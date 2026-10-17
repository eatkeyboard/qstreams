"""Single-use, budgeted post-development GPU measurement; no training entrypoint."""
import gc,json,os,subprocess,time,traceback
from contextlib import contextmanager
from pathlib import Path

import torch

from qstreams_v2_32.artifacts import atomic_json,read_json,file_hash,utc,source_manifest
from qstreams_v2_32.config import CONDITIONS,RuntimeConfig,DEV_TARGETS,digest
from qstreams_v2_32.data import TokenDataset
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.operations import checkpoint,validate_checkpoint_identity
from qstreams_v2_32.training import configure_numerics
from qstreams_v2_32_depth.collect import FROZEN_SOURCE
from qstreams_v2_32_depth.evidence import addon_manifest
from .measurement import measure

ADDON='bfdbbe10dc5b8a2d6e93ea5184c5366402b5fe7cb93f1f86c14a6ef24ced4930'
WALL_LIMIT_SECONDS=7200
DELIVERY_RESERVE_SECONDS=7200

def preflight(root):
    q=read_json(root/'queue.json');dev=read_json(root/'development/result.json')
    if q['status']!='awaiting_depth_diagnostics_and_delivery' or q['pid']!=839615:
        raise RuntimeError('Completed D8 queue required before independent depth work')
    if set(dev['conditions'])!={c.key for c in CONDITIONS}:raise RuntimeError('All13 selected qualifications required')
    if any((root/n).exists() for n in ('formal-approval.json','formal-ledger.json','freeze.json')):
        raise PermissionError('This helper has no formal execution authority')
    if any(root.glob('*.lock')):raise RuntimeError('Existing writer/transfer lock; do not duplicate work')
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip():
        raise RuntimeError('GPU must have no writer before the single depth launch')
    if source_manifest()['sha256']!=FROZEN_SOURCE or addon_manifest()['sha256']!=ADDON:
        raise RuntimeError('Scientific or original depth-addon source identity changed')
    source=Path(__file__).resolve().parents[2];manifest=read_json(source/'SOURCE_MANIFEST.json')
    if os.environ.get('QSTREAMS_DEPTH_RUNNER_SHA')!=manifest['sha256']:
        raise RuntimeError('Explicit independent helper identity required')
    for n,h in manifest['files'].items():
        if file_hash(source/n)!=h:raise RuntimeError('Depth helper member changed: '+n)
    return dev,manifest


@contextmanager
def exclusive(root):
    owned=[]
    try:
        for name in ('writer.lock','depth.lock'):
            p=root/name
            with p.open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'phase':'depth-development','started':utc()},f)
            owned.append(p)
        yield
    finally:
        for p in reversed(owned):
            if p.exists() and read_json(p).get('pid')==os.getpid():p.unlink()


def budget_admissible(summary,raw_seconds):
    if summary['allocation_hours']!=42 or summary['clock_reset'] or summary.get('formal_authorized'):
        raise RuntimeError('Depth must use the unchanged effective D8 development budget')
    if summary['used_hours']+1.25*raw_seconds/3600>42:raise RuntimeError('Insufficient budget for depth plus delivery reserve')


def main(root):
    from qstreams_v2_32_resume_d8.entry import install
    install()
    from qstreams_v2_32.budget import Ledger
    root=Path(root);out=root/'depth-development'
    if (out/'started.json').exists() or (out/'result.json').exists():raise FileExistsError('Depth was already launched; no automatic replay')
    dev,manifest=preflight(root);ledger=Ledger(root)
    budget_admissible(ledger.summary(),WALL_LIMIT_SECONDS+DELIVERY_RESERVE_SECONDS)
    out.mkdir(exist_ok=True);started=time.monotonic()
    def check():
        ledger.check('development')
        if time.monotonic()-started>=WALL_LIMIT_SECONDS:raise RuntimeError('Independent depth measurement wall cap reached')
        if ledger.summary()['remaining_hours']*3600<=DELIVERY_RESERVE_SECONDS:
            raise RuntimeError('Depth reached reserved delivery budget')
    with exclusive(root):
        with (out/'started.json').open('x',encoding='utf-8') as f:
            json.dump({'pid':os.getpid(),'at':utc(),'source':manifest['sha256'],'addon':ADDON,'development_sha256':digest(dev),'budget':ledger.summary()},f,indent=2)
        progress={'status':'running','started':utc(),'pid':os.getpid(),'conditions':{},'source':manifest['sha256'],
                  'addon':ADDON,'development_sha256':digest(dev),'formal_authorized':False}
        try:
            configure_numerics(19,'cuda')
            data=TokenDataset(root/'data','dev',DEV_TARGETS)
            for c in CONDITIONS:
                check();item=dev['conditions'][c.key]
                atomic_json(out/'active.json',{'condition':c.key,'started':utc(),'pid':os.getpid()})
                state=checkpoint(root,item['checkpoint']);validate_checkpoint_identity(root,state,c,19)
                if read_json((root/item['checkpoint']).with_suffix('.sha256.json'))['sha256']!=item['checkpoint_sha256']:
                    raise RuntimeError('Selected checkpoint differs from qualification')
                model=Decoder(c.model_config(),c.variant,19,RuntimeConfig(**item['runtime'])).cuda()
                model.load_state_dict(state['model'],strict=True);del state
                result=measure(model,data,out/c.key,check=check)
                result.update(condition=c.key,checkpoint=item['checkpoint'],checkpoint_sha256=item['checkpoint_sha256'],
                              selected_runtime=item['runtime'],original_numerical_status=item['audit_status'])
                atomic_json(out/c.key/'result.json',result)
                progress['conditions'][c.key]={'path':c.key+'/result.json','sha256':file_hash(out/c.key/'result.json'),
                      'budget_callback_seconds':result['budget_callback_seconds'],'peak_allocated_bytes':result['peak_allocated_bytes'],
                      'max_output_bytes':result['max_output_bytes'],'original_numerical_status':item['audit_status']}
                progress.update(at=utc(),budget=ledger.summary())
                atomic_json(out/'progress.json',progress)
                print(json.dumps({'condition':c.key,'status':'complete','seconds':result['budget_callback_seconds'],
                                 'peak_gib':result['peak_allocated_bytes']/2**30},ensure_ascii=True),flush=True)
                del model;gc.collect();torch.cuda.empty_cache()
            check()
            progress.update(status='complete',finished=utc(),seconds=time.monotonic()-started,budget=ledger.summary(),
                future_callback='qstreams_v2_32_depth_runner.measurement.training_callback',
                integration_scope='actual callback executed on all13 selected models with source/model gradients/AdamW resident; formal worker not activated')
            atomic_json(out/'result.json',progress);atomic_json(out/'progress.json',progress)
        except BaseException as exc:
            progress.update(status='incomplete',finished=utc(),error=repr(exc),traceback=traceback.format_exc(),
                            automatic_retry=False,budget=ledger.summary())
            atomic_json(out/'failure.json',progress);atomic_json(out/'progress.json',progress);raise
    return progress

if __name__=='__main__':
    import sys
    if len(sys.argv)!=2:raise SystemExit('One explicit artifact root required')
    main(sys.argv[1])
