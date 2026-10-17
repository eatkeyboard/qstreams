"""Explicitly authorized, single-worker, evaluation-only GPU execution.

This module is prepared locally. No GPU readiness is asserted until the separate
qualification phase and its independent CPU review have actually succeeded.
"""
from __future__ import annotations
from dataclasses import replace
from datetime import datetime
import gc, gzip, hashlib, io, json, os, shutil, subprocess, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from qstreams_attn_transfer_run.data import validate_binding, dataset
from qstreams_attn_transfer_run.state import build_model
from qstreams_v2_32.training import configure_numerics, rng_state
from .guards import read, now, validate_authorization, enforce_memory, acquire_lock, release_lock
from .interventions import Intervention, UndefinedRMS, evaluation_copy, preserved_evaluation
from .plan import sha, write_new
from .recompute import qualification_gates, summarize_arm

ART=Path('/root/autodl-tmp/qstreams-attn-transfer-r1-artifacts')

def state_digest(model) -> str:
    h=hashlib.sha256()
    for n,t in model.state_dict().items():
        h.update(n.encode());h.update(str((t.shape,t.dtype)).encode())
        h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def same_tree(a,b) -> bool:
    import numpy as np
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(same_tree(x,y) for x,y in zip(a,b))
    return a==b

def load_evaluation_model(entry: dict):
    # Read the new experiment's selected, SHA-bound checkpoint once for actual
    # evaluation. No data-shard body hashes, old backup revalidation or download.
    ck=entry['checkpoint'];path=ART/ck['path']
    if ART.resolve() not in path.resolve().parents or path.is_symlink():raise RuntimeError('Checkpoint path escape')
    if path.stat().st_size!=ck['bytes']:raise RuntimeError('Checkpoint size changed')
    body=path.read_bytes()
    if hashlib.sha256(body).hexdigest()!=ck['sha256']:raise RuntimeError('Checkpoint SHA changed')
    state=torch.load(io.BytesIO(body),map_location='cpu',weights_only=False);del body
    if state.get('format')!='at1-full-state-v1' or state.get('next_step')!=9155 or not state.get('safe_batch_boundary'):
        raise RuntimeError('Not an accepted complete final')
    identity=state['identity']
    if identity['sha256']!=ck['identity_sha256'] or identity['intervention']['family']!=entry['family'] or identity['intervention']['mode']!=entry['mode'] or identity['train']['seed']!=entry['seed']:
        raise RuntimeError('Wrong checkpoint identity')
    model=build_model(identity)
    model.load_state_dict(state['model'],strict=True);del state
    model.runtime=replace(model.runtime,micro_batch=1,compiled=False,prefetch=0)
    model.eval().requires_grad_(False)
    return model.to('cuda')

def window(ds,index):
    x,y=ds.window(index)
    return torch.tensor(x,dtype=torch.long,device='cuda')[None],torch.tensor(y,dtype=torch.long,device='cuda')[None]

def ce(logits,y) -> float:
    if not bool(torch.isfinite(logits).all()):raise FloatingPointError('Nonfinite logits')
    v=float(F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.flatten()))
    if not __import__('math').isfinite(v):raise FloatingPointError('Nonfinite CE')
    return v

def spec(a):return Intervention(a['kind'],a['scope'],a['matched_rms'])

def qualify(model,adapter,ds,p,entry) -> dict:
    rows=[];timings={};probes={};before=state_digest(model);adapter_before=state_digest(adapter)
    rng_before=rng_state();start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    with preserved_evaluation(model),preserved_evaluation(adapter):
        for i in p['qualification_windows']:
            x,y=window(ds,i)
            a=model(x,return_logits=True).logits
            adapter.intervention=Intervention();b=adapter(x,return_logits=True).logits
            repeated=model(x,return_logits=True).logits
            changed=x.clone();changed[:,512:]=(changed[:,512:]+1)%model.config.vocab
            causal=model(changed,return_logits=True).logits
            old=model.runtime
            try:
                model.runtime=replace(old,precision='fp32')
                reference=model(x,return_logits=True).logits
            finally:model.runtime=old
            den=float(torch.linalg.vector_norm(reference.double()))
            if den==0:raise FloatingPointError('Undefined reference logits norm')
            rows.append({'window':i,'ce_bf16':ce(a,y),'ce_fp32':ce(reference,y),
                'relative_logits_l2':float(torch.linalg.vector_norm((a-reference).double()))/den,
                'noop_exact':torch.equal(a,b),'repeat_exact':torch.equal(a,repeated),
                'causal_exact':torch.equal(a[:,:512],causal[:,:512])})
            del a,b,repeated,causal,reference
        x,y=window(ds,0)
        for arm in entry['arms']:
            adapter.intervention=spec(arm);torch.cuda.synchronize();t=time.perf_counter()
            try:
                logits=adapter(x,return_logits=True).logits;ce(logits,y)
                torch.cuda.synchronize();timings[arm['name']]=time.perf_counter()-t
                repeat=adapter(x,return_logits=True).logits
                changed=x.clone();changed[:,512:]=(changed[:,512:]+1)%model.config.vocab
                future=adapter(changed,return_logits=True).logits
                probes[arm['name']]={'status':'ok','repeat_exact':torch.equal(logits,repeat),
                                    'causal_exact':torch.equal(logits[:,:512],future[:,:512])}
                del logits,repeat,future
            except UndefinedRMS as e:
                probes[arm['name']]={'status':'undefined_rms','zero_replacement_vectors':e.count}
                torch.cuda.synchronize();timings[arm['name']]=time.perf_counter()-t
        adapter.intervention=Intervention()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profile:
            adapter(x,return_logits=True)
        ops=sorted(e.key for e in profile.key_averages() if 'scaled_dot_product' in e.key)
    gates=qualification_gates(rows,p['qualification'])
    state_ok=before==state_digest(model) and adapter_before==state_digest(adapter)
    rng_ok=same_tree(rng_before,rng_state());memory=enforce_memory(p)
    probe_ok=all(v['status']=='undefined_rms' or (v['repeat_exact'] and v['causal_exact']) for v in probes.values())
    passed=all(gates.values()) and probe_ok and state_ok and rng_ok and 'aten::_scaled_dot_product_flash_attention' in ops
    return {'status':'passed' if passed else 'failed','windows':rows,'gates':gates,
        'state_unchanged':state_ok,'rng_restored':rng_ok,'memory':memory,'prefill_operators':ops,
        'adapter_probe_seconds':timings,'adapter_probe_status':probes,'seconds':time.perf_counter()-start}

def score(adapter,ds,p,entry,out,plan_sha):
    groups={a['name']:[] for a in entry['arms']};before=state_digest(adapter);rng_before=rng_state()
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    # Compressed, per-window evidence; no logits/activations/checkpoint bodies saved.
    with (out/'windows.jsonl.gz').open('xb') as raw, gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as stream, preserved_evaluation(adapter):
        for i in p['evaluation_windows']:
            x,y=window(ds,i);adapter.intervention=Intervention()
            baseline=adapter(x,return_logits=True).logits
            base_ce=ce(baseline,y);base_geometry=adapter.measurements
            base_norm=float(torch.linalg.vector_norm(baseline.double()))
            for arm in entry['arms']:
                row={'run':entry['run'],'arm':arm['name'],'window':i,'plan_sha256':plan_sha,
                     'checkpoint_sha256':entry['checkpoint']['sha256']}
                adapter.intervention=spec(arm)
                try:
                    logits=baseline if arm['kind']=='none' else adapter(x,return_logits=True).logits
                    value=base_ce if arm['kind']=='none' else ce(logits,y)
                    diff=logits-baseline
                    row.update(status='ok',ce=value,baseline_ce=base_ce,delta_ce=value-base_ce,
                        logits_difference_l2=float(torch.linalg.vector_norm(diff.double())),
                        baseline_logits_l2=base_norm,logits_max_abs=float(diff.abs().max()),
                        geometry=base_geometry if arm['kind']=='none' else adapter.measurements)
                    if arm['kind']!='none':del logits
                    del diff
                except UndefinedRMS as e:
                    row.update(status='undefined_rms',zero_replacement_vectors=e.count)
                stream.write((json.dumps(row,ensure_ascii=True,allow_nan=False)+'\n').encode())
                groups[arm['name']].append({k:v for k,v in row.items() if k!='geometry'})
                enforce_memory(p)
            stream.flush();raw.flush()
            if shutil.disk_usage(out).free<2*2**30:raise OSError('Evidence disk reserve exhausted')
            del baseline
    result={'status':'complete','state_unchanged':before==state_digest(adapter),
        'rng_restored':same_tree(rng_before,rng_state()),'memory':enforce_memory(p),
        'seconds':time.perf_counter()-start,'evidence_sha256':sha(out/'windows.jsonl.gz'),
        'arms':{a:summarize_arm(rows,p['evaluation_windows']) for a,rows in groups.items()}}
    if not result['state_unchanged'] or not result['rng_restored']:raise RuntimeError('Evaluation mutated state or RNG')
    return result

def worker(plan_path,auth_path,binding_path,phase,out,index,owner_pid):
    p,a,_=validate_authorization(plan_path,auth_path,phase)
    if read(ART/'writer.lock').get('pid')!=owner_pid or os.getppid()!=owner_pid:
        raise RuntimeError('Unique parent ownership missing')
    if sha(binding_path)!=p['data_binding_sha256']:raise RuntimeError('Data binding changed')
    binding=validate_binding(binding_path);entry=p['models'][index]
    configure_numerics(entry['seed'],'cuda')
    ds=dataset(binding,'dev',8_388_608)
    model=load_evaluation_model(entry);adapter=evaluation_copy(model,Intervention())
    out.mkdir()  # no overwrite or implicit retry
    result=(qualify(model,adapter,ds,p,entry) if phase=='qualify' else
            score(adapter,ds,p,entry,out,sha(plan_path)))
    result.update(run=entry['run'],plan_sha256=sha(plan_path),authorization_sha256=sha(auth_path),
                  checkpoint_sha256=entry['checkpoint']['sha256'],completed_at_utc=now().isoformat(),pid=os.getpid(),
                  environment={'torch':str(torch.__version__),'cuda':torch.version.cuda,
                    'device':torch.cuda.get_device_name(),'capability':list(torch.cuda.get_device_capability()),
                    'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
                    'tf32':torch.backends.cuda.matmul.allow_tf32,'micro_batch':1,'compiled':False})
    write_new(out/'result.json',result)
    if result['status']=='failed':raise RuntimeError('Forward qualification failed; evidence retained')

def execute(plan_path: Path,auth_path: Path,binding_path: Path,phase: str,out: Path,review: Path | None = None):
    p,a,elapsed=validate_authorization(plan_path,auth_path,phase)
    if sys.platform!='linux':raise RuntimeError('Cloud Linux execution only; no local GPU dispatch')
    if out.name!=phase:raise ValueError('Phase directories must be named qualify/interventions under one session root')
    if sha(binding_path)!=p['data_binding_sha256']:raise RuntimeError('Binding changed')
    # Parent authorization validation precedes every model body/token read.
    if phase=='interventions':
        if review is None:raise PermissionError('Separate CPU qualification review required')
        v=read(review)
        if v.get('status')!='passed' or v.get('plan_sha256')!=sha(plan_path):raise PermissionError('Qualification not admitted')
        expected={m['run']+'/result.json' for m in p['models']}
        if set(v['files'])!=expected or any(sha(out.parent/'qualify'/k)!=h for k,h in v['files'].items()):raise RuntimeError('Qualification receipts changed')
        if elapsed+v['projected_remaining_hours']>a['cap_hours']:raise TimeoutError('Measured remaining quote exceeds approved cap')
    elif phase!='qualify':raise ValueError('Unknown phase')
    elif elapsed>=p['quote']['qualification_subcap_hours']:raise TimeoutError('Qualification subcap exhausted')
    if out.exists():raise FileExistsError('No overwrite/retry of a completed or partial phase')
    # Both phases share one immutable authorization/start. A different parent
    # directory is not a recovery path; it requires a newly reviewed protocol.
    session=out.parent/'mechanism-session.json'
    session_identity={'plan_sha256':sha(plan_path),'authorization_sha256':sha(auth_path),
                      'started_at_utc':a['started_at_utc'],'cap_hours':a['cap_hours']}
    if phase=='qualify':
        if session.exists():raise FileExistsError('Qualification session already started; no reset/retry')
    elif not session.exists() or read(session)!=session_identity:
        raise PermissionError('Original mechanism authorization/clock binding required')
    forbidden=[ART/'backup/transfer.lock',ART/'formal-p1/writer.lock',ART/'r7-production-p1-20261011/writer.lock',
               ART/'supplement45-production-p1/writer.lock',Path('/root/autodl-tmp/qstreams-v2-d3-artifacts/writer.lock')]
    if any(f.exists() for f in forbidden):raise RuntimeError('Prior workload/transfer lock present')
    query=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],check=True,capture_output=True,text=True)
    if query.stdout.strip():raise RuntimeError('GPU is occupied')
    if shutil.disk_usage(ART).free<(p['quote']['storage_budget_gib']+2)*2**30:raise OSError('Insufficient evidence storage')
    out.mkdir(parents=True)
    if phase=='qualify':write_new(session,session_identity)
    owner={'pid':os.getpid(),'phase':phase,'plan_sha256':sha(plan_path),'auth_sha256':sha(auth_path)}
    acquire_lock(ART/'writer.lock',owner)
    try:
        for index,m in enumerate(p['models']):
            _,_,elapsed=validate_authorization(plan_path,auth_path,phase)
            remaining=(a['cap_hours']-elapsed)*3600
            if phase=='qualify':remaining=min(remaining,(p['quote']['qualification_subcap_hours']-elapsed)*3600)
            if remaining<=0:raise TimeoutError('Phase clock exhausted')
            cmd=[sys.executable,'-m','qstreams_mechanism_v1','_worker','--plan',str(plan_path),
                '--authorization',str(auth_path),'--binding',str(binding_path),'--phase',phase,
                '--output',str(out/m['run']),'--index',str(index),'--owner',str(os.getpid())]
            with (out/(m['run']+'.log')).open('x',encoding='utf-8') as log:
                child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
                try:
                    rc=child.wait(timeout=min(remaining,p['quote']['per_model_timeout_seconds']))
                except BaseException:
                    child.kill();child.wait();raise
            if rc:raise RuntimeError(f'Worker {m["run"]} failed with {rc}; no retry')
        write_new(out/'COMPLETE.json',{'status':'phase_complete','phase':phase,'plan_sha256':sha(plan_path),
             'auth_sha256':sha(auth_path),'completed_at_utc':now().isoformat(),'independent_review_pending':True})
    except BaseException as e:
        write_new(out/'STOP.json',{'type':type(e).__name__,'message':str(e),'at':now().isoformat(),'owner':owner})
        raise
    finally:release_lock(ART/'writer.lock',owner)
