"""Evidence package with sidecar inventories; accepted old bodies are not reread."""
from pathlib import Path
import zipfile
from qstreams_v2_32.artifacts import read_json, atomic_json, file_hash, archive_source, utc
from qstreams_v2_32.config import CONDITIONS, formal_order
from qstreams_v2_32.workflow import require_evaluation_admission, formal_directory
from .resource import require_frozen, data_stat_check


def package(root):
    root=Path(root); f=require_frozen(root); require_evaluation_admission(root); data_stat_check(root)
    if read_json(root/'evaluation-complete.json')['status']!='complete': raise RuntimeError('Uniform evaluation incomplete')
    if read_json(root/'report/independent-verification.json')['status']!='passed': raise RuntimeError('Independent statistics missing')
    folder=root/'delivery-formal-f1';folder.mkdir(exist_ok=False)
    archive_source(folder/'science-source.zip')
    weights=[];depth=[]
    for row in formal_order():
        d=formal_directory(root,row);p=d/'final.pt';receipt=read_json(p.with_suffix('.sha256.json'))
        weights.append({'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':receipt['sha256'],'kind':'formal_final'})
        for step in (0,3052,15259,30517):
            p=d/f'analysis-{step}.depth.json';v=read_json(p)
            if v['snapshot_kind']!='formal_training':raise RuntimeError('Missing actual formal depth snapshot')
            depth.append({'path':p.relative_to(root).as_posix(),'sha256':file_hash(p)})
    for c in CONDITIONS:
        p=root/f['conditions'][c.key]['checkpoint'];receipt=read_json(p.with_suffix('.sha256.json'))
        weights.append({'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':receipt['sha256'],
                        'kind':'selected_development','reuse_existing_dual_sha':True})
    data=[{'path':str(Path(n).relative_to(root)),'bytes':v['bytes'],'sha256':v['sha256'],
           'kind':'new_data_identity','reuse_existing_dual_sha':True}
          for n,v in read_json(root/'formal-input-stats-f1.json')['files'].items() if v.get('kind')=='sealed_data']
    evidence={}
    for p in sorted(root.rglob('*')):
        if not p.is_file() or folder in p.parents:continue
        rel=p.relative_to(root)
        if any(part in ('tmp','__pycache__') or part.startswith('cpu-test-') for part in rel.parts):continue
        if p.suffix in ('.json','.jsonl','.md','.txt','.log','.xml','.csv','.png','.html','.npz') and p.stat().st_size<100*2**20:
            evidence[rel.as_posix()]=p
    archive=folder/'evidence.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for name,p in evidence.items():z.write(p,name)
    source=Path(__file__).resolve().parents[2]
    sources=folder/'formal-and-depth-source.zip'
    with zipfile.ZipFile(sources,'x',zipfile.ZIP_DEFLATED) as z:
        m=read_json(source/'SOURCE_MANIFEST.json')
        for name in m['files']:z.write(source/name,'formal/'+name)
        z.write(source/'SOURCE_MANIFEST.json','formal/SOURCE_MANIFEST.json')
        for base,sha in m['dependency_packages'].items():
            base=Path(base);other=read_json(base/'SOURCE_MANIFEST.json')
            for name in other['files']:z.write(base/name,base.name+'/'+name)
            z.write(base/'SOURCE_MANIFEST.json',base.name+'/SOURCE_MANIFEST.json')
    files=[{'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':file_hash(p),'kind':'small_archive'}
           for p in (archive,sources,folder/'science-source.zip')]
    v={'status':'ready_for_unique_local_backup','at':utc(),'freeze':f['sha256'],'formal_final_count':39,
       'selected_development_count':13,'depth_snapshots':depth,'files':files+weights+data,
       'member_hashes':{n:file_hash(p) for n,p in evidence.items()},'backup_status':'not_run',
       'independent_sha_status':'not_run','visual_status':'not_run','pending_depth_report_review':True}
    atomic_json(folder/'backup-manifest.json',v);return v
