"""Small evidence archive and explicit new-weight backup inventory."""
from pathlib import Path
import zipfile
from .artifacts import atomic_json,read_json,file_hash,archive_source,source_manifest,utc
from .config import CONDITIONS,formal_order
from .workflow import formal_directory

def package(root,*,development=False):
    root=Path(root);phase='development' if development else 'formal'
    if development:
        result=read_json(root/'development/result.json')
        if result['status']!='complete':raise RuntimeError('Development incomplete')
    else:
        from .workflow import require_evaluation_admission
        require_evaluation_admission(root)
        if read_json(root/'evaluation-complete.json')['status']!='complete':raise RuntimeError('Formal evaluation incomplete')
        if read_json(root/'report/independent-verification.json')['status']!='passed':raise RuntimeError('Independent statistics verification required')
        result=read_json(root/'development/result.json')
    folder=root/f'delivery-{phase}';folder.mkdir(parents=True,exist_ok=True)
    archive_source(folder/'source.zip')
    weights=[]
    for c in CONDITIONS:weights.append(root/result['conditions'][c.key]['checkpoint'])
    if not development:
        weights.extend(formal_directory(root,row)/'final.pt' for row in formal_order())
    inventory=[]
    for p in weights:
        receipt=read_json(p.with_suffix('.sha256.json'))
        inventory.append({'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':receipt['sha256'],
                          'kind':'selected_development' if 'development' in p.parts else 'formal_final'})
    evidence={}
    for p in sorted(root.rglob('*')):
        if not p.is_file() or folder in p.parents:continue
        rel=p.relative_to(root)
        if any(part in ('tmp','__pycache__') or part.startswith('cpu-test-') for part in rel.parts):continue
        if p.suffix in ('.json','.jsonl','.md','.txt','.log','.xml','.csv','.png','.html','.npz') and p.stat().st_size<100*2**20:
            evidence[rel.as_posix()]=p
    path=folder/'evidence.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for name,p in evidence.items():z.write(p,name)
    data=[]
    for p in [root/'data/excluded.sqlite',root/'data/new-holdout/documents.sqlite',*(root/'data/new-holdout/holdout').glob('*.bin')]:
        data.append({'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':file_hash(p),'kind':'new_data_identity'})
    files=[{'path':(folder/'source.zip').relative_to(root).as_posix(),'bytes':(folder/'source.zip').stat().st_size,'sha256':file_hash(folder/'source.zip'),'kind':'source'},
           {'path':path.relative_to(root).as_posix(),'bytes':path.stat().st_size,'sha256':file_hash(path),'kind':'small_evidence'},*weights_as_rows(inventory),*data]
    value={'status':'ready_for_local_backup','phase':phase,'at':utc(),'source':source_manifest()['sha256'],
           'weight_count':len(weights),'files':files,'member_hashes':{name:file_hash(p) for name,p in evidence.items()},
           'backup_status':'not_run','independent_sha_status':'not_run','visual_status':'not_run' if not development else 'not_applicable'}
    atomic_json(folder/'backup-manifest.json',value);return value

def weights_as_rows(inventory):return inventory
