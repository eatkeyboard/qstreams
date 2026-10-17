"""Independent release checks of saved files; no experiment execution."""
from pathlib import Path
import argparse, ast, hashlib, json, os, re, sqlite3

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def review(out):
    repo=Path(__file__).resolve().parents[2];r=out/'reproducibility';v=out/'verification'
    n=0
    def ck(b,label):
        nonlocal n
        if not b:raise AssertionError(label)
        n+=1
    for row in load(r/'metadata/source-provenance.json'):
        ck(sha(r/row['path'])==row['original_sha256']==row['export_sha256'],'original source '+row['path'])
    for row in load(r/'metadata/input-inventory.json'):
        ck(sha(r/row['path'])==row['sha256'],'input '+row['path'])
    base=repo.parent/'i_love_encoder_artifacts/qstreams-attn-transfer/paper-v3-20261014'
    ck(sha(base/'FREEZE.json')=='a0fb1c5e257031d5f4787bc387ff816958e0a0ed5665b661e50a6ec00dcab959','base freeze identity')
    for p,h in load(base/'FREEZE.json')['files'].items():ck(sha(base/p)==h,'frozen original '+p)
    for f in (base/'generated').iterdir():
        if f.is_file():ck(sha(r/'results'/f.name)==sha(f),'unchanged scientific result '+f.name)
    # Exact text tables and normalized plotting geometries, not metadata-dependent PDF bytes.
    regenerated=v/'regenerated-figures'
    for f in regenerated.glob('*.tex'):
        ck((r/'results'/f.name).is_file(),'regenerated table present')
        ck(sha(f)==sha(r/'results'/f.name),'regenerated table '+f.name)
    from PIL import Image,ImageChops
    images=[]
    for f in regenerated.glob('*.png'):
        target=r/'results'/f.name
        ck(target.is_file(),'figure target '+f.name)
        with Image.open(f) as a,Image.open(target) as b:
            ck(a.size==b.size,'figure size '+f.name)
            # Same plotting code and scalar input should reproduce exact pixels here.
            ck(ImageChops.difference(a.convert('RGB'),b.convert('RGB')).getbbox() is None,'figure pixels '+f.name)
        images.append(f.name)
    ck(len(images)==16,'all sixteen figures regenerated')
    plan=load(r/'metadata/t1/plan.json');ids=load(r/'metadata/t1/accepted-identities.json')
    import sys
    sys.path.insert(0,str(r/'src'))
    from qstreams_test_v1.loader import builder
    ck(len(plan['models'])==162 and len(ids)==162,'all accepted model identities')
    for row in plan['models']:
        _,validate=builder(row['batch']);validate(ids[row['run']]);ck(True,'validated identity')
    ck(len(list((r/'evidence/t1/qualifications').glob('*.json')))==162,'all qualifications distributed')
    indexes=load(r/'metadata/data-indexes.json')['files'];total=0
    for item in indexes:
        p=r/item['path'];ck(sha(p)==item['sha256'],'accepted index SHA')
        c=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)
        rows=c.execute('select count(*) from '+item['table']).fetchone()[0]
        ck(rows==item['rows'],'index rows');total+=rows;c.close()
    ck(total==2683291,'historical exclusion inventory')
    # No code executes on import solely to connect to a cloud machine.
    sources=list((r/'src').rglob('*.py'))
    for p in sources:ast.parse(p.read_text(encoding='utf-8'));ck(True,'syntax '+p.name)
    patterns={
      'private_key':r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
      'github_token':r'\b(?:ghp_|github_pat_)[A-Za-z0-9_]{30,}',
      'hf_token':r'\bhf_[A-Za-z0-9]{25,}',
      'aws_key':r'\bAKIA[0-9A-Z]{16}\b',
      'openai_key':r'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{35,}',
    }
    scanned=0;hits=[]
    for p in r.rglob('*'):
        if not p.is_file() or any(z in p.parts for z in ['__pycache__','.pytest_cache']):continue
        ck(p.suffix.lower() not in ['.pt','.pth','.safetensors','.bin','.parquet','.env','.pem','.key'],'file allowlist '+p.name)
        if p.suffix.lower() in ['.py','.json','.md','.txt','.tex','.bib','.cff','.toml','.csv']:
            s=p.read_text(encoding='utf-8');scanned+=1
            for name,pat in patterns.items():
                if re.search(pat,s):hits.append({'path':str(p.relative_to(r)),'pattern':name})
    ck(not hits,'credential-pattern scan; values never printed')
    result=dict(status='passed',pid=os.getpid(),checks=n,scientific_source_files=len(sources),
        model_identities=162,figure_pixel_matches=len(images),index_rows=total,
        text_files_scanned=scanned,credential_patterns_found=hits,
        base_frozen_files=len(load(base/'FREEZE.json')['files']),
        scope='Export/source identities, all model identity contracts, exact figure pixels/table bytes, hash-only indexes and distribution scan. No GPU or trained-weight read.')
    write(v/'independent-release-review.json',result);print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);review(p.parse_args().out)
