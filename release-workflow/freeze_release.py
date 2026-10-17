"""Finalize and independently verify the new publication release."""
from pathlib import Path
import argparse,hashlib,json,os,zipfile
from datetime import datetime,timezone

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def verify_archives(out):
    n=0;packages={}
    def ck(b,label):
        nonlocal n
        if not b:raise AssertionError(label)
        n+=1
    for receipt,root in [('upload-package.json','manuscript'),('repro-package.json','reproducibility')]:
        record=load(out/'verification'/receipt);p=out/record['filename']
        ck(sha(p)==record['sha256'],'ZIP outer SHA')
        if root=='manuscript':expected={k:{'sha256':v} for k,v in record['files'].items()}
        else:
            manifest=load(out/root/'MANIFEST.json');expected=manifest['files'].copy()
            expected['MANIFEST.json']={'sha256':record['manifest_sha256']}
        with zipfile.ZipFile(p) as z:
            ck(len(z.namelist())==len(set(z.namelist())),'no duplicate members')
            ck(set(z.namelist())==set(expected),'exact member inventory')
            for name,info in expected.items():
                ck(not Path(name).is_absolute() and '..' not in Path(name).parts,'safe relative path')
                ck('__pycache__' not in name and '.pytest_cache' not in name,'no cache')
                h=hashlib.sha256()
                with z.open(name) as f:
                    for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
                ck(h.hexdigest()==info['sha256'],'member digest '+name)
                ck(sha(out/root/name)==info['sha256'],'on-disk digest '+name)
            if root=='reproducibility':
                for name in ['LICENSE','LICENSES/Apache-2.0.txt','LICENSES/CC-BY-4.0.txt','NOTICE','THIRD_PARTY.md','tools/verify_results.py','tools/models.py','tools/build_figures.py','paper/main.pdf','data-indexes/excluded.sqlite']:
                    ck(name in expected,'required release file '+name)
                ck('Apache License' in z.read('LICENSE').decode(),'Apache text')
                ck('Creative Commons Attribution 4.0 International' in z.read('LICENSES/CC-BY-4.0.txt').decode(),'CC text')
            else:ck('main.pdf' not in expected and 'main.bbl' in expected,'arXiv source scope')
        packages[p.name]=dict(bytes=p.stat().st_size,sha256=record['sha256'],members=len(expected))
    result=dict(status='passed',pid=os.getpid(),checks=n,packages=packages,
        scope='Independent second-process whole-ZIP, all member and on-disk SHA checks; no GPU or original model/token reads.')
    write(out/'verification/independent-archive-review.json',result);print(json.dumps(result))

def freeze(out):
    assert not (out/'FREEZE.json').exists(),'already frozen'
    for name in ['independent-archive-review.json','independent-release-review.json','scalar-review.json','models-54.json','cpu-tests.json','pdf-review.json','clean-room-review.json','visual-review.json']:
        assert load(out/'verification'/name)['status']=='passed',name
    files={}
    for p in sorted((out/'verification').glob('*.json')):files[p.relative_to(out).as_posix()]=sha(p)
    for name in ['qstreams-arxiv-v1-source.zip','qstreams-reproducibility-v1.zip','manuscript/main.pdf','SUBMISSION_GUIDE_ZH.md','submission-metadata.json','submission-metadata.txt','reproducibility/MANIFEST.json']:
        files[name]=sha(out/name)
    repo=Path(__file__).resolve().parents[2]
    sources={p.relative_to(repo).as_posix():sha(p) for directory in [repo/'paper/qstreams-arxiv-v1',repo/'ops/arxiv_release_v1'] for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    record=dict(schema='qstreams-arxiv-submission-v1-release-freeze',status='frozen',pid=os.getpid(),
        created_utc=datetime.now(timezone.utc).isoformat(),title='Qstreams: Role-Biased Residual Streams for Transformers',
        author='Jianfeng Chen',affiliation='Independent Researcher',email='gg.eat.keyboard@gmail.com',
        primary_category='cs.LG',code_license='Apache-2.0',content_license='CC-BY-4.0',
        license_authorization='User explicitly selected the recommended license combination.',
        base_v3_freeze_sha256='a0fb1c5e257031d5f4787bc387ff816958e0a0ed5665b661e50a6ec00dcab959',
        files=files,repository_sources=sources,uploaded=False,public_repository_created=False,
        new_GPU_runs=False,new_training=False,original_weights_read=False,raw_tokens_read=False,
        model_bodies_distributed=False,hash_only_exclusion_indexes_distributed=True,
        remaining_user_steps=['cs.LG endorsement if required by account','arXiv upload and server-generated PDF review','author final submission','choose and publish the separate source/results repository or archive'])
    write(out/'FREEZE.json',record)
    sums=[f'{sha(out/n)}  {n}' for n in ['qstreams-arxiv-v1-source.zip','qstreams-reproducibility-v1.zip','manuscript/main.pdf','FREEZE.json']]
    (out/'SHA256SUMS.txt').write_text('\n'.join(sums)+'\n',encoding='utf-8')
    print(json.dumps({'status':'frozen','pid':os.getpid(),'files':len(files),'source_files':len(sources),'freeze_sha256':sha(out/'FREEZE.json')}))

def verify_freeze(out):
    r=load(out/'FREEZE.json');repo=Path(__file__).resolve().parents[2];n=0
    assert os.getpid()!=r['pid']
    for rel,h in r['files'].items():assert sha(out/rel)==h,rel;n+=1
    for rel,h in r['repository_sources'].items():assert sha(repo/rel)==h,rel;n+=1
    assert load(out/'verification/independent-archive-review.json')['pid']!=r['pid'];n+=1
    result=dict(status='passed',pid=os.getpid(),checks=n,freeze_sha256=sha(out/'FREEZE.json'),
        scope='Independent frozen delivery and repository-source identities. Successful earlier numerical reviews are reused by SHA.')
    write(out/'VERIFY_FREEZE.json',result);print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['archives','freeze','verify-freeze']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    {'archives':verify_archives,'freeze':freeze,'verify-freeze':verify_freeze}[a.action](a.out)
