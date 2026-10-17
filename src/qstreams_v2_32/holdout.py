"""Document-disjoint new holdout; no access to historical test token files."""
from pathlib import Path
import hashlib
import json
import re
import sqlite3
import numpy as np
from .artifacts import atomic_json,file_hash,read_json
from .config import VERSION,DATA_REVISION,TOKENIZER_REVISION,FINAL_TARGETS,digest
from .data import Document,TokenWriter,TokenDataset,normalized_hash,verify_data

HISTORICAL_FAMILIES={'moe-v1','qread-v1','qroles-v1','qstreams-v1'}

def bind_data(root:Path,directory:Path):
    manifest=verify_data(directory)
    p=manifest['provenance']
    if manifest['seed']!=20260913 or p['data_revision']!=DATA_REVISION or p['tokenizer_revision']!=TOKENIZER_REVISION:
        raise RuntimeError('Historical train/dev identity differs from v2 protocol')
    value={'directory':str(directory.resolve()),'sha256':manifest['sha256'],
           'document_index_sha256':manifest['document_index_sha256'],'read_only':True,'allowed_splits':['train','dev']}
    path=root/'data/binding.json'
    if path.exists() and read_json(path)!=value: raise RuntimeError('Do not replace an existing data binding')
    atomic_json(path,value);atomic_json(root/'data/manifest-copy.json',manifest)
    return value

def exclusion_index(destination:Path,catalog:dict,*,fixtures=False):
    """Catalog records bind indices to checksum-verified historical data manifests."""
    if not fixtures and set(catalog.get('families',{}))!=HISTORICAL_FAMILIES:
        raise RuntimeError('Historical language-model data coverage is incomplete')
    rows=catalog.get('indices',[])
    if not rows: raise RuntimeError('No historical document exclusion evidence')
    known={r['id'] for r in rows}
    if any(i not in known for i in catalog.get('families',{}).values()): raise RuntimeError('Unresolved historical dataset alias')
    if not fixtures:
        aliases=catalog.get('binding_evidence',[])
        if not {'qroles-v1','qstreams-v1'}<=set(r['family'] for r in aliases):
            raise RuntimeError('Readonly historical data reuse needs original binding evidence')
        byid={r['id']:r for r in rows}
        for alias in aliases:
            path=Path(alias['path'])
            if file_hash(path)!=alias['sha256']:raise RuntimeError('Historical binding evidence changed')
            value=read_json(path);target=byid[catalog['families'][alias['family']]]
            if Path(value['directory']).resolve()!=Path(target['index']).parent.resolve():
                raise RuntimeError('Historical data alias points to an unexcluded document index')
        if any(read_json(Path(row['manifest']))['provenance']['data_revision']!=DATA_REVISION for row in rows):
            raise RuntimeError('Unexpected historical language-data revision; expand provenance review')
    if destination.exists(): raise FileExistsError('Preserve prior exclusion preparation')
    destination.parent.mkdir(parents=True,exist_ok=True)
    out=sqlite3.connect(destination)
    out.execute('CREATE TABLE excluded (hash TEXT PRIMARY KEY) WITHOUT ROWID')
    evidence=[]
    try:
        for row in rows:
            index=Path(row['index']);manifest_path=Path(row['manifest'])
            manifest=read_json(manifest_path)
            if file_hash(manifest_path)!=row['manifest_file_sha256'] or file_hash(index)!=row['index_sha256']:
                raise RuntimeError('Historical index/manifest evidence changed')
            if manifest.get('document_index_sha256')!=row['index_sha256']:
                raise RuntimeError('Historical manifest does not bind this index')
            if digest({k:v for k,v in manifest.items() if k!='sha256'})!=manifest.get('sha256'):
                raise RuntimeError('Historical manifest content identity is invalid')
            db=sqlite3.connect(index.resolve().as_uri()+'?mode=ro',uri=True)
            try:
                cursor=db.execute('SELECT hash FROM docs');count=0
                while batch:=cursor.fetchmany(8192):
                    if any(not re.fullmatch('[0-9a-f]{64}',r[0]) for r in batch): raise RuntimeError('Malformed historical document hash')
                    out.executemany('INSERT OR IGNORE INTO excluded VALUES(?)',batch);count+=len(batch)
                out.commit()
            finally: db.close()
            evidence.append({**row,'documents':count})
        total=out.execute('SELECT count(*) FROM excluded').fetchone()[0]
    finally: out.close()
    result={'catalog_sha256':digest(catalog),'indices':evidence,'documents':total,'sha256':file_hash(destination)}
    atomic_json(destination.with_suffix('.json'),result)
    return result

def build_holdout(directory:Path,documents,encoder,exclusions:Path,*,provenance:dict,
                  targets=FINAL_TARGETS,check=lambda:None):
    if (directory/'manifest.json').exists() or (directory/'PREPARING.json').exists():
        raise FileExistsError('Holdout preparation already exists; verify or preserve it')
    directory.mkdir(parents=True,exist_ok=True)
    atomic_json(directory/'PREPARING.json',{'targets':targets,'provenance':provenance})
    ex=sqlite3.connect(exclusions.resolve().as_uri()+'?mode=ro',uri=True)
    db=sqlite3.connect(directory/'documents.sqlite')
    db.execute('CREATE TABLE docs(hash TEXT PRIMARY KEY,source TEXT,row_id INTEGER,raw_hash TEXT,encoded INTEGER,kept INTEGER)')
    writer=TokenWriter(directory/'holdout',targets);seen=excluded=duplicates=0
    try:
        for doc in documents:
            seen+=1
            if seen%1024==1: check()
            key=normalized_hash(doc.text)
            if ex.execute('SELECT 1 FROM excluded WHERE hash=?',(key,)).fetchone(): excluded+=1;continue
            if db.execute('SELECT 1 FROM docs WHERE hash=?',(key,)).fetchone(): duplicates+=1;continue
            tokens=encoder(doc.text)+[2];kept=writer.append(tokens)
            db.execute('INSERT INTO docs VALUES(?,?,?,?,?,?)',(key,doc.source,doc.row,hashlib.sha256(doc.text.encode()).hexdigest(),len(tokens),kept))
            if seen%1024==0: db.commit()
            if writer.count==writer.limit: break
        if writer.count!=writer.limit: raise RuntimeError('Insufficient unused documents; no fallback split permitted')
        db.commit();db.close();db=None
        value={'version':VERSION,'kind':'new_holdout','seed':20260921,'context':1024,'eos':2,'auto_special_tokens':False,
               'normalization':'NFC; CRLF/CR to LF; whitespace collapsed and stripped for hash ONLY',
               'provenance':provenance,'exclusion_index_sha256':file_hash(exclusions),
               'document_index_sha256':file_hash(directory/'documents.sqlite'),'seen':seen,'excluded':excluded,'duplicates':duplicates,
               'splits':{'holdout':writer.finish()}}
        value['sha256']=digest(value);atomic_json(directory/'manifest.json',value)
        (directory/'PREPARING.json').unlink()
        return value
    finally:
        ex.close()
        if db is not None: db.close()
        if writer.stream is not None: writer.stream.close()

def verify_holdout(directory:Path,exclusions:Path|None=None):
    m=read_json(directory/'manifest.json')
    from .continuation import HOLDOUT_SHA
    compatible=(m.get('version')==VERSION or (m.get('version')=='qstreams-v2.0' and m.get('sha256')==HOLDOUT_SHA))
    if not compatible or m.get('kind')!='new_holdout' or digest({k:v for k,v in m.items() if k!='sha256'})!=m['sha256']:
        raise RuntimeError('New holdout identity invalid')
    if file_hash(directory/'documents.sqlite')!=m['document_index_sha256']: raise RuntimeError('Holdout document index corrupted')
    s=m['splits']['holdout'];total=0
    for shard in s['shards']:
        p=directory/'holdout'/shard['file']
        if p.parent.resolve()!= (directory/'holdout').resolve() or p.stat().st_size!=2*shard['tokens'] or file_hash(p)!=shard['sha256']:
            raise RuntimeError('Holdout token data corrupted')
        total+=shard['tokens']
    if total!=s['tokens'] or total-1!=s['target_tokens']: raise RuntimeError('Holdout target count mismatch')
    if exclusions:
        if file_hash(exclusions)!=m['exclusion_index_sha256']: raise RuntimeError('Exclusion identity mismatch')
        db=sqlite3.connect((directory/'documents.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        try:
            db.execute('ATTACH DATABASE ? AS history',(exclusions.resolve().as_uri()+'?mode=ro',))
            if db.execute('SELECT 1 FROM docs JOIN history.excluded USING(hash) LIMIT 1').fetchone():
                raise RuntimeError('Holdout overlaps historical documents')
        finally: db.close()
    return m

class HoldoutDataset(TokenDataset):
    def __init__(self,root:Path):
        from .workflow import require_evaluation_admission
        admission=require_evaluation_admission(root)
        directory=root/'data/new-holdout';m=verify_holdout(directory)
        if admission['holdout_sha256']!=m['sha256']: raise RuntimeError('Holdout changed after admission')
        s=m['splits']['holdout'];self.split='holdout';self.context=1024;self.targets=FINAL_TARGETS
        if s['target_tokens']!=self.targets: raise RuntimeError('Wrong holdout length')
        self.shards=[np.memmap(directory/'holdout'/v['file'],mode='r',dtype='<u2') for v in s['shards']]
        self.ends=np.cumsum([len(s) for s in self.shards]);self.starts=np.r_[0,self.ends[:-1]]

def prepare(root:Path,catalog_path:Path,*,cache:Path,check=lambda:None):
    from huggingface_hub import HfApi,hf_hub_download
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    catalog=read_json(catalog_path);ex=root/'data/excluded.sqlite'
    evidence=exclusion_index(ex,catalog)
    original=read_json(root/'data/manifest-copy.json')
    repo='HuggingFaceFW/fineweb-edu';tokrepo='mistralai/Mistral-7B-v0.1'
    names=[n for n in HfApi().list_repo_files(repo,repo_type='dataset',revision=DATA_REVISION) if n.startswith('sample/10BT/') and n.endswith('.parquet')]
    if len(names)!=14: raise RuntimeError('Unexpected pinned sample-10BT source inventory')
    names.sort(key=lambda n:digest([20260921,'qstreams-v2-holdout-shard-order',n]))
    tokenizer_files={}
    for name,sha in original['provenance']['tokenizer_files'].items():
        p=Path(hf_hub_download(tokrepo,name,revision=TOKENIZER_REVISION,cache_dir=str(cache)))
        if file_hash(p)!=sha: raise RuntimeError('Tokenizer identity mismatch')
        tokenizer_files[name]=str(p)
    encoder=Tokenizer.from_file(tokenizer_files['tokenizer.json'])
    provenance={'dataset':repo,'data_revision':DATA_REVISION,'tokenizer':tokrepo,'tokenizer_revision':TOKENIZER_REVISION,
                'shard_order':names,'source_shas':{},'exclusions':evidence,'catalog':catalog}
    def documents():
        for name in names:
            check();p=Path(hf_hub_download(repo,name,repo_type='dataset',revision=DATA_REVISION,cache_dir=str(cache)))
            provenance['source_shas'][name]=file_hash(p);row=0
            for batch in pq.ParquetFile(p).iter_batches(batch_size=2048,columns=['text']):
                check()
                for text in batch.column(0).to_pylist():
                    yield Document(text,name,row);row+=1
    return build_holdout(root/'data/new-holdout',documents(),lambda s:encoder.encode(s,add_special_tokens=False).ids,
                         ex,provenance=provenance,check=check)
