"""Create a new publication workspace without touching frozen scientific artifacts."""
from pathlib import Path
import argparse, ast, hashlib, json, re, shutil, zipfile

REPO = Path(__file__).resolve().parents[2]
A = REPO.parent / 'i_love_encoder_artifacts/qstreams-attn-transfer'
V3 = A / 'paper-v3-20261014'
V3_SHA = 'a0fb1c5e257031d5f4787bc387ff816958e0a0ed5665b661e50a6ec00dcab959'
SOURCE = REPO / 'paper/qstreams-arxiv-v1'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def text(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(v,encoding='utf-8')
def copy(p,q):
    q=Path(q);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)

def main(out):
    if out.exists(): raise FileExistsError('Use a fresh release directory')
    assert sha(V3/'FREEZE.json')==V3_SHA
    freeze=read(V3/'FREEZE.json')
    for rel,h in freeze['files'].items(): assert sha(V3/rel)==h,rel
    if SOURCE.exists(): raise FileExistsError('New manuscript source already exists')
    SOURCE.mkdir(parents=True)
    for n in ['main.tex','references.bib','claims-zh.md','literature.json']:
        copy(REPO/'paper/qstreams-v3'/n,SOURCE/n)
    shutil.copytree(REPO/'paper/qstreams-v3/sections',SOURCE/'sections')
    s=(SOURCE/'main.tex').read_text(encoding='utf-8')
    s=s.replace('\\author{}',r'\author{Jianfeng Chen\\Independent Researcher\\\texttt{gg.eat.keyboard@gmail.com}}')
    s=s.replace('\\date{Version 3 --- 14 October 2026}',r'\date{15 October 2026}')
    s=s.replace('\\begin{document}',r'\hypersetup{pdftitle={Qstreams: Role-Biased Residual Streams for Transformers},pdfauthor={Jianfeng Chen}}'+'\n'+r'\begin{document}')
    s=s.replace('\\label{maintext:end}',r'\input{sections/10-availability.tex}'+'\n'+r'\label{maintext:end}')
    text(SOURCE/'main.tex',s)
    bib='''
@misc{finewebedu,
 title={{FineWeb-Edu}: the Finest Collection of Educational Content},
 author={Lozhkov, Anton and Ben Allal, Loubna and von Werra, Leandro and Wolf, Thomas},
 year={2024}, publisher={Hugging Face}, doi={10.57967/hf/2497},
 url={https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu}}
@article{mistral7b,
 title={Mistral 7B}, author={Jiang, Albert Q. and others}, year={2023},
 journal={arXiv preprint arXiv:2310.06825}, url={https://arxiv.org/abs/2310.06825}}
'''
    with (SOURCE/'references.bib').open('a',encoding='utf-8') as f:f.write(bib)
    p=SOURCE/'sections/03-protocol.tex';s=p.read_text(encoding='utf-8')
    s=s.replace('FineWeb-Edu',r'FineWeb-Edu~\citep{finewebedu}',1)
    s=s.replace('Mistral-7B-v0.1',r'Mistral-7B-v0.1~\citep{mistral7b}',1)
    text(p,s)
    text(SOURCE/'sections/10-availability.tex',r'''\section*{Code, data, and AI assistance}
The accompanying reproducibility bundle contains the model implementations, fixed protocols, CPU tests, saved evaluation records, and scripts for checking the reported comparisons and regenerating figures. Original code is licensed under Apache-2.0; the manuscript, original figures, and derived result tables use CC BY 4.0. FineWeb-Edu and the Mistral tokenizer retain their respective upstream terms. Model weights and corpus text are distributed separately from this source-and-results bundle; its inventory specifies the available evidence and the inputs required for new runs.

AI-assisted tools contributed substantially to implementation, debugging, analysis scripts, and manuscript drafting and revision. Jianfeng Chen directed the research and is responsible for the submitted work. The recorded numerical checks and independent CPU recomputations describe validation procedures; they do not constitute independent human peer review.
''')
    p=SOURCE/'sections/09-appendix.tex';s=p.read_text(encoding='utf-8')
    start=s.index('\\section{Reproduction, data identity, and version history}')
    s=s[:start]+r'''\section{Reproduction and data identity}
The release separates three reproduction levels. The saved-record path recomputes paired effects and sample SDs, rebuilds figures, and compiles this manuscript without a GPU. The implementation path constructs the 54 architectures and checks their interfaces and recovery logic using CPU fixtures. New training or frozen-weight evaluation additionally requires the identified data and checkpoints, compatible GPU software, and a separately configured run. Historical qualification and scoring decisions remain part of the experiment record.

AT1 used one NVIDIA GeForce RTX 5090 (32 GB class), Python 3.12.3, PyTorch 2.12.1 with CUDA 13.0, and driver 595.71.05. The accepted environment records and dependency locks accompany the release. Full-sequence attention used Flash SDPA; cached-path checks recorded their actual efficient-attention backend separately. TF32 was disabled and deterministic algorithms were enabled. AT1's common training microbatch was 32 with effective batch 32; the complete recipe and production-specific memory adaptations are retained in code. These measurements describe the reported environment rather than a portable performance guarantee.

FineWeb-Edu sample-10BT revision \texttt{87f09149ef4734204d70ed1d046ddc9ca3f2b8f9} and Mistral-7B-v0.1 tokenizer revision \texttt{27d67f1b5f57dc0953326b2601d68371d40ea8da} fix the source inputs. The test manifest records the new document order, normalized-document identities, and target/window inventory. Exact exclusion covers the recorded historical document indexes. Reconstructing that exact test selection requires those indexes as well as the source shards; the public source-and-results package does not contain corpus text or token shards.

Machine-readable material contains all 162 model rows, all 279 original contrast names and weights, 243 read/write conditions, the complete SD1 scalar scan, and the separate F1 results. Statistics identify scoring population, window scope, seed, comparison direction, and measurement site. Original source hashes and export hashes distinguish accepted records from publication-oriented metadata. New scalar verification checks the included measurements without reconstructing unsaved activations or gradients.

This is the first public submission version. Its scientific content derives from an internally frozen manuscript dated 14 October 2026; the publication preparation adds authorship, data citations, environment and reproducibility information, and the AI-assistance disclosure. The experimental chronology remains exploratory. Independent test adds new text while retaining the original training seeds and the complete architecture inventory.
'''
    text(p,s)
    pub=out/'reproducibility';paper=out/'manuscript'
    shutil.copytree(SOURCE,paper)
    shutil.copytree(V3/'generated',paper/'generated')
    # Byte-identical scientific implementation/dependency closure. No deployment credentials.
    selected={p.name for p in (REPO/'src').iterdir() if p.is_dir() and p.name.startswith(
        ('qstreams_attn_transfer','qstreams_mechanism','qstreams_signed_ffn','qstreams_test','qstreams_v2'))}
    provenance=[]
    for package in sorted(selected):
        for p in sorted((REPO/'src'/package).rglob('*.py')):
            rel=p.relative_to(REPO);copy(p,pub/rel)
            provenance.append(dict(path=rel.as_posix(),original_sha256=sha(p),export_sha256=sha(pub/rel),transformation='none'))
        testdir=REPO/'tests'/package
        if testdir.exists():
            for p in sorted(testdir.glob('*.py')):copy(p,pub/'tests-historical'/package/p.name)
    for p in (REPO/'protocol').glob('qstreams*.json'):
        if 'v2' in p.name or 'attn-transfer' in p.name:copy(p,pub/'protocol'/p.name)
    for p in (REPO/'requirements').glob('qstreams-v2*'):copy(p,pub/'requirements'/p.name)
    for folder in ['formal-p1-20261002','memory-extension-mx1-20261001','cost-extension-cx1-20261001']:
        for p in (A/folder/'source').rglob('*.py'):
            rel=Path('historical-controllers')/folder/p.relative_to(A/folder/'source')
            copy(p,pub/rel)
            provenance.append(dict(path=rel.as_posix(),original_sha256=sha(p),export_sha256=sha(pub/rel),transformation='none'))
    # Identities remain byte-identical because their embedded digests are meaningful.
    for name in ['accepted-identities.json','plan.json']:
        copy(A/'test-t1-preparation-20261013'/name,pub/'metadata/t1'/name)
    with zipfile.ZipFile(A/'formal-p1-20261002/startup/evidence.zip') as z:
        identity=json.loads(z.read('runs/1001-HC-base/identity.json'))
        write(pub/'metadata/environment.json',identity['environment']['gpu'])
    # The complete manuscript scalar inputs; no token or parameter bodies.
    d=read(V3/'generated/paper-data.json')
    inventory=[]
    for x in d['inputs']:
        p=Path(x['path']);assert sha(p)==x['sha256'],p
        if p.suffix not in ('.json','.csv','.tex'):continue # upstream source snapshots not redistributed
        if REPO in p.parents:rel=Path('inputs/repository')/p.relative_to(REPO)
        else:rel=Path('inputs/artifacts')/p.relative_to(REPO.parent/'i_love_encoder_artifacts')
        copy(p,pub/rel)
        inventory.append(dict(path=rel.as_posix(),sha256=x['sha256'],bytes=p.stat().st_size))
    for p in (V3/'generated').iterdir():
        if p.is_file():copy(p,pub/'results'/p.name)
    # Accepted score JSONs are useful for independently recomputing window means.
    tbase=A/'test-t1-execution-20261013/closing-20261014/files'
    for p in tbase.rglob('*.json'):
        rel=p.relative_to(tbase)
        if any(s in rel.parts for s in ('scores','qualifications')) or p.name in ('manifest.json','data-review.json','statistics.json'):
            copy(p,pub/'evidence/t1'/rel)
    # Supplemental original diagnostic, summary, and report data (no deployment logs).
    for label,folder,paths in [
        ('at1-99','closing-20261008',['delivery-data.json','original-report/statistics.json']),
        ('at1-144','closing-144-20261010',['report/delivery-data.json','report/combined-statistics.json']),
        ('at1-162','closing-162-20261012',['report/delivery-data.json','report/combined-statistics.json']),
        ('mechanism','mechanism-v1-execution-20261012/closing-20261012',['analysis/analysis.json','analysis/geometry.json']),
        ('sd1','signed-ffn-sd1-lf1-execution-20261013/closing-20261013',['analysis/analysis.json'])]:
        for rel in paths:
            p=A/folder/rel
            if p.is_file():copy(p,pub/'evidence'/label/rel)
    # Retain checkpoint inventory only: do not even open a model file.
    for label,folder in [('at1-99','closing-20261008'),('at1-45','closing-144-20261010'),('at1-18','closing-162-20261012')]:
        p=A/folder/'backup-manifest.json';copy(p,pub/'metadata/checkpoints'/f'{label}.json')
    write(pub/'metadata/input-inventory.json',inventory)
    write(pub/'metadata/source-provenance.json',provenance)
    for n in ['build_evidence.py','mechanism_figures.py','training_evidence.py','literature.json']:
        copy(REPO/'paper/qstreams-v3'/n,pub/'analysis'/n)
    write(out/'preparation.json',dict(status='prepared',base_freeze_sha256=V3_SHA,
        author='Jianfeng Chen',category='cs.LG',code_license='Apache-2.0',content_license='CC-BY-4.0',
        scientific_packages=len(selected),scientific_files=len(provenance),
        old_frozen_files_verified=len(freeze['files']),no_gpu=True,no_model_or_token_body_read=True))
    print(json.dumps(read(out/'preparation.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
