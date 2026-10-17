"""Review the new submission PDF, distinct from manual page inspection."""
from pathlib import Path
import argparse,hashlib,json,os,re
import pdfplumber
from pypdf import PdfReader

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(out):
    root=out/'manuscript';n=0
    def ck(v,k):
        nonlocal n
        if not v:raise AssertionError(k)
        n+=1
    tex='\n'.join(p.read_text(encoding='utf-8') for p in [root/'main.tex',*sorted((root/'sections').glob('*.tex'))])
    log=(root/'main.log').read_text(encoding='utf-8');aux=(root/'main.aux').read_text(encoding='utf-8')
    labels={a:int(b) for a,b in re.findall(r'\\newlabel\{([^}]+)\}\{\{[^}]*\}\{(\d+)\}',aux)}
    ck(labels['maintext:end']==15,'15 main pages');ck(labels['sd1:end']-labels['sd1:start']+1==2,'two SD1 pages')
    ck('Overfull' not in log,'no overfull boxes')
    ck(not re.search(r'(undefined references|Citation .+ undefined|Reference .+ undefined|Missing character)',log,re.I),'resolved references/glyphs')
    cited={x for group in re.findall(r'\\cite\w*\{([^}]+)\}',tex) for x in group.split(',')}
    ck(cited==set(re.findall(r'\\bibcite\{([^}]+)\}',aux)) and len(cited)==14,'14 resolved references')
    for label in re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',tex):ck(label in labels,'label '+label)
    figures=re.findall(r'\\includegraphics\[[^]]*\]\{([^}]+)\}',tex)
    ck(len(figures)==len(set(figures))==16,'sixteen unique figures')
    for rel in figures:ck((root/rel).is_file(),'figure '+rel)
    reader=PdfReader(root/'main.pdf');ck(not reader.is_encrypted,'unencrypted PDF')
    ck(reader.metadata.author=='Jianfeng Chen','PDF author')
    ck('/JavaScript' not in str(reader.trailer['/Root'].get('/Names',{})),'no embedded JS')
    texts=[];pages=[]
    with pdfplumber.open(root/'main.pdf') as pdf:
        ck(len(pdf.pages)==28,'28 total pages')
        for i,page in enumerate(pdf.pages,1):
            s=page.extract_text(x_tolerance=1) or '';texts.append(s)
            ck(len(s)>200,'nonblank '+str(i));ck('\ufffd' not in s,'glyphs '+str(i))
            ck(not [c for c in page.chars if c['x0']<-.5 or c['x1']>page.width+.5 or c['top']<-.5 or c['bottom']>page.height+.5],'page bounds '+str(i))
            p=out/'rendered-final'/f'page-{i:02}.png';ck(p.exists(),'page rendered '+str(i))
            pages.append(dict(page=i,characters=len(s),render_sha256=sha(p)))
    for term in ['Jianfeng Chen','Independent Researcher','gg.eat.keyboard@gmail.com']:ck(term in texts[0],'author block '+term)
    ck(texts[15].startswith('References'),'reference page')
    ck('Complete AT1 development' in texts[16],'appendix begins after references')
    full='\n\n'.join(texts)
    for i in range(1,17):ck(f'Figure {i}:' in full,'figure caption '+str(i))
    ck('AI-assisted' in full and 'Apache-2.0' in full and 'CC BY 4.0' in full,'disclosures and license')
    (out/'verification/pdf-text.txt').write_text(full,encoding='utf-8')
    result=dict(status='passed',pid=os.getpid(),checks=n,pdf_sha256=sha(root/'main.pdf'),
        main_pages=15,reference_pages=1,appendix_pages=12,total_pages=28,references=14,
        author='Jianfeng Chen',figures=16,page_info=pages,
        compiler='Tectonic local preflight; arXiv server preview remains required',
        scope='Structure, resolved labels, page bounds, author, all renders. Visual inspection recorded separately.')
    (out/'verification/pdf-review.json').write_text(json.dumps(result,ensure_ascii=True,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='page_info'}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
