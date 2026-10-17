from pathlib import Path
import argparse,hashlib,json,os,re,zipfile
import pdfplumber

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(out):
    original=out/'manuscript';clean=out/'upload-clean-room-final';n=0
    def ck(b,s):
        nonlocal n
        if not b:raise AssertionError(s)
        n+=1
    record=json.loads((out/'verification/upload-package.json').read_text())
    ck(sha(out/record['filename'])==record['sha256'],'upload ZIP unchanged')
    with zipfile.ZipFile(out/record['filename']) as z:
        ck(set(z.namelist())==set(record['files']),'exact upload members')
        for name,h in record['files'].items():
            ck(hashlib.sha256(z.read(name)).hexdigest()==h,'member hash')
            ck(sha(clean/name)==h,'extracted source identity')
    log=(clean/'main.log').read_text(encoding='utf-8')
    ck(not re.search(r'(Overfull|undefined references|Citation .+ undefined|Reference .+ undefined|Missing character)',log,re.I),'clean-room diagnostics')
    with pdfplumber.open(original/'main.pdf') as a,pdfplumber.open(clean/'main.pdf') as b:
        ck(len(a.pages)==len(b.pages)==28,'same page count')
        for i,(p,q) in enumerate(zip(a.pages,b.pages),1):
            ck(p.extract_text()==q.extract_text(),'same page text '+str(i))
            ck((p.width,p.height)==(q.width,q.height),'page geometry '+str(i))
    result=dict(status='passed',pid=os.getpid(),checks=n,upload_zip_sha256=record['sha256'],
        clean_pdf_sha256=sha(clean/'main.pdf'),delivered_pdf_sha256=sha(original/'main.pdf'),
        pages=28,source_members=len(record['files']),compiler='Tectonic',
        scope='Compile exact minimal ZIP in isolated directory and compare every page text and geometry. arXiv server compilation remains to be checked.')
    (out/'verification/clean-room-review.json').write_text(json.dumps(result,ensure_ascii=True,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
