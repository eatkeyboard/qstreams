"""Download only the public release archive and hydrate its large hash index."""
from pathlib import Path
import argparse, hashlib, json, os, tempfile, urllib.request, zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://github.com/eatkeyboard/qstreams/releases/download/v1.0.0/qstreams-reproducibility-v1.zip'
ZIP_SHA = '38cbf14a0e0993e4e4aed798897ea6ee615407fa470a8a28fe59fef72f838654'
REL = 'data-indexes/excluded.sqlite'

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Use an already downloaded release ZIP')
    args = parser.parse_args()
    rec = json.loads((ROOT/'metadata/frozen-export-manifest.json').read_text())['files'][REL]
    target = ROOT/REL
    if target.exists():
        if target.stat().st_size != rec['bytes'] or digest(target) != rec['sha256']:
            raise RuntimeError('Existing index does not match; left untouched')
        print('Index already present and verified'); return
    with tempfile.TemporaryDirectory(prefix='qstreams-release-') as temp:
        archive = args.archive
        if archive is None:
            archive = Path(temp)/'release.zip'
            request = urllib.request.Request(URL, headers={'User-Agent':'qstreams-reproduction/1.0'})
            with urllib.request.urlopen(request, timeout=120) as response, archive.open('wb') as output:
                for block in iter(lambda: response.read(1048576), b''): output.write(block)
        if digest(archive) != ZIP_SHA: raise RuntimeError('Release ZIP SHA-256 mismatch')
        staged = Path(temp)/'excluded.sqlite'
        with zipfile.ZipFile(archive) as z, z.open(REL) as source, staged.open('wb') as output:
            for block in iter(lambda: source.read(1048576), b''): output.write(block)
        if staged.stat().st_size != rec['bytes'] or digest(staged) != rec['sha256']:
            raise RuntimeError('Exclusion index SHA-256 mismatch')
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as output, staged.open('rb') as source:
            for block in iter(lambda: source.read(1048576), b''): output.write(block)
    print('Installed and verified ' + REL)

if __name__ == '__main__': main()
