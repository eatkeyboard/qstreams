"""Verify the release files without executing scientific or network workloads."""
from pathlib import Path
import argparse, hashlib, json
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);a=p.parse_args()
    m=json.loads((a.root/'MANIFEST.json').read_text())
    for rel,entry in m['files'].items():
        target=(a.root/rel).resolve();assert target.is_relative_to(a.root.resolve())
        assert target.stat().st_size==entry['bytes'],rel
        assert hashlib.sha256(target.read_bytes()).hexdigest()==entry['sha256'],rel
    print(json.dumps({'status':'passed','files':len(m['files']),'scope':'release content identity only'}))
