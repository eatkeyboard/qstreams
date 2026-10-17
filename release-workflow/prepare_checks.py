from pathlib import Path
import argparse, json
from prepare import REPO,copy,text,write

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=a.out/'reproducibility'
    copy(Path(__file__).with_name('public_verify_manifest.py'),r/'tools/verify_manifest.py')
    portable=['qstreams_attn_transfer','qstreams_attn_transfer_r2','qstreams_attn_transfer_r3',
        'qstreams_attn_transfer_r4','qstreams_attn_transfer_r5','qstreams_attn_transfer_r6',
        'qstreams_attn_transfer_r7','qstreams_attn_transfer_tc1','qstreams_mechanism_v1',
        'qstreams_signed_ffn_v1']
    for name in portable:
        for f in (REPO/'tests'/name).glob('*.py'):copy(f,r/'tests-public'/name/f.name)
    text(r/'tests-public/conftest.py','''from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch
def pytest_sessionstart(session):
    torch.set_num_threads(1)
    torch.manual_seed(7)
''')
    write(a.out/'verification/preflight.json',{'scope':'new distribution portability and saved-result arithmetic','no_GPU':True,'no_old_checkpoint_body':True,'unchanged_scientific_tests':portable})
