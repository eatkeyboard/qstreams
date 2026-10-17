"""D3 keeps the original paid clock and the one authorized D2 exclusion."""
import os
from datetime import datetime
from pathlib import Path
from .config import digest

LEDGER_SHA='fdde86a2582b4d673c3d31f3cc11cb776df0ab225d654af842e800faff0b3bc8'
ANCHOR_SHA='2aa7cce445c951d714898d043a22862922061d8d6a2ff3d9f2c5f237af0d826d'
HOLDOUT_SHA='c9059ad2359decd4148e382793f6e5d38460f9ea5ae874b942e9231fa6f90827'
PAUSE='2026-09-21T14:12:10.841942+00:00'
START='2026-09-21T06:26:00+00:00'

def authorization(root):
    from .artifacts import read_json,file_hash,source_manifest
    root=Path(root).resolve();p=root/'authorization-d3.json';a=read_json(p)
    if (a.get('sha256')!=digest({k:v for k,v in a.items() if k!='sha256'}) or
        file_hash(p)!=os.environ.get('QSTREAMS_V2_32_AUTH_SHA') or
        a.get('development_cap_hours')!=36 or a.get('formal_authorized') is not False or
        a.get('formal_quote_ceiling_hours')!=300 or a.get('main_layers')!=32 or
        a.get('width')!=256 or a.get('mechanism_layers')!=16 or
        a.get('physical_ledger_sha256')!=LEDGER_SHA or a.get('resume_anchor_sha256')!=ANCHOR_SHA or
        a.get('source')!=source_manifest()['sha256'] or Path(a['artifact_root']).resolve()!=root):
        raise RuntimeError('D3 scope/source/resource authorization changed')
    if file_hash(root/'development-ledger.json')!=LEDGER_SHA or file_hash(root/'resume-anchor-d2.json')!=ANCHOR_SHA:
        raise RuntimeError('Historical clock identity changed; never reset or add another exclusion')
    return a

def continued_summary(root,physical):
    from .artifacts import read_json,utc
    authorization(root)
    anchor=read_json(Path(root)/'resume-anchor-d2.json')
    end=datetime.fromisoformat(anchor['started']);pause=datetime.fromisoformat(PAUSE)
    excluded=(end-pause).total_seconds()/3600
    if abs(excluded-3.9860230841666664)>1e-10:
        raise RuntimeError('Unexpected stopped interval')
    used=physical['used_hours']-excluded
    if used<0:raise RuntimeError('Negative effective used time')
    return {**physical,'at':utc(),'original_allocation_hours':24,'allocation_hours':36,
            'used_hours':used,'remaining_hours':36-used,'round_used_hours':used,
            'round_remaining_hours':36-used,'physical_used_hours':physical['used_hours'],
            'excluded_hours':excluded,'clock_reset':False,'formal_authorized':False}

def deny_unapproved_formal(root):
    if (Path(root)/'authorization-d3.json').exists():
        authorization(root)
        raise PermissionError('D3 is development-only; actual quote and depth costs require new user approval')
