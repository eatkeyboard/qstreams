"""New, explicit authorization; old AT1 clocks and admissions are not accepted."""
from __future__ import annotations
from datetime import datetime, timezone
import json, math, os
from pathlib import Path
from .plan import sha, source_files

def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))

def now() -> datetime:
    return datetime.now(timezone.utc)

def validate_authorization(plan_path: Path, auth_path: Path, phase: str,
                           at: datetime | None = None) -> tuple[dict,dict,float]:
    p,a=read(plan_path),read(auth_path)
    if (p.get('schema')!='qstreams-mechanism-v1-plan' or a.get('approved') is not True
        or not a.get('human_statement','').strip() or not a.get('approval_evidence','').strip()
        or a.get('plan_sha256')!=sha(plan_path) or phase not in a.get('phases',[])):
        raise PermissionError('New mechanism-v1 resource authorization required')
    cap=a.get('cap_hours')
    if type(cap) not in (int,float) or not math.isfinite(cap) or cap<=0:
        raise PermissionError('Explicit positive bounded hours required')
    start=datetime.fromisoformat(a['started_at_utc'])
    if start.tzinfo is None:raise PermissionError('UTC-aware single start required')
    elapsed=((at or now())-start).total_seconds()/3600
    if elapsed<0 or elapsed>=cap:raise TimeoutError('New resource clock not active or exhausted')
    if p['source_files']!=source_files():raise RuntimeError('Frozen mechanism source changed')
    return p,a,elapsed

def enforce_memory(plan: dict) -> dict:
    import torch
    a,r=torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()
    q=plan['qualification']
    if a>q['allocated_gib_max']*2**30 or r>q['reserved_gib_max']*2**30:
        raise MemoryError('Frozen evaluation memory resource bound exceeded')
    return {'allocated_bytes':a,'reserved_bytes':r}

def acquire_lock(path: Path, payload: dict) -> None:
    # Exclusive creation; stale locks require explicit inspection, never deletion here.
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(payload,f,ensure_ascii=True)

def release_lock(path: Path, owner: dict) -> None:
    if read(path)!=owner:raise RuntimeError('Cannot release another lock owner')
    path.unlink()
