"""Read the original clock; require a new human-approved bounded R7 overlay."""
from datetime import datetime, timezone
from pathlib import Path
import math
import time
from .identity import file_sha, ACCEPTANCE_SHA, ANCHOR, CLOCK_SHA, protocol_lineage
from .storage import read_json


def verify_acceptance(path, expected_sha=ACCEPTANCE_SHA):
    if expected_sha!=ACCEPTANCE_SHA or file_sha(Path(path))!=expected_sha:
        raise RuntimeError('Accepted144 delivery acceptance changed')
    value=read_json(Path(path))
    if value.get('delivery_complete') is not True or value.get('scope',{}).get('total_runs')!=144:
        raise RuntimeError('Accepted144 delivery prerequisite incomplete')


class ResourceGuard:
    def __init__(self, root, authorization, expected_sha, *, source, plan_sha, phase):
        if file_sha(authorization)!=expected_sha: raise RuntimeError('R7 authorization SHA mismatch')
        auth=read_json(authorization)
        if (auth.get('project')!='qstreams-attn-transfer-r7' or auth.get('phase')!=phase or
            auth.get('approved') is not True or not auth.get('human_authorization') or
            auth.get('source')!=source or auth.get('plan_sha256')!=plan_sha or
            auth.get('protocol_lineage')!=protocol_lineage() or auth.get('F1_hours_transferred')!=0 or
            auth.get('SA1_inherited') is not False or auth.get('SA2_inherited') is not False or
            auth.get('allocated_bytes')!=28*2**30 or auth.get('reserved_bytes')!=30*2**30):
            raise RuntimeError('No matching explicit R7 resource approval')
        verify_acceptance(auth['accepted144_acceptance_path'],auth['accepted144_acceptance_sha256'])
        clock_path=Path(auth['original_clock_path'])
        if file_sha(clock_path)!=CLOCK_SHA or auth.get('original_clock_sha256')!=CLOCK_SHA:
            raise RuntimeError('Original AT1 clock bytes changed')
        clock=read_json(clock_path)
        self.start=datetime.fromisoformat(clock['start'].replace('Z','+00:00'))
        if self.start!=datetime.fromisoformat(ANCHOR.replace('Z','+00:00')):
            raise RuntimeError('Original clock was reset')
        cap=auth.get('cap_hours'); window=auth.get('phase_cap_hours')
        if (type(cap) not in (int,float) or not math.isfinite(cap) or cap != 290 or
            type(window) not in (int,float) or not math.isfinite(window) or
            not 0<window<=(6 if phase=='qualification' else cap)):
            raise RuntimeError('Explicit total cap increase and bounded phase required')
        self.phase_start=datetime.fromisoformat(auth['phase_start'].replace('Z','+00:00'))
        now=datetime.now(timezone.utc)
        if not self.start<=self.phase_start<=now: raise RuntimeError('Invalid phase start; no future/reset clock')
        self.root,self.authorization,self.source,self.plan_sha,self.phase=root,expected_sha,source,plan_sha,phase
        self.global_root = Path(auth['original_clock_path']).parent
        for path, sha in auth.get('fixed_small_inputs', {}).items():
            if file_sha(Path(path)) != sha: raise RuntimeError('Fixed R7 prerequisite changed: '+path)
        self.cap_hours,self.phase_cap_hours=float(cap),float(window)
        self.initial_elapsed=(now-self.start).total_seconds()
        self.initial_phase_elapsed=(now-self.phase_start).total_seconds()
        self.started_monotonic=time.monotonic()
        self.check()

    def remaining_seconds(self):
        now=datetime.now(timezone.utc); delta=time.monotonic()-self.started_monotonic
        total=max((now-self.start).total_seconds(),self.initial_elapsed+delta)
        phase=max((now-self.phase_start).total_seconds(),self.initial_phase_elapsed+delta)
        return min(self.cap_hours*3600-total,self.phase_cap_hours*3600-phase)

    def check(self,*args,reserve_seconds=0):
        if self.remaining_seconds()<=reserve_seconds:
            raise RuntimeError('Approved R7 window/original total cap exhausted; preserve, no retry')
