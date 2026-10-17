"""Independent development clock and separately approved formal clock."""
from datetime import datetime, timezone
import math
from pathlib import Path
import time

class Deadline(RuntimeError): pass

class Ledger:
    def __init__(self,root:Path,kind='development'):
        self.root=Path(root);self.kind=kind;self.path=self.root/f'{kind}-ledger.json'
        if kind not in ('development','formal') or not self.path.is_file():
            raise RuntimeError('Explicit v2 paid-session anchor required')
    def summary(self):
        from .artifacts import read_json,utc
        from .config import VERSION,digest
        value=read_json(self.path)
        continuation=self.kind=='development' and (self.root/'authorization-d3.json').exists()
        expected_version='qstreams-v2.0' if continuation else VERSION
        if value.get('version')!=expected_version or value.get('phase')!=self.kind: raise RuntimeError('Ledger identity mismatch')
        cap=value['allocation_hours']
        expected_cap=24 if continuation else 36
        if not math.isfinite(cap) or cap<=0 or (self.kind=='development' and cap!=expected_cap): raise RuntimeError('Invalid budget')
        if self.kind=='formal':
            approval=read_json(self.root/'formal-approval.json')
            if value.get('approval_sha256')!=digest(approval) or approval.get('hours')!=cap or not approval.get('authorized'):
                raise RuntimeError('Formal resource approval changed')
        now=time.time();total=0.;previous=-math.inf
        for i,s in enumerate(value['sessions']):
            start=datetime.fromisoformat(s['start']).timestamp()
            end=now if s['end'] is None else datetime.fromisoformat(s['end']).timestamp()
            if start<previous or end<start or end>now+1 or (s['end'] is None and i!=len(value['sessions'])-1):
                raise RuntimeError('Invalid paid session history')
            total+=end-start;previous=end
        if not value['sessions']: raise RuntimeError('No paid-session anchor')
        result={'at':utc(),'phase':self.kind,'allocation_hours':cap,'used_hours':total/3600,
                'remaining_hours':cap-total/3600,'round_used_hours':total/3600,
                'round_remaining_hours':cap-total/3600,'open_session':value['sessions'][-1]['end'] is None,
                'note':'Open paid-time snapshot; never shutdown evidence or a cloud billing exemption.'}
        if continuation:
            from .continuation import continued_summary
            return continued_summary(self.root,result)
        return result
    def closing_hours(self):
        from .artifacts import read_json
        p=self.root/'closing-estimate.json'
        return max(4.,read_json(p)['raw_seconds']*1.25/3600) if p.exists() else 4.
    def check(self,phase=None,save_margin_seconds=180):
        s=self.summary()
        if self.kind=='development' and (self.root/'authorization-d3.json').exists() and not (self.root/'development/execution-phase-complete-d2.json').exists():
            from .artifacts import read_json
            anchor=read_json(self.root/'resume-anchor-d2.json')
            age=time.time()-datetime.fromisoformat(anchor['started']).timestamp()
            if age>=6*3600-save_margin_seconds:raise Deadline('Original bounded D2/D3 profiling window exhausted')
        reserve=self.closing_hours() if self.kind=='formal' and phase in ('train','freeze') else 0.
        if not s['open_session'] or s['remaining_hours']<=reserve+save_margin_seconds/3600:
            raise Deadline('Paid budget / recoverable-save reserve reached')
    def affordability(self,remaining_seconds,*,fail=True):
        from .artifacts import atomic_json
        if not math.isfinite(remaining_seconds) or remaining_seconds<0: raise ValueError('Invalid remaining estimate')
        s=self.summary();closing=self.closing_hours() if self.kind=='formal' else 0.
        r={**s,'remaining_raw_hours':remaining_seconds/3600,'safety_factor':1.25,'closing_hours':closing,
           'projected_hours':s['used_hours']+1.25*remaining_seconds/3600+closing}
        r['feasible']=r['projected_hours']<=s['allocation_hours']
        atomic_json(self.root/f'{self.kind}-budget-latest.json',r)
        if fail and not r['feasible']: raise Deadline('Fixed remaining work exceeds approved budget')
        return r

def start_development(root:Path,*,start:str,evidence:str):
    from .artifacts import atomic_json
    from .config import VERSION
    if not evidence.strip(): raise ValueError('Paid-start evidence required')
    stamp=datetime.fromisoformat(start)
    if stamp.tzinfo is None or stamp.timestamp()>time.time()+1: raise ValueError('Timezone-aware real start required')
    p=root/'development-ledger.json'
    if p.exists(): raise FileExistsError('Budget anchor already exists; never reset on resume')
    atomic_json(p,{'version':VERSION,'phase':'development','allocation_hours':36,
                   'sessions':[{'start':start,'end':None,'evidence':evidence}]})
    return Ledger(root).summary()
