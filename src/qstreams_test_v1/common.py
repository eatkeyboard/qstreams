from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import hashlib
import json
import math

VERSION = 'qstreams-at1-independent-test-t1'
TARGETS = 8_388_608
SEEDS = (1001, 2002, 3003)
ACCEPTED = {
    'closing-20261008': '627c4ff7189eeaaf5fa5a1b38a81773130b9efc210d171ade10a654cc842bc7d',
    'closing-144-20261010': 'c2a3edb6353fd2de8d522eede0ea0e2785c41663b1fd4b00d3cc1edad2dd6140',
    'closing-162-20261012': 'b8b508bf30755938a5418ac7f131a2b125a42ecd846d2ae4e98df1f371c30bb7',
}

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))

def execution_source_digest():
    return digest({p.name: sha(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))})

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='ascii', newline='\n') as f:
        f.write(json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2) + '\n')

def safe_child(root, relative):
    n = PurePosixPath(relative)
    if n.is_absolute() or '..' in n.parts or '\\' in relative or ':' in relative or n.as_posix() != relative:
        raise ValueError('Unsafe relative path')
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Path leaves bound artifact root')
    return path

def verify_plan(plan):
    if plan.get('version') != VERSION or plan.get('sha256') != digest({k: v for k, v in plan.items() if k != 'sha256'}):
        raise RuntimeError('T1 plan identity mismatch')
    rows = plan['models']
    if len(rows) != 162 or len({r['run'] for r in rows}) != 162:
        raise RuntimeError('T1 requires every accepted final exactly once')
    cells = {}
    for row in rows:
        cells.setdefault(row['condition'], []).append(row['seed'])
    if len(cells) != 54 or any(sorted(v) != list(SEEDS) for v in cells.values()):
        raise RuntimeError('T1 requires 54 complete three-seed cells')
    if plan['targets_per_model'] != TARGETS or plan['context'] != 1024:
        raise RuntimeError('Test length changed')
    return plan

class ResourceGuard:
    """A new, explicit cap and clock; no borrowing from a previous experiment."""
    def __init__(self, plan, authorization, clock):
        verify_plan(plan)
        if (authorization.get('approved') is not True or not authorization.get('human_instruction')
                or authorization.get('plan_sha256') != plan['sha256']
                or authorization.get('scope') != VERSION
                or authorization.get('execution_source_sha256') != execution_source_digest()
                or authorization.get('cap_hours') != plan['requested_cap_hours']
                or clock.get('authorization_sha256') != digest(authorization)
                or clock.get('plan_sha256') != plan['sha256']
                or clock.get('exclusions_hours') != 0 or clock.get('prior_budget_transfer_hours') != 0):
            raise PermissionError('New T1 resource authorization and bound clock required')
        self.start = datetime.fromisoformat(clock['start'].replace('Z', '+00:00'))
        if self.start.tzinfo is None:
            raise ValueError('Clock requires an absolute timezone')
        self.cap = authorization['cap_hours']

    def check(self, phase=None, *, reserve_hours=0, now=None):
        now = now or datetime.now(timezone.utc)
        used = (now - self.start).total_seconds() / 3600
        if not math.isfinite(used + reserve_hours) or used < 0 or reserve_hours < 0 or used + reserve_hours >= self.cap:
            raise TimeoutError('T1 cap exceeded or remaining work not covered; preserve and stop')
        return {'at': now.isoformat(), 'used_hours': used, 'remaining_hours': self.cap - used}
