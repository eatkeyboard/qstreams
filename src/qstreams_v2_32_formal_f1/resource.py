"""Immutable authorization, complete quote, formal freeze and separate clock."""
from dataclasses import asdict
from datetime import datetime
import os
from pathlib import Path

from qstreams_v2_32.artifacts import read_json, atomic_json, file_hash, utc, source_manifest
from qstreams_v2_32.config import CONDITIONS, VERSION, FORMAL_TOKENS, digest, formal_order
from qstreams_v2_32.workflow import identity, immutable, checksum_record
from .policy import POLICY


def manifest():
    files = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    return {'files': files, 'sha256': digest(files)}


def authorization(root):
    root = Path(root)
    p = root/'formal-authorization-f1.json'
    a = read_json(p)
    if (file_hash(p) != os.environ.get('QSTREAMS_FORMAL_F1_AUTH_SHA') or
        a.get('policy') != POLICY or a.get('runtime_source') != manifest()['sha256'] or
        a.get('runtime_source') != os.environ.get('QSTREAMS_FORMAL_F1_SOURCE_SHA') or
        a.get('authorized') is not True or a.get('hours') != 200):
        raise PermissionError('Exact F1 user authorization/source binding required')
    if identity(root) != a['identity'] or a['identity']['source'] != POLICY['science']:
        raise RuntimeError('Formal scientific/data identity changed')
    for name, sha in a['pinned_evidence'].items():
        if file_hash(root/name) != sha: raise RuntimeError('Formal input evidence changed: '+name)
    return a


def complete_quote(root):
    path = Path(root)/'formal-quote-f1.json'
    if file_hash(path) != POLICY['complete_quote_file_sha256']:
        raise RuntimeError('Accepted complete quote changed')
    q = checksum_record(read_json(path))
    if (not q['quote_complete'] or q['identity'] != identity(Path(root)) or
        q['depth_source_sha256'] != POLICY['depth_source'] or q['predicted_formal_hours'] > 200):
        raise RuntimeError('Complete depth-inclusive quote is not admissible')
    return q


def data_stat_check(root):
    """Reuse accepted data hashes with exact stat; do not reopen sealed token bodies."""
    root = Path(root)
    v = read_json(root/'formal-input-stats-f1.json')
    for name, row in v['files'].items():
        p = Path(name); st = p.stat()
        if st.st_size != row['bytes'] or st.st_mtime_ns != row['mtime_ns']:
            raise RuntimeError('Previously verified input stat changed: '+name)
    return v


def approve_and_freeze(root):
    root = Path(root); a = authorization(root); q = complete_quote(root)
    if any((root/n).exists() for n in ('formal-approval.json', 'freeze.json', 'formal-ledger.json')):
        raise FileExistsError('Formal admission already exists; never replace or reset it')
    from qstreams_v2_32.full_numerical import verify_audit_receipt
    dev = read_json(root/'development/result.json')
    if digest(dev) != q['development_sha256']: raise RuntimeError('Accepted development changed')
    data_stat_check(root)
    rows = {v['condition']: v for v in q['rows']}
    if set(dev['conditions']) != {c.key for c in CONDITIONS}: raise RuntimeError('Fixed13 matrix required')
    for c in CONDITIONS:
        v = dev['conditions'][c.key]; audit = verify_audit_receipt(root/v['audit_file'])
        if (audit['identity']['checkpoint'] != {'condition': c.key, 'seed': 19, 'sha256': v['checkpoint_sha256']} or
            audit['identity']['model_config'] != asdict(c.model_config()) or
            audit['identity']['runtime'] != v['runtime'] or rows[c.key]['runtime'] != v['runtime'] or
            rows[c.key]['lr'] != v['lr'] or rows[c.key]['checkpoint_sha256'] != v['checkpoint_sha256']):
            raise RuntimeError('Selected qualification/quote lineage differs: '+c.key)
    approval = {'authorized': True, 'hours': 200, 'quote_sha256': q['sha256'], 'identity': q['identity'],
        'user_authorization': POLICY['user_authorization'], 'at': utc(),
        'authorization_file_sha256': file_hash(root/'formal-authorization-f1.json'),
        'runtime_source': manifest()['sha256'], 'depth_source': POLICY['depth_source']}
    immutable(root/'formal-approval.json', approval)
    f = {'version': VERSION, 'identity': q['identity'], 'approval_sha256': digest(approval),
        'quote_sha256': q['sha256'], 'conditions': dev['conditions'], 'order': formal_order(),
        'formal_tokens': FORMAL_TOKENS, 'steps': 30517, 'warmup_steps': 1526,
        'evaluation': {'compiled': False, 'micro_batch': 1, 'head_precision': 'fp32'},
        'formal_entry': POLICY, 'operations_source': manifest()['sha256'],
        'accepted_evidence_sha256': digest(a['pinned_evidence'])}
    f['sha256'] = digest(f); immutable(root/'freeze.json', f)
    return f


def require_frozen(root):
    root = Path(root); a = authorization(root); q = complete_quote(root)
    f = checksum_record(read_json(root/'freeze.json')); approval = read_json(root/'formal-approval.json')
    if (not approval.get('authorized') or approval['hours'] != 200 or
        digest(approval) != f['approval_sha256'] or approval['authorization_file_sha256'] != file_hash(root/'formal-authorization-f1.json') or
        f['quote_sha256'] != q['sha256'] or f['identity'] != identity(root) or f['order'] != formal_order() or
        f['operations_source'] != manifest()['sha256'] or f['formal_entry'] != POLICY or
        f['accepted_evidence_sha256'] != digest(a['pinned_evidence'])):
        raise RuntimeError('Formal freeze/authorization changed')
    return f


def development_at(root, stamp):
    root = Path(root); ledger = read_json(root/'development-ledger.json')
    if file_hash(root/'development-ledger.json') != POLICY['physical_ledger_sha256']:
        raise RuntimeError('Historical physical ledger changed')
    stop = datetime.fromisoformat(stamp)
    physical = sum(((stop if v['end'] is None else datetime.fromisoformat(v['end'])) -
                    datetime.fromisoformat(v['start'])).total_seconds()/3600 for v in ledger['sessions'])
    starts = [('d2','2026-09-21T14:12:10.841942+00:00'), ('d4','2026-09-22T07:19:39.680927+00:00'),
              ('d5','2026-09-23T04:18:34.247634+00:00')]
    excluded = sum((datetime.fromisoformat(read_json(root/f'resume-anchor-{k}.json')['started'])-
                    datetime.fromisoformat(s)).total_seconds()/3600 for k,s in starts)
    if abs(excluded-27.71004481) > 1e-10: raise RuntimeError('Historical exclusions changed')
    return {'at': stamp, 'allocation_hours': 42, 'used_hours': physical-excluded,
        'remaining_hours': 42-physical+excluded, 'physical_used_hours': physical, 'excluded_hours': excluded,
        'historical_ledger_unchanged': True, 'balance_transferred': 0,
        'note': 'Derived development handover; historical open physical ledger is preserved, not a billing exemption.'}


def start_formal(root):
    root = Path(root); f = require_frozen(root); a = read_json(root/'formal-approval.json')
    p = root/'formal-ledger.json'; anchor_path = root/'formal-budget-start.json'
    if p.exists():
        v = read_json(p); anchor = read_json(anchor_path)
        if (v['freeze_sha256'] != f['sha256'] or v['approval_sha256'] != digest(a) or
            v['allocation_hours'] != 200 or len(v['sessions']) != 1 or v['sessions'][0]['start'] != anchor['started'] or
            v['anchor_sha256'] != digest(anchor)):
            raise RuntimeError('Formal clock changed; cannot reset on recovery')
        return v
    if anchor_path.exists():
        raise RuntimeError('Partially committed formal anchor requires explicit infrastructure recovery')
    owner = read_json(root/'writer.lock')
    if owner['pid'] != os.getpid(): raise RuntimeError('Formal stage lock owner must start its clock')
    stamp = utc(); dev = development_at(root, stamp)
    if dev['used_hours'] > 42: raise RuntimeError('Development cap exceeded before handover')
    anchor = {'started': stamp, 'freeze_sha256': f['sha256'], 'approval_sha256': digest(a),
        'authorization_sha256': file_hash(root/'formal-authorization-f1.json'), 'source': POLICY['science'],
        'operations_source': manifest()['sha256'], 'scheduler_pid': os.getppid(), 'train_phase_pid': os.getpid(),
        'hours': 200, 'reset_on_resume': False, 'development_handover': dev}
    immutable(anchor_path, anchor)
    v = {'version': VERSION, 'phase': 'formal', 'allocation_hours': 200, 'approval_sha256': digest(a),
        'freeze_sha256': f['sha256'], 'anchor_sha256': digest(anchor),
        'sessions': [{'start': stamp, 'end': None, 'evidence': 'First explicitly authorized formal train phase F1'}]}
    immutable(p, v)
    return v


def remaining_training_seconds(quote, order):
    rows = {r['condition']: r for r in quote['rows']}
    fields = ('train_seconds','periodic_seconds','setup_seconds','diagnostic_seconds')
    return sum(sum(rows[r['condition']][k] for k in fields)/3 for r in order)


def formal_closing_hours(ledger):
    if ledger.kind != 'formal': return max(4., read_json(ledger.root/'closing-estimate.json')['raw_seconds']*1.25/3600)
    return complete_quote(ledger.root)['closing_reserve_hours']


def verify_clock(root, value):
    """Every budget read binds the original single session; no recovery can reset it."""
    root=Path(root); anchor=read_json(root/'formal-budget-start.json')
    approval=read_json(root/'formal-approval.json'); freeze=read_json(root/'freeze.json')
    if (value['allocation_hours']!=200 or value['anchor_sha256']!=digest(anchor) or
        value['freeze_sha256']!=freeze['sha256'] or anchor['freeze_sha256']!=freeze['sha256'] or
        value['approval_sha256']!=digest(approval) or anchor['approval_sha256']!=digest(approval) or
        anchor['authorization_sha256']!=file_hash(root/'formal-authorization-f1.json') or
        len(value['sessions'])!=1 or value['sessions'][0]['start']!=anchor['started'] or
        value['sessions'][0]['end'] is not None):
        raise RuntimeError('Original formal clock/approval binding changed')
