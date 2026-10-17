"""One immutable additional waiting exclusion; retain the original paid ledger."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

STOP = '2026-09-22T07:19:39.680927+00:00'
BASE = '8292efbd42198e283a29fe62daa82acc8af4976278abd852f9952357d79aff02'
LOGGING = '48eb61efdca2f7a6fc275a02a678c77014aa030155cbd1f3f2516e47bb51f750'
_old_summary = None


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(v): return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def manifest():
    folder = Path(__file__).resolve().parent
    files = {p.name:sha(p) for p in sorted(folder.glob('*.py'))}
    return {'files':files, 'sha256':digest(files), 'science':BASE, 'logging':LOGGING}


def authorization(root):
    from qstreams_v2_32.continuation import authorization as original_authorization
    from qstreams_v2_32_logging.runtime import operations_manifest
    root = Path(root).resolve(); original_authorization(root)
    p = root/'authorization-d4.json'; a = read(p)
    if (sha(p) != os.environ.get('QSTREAMS_V2_D4_AUTH_SHA') or a['source'] != BASE or
        a['logging_source'] != LOGGING or a['resume_source'] != manifest()['sha256'] or
        operations_manifest()['sha256'] != LOGGING or a['development_cap_hours'] != 36 or
        a['formal_authorized'] is not False or a['exclude_from'] != STOP or
        a['clock_reset'] is not False or Path(a['artifact_root']).resolve() != root or
        sha(root/'lineage-d4.json') != a['lineage_sha256']):
        raise RuntimeError('D4 resource, source or recovery identity changed')
    anchor = read(root/'resume-anchor-d4.json')
    if (sha(root/'resume-anchor-d4.json') != os.environ.get('QSTREAMS_V2_D4_ANCHOR_SHA') or
        anchor['authorization_sha256'] != sha(p) or anchor['resume_source'] != a['resume_source']):
        raise RuntimeError('D4 unique resume anchor changed')
    return a, anchor


def reconcile(original, started, now):
    stop = datetime.fromisoformat(STOP); end = datetime.fromisoformat(started)
    if not stop < end <= now or original['allocation_hours'] != 36:
        raise RuntimeError('Invalid authorized waiting interval')
    additional = (end-stop).total_seconds()/3600
    used = original['used_hours']-additional
    if used < 0: raise RuntimeError('Negative effective budget use')
    return {**original, 'used_hours':used, 'remaining_hours':36-used, 'round_used_hours':used,
            'round_remaining_hours':36-used, 'previous_excluded_hours':original['excluded_hours'],
            'd4_excluded_hours':additional, 'excluded_hours':original['excluded_hours']+additional,
            'd4_resume_started':started, 'd4_exclude_from':STOP, 'clock_reset':False,
            'note':'User-authorized waiting exclusion; physical ledger retained, not a cloud billing exemption.'}


def continued_summary(root, physical):
    _, anchor = authorization(root)
    original = _old_summary(root, physical)
    return reconcile(original, anchor['started'], datetime.now(timezone.utc))


def install():
    global _old_summary
    import qstreams_v2_32.continuation as old
    if os.environ.get('QSTREAMS_V2_D4_SOURCE_SHA') != manifest()['sha256']:
        raise RuntimeError('Explicit D4 resume source pin required')
    if _old_summary is None:
        _old_summary = old.continued_summary; old.continued_summary = continued_summary
