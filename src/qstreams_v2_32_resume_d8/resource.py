"""Raise only the effective cap; keep paid history and all three exclusions."""
import os
from pathlib import Path
from qstreams_v2_32_resume_d5.resource import sha, read, digest, BASE
from .policy import POLICY

_old_summary = None


def manifest():
    folder = Path(__file__).resolve().parent
    files = {p.name: sha(p) for p in sorted(folder.glob('*.py'))}
    return {'files': files, 'sha256': digest(files), 'science': BASE,
            'policy_sha256': digest(POLICY)}


def authorization(root):
    from qstreams_v2_32_resume_d7.resource import authorization as prior
    root = Path(root).resolve(); _, anchor = prior(root)
    p = root/'authorization-d8.json'; a = read(p)
    if (sha(p) != os.environ.get('QSTREAMS_V2_D8_AUTH_SHA') or
        a['source'] != BASE or a['resume_source'] != manifest()['sha256'] or
        a['policy'] != POLICY or a['development_cap_hours'] != 42 or
        a['formal_authorized'] is not False or a['clock_reset'] is not False or
        a['additional_excluded_hours'] != 0 or Path(a['artifact_root']).resolve() != root or
        a['lineage_sha256'] != sha(root/'lineage-d8.json') or
        a['previous_authorization_sha256'] != sha(root/'authorization-d7.json') or
        a['previous_anchor_sha256'] != sha(root/'resume-anchor-d5.json') or
        a['physical_ledger_sha256'] != sha(root/'development-ledger.json') or
        (root/'resume-anchor-d8.json').exists()):
        raise RuntimeError('D8 resource/source/authorization identity changed')
    return a, anchor


def reconcile(original):
    if original['allocation_hours'] != 36 or original['used_hours'] < 0:
        raise RuntimeError('D8 requires the unchanged prior effective ledger')
    used = original['used_hours']
    return {**original, 'allocation_hours': 42, 'remaining_hours': 42-used,
            'round_remaining_hours': 42-used, 'd8_additional_hours': 6,
            'd8_additional_excluded_hours': 0, 'clock_reset': False,
            'note': 'D8 bounded development extension; all elapsed and idle time count; physical ledger and three exclusions retained.'}


def continued_summary(root, physical):
    authorization(root)
    return reconcile(_old_summary(root, physical))


def install():
    global _old_summary
    import qstreams_v2_32.continuation as old
    if os.environ.get('QSTREAMS_V2_D8_SOURCE_SHA') != manifest()['sha256']:
        raise RuntimeError('Explicit D8 source pin required')
    if _old_summary is None:
        _old_summary = old.continued_summary
        old.continued_summary = continued_summary
