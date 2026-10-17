"""No new time exclusion or budget reset; D5's authenticated clock is retained."""
import os
from pathlib import Path
from qstreams_v2_32_resume_d5.resource import sha, read, digest, BASE, LOGGING
from .policy import POLICY


def manifest():
    folder = Path(__file__).resolve().parent
    files = {p.name: sha(p) for p in sorted(folder.glob('*.py'))}
    return {'files': files, 'sha256': digest(files), 'science': BASE, 'policy_sha256': digest(POLICY)}


def authorization(root):
    from qstreams_v2_32_resume_d5.resource import authorization as prior_authorization
    root = Path(root).resolve(); prior_authorization(root)
    p = root/'authorization-d6.json'; a = read(p)
    if (sha(p) != os.environ.get('QSTREAMS_V2_D6_AUTH_SHA') or a['source'] != BASE or
            a['resume_source'] != manifest()['sha256'] or a['policy'] != POLICY or
            a['development_cap_hours'] != 36 or a['formal_authorized'] is not False or
            a['clock_reset'] is not False or a['additional_excluded_hours'] != 0 or
            Path(a['artifact_root']).resolve() != root or
            sha(root/'lineage-d6.json') != a['lineage_sha256'] or
            a['previous_authorization_sha256'] != sha(root/'authorization-d5.json') or
            a['previous_anchor_sha256'] != sha(root/'resume-anchor-d5.json')):
        raise RuntimeError('D6 source/policy/recovery identity changed')
    return a, read(root/'resume-anchor-d5.json')
