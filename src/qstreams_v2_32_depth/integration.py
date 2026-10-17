"""Explicit, future-only integration; importing never patches the live workflow."""
from pathlib import Path
import time
from .collect import DepthSpec, collect_depth


def augment_mechanism(original, *, snapshot_kind, spec=DepthSpec(), check=lambda: None):
    """Return a callback for a newly authorized worker, retaining original JSON.

    Developer overhead measurement must use this same callback before formal
    quotation. It is deliberately not auto-installed into qstreams_v2_32.operations.
    """
    def callback(model, data, path, fraction):
        check()
        started = time.perf_counter()
        base = original(model, data, path, fraction)
        additional = Path(path).with_suffix('.depth.json')
        detail = collect_depth(model, data, additional, fraction=fraction,
                               snapshot_kind=snapshot_kind, spec=spec, check=check)
        return {**base, 'seconds': time.perf_counter() - started,
                'original_diagnostic_seconds': base['seconds'],
                'depth_diagnostics': {'path': str(additional), 'version': detail['version'],
                                      'spec_sha256': detail['spec_sha256'], 'seconds': detail['seconds']}}
    return callback
