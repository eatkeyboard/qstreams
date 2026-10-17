"""Optional depth observers, separate from the frozen qstreams_v2_32 source."""
from .collect import DepthSpec, collect_depth
from .integration import augment_mechanism

__all__ = ['DepthSpec', 'collect_depth', 'augment_mechanism']
