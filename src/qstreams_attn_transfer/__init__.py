"""Post-F1 attention-transfer candidates; CPU preparation, no queue entry point."""

from .config import FAMILIES, MODES, SEEDS, parameter_count, run_order
from .model import TransferDecoder

__all__ = ['TransferDecoder', 'FAMILIES', 'MODES', 'SEEDS', 'parameter_count', 'run_order']
