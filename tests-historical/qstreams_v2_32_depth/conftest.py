import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import torch
import pytest
from qstreams_v2_32.training import configure_numerics


@pytest.fixture(autouse=True)
def deterministic_cpu():
    configure_numerics(713, 'cpu')

