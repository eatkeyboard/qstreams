from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import pytest
from qstreams_v2_32.training import configure_numerics

@pytest.fixture(autouse=True)
def cpu():
    configure_numerics(19, 'cpu')

