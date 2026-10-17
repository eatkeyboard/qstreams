import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
import torch
def pytest_sessionstart(session): torch.set_num_threads(1)

from pathlib import Path
import pytest
from qstreams_v2_32.data import Document, build_documents
from qstreams_v2_32.training import configure_numerics


@pytest.fixture(autouse=True)
def deterministic_cpu():
    configure_numerics(7, "cpu")


@pytest.fixture
def tiny_data(tmp_path: Path) -> Path:
    root = tmp_path/"experiment"
    docs = (Document(f"unique document {i} with some text", "fixture", i) for i in range(100000))
    build_documents(root/"data", docs, lambda text: [3+ord(x)%35 for x in text],
                    targets={"train": 512, "dev": 128, "test": 128})
    return root
