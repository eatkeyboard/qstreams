"""Atomic, checksummed artifacts and a paid-instance ledger; never powers off a host."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Iterator
import zipfile

import torch

from .config import VERSION, digest

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO.parent / f"{REPO.name}_artifacts" / "qstreams-v2"

def utc() -> str:
    return datetime.now(timezone.utc).isoformat()

def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()

def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))

def append_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()

def atomic_checkpoint(path: Path, state: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    checksum = file_hash(tmp)
    os.replace(tmp, path)
    atomic_json(path.with_suffix(".sha256.json"), {"sha256": checksum})
    return checksum

def load_checkpoint(path: Path, device: str = "cpu") -> dict[str, Any]:
    expected = read_json(path.with_suffix(".sha256.json"))["sha256"]
    if file_hash(path) != expected:
        raise RuntimeError(f"Checkpoint checksum failure: {path}")
    # Only our own local checksummed checkpoints; never load arbitrary downloaded pickle.
    return torch.load(path, map_location=device, weights_only=False)

def outside_repo(path: Path) -> Path:
    path = path.resolve()
    if path == REPO or REPO in path.parents:
        raise ValueError("Generated artifacts must be outside the source repository")
    path.mkdir(parents=True, exist_ok=True)
    return path

def source_files() -> list[Path]:
    files: list[Path] = []
    for directory in ("src/qstreams_v2", "tests/qstreams_v2"):
        files.extend(p for p in (REPO / directory).rglob("*.py") if p.is_file() and "__pycache__" not in p.parts)
    allowlist = ("qstreams_v2/pyproject.toml", "protocol/qstreams-v2.json", "protocol/qstreams-v2-provenance.json",
                 "docs/PROTOCOL_QSTREAMS_V2.md", "docs/RUNBOOK_QSTREAMS_V2.md", "docs/RESEARCH_QSTREAMS_V2.md",
                 "requirements/qstreams-v2-common.txt", "requirements/qstreams-v2-cpu.txt", "requirements/qstreams-v2-cloud.txt",
                 "requirements/qstreams-v2-cpu-lock.txt", "requirements/qstreams-v2-cloud-lock.txt",
                 "scripts/setup_qstreams_v2_cpu.ps1", "scripts/setup_qstreams_v2_cloud.sh", "scripts/qstreams_v2_queue.py")
    files.extend(REPO / name for name in allowlist if (REPO / name).is_file())
    if any(p.is_symlink() or REPO not in p.resolve().parents for p in files):
        raise RuntimeError("Source allowlist cannot follow symlinks or escape the repository")
    return sorted(set(files))

def source_manifest() -> dict[str, Any]:
    files = {p.relative_to(REPO).as_posix(): file_hash(p) for p in source_files()}
    return {"version": VERSION, "files": files, "sha256": digest(files)}

def archive_source(path: Path) -> dict[str, Any]:
    manifest = source_manifest()
    tmp = path.with_suffix(".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for relative in manifest["files"]:
            info = zipfile.ZipInfo(relative, date_time=(2026, 9, 13, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (REPO / relative).read_bytes())
        z.writestr("SOURCE_MANIFEST.json", json.dumps(manifest, sort_keys=True, indent=2))
    os.replace(tmp, path)
    return {**manifest, "archive_sha256": file_hash(path)}

def environment() -> dict[str, Any]:
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--exclude-editable"], text=True, capture_output=True, check=True)
    result: dict[str, Any] = {"python": sys.version, "platform": platform.platform(),
        "torch": torch.__version__, "cuda_build": torch.version.cuda, "dependencies": freeze.stdout.splitlines(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    if torch.cuda.is_available():
        result["device"] = torch.cuda.get_device_name()
        result["capability"] = list(torch.cuda.get_device_capability())
        result["total_memory"] = torch.cuda.get_device_properties(0).total_memory
        result["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                            text=True, capture_output=True, check=True).stdout.strip()
    return result

def verify_dependency_lock(kind: str, dependencies: list[str]) -> None:
    def normalized(lines: list[str]) -> set[str]:
        result = set()
        for line in lines:
            line = line.strip()
            if not line or line.startswith(("#", "--")):
                continue
            name, version = line.split("==", 1)
            result.add(re.sub(r"[-_.]+", "-", name.lower()) + "==" + version.lower())
        return result
    expected = (REPO / f"requirements/qstreams-v2-{kind}-lock.txt").read_text(encoding="utf-8").splitlines()
    if normalized(expected) != normalized(dependencies):
        raise RuntimeError("Installed complete dependency list differs from the qstreams lock")

def require_disk(root: Path, estimated_bytes: int = 0) -> None:
    if shutil.disk_usage(root).free < estimated_bytes + 8 * 2**30:
        raise RuntimeError("Insufficient disk: estimated artifacts plus an 8 GiB reserve are required")

@contextmanager
def stage(root: Path, name: str) -> Iterator[None]:
    lock = root / "writer.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Writer lock exists: {lock}; inspect PID and incomplete run before explicit removal") from exc
    os.write(descriptor, json.dumps({"pid": os.getpid(), "phase": name, "started": utc()}).encode())
    os.close(descriptor)
    state = {"phase": name, "started": utc(), "status": "running"}
    atomic_json(root / "stage.json", state)
    try:
        yield
    except BaseException as exc:
        atomic_json(root / "stage.json", {**state, "ended": utc(), "status": "incomplete",
                                          "error": f"{type(exc).__name__}: {exc}"})
        raise
    else:
        atomic_json(root / "stage.json", {**state, "ended": utc(), "status": "complete"})
    finally:
        lock.unlink(missing_ok=True)

from .budget import Deadline, Ledger
