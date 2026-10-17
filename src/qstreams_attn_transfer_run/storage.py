"""AT1-owned ASCII JSON and atomic full-state checkpoints, outside the repo."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Iterator
import torch
from .identity import REPO, file_sha


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False) + '\n'
    if exclusive:
        with path.open('x', encoding='ascii', newline='\n') as stream:
            stream.write(text); stream.flush(); os.fsync(stream.fileno())
        return
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('x', encoding='ascii', newline='\n') as stream:
        stream.write(text); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def append_json(path: Path, value: Any) -> None:
    with path.open('a', encoding='ascii', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=True, allow_nan=False) + '\n')
        stream.flush()


def outside_repo(path: Path) -> Path:
    path = path.resolve()
    if path == REPO or REPO in path.parents:
        raise ValueError('Generated artifacts must be outside repository')
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_checkpoint(path: Path, state: dict) -> str:
    if path.exists() or path.with_suffix('.sha256.json').exists():
        raise FileExistsError(f'Checkpoint already published: {path}')
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('xb') as stream:
        torch.save(state, stream); stream.flush(); os.fsync(stream.fileno())
    sha = file_sha(temporary)
    os.replace(temporary, path)
    write_json(path.with_suffix('.sha256.json'), {'sha256': sha, 'bytes': path.stat().st_size}, exclusive=True)
    return sha


def load_checkpoint(path: Path) -> dict:
    # Only our own checksum-bound AT1 files may be passed to this trusted-pickle reader.
    record = read_json(path.with_suffix('.sha256.json'))
    if path.stat().st_size != record['bytes'] or file_sha(path) != record['sha256']:
        raise RuntimeError('Checkpoint size/SHA mismatch')
    return torch.load(path, map_location='cpu', weights_only=False)


@contextmanager
def writer(root: Path, phase: str) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'writer.lock'
    write_json(lock, {'pid': os.getpid(), 'phase': phase, 'at': utc()}, exclusive=True)
    try:
        yield
    finally:
        lock.unlink()
