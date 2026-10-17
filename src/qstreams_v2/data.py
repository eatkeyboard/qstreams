"""Deterministic document preparation, uint16 shards, and consumption-based prefetch."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import TYPE_CHECKING, Callable, Iterable, Iterator
import unicodedata

import numpy as np
import torch

if TYPE_CHECKING:
    from huggingface_hub import HfApi

from .artifacts import atomic_json, file_hash, read_json, require_disk
from .config import DATA_REVISION, TOKENIZER_REVISION, VERSION, digest, namespace_seed
from .types import BatchMetadata, LMTargets, ModelInputs

DATA_SEED = 20260913
TARGETS = {"train": 2_000_000_000, "dev": 8_388_608, "test": 8_388_608}

def normalized_hash(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return hashlib.sha256(re.sub(r"\s+", " ", text).strip().encode("utf-8")).hexdigest()

def document_split(document_hash: str) -> str:
    number = int(digest([DATA_SEED, "document-split", document_hash])[:16], 16) % 10_000
    return "train" if number < 9800 else ("dev" if number < 9900 else "test")

def shard_order(names: list[str]) -> list[str]:
    return sorted(names, key=lambda name: digest([DATA_SEED, "source-shard-order", name]))

@dataclass(frozen=True)
class Document:
    text: str
    source: str
    row: int

class TokenWriter:
    def __init__(self, directory: Path, limit: int, shard_tokens: int = 1 << 26) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.limit = limit + 1  # one extra symbol for right-shifted labels
        self.shard_tokens = shard_tokens
        self.count = 0
        self.stream = None
        self.files: list[Path] = []

    def append(self, ids: list[int]) -> int:
        ids = ids[:max(0, self.limit - self.count)]
        if any(token < 0 or token >= 32_000 for token in ids):
            raise ValueError("Tokenizer emitted ID outside the fixed 32,000 vocabulary")
        consumed = 0
        while consumed < len(ids):
            offset = self.count % self.shard_tokens
            if offset == 0:
                if self.stream is not None:
                    self.stream.close()
                path = self.directory / f"tokens-{len(self.files):05d}.bin"
                self.files.append(path)
                self.stream = path.open("xb")
            n = min(self.shard_tokens - offset, len(ids) - consumed)
            self.stream.write(np.asarray(ids[consumed:consumed + n], dtype="<u2").tobytes())
            consumed += n
            self.count += n
        return consumed

    def finish(self) -> dict:
        if self.stream is not None:
            self.stream.close()
        return {"tokens": self.count, "target_tokens": self.count - 1, "dtype": "<u2",
                "shards": [{"file": p.name, "tokens": p.stat().st_size // 2, "sha256": file_hash(p)} for p in self.files]}

def build_documents(directory: Path, documents: Iterable[Document], encoder: Callable[[str], list[int]],
                    *, targets: dict[str, int] | None = None, eos: int = 2,
                    provenance: dict | None = None, check: Callable[[], None] | None = None) -> dict:
    """Offline-injectable builder. Interrupted preparation is retained, never silently reused.

    Training resume is exact. Preparation deliberately restarts in a NEW directory after
    a crash: incomplete outputs and document evidence remain available for diagnosis.
    """
    targets = targets or TARGETS
    if (directory / "PREPARING.json").exists() or (directory / "manifest.json").exists():
        raise FileExistsError("Data destination already contains a preparation; use a new root or verify the complete manifest")
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "PREPARING.json", {"version": VERSION, "targets": targets})
    writers = {split: TokenWriter(directory / split, count) for split, count in targets.items()}
    database = sqlite3.connect(directory / "documents.sqlite")
    database.execute("CREATE TABLE docs (hash TEXT PRIMARY KEY, split TEXT, source TEXT, row_id INTEGER, raw_hash TEXT, encoded INTEGER, kept INTEGER)")
    seen, duplicates = 0, 0
    try:
        for document in documents:
            if check and seen % 2048 == 0:
                check()
            seen += 1
            key = normalized_hash(document.text)
            split = document_split(key)
            raw_hash = hashlib.sha256(document.text.encode()).hexdigest()
            if database.execute("SELECT 1 FROM docs WHERE hash=?", (key,)).fetchone():
                duplicates += 1
                continue
            writer = writers[split]
            encoded = encoder(document.text) + [eos] if writer.count < writer.limit else []
            kept = writer.append(encoded)
            database.execute("INSERT INTO docs VALUES(?,?,?,?,?,?,?)", (key, split, document.source, document.row, raw_hash, len(encoded), kept))
            if seen % 2048 == 0:
                database.commit()
                atomic_json(directory / "progress.json", {"seen": seen, "duplicates": duplicates,
                            "tokens": {name: w.count for name, w in writers.items()}, "source": document.source, "row": document.row})
            if all(w.count == w.limit for w in writers.values()):
                break
        if any(w.count != w.limit for w in writers.values()):
            raise RuntimeError("Source exhausted before all preregistered token quotas were filled")
        database.commit()
        manifest = {"version": VERSION, "seed": DATA_SEED, "normalization": "NFC; CRLF/CR to LF; whitespace collapsed and stripped for hash ONLY",
                    "eos": eos, "auto_special_tokens": False, "context": 1024,
                    "seen": seen, "duplicates": duplicates, "provenance": provenance or {"fixture": True},
                    "splits": {name: writer.finish() for name, writer in writers.items()}}
        database.close()
        manifest["document_index_sha256"] = file_hash(directory / "documents.sqlite")
        manifest["sha256"] = digest(manifest)
        atomic_json(directory / "manifest.json", manifest)
        (directory / "PREPARING.json").unlink()
        return manifest
    except BaseException:
        for writer in writers.values():
            if writer.stream is not None:
                writer.stream.close()
        database.close()
        raise

def verify_data(directory: Path) -> dict:
    manifest = read_json(directory / "manifest.json")
    checksum = manifest.pop("sha256")
    if digest(manifest) != checksum or file_hash(directory / "documents.sqlite") != manifest["document_index_sha256"]:
        raise RuntimeError("Data manifest/document index checksum failed")
    for split in ("train", "dev"):
        spec = manifest["splits"][split]
        total = 0
        for shard in spec["shards"]:
            path = directory / split / shard["file"]
            if path.stat().st_size != shard["tokens"] * 2 or file_hash(path) != shard["sha256"]:
                raise RuntimeError(f"Token shard checksum failed: {path}")
            total += shard["tokens"]
        if total != spec["tokens"] or total - 1 != spec["target_tokens"]:
            raise RuntimeError("Token counts inconsistent")
    manifest["sha256"] = checksum
    return manifest

class TokenDataset:
    def __init__(self, directory: Path, split: str, targets: int, *, context: int = 1024,
                 allow_test: bool = False) -> None:
        if split not in ("train", "dev"):
            raise PermissionError("Qstreams never accesses test tokens, including allow_test=True")
        directory = data_directory(directory)
        manifest = read_json(directory / "manifest.json")
        spec = manifest["splits"][split]
        if targets > spec["target_tokens"] or targets % context:
            raise ValueError("Invalid fixed token prefix")
        self.split, self.context, self.targets = split, context, targets
        self.shards = [np.memmap(directory / split / s["file"], mode="r", dtype="<u2") for s in spec["shards"]]
        self.ends = np.cumsum([len(s) for s in self.shards])
        self.starts = np.r_[0, self.ends[:-1]]

    def __len__(self) -> int:
        return self.targets // self.context

    def window(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        start, end = index * self.context, (index + 1) * self.context + 1
        first, last = np.searchsorted(self.ends, [start, end - 1], side="right")
        if first == last:
            tokens = self.shards[first][start - self.starts[first]:end - self.starts[first]]
        else:
            parts = [self.shards[i][max(0, start - self.starts[i]):min(len(self.shards[i]), end - self.starts[i])]
                     for i in range(first, last + 1)]
            tokens = np.concatenate(parts)
        return tokens[:-1], tokens[1:]

class BatchStream:
    """Prefetch has no authority over the committed data cursor; caller commits completed steps."""
    def __init__(self, dataset: TokenDataset, seed: int, batch: int, *, consumed: int = 0,
                 shuffle: bool = True, prefetch: int = 0, pin_memory: bool = False) -> None:
        if len(dataset) % batch:
            raise ValueError("Dataset prefix must contain whole effective batches")
        self.dataset, self.batch, self.consumed = dataset, batch, consumed
        self.order = np.arange(len(dataset), dtype=np.int64)
        if shuffle:
            np.random.Generator(np.random.PCG64(namespace_seed(seed, "training-window-order"))).shuffle(self.order)
        self.order_hash = hashlib.sha256(self.order.tobytes()).hexdigest()
        self.prefetch, self.pin_memory = prefetch, pin_memory

    def state_dict(self) -> dict:
        return {"consumed_batches": self.consumed, "order_hash": self.order_hash,
                "windows": len(self.dataset), "batch": self.batch}

    def restore(self, state: dict) -> None:
        if any(state[key] != self.state_dict()[key] for key in ("order_hash", "windows", "batch")):
            raise RuntimeError("Data order/prefix changed on resume")
        self.consumed = state["consumed_batches"]

    def _read(self, step: int) -> tuple[ModelInputs, LMTargets, BatchMetadata]:
        indices = self.order[step * self.batch:(step + 1) * self.batch]
        pairs = [self.dataset.window(int(i)) for i in indices]
        x = torch.from_numpy(np.stack([p[0] for p in pairs]).astype(np.int64))
        y = torch.from_numpy(np.stack([p[1] for p in pairs]).astype(np.int64))
        if self.pin_memory:
            x, y = x.pin_memory(), y.pin_memory()
        return ModelInputs(x), LMTargets(y), BatchMetadata(torch.from_numpy(indices.copy()), self.dataset.split)

    def __iter__(self) -> Iterator[tuple[ModelInputs, LMTargets, BatchMetadata]]:
        if self.prefetch == 0:
            for step in range(self.consumed, len(self.dataset) // self.batch):
                yield self._read(step)
            return
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending: deque = deque()
            next_step = self.consumed
            last = len(self.dataset) // self.batch
            while next_step < last or pending:
                while next_step < last and len(pending) < self.prefetch:
                    pending.append(executor.submit(self._read, next_step))
                    next_step += 1
                yield pending.popleft().result()

def device_batches(stream: BatchStream, device: str | torch.device) -> Iterator[tuple[ModelInputs, LMTargets, BatchMetadata]]:
    """Overlap pinned host-to-device copies with compute without committing prefetch positions."""
    device = torch.device(device)
    if device.type != "cuda" or stream.prefetch == 0:
        for x, y, metadata in stream:
            yield ModelInputs(x.token_ids.to(device, non_blocking=True)), LMTargets(y.token_ids.to(device, non_blocking=True)), metadata
        return
    copy_stream = torch.cuda.Stream(device=device)
    iterator = iter(stream)
    def preload():
        try:
            x, y, metadata = next(iterator)
        except StopIteration:
            return None
        with torch.cuda.stream(copy_stream):
            return ModelInputs(x.token_ids.to(device, non_blocking=True)), LMTargets(y.token_ids.to(device, non_blocking=True)), metadata
    pending = preload()
    while pending is not None:
        current = torch.cuda.current_stream(device)
        current.wait_stream(copy_stream)
        item = pending
        item[0].token_ids.record_stream(current)
        item[1].token_ids.record_stream(current)
        pending = preload()
        yield item

def data_directory(root: Path) -> Path:
    binding = root / "binding.json"
    return Path(read_json(binding)["directory"]) if binding.exists() else root
