"""Effective-batch AdamW and transactional, identity-checked recovery."""
from __future__ import annotations

from dataclasses import asdict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .artifacts import (Ledger, append_json, archive_source, atomic_checkpoint, atomic_json,
                        environment, load_checkpoint, read_json, require_disk, source_manifest, utc)
from .config import DEV_TARGETS, ModelConfig, RuntimeConfig, TrainConfig, scientific_identity, decay_parameter
from .data import BatchStream, TokenDataset, device_batches, data_directory
from .model import Decoder, statistics_dtype
from .types import LMTargets, ModelInputs

@contextmanager
def eager_evaluation(model):
    """Declared evaluation path, temporarily sharing the identical parameter objects."""
    hidden, inference = model._compiled_hidden, model._compiled_inference
    model._compiled_hidden = model._compiled_inference = None
    try:
        yield model
    finally:
        model._compiled_hidden, model._compiled_inference = hidden, inference

def configure_numerics(seed: int, device: str) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if device == "cpu":
        torch.set_num_threads(1)

def rng_state() -> dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}

def restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])

def optimizer_for(model: Decoder, config: TrainConfig, *, fused: bool = False) -> torch.optim.AdamW:
    groups: dict[float, list[Tensor]] = {}
    for name, parameter in model.named_parameters():
        decay = config.weight_decay if decay_parameter(name) else 0.0
        groups.setdefault(decay, []).append(parameter)
    return torch.optim.AdamW([{"params": ps, "weight_decay": wd, "lr": config.lr}
                              for wd, ps in groups.items()], betas=(.9, .95), eps=1e-8,
                             fused=fused, foreach=False if not fused else None)

def train_step(model: Decoder, optimizer: torch.optim.Optimizer, inputs: ModelInputs | Tensor,
               targets: LMTargets | Tensor, config: TrainConfig, step: int) -> dict[str, float]:
    model.train()
    x = inputs if isinstance(inputs, Tensor) else inputs.token_ids
    y = targets if isinstance(targets, Tensor) else targets.token_ids
    if x.shape[0] != config.batch:
        raise ValueError("One update requires exactly a full effective batch")
    model.runtime.validate(config.batch)
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group["lr"] = config.learning_rate(step)
    ce = torch.zeros((), dtype=statistics_dtype(model.embedding.weight), device=x.device)
    for start in range(0, len(x), model.runtime.micro_batch):
        result = model.loss(x[start:start+model.runtime.micro_batch], y[start:start+model.runtime.micro_batch])
        fraction = model.runtime.micro_batch / config.batch
        (result.loss*fraction).backward()
        ce += result.ce.detach()*fraction
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip, foreach=True,
                                          error_if_nonfinite=False)
    if not bool(torch.isfinite(torch.stack((ce, norm.to(ce.dtype)))).all()):
        raise FloatingPointError("Non-finite CE/gradient; update was not applied")
    optimizer.step()
    return {"ce": float(ce), "grad_norm": float(norm), "clipped": float(norm > config.clip)}

@torch.no_grad()
def score(model: Decoder, stream: BatchStream, *, ledger: Ledger | None = None,
          phase: str = "evaluate", collect: bool = False) -> dict[str, Any]:
    model.eval()
    device = model.embedding.weight.device
    total = torch.zeros((), dtype=torch.float64, device=device)
    count, values_all, ids_all = 0, [], []
    start = time.perf_counter()
    for x, y, meta in device_batches(stream, device):
        if ledger:
            ledger.check(phase)
        hidden = model(x).hidden.flatten(0, 1)
        targets = y.token_ids.flatten()
        pieces = []
        for i in range(0, len(targets), model.runtime.output_chunk):
            logits = model.logits(hidden[i:i+model.runtime.output_chunk])
            pieces.append(F.cross_entropy(logits.to(statistics_dtype(hidden)),
                          targets[i:i+model.runtime.output_chunk], reduction="none"))
        values = torch.cat(pieces).reshape_as(y.token_ids)
        total += values.double().sum()
        count += targets.numel()
        if collect:
            values_all.append(values.double().mean(-1).cpu().numpy())
            ids_all.append(meta.window_ids.numpy())
    ce = float(total/count)
    if not math.isfinite(ce):
        raise FloatingPointError("Non-finite evaluation CE")
    result = {"ce": ce, "ppl": math.exp(ce), "tokens": count, "seconds": time.perf_counter()-start}
    if collect:
        result.update(sample_ce=np.concatenate(values_all), window_ids=np.concatenate(ids_all))
    return result

def checkpoint_state(model: Decoder, optimizer: torch.optim.Optimizer, stream: BatchStream,
                     step: int, identity: dict, elapsed: float) -> dict[str, Any]:
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "next_step": step,
            "data": stream.state_dict(), "rng": rng_state(), "identity": identity,
            "elapsed_seconds": elapsed, "safe_batch_boundary": True,
            "scheduler": {"completed_steps": step, "next_lr": TrainConfig(**identity["train"]).learning_rate(step)}}

def restore_training(state: dict, model: Decoder, optimizer: torch.optim.Optimizer,
                     stream: BatchStream, identity: dict) -> tuple[int, float]:
    if state["identity"] != identity or not state.get("safe_batch_boundary", False):
        raise RuntimeError("Unsafe checkpoint or changed source/data/config/environment")
    if state["data"]["consumed_batches"] != state["next_step"] or state["scheduler"]["completed_steps"] != state["next_step"]:
        raise RuntimeError("Optimizer, scheduler and committed cursor disagree")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    stream.restore(state["data"])
    restore_rng(state["rng"])
    return state["next_step"], state["elapsed_seconds"]

def run_training(root: Path, run_dir: Path, config: TrainConfig, runtime: RuntimeConfig, *,
                 model_config: ModelConfig, ledger: Ledger | None, phase: str, device: str = "cuda",
                 resume: bool = False, mechanism: Callable[[Decoder, Path, float], None] | None = None,
                 affordability: Callable[[int], None] | None = None,
                 backend_check: Callable[[Decoder, Tensor, Tensor], dict] | None = None,
                 model_only_final: bool = False, branch_check: bool = False) -> dict:
    config.validate()
    runtime.validate(config.batch, scientific=device == "cuda")
    configure_numerics(config.seed, device)
    if runtime.compiled:
        torch.compiler.reset()
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_json(data_directory(root/"data")/"manifest.json")
    env = environment()
    identity = {**scientific_identity(model_config, config, runtime),
                "source": source_manifest()["sha256"], "data": manifest["sha256"],
                "torch": torch.__version__, "dependencies": env["dependencies"], "device_type": device,
                "gpu": {k: env.get(k) for k in ("device", "capability", "driver")}}
    if device=='cuda':
        from .workflow import identity as workflow_identity, require_frozen
        identity['workflow']=workflow_identity(root)
        if phase=='train':
            frozen=require_frozen(root);clock=read_json(root/'formal-ledger.json')
            identity['formal_freeze']=frozen['sha256']
            identity['formal_approval']=frozen['approval_sha256']
            identity['formal_budget_start']=clock['sessions'][0]['start']
    previous = read_json(run_dir/"status.json") if (run_dir/"status.json").exists() else {}
    if (run_dir/"identity.json").exists():
        if read_json(run_dir/"identity.json") != identity:
            raise RuntimeError("Existing run identity differs")
        if previous.get("nonfinite_events") or previous.get("hard_failure"):
            raise RuntimeError("Scientific failure cannot be resumed as an infrastructure interruption")
        if (run_dir/"result.json").exists():
            final = load_checkpoint(run_dir/"final.pt")
            if final["identity"] != identity or final["next_step"] != config.steps:
                raise RuntimeError("Existing completion checkpoint is invalid")
            return read_json(run_dir/"result.json")
        if not resume:
            raise FileExistsError("Incomplete run exists; explicit --resume is required")
    atomic_json(run_dir/"identity.json", identity)
    atomic_json(run_dir/"environment.json", env)
    if not (run_dir/"source.zip").exists():
        archive_source(run_dir/"source.zip")
    atomic_json(run_dir/"data-manifest.json", manifest)
    atomic_json(run_dir/"status.json", {"status": "running", "started": utc()})
    model = Decoder(model_config, config.variant, config.seed, runtime).to(device)
    original = {n:p.detach().cpu().clone() for n,p in model.named_parameters()} if branch_check else None
    gradient_open = {n:False for n,_ in model.named_parameters()}
    optimizer = optimizer_for(model, config, fused=device == "cuda")
    dataset = TokenDataset(root/"data", "train", config.actual_tokens, context=config.context)
    stream = BatchStream(dataset, config.seed, config.batch, pin_memory=device == "cuda")
    step, elapsed, pending = 0, 0.0, []
    if resume:
        candidates = [*sorted(run_dir.glob("step-*.pt")), run_dir/"interrupted.pt", run_dir/"final.pt"]
        states = []
        for p in candidates:
            if p.exists() and p.with_suffix(".sha256.json").exists():
                states.append(load_checkpoint(p))
            elif p.exists():
                append_json(run_dir/"events.jsonl", {"event":"unpublished_checkpoint_ignored",
                            "path":p.name,"at":utc()})
        valid = [s for s in states if s.get("safe_batch_boundary", False)]
        if not valid:
            raise RuntimeError("No verified committed checkpoint; retain failure evidence")
        state = max(valid, key=lambda s: s["next_step"])
        step, elapsed = restore_training(state, model, optimizer, stream, identity)
        pending = state.get("pending_log", [])
        append_json(run_dir/"events.jsonl", {"event": "resume", "at": utc(), "step": step})
        for name in ("train.jsonl", "dev.jsonl"):
            path = run_dir/name
            if path.exists():
                lines = path.read_text().splitlines()
                kept = [line for line in lines if json.loads(line)["step"] <= step]
                if kept != lines:
                    path.rename(run_dir/f"abandoned-{time.time_ns()}-{name}")
                    path.write_text("\n".join(kept)+("\n" if kept else ""), encoding="utf-8")
    start = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    def validation() -> dict:
        n = min(DEV_TARGETS, manifest["splits"]["dev"]["target_tokens"])
        ds = TokenDataset(root/"data", "dev", n, context=config.context)
        with eager_evaluation(model):
            result=score(model, BatchStream(ds, 0, 1, shuffle=False), ledger=ledger, phase=phase)
        return {**result,'execution':'eager','micro_batch':1,'head_precision':runtime.head_precision}
    def state_now() -> dict:
        state = checkpoint_state(model, optimizer, stream, step, identity, elapsed+time.perf_counter()-start)
        state["pending_log"] = pending
        return state
    def save_rolling() -> None:
        require_disk(root, model_config.parameters(config.variant)*12)
        atomic_checkpoint(run_dir/f"step-{step:08d}.pt", state_now())
        for obsolete in sorted(run_dir.glob("step-*.pt"))[:-2]:
            obsolete.unlink()
            obsolete.with_suffix(".sha256.json").unlink(missing_ok=True)
    fractions = {0: 0., math.ceil(.1*config.steps): .1, math.ceil(.5*config.steps): .5, config.steps: 1.}
    safe = True
    window_start = time.perf_counter()
    try:
        if backend_check:
            x0, y0, _ = stream._read(0)
            receipt = backend_check(model, x0.token_ids[:runtime.micro_batch].to(device),
                                    y0.token_ids[:runtime.micro_batch].to(device))
            atomic_json(run_dir/"backend.json", receipt)
            optimizer.zero_grad(set_to_none=True)
        if step == 0:
            if not (run_dir/"initial-dev.json").exists():
                atomic_json(run_dir/"initial-dev.json", validation())
            if mechanism:
                mechanism(model, run_dir/"analysis-0.json", 0.)
            save_rolling()
        for inputs, targets, _ in device_batches(stream, device):
            if ledger:
                ledger.check(phase)
            if affordability and step % 50 == 0:
                affordability(step)
            safe = False
            summary = train_step(model, optimizer, inputs, targets, config, step)
            if branch_check and (step<3 or step==config.steps-1):
                for name,p in model.named_parameters():
                    gradient_open[name] |= p.grad is not None and bool(torch.count_nonzero(p.grad))
            step += 1
            stream.consumed = step
            safe = True
            if device == "cuda" and torch.cuda.max_memory_allocated() >= 26*2**30:
                raise RuntimeError("Frozen training exceeded the declared 26 GiB allocated cap")
            pending.append(summary)
            if step % 50 == 0 or step == config.steps:
                append_json(run_dir/"train.jsonl", {"step": step, "tokens": step*config.batch*config.context,
                    **{k: sum(p[k] for p in pending)/len(pending) for k in summary},
                    "ce_each_step": [p["ce"] for p in pending], "window_steps": len(pending),
                    "seconds_including_overhead": time.perf_counter()-window_start,
                    "lr": config.learning_rate(step-1)})
                pending = []
                window_start = time.perf_counter()
                atomic_json(run_dir/"status.json", {"status": "running", "step": step,
                                                    "total_steps": config.steps, "at": utc()})
            if mechanism and step in fractions:
                mechanism(model, run_dir/f"analysis-{step}.json", fractions[step])
            if step % 1000 == 0:
                save_rolling()
                append_json(run_dir/"dev.jsonl", {"step": step, **validation()})
            if step == config.steps:
                break
        if step != config.steps:
            raise RuntimeError("Data exhausted before fixed training duration")
        final_dev = validation()
        state=state_now()
        if model_only_final:
            state={k:v for k,v in state.items() if k not in ('optimizer','rng','pending_log')}
            state['model_only']=True
        checksum = atomic_checkpoint(run_dir/"final.pt", state)
        branches=None
        if branch_check:
            branches={n:{'gradient_open':gradient_open[n], 'updated':not torch.equal(original[n],p.detach().cpu())}
                      for n,p in model.named_parameters()}
            atomic_json(run_dir/'branch-opening.json',{'parameters':branches,'passed':all(v['gradient_open'] and v['updated'] for v in branches.values())})
        result = {"status": "complete", "variant": config.variant, "seed": config.seed,
                  "steps": step, "tokens": config.actual_tokens, "final_dev": final_dev,
                  "initial_dev": read_json(run_dir/"initial-dev.json"),
                  "elapsed_seconds": elapsed+time.perf_counter()-start,
                  "parameters": model_config.parameters(config.variant), "nonfinite_events": 0,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None,
                  "final_sha256": checksum, 'model_only':model_only_final,
                  'branch_opening_passed': all(v['gradient_open'] and v['updated'] for v in branches.values()) if branches else None}
        atomic_json(run_dir/"result.json", result)
        atomic_json(run_dir/"status.json", result)
        if model_only_final:
            # Completed development pilots are not resumed. Only their logs and
            # model states are retained; formal rolling/final states stay complete.
            for obsolete in run_dir.glob('step-*.pt'):
                obsolete.unlink();obsolete.with_suffix('.sha256.json').unlink(missing_ok=True)
        return result
    except BaseException as exc:
        snapshot = state_now()
        snapshot["safe_batch_boundary"] = safe
        atomic_checkpoint(run_dir/"interrupted.pt", snapshot)
        failed = {"status": "incomplete", "step": step, "at": utc(),
                  "error": f"{type(exc).__name__}: {exc}", "safe_batch_boundary": safe,
                  "hard_failure": not isinstance(exc, (KeyboardInterrupt, ConnectionError)),
                  "nonfinite_events": int(isinstance(exc, FloatingPointError))}
        append_json(run_dir/"events.jsonl", failed)
        atomic_json(run_dir/"status.json", failed)
        raise
