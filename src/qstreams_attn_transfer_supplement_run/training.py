"""AT1-only training loop; immutable source and prototype are not monkey-patched."""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import time
from typing import Any
import torch
from qstreams_v2_32.config import TrainConfig
from qstreams_v2_32.data import BatchStream, device_batches
from qstreams_v2_32.training import configure_numerics, train_step, score, optimizer_for
from .diagnostics import (measure, observational, opening_snapshot, observe_opening, opening_report)
from .identity import source_manifest, file_sha
from .freeze import validate_freeze
from .state import build_model, checkpoint, restore, finite_tree
from .storage import (read_json, write_json, append_json, save_checkpoint, load_checkpoint,
                      outside_repo, writer, utc)


def run_training(run_dir: Path, identity: dict, train_data: Any, dev_data: Any, *,
                 device: str = 'cpu', guard: Any = None, resume: bool = False,
                 fixture_interrupt_after: int | None = None,
                 diagnostic_windows: int = 8, backend_check: Any = None) -> dict:
    """CPU accepts only labelled fixtures; CUDA also requires an active AT1 train guard.

    No existing F1 runner is called. Checkpoints use the exact effective S45 model,
    identity, optimizer names and committed cursor, including pending observations.
    """
    is_cuda = torch.device(device).type == 'cuda'
    if is_cuda:
        if (guard is None or guard.phase != 'train' or identity['phase'] != 'train' or
            guard.authorization != identity['authorization'] or guard.source != identity['source'] or
            source_manifest()['sha256'] != identity['source'] or backend_check is None):
            raise RuntimeError('CUDA training requires matching AT1 resources/source/freeze/backend')
        guard.check()
        freeze_path = guard.root/'freeze.json'
        if file_sha(freeze_path) != identity['freeze']:
            raise RuntimeError('Production freeze file SHA differs')
        validate_freeze(read_json(freeze_path), identity, guard)
        if fixture_interrupt_after is not None or diagnostic_windows != 8:
            raise RuntimeError('Fixture controls cannot alter production')
    elif identity['phase'] != 'cpu_fixture':
        raise RuntimeError('Production identity cannot be executed as a CPU fixture')
    run_dir = outside_repo(run_dir)
    with writer(run_dir, 'train' if is_cuda else 'cpu_fixture'):
        return _run(run_dir, identity, train_data, dev_data, device=device, guard=guard,
                    resume=resume, fixture_interrupt_after=fixture_interrupt_after,
                    diagnostic_windows=diagnostic_windows, backend_check=backend_check)


def _run(run_dir: Path, identity: dict, train_data: Any, dev_data: Any, *, device: str,
         guard: Any, resume: bool, fixture_interrupt_after: int | None,
         diagnostic_windows: int, backend_check: Any) -> dict:
    is_cuda = torch.device(device).type == 'cuda'
    train = TrainConfig(**identity['train'])
    if (len(train_data) * train.context != train.actual_tokens or
            train_data.split != 'train' or dev_data.split != 'dev' or
            train_data.context != train.context or dev_data.context != train.context):
        raise RuntimeError('Fixed train/dev prefix mismatch')
    if is_cuda and len(dev_data) * train.context != 1048576:
        raise RuntimeError('Production periodic dev must be exactly 1M targets')
    status_path = run_dir / 'status.json'
    if (run_dir / 'identity.json').exists():
        if read_json(run_dir / 'identity.json') != identity:
            raise RuntimeError('Existing run has another AT1 identity')
        prior = read_json(status_path)
        if prior.get('hard_failure') or prior.get('nonfinite_events'):
            raise RuntimeError('A scientific failure is not an infrastructure resume')
        if (run_dir / 'result.json').exists():
            raise FileExistsError('Completed run must not be trained again')
        if not resume:
            raise FileExistsError('Incomplete run requires explicit recovery')
    else:
        if resume: raise FileNotFoundError('No prior AT1 run to resume')
        write_json(run_dir / 'identity.json', identity, exclusive=True)
    configure_numerics(train.seed, device)
    model = build_model(identity, device)
    optimizer = optimizer_for(model, train, fused=is_cuda)
    stream = BatchStream(train_data, train.seed, train.batch, prefetch=0, pin_memory=is_cuda)
    step, elapsed, pending, done = 0, 0., [], []
    opening = opening_snapshot(model)
    if resume:
        # Never silently select an older checkpoint when a later published one is corrupt.
        paths = [p for p in run_dir.glob('*.pt') if p.name.startswith(('step-', 'interrupted-'))]
        states = [load_checkpoint(p) for p in paths if p.with_suffix('.sha256.json').exists()]
        if not states: raise RuntimeError('No verified committed AT1 checkpoint')
        state = max(states, key=lambda s: s['next_step'])
        step, elapsed = restore(state, model, optimizer, stream, identity)
        pending, opening, done = state['pending_log'], state['opening'], state['diagnostics_done']
        # Preserve uncommitted observations before rewinding derived logs.
        for name in ('train.jsonl', 'dev.jsonl'):
            path = run_dir / name
            if path.exists():
                lines = path.read_text(encoding='ascii').splitlines()
                kept = [line for line in lines if read_step(line) <= step]
                if kept != lines:
                    path.rename(run_dir / f'abandoned-{time.time_ns()}-{name}')
                    path.write_text('\n'.join(kept)+('\n' if kept else ''), encoding='ascii')
        append_json(run_dir / 'events.jsonl', {'event': 'resume', 'step': step, 'at': utc()})
    started = time.perf_counter(); safe = True
    write_json(status_path, {'status': 'running', 'step': step, 'at': utc()})
    if is_cuda: torch.cuda.reset_peak_memory_stats()
    check = guard.check if guard else lambda: None

    def current() -> dict:
        return checkpoint(model, optimizer, stream, identity, step,
            elapsed + time.perf_counter()-started, pending_log=pending, opening=opening,
            diagnostics_done=done)

    def validate() -> dict:
        check()
        with observational(model):
            result = score(model, BatchStream(dev_data, 0, 1, shuffle=False),
                           ledger=guard, phase='train')
        return {**result, 'execution': 'eager', 'micro_batch': 1, 'head_precision': 'fp32'}

    def save() -> None:
        if shutil.disk_usage(run_dir).free < identity['parameters'] * 16 + 8 * 2**30:
            raise RuntimeError('Insufficient checkpoint space plus 8GiB reserve')
        save_checkpoint(run_dir / f'step-{step:08d}.pt', current())
        for obsolete in sorted(run_dir.glob('step-*.pt'))[:-2]:
            obsolete.unlink(); obsolete.with_suffix('.sha256.json').unlink()

    fractions = {0, math.ceil(.1 * train.steps), math.ceil(.5 * train.steps), train.steps}
    def diagnose() -> None:
        if step not in fractions or step in done: return
        value = measure(model, dev_data, windows=diagnostic_windows, check=check)
        path = run_dir / f'analysis-{step}.json'
        if path.exists():
            # Only possible after interruption before a committed save; preserve previous evidence.
            path.rename(run_dir / f'abandoned-{time.time_ns()}-{path.name}')
        write_json(path, {**value, 'step': step, 'identity_sha256': identity['sha256']}, exclusive=True)
        done.append(step)

    try:
        if step == 0:
            if backend_check:
                x, y, _ = stream._read(0)
                write_json(run_dir / 'backend.json', backend_check(model, x.token_ids.to(device),
                            y.token_ids.to(device)), exclusive=True)
            if not (run_dir / 'initial-dev.json').exists():
                write_json(run_dir / 'initial-dev.json', validate(), exclusive=True)
            diagnose()
            if not (run_dir / 'step-00000000.pt').exists(): save()
        window_start = time.perf_counter()
        for x, y, _ in device_batches(stream, device):
            check(); safe = False
            row = train_step(model, optimizer, x, y, train, step)
            step += 1; stream.consumed = step; safe = True
            if step <= 2: observe_opening(model, opening, step)
            if step == 2 and not opening_report(opening, step)['passed']:
                raise RuntimeError('AT1 output/LoRA branch failed two-step opening')
            if is_cuda and (torch.cuda.max_memory_allocated() >= 28 * 2**30 or
                            torch.cuda.max_memory_reserved() >= 30 * 2**30):
                raise RuntimeError('Qualified memory ceiling exceeded')
            pending.append(row)
            if step % 50 == 0 or step == train.steps:
                append_json(run_dir / 'train.jsonl', {'step': step, 'tokens': step*train.batch*train.context,
                    **{k: sum(r[k] for r in pending)/len(pending) for k in row},
                    'ce_each_step': [r['ce'] for r in pending], 'window_steps': len(pending),
                    'seconds_including_overhead': time.perf_counter()-window_start,
                    'lr': train.learning_rate(step-1)})
                pending = []; window_start = time.perf_counter()
                write_json(status_path, {'status': 'running', 'step': step, 'at': utc()})
            diagnose()
            if step % 1000 == 0:
                append_json(run_dir / 'dev.jsonl', {'step': step, **validate()})
                save()
            if fixture_interrupt_after == step: raise KeyboardInterrupt('CPU recovery fixture')
            if step == train.steps: break
        if step != train.steps: raise RuntimeError('Data exhausted before planned final')
        final_dev = validate(); finite_tree(model.state_dict()); finite_tree(optimizer.state_dict())
        branches = opening_report(opening, step)
        if not branches['passed']: raise RuntimeError('Branch opening not complete')
        sha = save_checkpoint(run_dir / 'final.pt', current())
        write_json(run_dir / 'branch-opening.json', branches, exclusive=True)
        result = {'status': 'complete', 'identity_sha256': identity['sha256'],
                  'family': identity['intervention']['family'], 'mode': identity['intervention']['mode'],
                  'seed': train.seed, 'steps': step, 'tokens': train.actual_tokens,
                  'final_dev': final_dev, 'final_sha256': sha, 'parameters': identity['parameters'],
                  'nonfinite_events': 0, 'elapsed_seconds': elapsed+time.perf_counter()-started,
                  'peak_allocated_bytes': torch.cuda.max_memory_allocated() if is_cuda else None,
                  'peak_reserved_bytes': torch.cuda.max_memory_reserved() if is_cuda else None,
                  'diagnostics_done': done, 'complete_model_optimizer_rng_cursor': True}
        write_json(run_dir / 'result.json', result, exclusive=True); write_json(status_path, result)
        return result
    except BaseException as exc:
        if safe:
            save_checkpoint(run_dir / f'interrupted-{time.time_ns()}.pt', current())
        event = {'status': 'incomplete', 'step': step, 'at': utc(), 'error': f'{type(exc).__name__}: {exc}',
                 'hard_failure': not isinstance(exc, (KeyboardInterrupt, ConnectionError)),
                 'safe_batch_boundary': safe, 'nonfinite_events': int(isinstance(exc, FloatingPointError))}
        write_json(status_path, event); append_json(run_dir / 'events.jsonl', event)
        raise


def read_step(line: str) -> int:
    import json
    return json.loads(line)['step']
