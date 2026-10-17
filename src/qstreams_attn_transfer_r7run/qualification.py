"""Bounded measurements after separate resource approval; never starts formal runs."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import shutil
import sys
import time
import os
import torch
from qstreams_attn_transfer.config import STEPS, TARGETS
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig
from qstreams_v2_32.data import BatchStream
from qstreams_v2_32.training import configure_numerics, optimizer_for, train_step, score
from qstreams_v2_32.backend import backend_receipt
from qstreams_v2_32.audits import require_gpu
from .data import validate_binding, dataset
from .catalog import core_variant
from .identity import make_identity, source_manifest, file_sha, digest
from .state import build_model, checkpoint, restore, finite_tree
from .diagnostics import measure, opening_snapshot, observe_opening, opening_report, observational
from .numerical import audit, inference_backend_receipt, verify_backend
from .plan import qualification_plan, common_runtime, storage_estimate, LIMITS
from .resources import ResourceGuard
from .storage import read_json, write_json, save_checkpoint, load_checkpoint, writer, utc


def memory_check():
    if torch.cuda.is_initialized() and (torch.cuda.max_memory_allocated() >= LIMITS['allocated_bytes'] or
                                      torch.cuda.max_memory_reserved() >= LIMITS['reserved_bytes']):
        raise torch.cuda.OutOfMemoryError('Declared R7 whole-worker memory cap')


def _guard(root, authorization, authorization_sha):
    from .resources import verify_acceptance
    plan=qualification_plan(); auth=read_json(authorization)
    guard=ResourceGuard(root,authorization,authorization_sha,source=source_manifest()['sha256'],
                        plan_sha=plan['sha256'],phase='qualification')
    if not auth.get('prior_writer_locks'):
        raise RuntimeError('Prior writer-lock inventory required')
    if any(Path(p).exists() for p in auth['prior_writer_locks']):
        raise RuntimeError('Prior writer still present; no concurrent GPU execution')
    shared=guard.global_root/'writer.lock'
    if shared.exists():
        owner=read_json(shared)
        if owner.get('pid') not in (os.getpid(),os.getppid()) or owner.get('phase')!='r7-qualification':
            raise RuntimeError('Another shared GPU writer exists')
    return guard


def run_candidate(root: Path, authorization: Path, authorization_sha: str,
                  binding_path: Path, job_index: int) -> dict:
    plan = qualification_plan()
    if not 0 <= job_index < 6: raise ValueError('Invalid candidate index')
    guard = _guard(root, authorization, authorization_sha)
    auth = read_json(authorization)
    if file_sha(binding_path) != auth.get('data_binding_sha256'):
        raise RuntimeError('Qualification data binding differs from approval')
    binding = validate_binding(binding_path)
    job = plan['jobs'][job_index]; folder = root/'qualification'/job['job_key']
    folder.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    def check(*_args, **_kwargs):
        guard.check()
        memory_check()
        if time.perf_counter()-started >= plan['per_job_wall_limit_seconds']:
            raise RuntimeError('Candidate time limit reached')
    try:
        env = require_gpu()  # Authorization and input checks precede CUDA use.
        configure_numerics(1001, 'cuda')
        identity = make_identity(job['family'], job['mode'], ModelConfig(layers=16),
            TrainConfig(variant=core_variant(job['family']), seed=1001, lr=.001, nominal_tokens=TARGETS),
            RuntimeConfig(micro_batch=job['micro_batch']), source=source_manifest()['sha256'],
            data=binding, environment=env, phase='qualification', authorization=authorization_sha)
        write_json(folder/'identity.json', identity, exclusive=True)
        model = build_model(identity, 'cuda'); train = TrainConfig(**identity['train'])
        optimizer = optimizer_for(model, train, fused=True)
        stream = BatchStream(dataset(binding, 'train', TARGETS), 1001, 32, pin_memory=True)
        dev = dataset(binding, 'dev', 1048576)
        opening = opening_snapshot(model); seconds = []; step = 0
        torch.cuda.reset_peak_memory_stats()
        for block in range(4):
            count = 10 if block == 0 else 30
            torch.cuda.synchronize(); begin = time.perf_counter()
            for _ in range(count):
                check(); x, y, _ = stream._read(step)
                train_step(model, optimizer, x.token_ids.cuda(), y.token_ids.cuda(), train, step)
                step += 1; stream.consumed = step
                if step <= 2: observe_opening(model, opening, step)
                if torch.cuda.max_memory_allocated() >= LIMITS['allocated_bytes'] or torch.cuda.max_memory_reserved() >= LIMITS['reserved_bytes']:
                    raise torch.cuda.OutOfMemoryError('Declared AT1 memory cap')
            torch.cuda.synchronize()
            if block: seconds.append((time.perf_counter()-begin)/count)
        memory = {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
        branches = opening_report(opening, step)
        if not branches['passed']: raise RuntimeError('Branch did not open after B update')
        write_json(folder/'branch-opening.json', branches, exclusive=True)
        # An actual full-state save/reload and next update, not just tensor shape inspection.
        check(); begin = time.perf_counter()
        finite_tree(model.state_dict()); finite_tree(optimizer.state_dict())
        sha = save_checkpoint(folder/'checkpoint.pt', checkpoint(model, optimizer, stream, identity, step,
                                      time.perf_counter()-started, opening=opening))
        save_seconds = time.perf_counter()-begin
        x, y, _ = stream._read(step); x, y = x.token_ids.cuda(), y.token_ids.cuda()
        train_step(model, optimizer, x, y, train, step)
        uninterrupted = {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}
        opt_uninterrupted = optimizer.state_dict()
        # CPU snapshots avoid retaining a second live GPU training model/optimizer.
        opt_uninterrupted = {k: v for k, v in opt_uninterrupted.items()}
        expected_moments = {i: {k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
                               for k, v in row.items()} for i, row in opt_uninterrupted['state'].items()}
        del opt_uninterrupted
        restore(load_checkpoint(folder/'checkpoint.pt'), model, optimizer, stream, identity)
        train_step(model, optimizer, x, y, train, step)
        if any(not torch.equal(uninterrupted[n], p.cpu()) for n, p in model.state_dict().items()):
            raise RuntimeError('GPU checkpoint recovery changed the next update')
        for i, row in optimizer.state_dict()['state'].items():
            if any(not torch.equal(expected_moments[i][k], v.cpu()) for k, v in row.items()):
                raise RuntimeError('GPU checkpoint recovery changed AdamW state')
        del uninterrupted, expected_moments, x, y
        step += 1; stream.consumed = step
        # Bind the actual final audit state independently of the profiling checkpoint.
        x, y, _ = stream._read(0); x, y = x.token_ids.cuda(), y.token_ids.cuda()
        check(); audit_started = time.perf_counter()
        backends = backend_receipt(model, x[:job['micro_batch']], y[:job['micro_batch']])
        if not backends['deterministic'] or backends['compiled']:
            raise RuntimeError('Unexpected actual backend policy')
        inference_backends = inference_backend_receipt(model, x[:1])
        backends = {'training': backends, 'inference': inference_backends}
        verify_backend(backends)
        write_json(folder/'backend.json', backends, exclusive=True)
        numeric = audit(model, (x, y), dev, check=check)
        audit_seconds = time.perf_counter()-audit_started
        write_json(folder/'numerical.json', numeric, exclusive=True)
        check()
        with observational(model):
            prefix = score(model, BatchStream(dev, 0, 1, shuffle=False), ledger=guard, phase='qualification')
        diagnostic = measure(model, dev, check=check)
        check()
        write_json(folder/'diagnostics.json', diagnostic, exclusive=True)
        result = {**job, 'status': 'passed' if numeric['passed'] else 'finite_numerical_failure',
            'identity_sha256': identity['sha256'], 'source': identity['source'], 'plan_sha256': plan['sha256'],
            'authorization_sha256': authorization_sha, 'started': started, 'ended_at': utc(),
            'elapsed_seconds': time.perf_counter()-started, 'seconds_per_step_repeats': seconds,
            'dev_prefix_seconds': prefix['seconds'], 'checkpoint_seconds': save_seconds,
            'diagnostic_seconds': diagnostic['seconds'], 'audit_seconds': audit_seconds,
            'final_bytes': (folder/'checkpoint.pt').stat().st_size, 'checkpoint_sha256': sha,
            'resume_next_update_exact': True, 'branch_opening_passed': True, 'backend': backends,
            'training_peak': memory, 'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
        write_json(folder/'result.json', result, exclusive=True)
        return result
    except torch.cuda.OutOfMemoryError as exc:
        result = {**job, 'status': 'oom', 'error': str(exc), 'at': utc()}
        write_json(folder/'result.json', result, exclusive=True); return result
    except BaseException as exc:
        write_json(folder/'hard-failure.json', {'error': f'{type(exc).__name__}: {exc}', 'at': utc()}, exclusive=True)
        raise


def full_dev_cost(root: Path, authorization: Path, authorization_sha: str,
                  binding_path: Path, job_index: int) -> dict:
    guard = _guard(root, authorization, authorization_sha)
    auth = read_json(authorization)
    if file_sha(binding_path) != auth.get('data_binding_sha256'):
        raise RuntimeError('Changed full-dev cost binding')
    binding = validate_binding(binding_path)
    plan = qualification_plan()
    if not 0 <= job_index < 6: raise ValueError('Invalid full-dev job index')
    job = plan['jobs'][job_index]
    summary = read_json(root/'qualification-summary.json')
    if job['micro_batch'] != summary['micro_batch']:
        raise RuntimeError('Only the selected common candidate receives full-dev timing')
    folder = root/'qualification'/job['job_key']
    if (folder/'full-dev-cost.json').exists(): raise FileExistsError('Full-dev cost already measured')
    row = read_json(folder/'result.json'); identity = read_json(folder/'identity.json')
    if row['status'] != 'passed' or identity['source'] != source_manifest()['sha256']:
        raise RuntimeError('Unqualified or changed-source full-dev timing')
    require_gpu(); configure_numerics(1001, 'cuda')
    torch.cuda.reset_peak_memory_stats()
    model = build_model(identity, 'cuda')
    if file_sha(folder/'checkpoint.pt') != row['checkpoint_sha256']:
        raise RuntimeError('Timing checkpoint differs from candidate receipt')
    state = load_checkpoint(folder/'checkpoint.pt')
    if state['identity'] != identity: raise RuntimeError('Qualification checkpoint identity changed')
    model.load_state_dict(state['model'], strict=True)
    with observational(model):
        value = score(model, BatchStream(dataset(binding, 'dev', 8388608), 0, 1, shuffle=False),
                      ledger=guard, phase='qualification')
    guard.check(); memory_check()
    if value['tokens'] != 8388608: raise RuntimeError('Full dev cost did not cover the fixed8M prefix')
    result = {'seconds': value['seconds'], 'tokens': value['tokens'],
              'purpose': 'qualification timing only, not a final-trained-model result',
              'identity_sha256': identity['sha256'], 'at': utc()}
    write_json(folder/'full-dev-cost.json', result, exclusive=True)
    return result


def _run_suite(root: Path, authorization: Path, authorization_sha: str, binding: Path) -> dict:
    """One parent and at most one worker. The parent enforces the wall limit too."""
    guard = _guard(root, authorization, authorization_sha); plan = qualification_plan()
    if shutil.disk_usage(root).free < storage_estimate()['qualification_required_bytes']:
        raise RuntimeError('Insufficient room for all6 qualification checkpoints and reserve')
    if (root/'qualification-summary.json').exists():
        raise FileExistsError('Qualification already completed; no rerun')
    with writer(root, 'qualification'):
        rows = []
        for i, job in enumerate(plan['jobs']):
            guard.check()
            write_json(root/'queue.json',{'stage':'candidate','index':i,'completed':len(rows),'job':job,'at':utc(),'parent_pid':os.getpid()})
            folder = root/'qualification'/job['job_key']
            if folder.exists():
                raise FileExistsError('Existing candidate requires explicit infrastructure recovery review')
            command = [sys.executable, '-B', '-m', 'qstreams_attn_transfer_r7run', '_candidate',
                '--root', str(root), '--authorization', str(authorization), '--authorization-sha', authorization_sha,
                '--binding', str(binding), '--job-index', str(i)]
            try:
                completed = subprocess.run(command, timeout=min(plan['per_job_wall_limit_seconds'], guard.remaining_seconds()),
                                           capture_output=True, text=True, encoding='utf-8', errors='replace')
            except subprocess.TimeoutExpired as exc:
                write_json(root/'qualification-stop.json', {'reason': 'watchdog_timeout', 'job': job, 'at': utc()}, exclusive=True)
                raise RuntimeError('Qualification watchdog stopped worker; no retry') from exc
            (root/f'candidate-{i:02d}.log').write_text(completed.stdout+completed.stderr, encoding='utf-8')
            if completed.returncode:
                raise RuntimeError(f'Qualification worker hard failure {job["job_key"]}')
            rows.append(read_json(folder/'result.json'))
        selected = common_runtime(rows)
        result = {'status': 'common_candidate_selected_full_dev_cost_pending',
                  'micro_batch': selected, 'receipts': rows, 'plan_sha256': plan['sha256'],
                  'source': source_manifest()['sha256'], 'at': utc(),
                  'production_launch_authorized': False}
        write_json(root/'qualification-summary.json', result, exclusive=True)
        # Full 8M-dev timing is measured once for each selected condition, not extrapolated from 1M.
        for i, job in enumerate(plan['jobs']):
            if job['micro_batch'] != selected: continue
            guard.check()
            write_json(root/'queue.json',{'stage':'full-dev-cost','index':i,'completed':i,'job':job,'at':utc(),'parent_pid':os.getpid()})
            command = [sys.executable, '-B', '-m', 'qstreams_attn_transfer_r7run', '_full-dev',
                '--root', str(root), '--authorization', str(authorization), '--authorization-sha', authorization_sha,
                '--binding', str(binding), '--job-index', str(i)]
            try:
                completed = subprocess.run(command, timeout=min(plan['full_dev_wall_limit_seconds'], guard.remaining_seconds()),
                    capture_output=True, text=True, encoding='utf-8', errors='replace')
            except subprocess.TimeoutExpired as exc:
                write_json(root/'qualification-stop.json', {'reason': 'full_dev_watchdog_timeout', 'job': job, 'at': utc()}, exclusive=True)
                raise RuntimeError('Full-dev cost watchdog stopped worker') from exc
            (root/f'full-dev-cost-{i:02d}.log').write_text(completed.stdout+completed.stderr, encoding='utf-8')
            if completed.returncode: raise RuntimeError('Full-dev cost worker failed')
            timing = read_json(root/'qualification'/job['job_key']/'full-dev-cost.json')
            rows[i] = {**rows[i], 'full_dev_seconds': timing['seconds']}
        final = {**result, 'status': 'qualification_and_measured_cost_inputs_complete', 'receipts': rows,
                 'qualification_elapsed_hours': (time.time()-guard.start.timestamp())/3600, 'at': utc()}
        write_json(root/'qualification-cost-inputs.json', final, exclusive=True)
        write_json(root/'queue.json',{'stage':'complete','at':utc(),'candidates':6,'costs':6,'parent_pid':os.getpid()})
        return final


def run_suite(root, authorization, authorization_sha, binding):
    guard=_guard(root,authorization,authorization_sha)
    with writer(guard.global_root,'r7-qualification'):
        try:
            return _run_suite(root,authorization,authorization_sha,binding)
        except BaseException as exc:
            write_json(root/'controller-stop.json',{'at':utc(),'pid':os.getpid(),
                'error':type(exc).__name__+': '+str(exc),'automatic_retry':False},exclusive=True)
            raise
