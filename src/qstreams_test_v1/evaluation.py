"""Full-sequence T1 evaluation and small-dev reproduction; no backward or optimizer."""
import hashlib
import math
import time
import numpy as np
import torch
from qstreams_v2_32.data import BatchStream
from qstreams_v2_32.training import rng_state, score
from .common import TARGETS, digest, verify_plan

def tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(tree_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(tree_equal(x, y) for x, y in zip(a, b))
    return a == b

def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        h.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def memory_check():
    allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    if allocated > 28 * 2**30 or reserved > 30 * 2**30:
        raise MemoryError('T1 28/30 GiB resource limit exceeded')
    return {'peak_allocated_bytes': allocated, 'peak_reserved_bytes': reserved}

def full_sequence_score(model, dataset, seed, *, guard=None):
    if (model.training or any(p.requires_grad or p.grad is not None for p in model.parameters())
            or model.runtime.micro_batch != 1 or model.runtime.compiled or model.runtime.prefetch != 0):
        raise RuntimeError('T1 requires frozen eager batch1 with no gradients')
    stream = BatchStream(dataset, seed, 1, shuffle=False, prefetch=0)
    result = score(model, stream, ledger=guard, phase='test-t1', collect=True)
    result['sample_ce'] = result['sample_ce'].tolist()
    result['window_ids'] = result['window_ids'].tolist()
    if not all(math.isfinite(x) for x in result['sample_ce']):
        raise FloatingPointError('Nonfinite window CE')
    return result

def qualification_decision(entry, result, *, repeat, causal, state_unchanged, rng_unchanged, backend):
    saved = entry['reference_dev_0_7']
    if len(saved) != 8 or len(result['sample_ce']) != 8 or result['window_ids'] != list(range(8)) or result['tokens'] != 8192:
        raise RuntimeError('Qualification dev0-7 coverage changed')
    differences = [x - y for x, y in zip(result['sample_ce'], saved)]
    finite = all(math.isfinite(x) for x in differences)
    gates = {'saved_dev_reproduction': finite and max(map(abs, differences)) <= 1e-7,
             'repeat_bitwise': bool(repeat), 'causal_bitwise': bool(causal),
             'state_unchanged': bool(state_unchanged), 'rng_unchanged': bool(rng_unchanged),
             'actual_flash_forward': bool(backend)}
    return {'status': 'passed' if all(gates.values()) else 'failed', 'gates': gates,
            'saved_ce_differences': differences, 'reference_windows_sha256': entry['reference_windows_sha256']}

@torch.no_grad()
def qualify(model, dataset, entry, plan, guard):
    verify_plan(plan)
    guard.check('qualification')
    if len(dataset) != 8 or dataset.split != 'dev':
        raise RuntimeError('Qualification may access only the planned dev0-7 prefix')
    before, random_before = state_digest(model), rng_state()
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    result = full_sequence_score(model, dataset, entry['seed'], guard=guard)
    device = next(model.parameters()).device
    x = torch.tensor(dataset.window(0)[0], dtype=torch.long, device=device)[None]
    native = model(x).hidden
    repeated = model(x).hidden
    altered = x.clone()
    altered[:, 512:] = (altered[:, 512:] + 1) % model.config.vocab
    causal = torch.equal(native[:, :512], model(altered).hidden[:, :512])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                          torch.profiler.ProfilerActivity.CUDA]) as profile:
        model(x)
    operations = sorted({row.key for row in profile.key_averages()})
    memory = memory_check()
    decision = qualification_decision(entry, result, repeat=torch.equal(native, repeated), causal=causal,
                                      state_unchanged=before == state_digest(model),
                                      rng_unchanged=tree_equal(random_before, rng_state()),
                                      backend='aten::_scaled_dot_product_flash_attention' in operations)
    return {**decision, 'run': entry['run'], 'plan_sha256': plan['sha256'],
            'checkpoint_sha256': entry['checkpoint']['sha256'], 'seconds': time.perf_counter() - started,
            'score': result, 'operations': operations, **memory}

def make_admission(plan, qualifications, data_review):
    verify_plan(plan)
    if set(qualifications) != {x['run'] for x in plan['models']} or data_review.get('status') != 'passed':
        raise PermissionError('All162 qualification and data review must precede test')
    bindings = {}
    for entry in plan['models']:
        row = qualifications[entry['run']]
        if (row['status'] != 'passed' or not all(row['gates'].values())
                or row['plan_sha256'] != plan['sha256'] or row['checkpoint_sha256'] != entry['checkpoint']['sha256']):
            raise PermissionError('A failed, foreign or missing model blocks test admission')
        bindings[entry['run']] = digest(row)
    return {'status': 'passed', 'plan_sha256': plan['sha256'], 'qualified_models': 162,
            'test_manifest_sha256': data_review['manifest_sha256'],
            'data_review_sha256': digest(data_review), 'qualifications': bindings,
            'scope': 'T1 full-sequence scoring only; original training/cache numerical labels retained'}

def evaluate(model, dataset, entry, plan, admission, guard):
    verify_plan(plan)
    if admission.get('plan_sha256') != plan['sha256'] or entry['run'] not in admission.get('qualifications', {}):
        raise PermissionError('Entry is outside T1 admission')
    guard.check('test')
    if dataset.split != 'test-t1' or len(dataset) != TARGETS // 1024:
        raise RuntimeError('Test scope changed')
    before, random_before = state_digest(model), rng_state()
    torch.cuda.reset_peak_memory_stats()
    result = full_sequence_score(model, dataset, entry['seed'], guard=guard)
    memory = memory_check()
    if before != state_digest(model) or not tree_equal(random_before, rng_state()):
        raise RuntimeError('Scoring modified model state or RNG')
    return {**result, **memory, 'run': entry['run'], 'plan_sha256': plan['sha256'],
            'checkpoint_sha256': entry['checkpoint']['sha256'], 'admission_sha256': digest(admission),
            'test_manifest_sha256': admission['test_manifest_sha256'],
            'original_numeric_status': entry['original_numeric_status'],
            'original_scoring_admission': entry['original_scoring_admission']}
