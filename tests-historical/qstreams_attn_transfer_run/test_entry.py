import copy
import random
from pathlib import Path
import numpy as np
import pytest
import torch
from qstreams_attn_transfer.config import FAMILIES, MODES
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig
from qstreams_v2_32.data import BatchStream
from qstreams_v2_32.training import optimizer_for, train_step, rng_state
from qstreams_attn_transfer_run.identity import make_identity, validate_identity, intervention, digest
from qstreams_attn_transfer_run.state import build_model, checkpoint, restore
from qstreams_attn_transfer_run.diagnostics import measure, opening_snapshot, observe_opening, opening_report
from qstreams_attn_transfer_run.training import run_training
from qstreams_attn_transfer_run.storage import load_checkpoint, save_checkpoint
from qstreams_attn_transfer_run.plan import qualification_plan, common_runtime, complete_quote, storage_estimate


class Dataset:
    def __init__(self, split='train', windows=10, context=8):
        self.split, self.context, self.targets = split, context, windows*context
        self.tokens = np.random.default_rng(98).integers(0, 41, self.targets+1, dtype=np.uint16)
    def __len__(self): return self.targets // self.context
    def window(self, i):
        a = i*self.context
        return self.tokens[a:a+self.context], self.tokens[a+1:a+self.context+1]


def identity(family='HC', mode='base', micro=2):
    return make_identity(family, mode, ModelConfig.tiny(),
        TrainConfig(variant=family, seed=1001, lr=.001, nominal_tokens=80, batch=2, context=8),
        RuntimeConfig(precision='fp64', micro_batch=micro, output_chunk=7),
        source='fixture-source', data={'train_dev': 'synthetic-only'},
        environment={'device': 'cpu'}, phase='cpu_fixture', rank=4)


def equal_tree(a, b):
    if isinstance(a, torch.Tensor): assert torch.equal(a, b)
    elif isinstance(a, np.ndarray): np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a: equal_tree(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b): equal_tree(x, y)
    else: assert a == b


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('mode', MODES)
def test_actual_next_update_matches_after_full_restore(family, mode, tmp_path):
    ident = identity(family, mode); model = build_model(ident)
    config = TrainConfig(**ident['train']); opt = optimizer_for(model, config)
    stream = BatchStream(Dataset(), 1001, 2)
    opening = opening_snapshot(model)
    for step in range(2):
        x, y, _ = stream._read(step)
        train_step(model, opt, x, y, config, step); stream.consumed = step+1
        observe_opening(model, opening, step+1)
    assert opening_report(opening, 2)['passed']
    path = tmp_path/'state.pt'; save_checkpoint(path, checkpoint(model, opt, stream, ident, 2, 1.2, opening=opening))
    expected_rng = [random.random(), np.random.random(), torch.rand(7)]
    x, y, _ = stream._read(2); expected = train_step(model, opt, x, y, config, 2)
    restored = build_model(ident); opt2 = optimizer_for(restored, config); stream2 = BatchStream(Dataset(), 1001, 2)
    step, elapsed = restore(load_checkpoint(path), restored, opt2, stream2, ident)
    assert (step, elapsed, stream2.consumed) == (2, 1.2, 2)
    equal_tree(expected_rng, [random.random(), np.random.random(), torch.rand(7)])
    x, y, _ = stream2._read(step); actual = train_step(restored, opt2, x, y, config, step)
    equal_tree(expected, actual); equal_tree(model.state_dict(), restored.state_dict())
    equal_tree(opt.state_dict(), opt2.state_dict())


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('mode', MODES)
def test_diagnostics_preserve_rng_parameters_gradients_and_training_flag(family, mode):
    ident = identity(family, mode); model = build_model(ident)
    x, y, _ = BatchStream(Dataset(), 1001, 2)._read(0)
    model.train(); model.loss(x, y).loss.backward()
    params = copy.deepcopy(model.state_dict()); rng = rng_state()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    result = measure(model, Dataset('dev'), windows=2)
    assert result['family'] == family and result['mode'] == mode and len(result['windows']) == 2
    equal_tree(params, model.state_dict()); equal_tree(rng, rng_state())
    equal_tree(grads, {n: p.grad for n, p in model.named_parameters()}); assert model.training
    for layer in result['windows'][0]['layers']:
        maps = layer['output_maps']
        assert all(v['calls'] == 1 for v in maps.values())
        assert ('ffn_delta_1' in maps) == (mode in ('o_ffn_lora', 'qkv_ffn_lora', 'ffn_lora', 'qkv_ffn_only_lora'))
        assert ('attention_delta_1' in maps) == (mode in ('o_lora', 'qkv_lora', 'o_ffn_lora', 'qkv_ffn_lora'))


@pytest.mark.parametrize('mutation', ['mode', 'cursor', 'schedule', 'moment', 'rng', 'unsafe', 'nonfinite', 'names', 'dtype', 'lr'])
def test_invalid_checkpoint_rejected_before_any_restore(mutation):
    ident = identity(mode='qkv_ffn_only_lora'); model = build_model(ident)
    conf = TrainConfig(**ident['train']); opt = optimizer_for(model, conf); stream = BatchStream(Dataset(), 1001, 2)
    x, y, _ = stream._read(0); train_step(model, opt, x, y, conf, 0); stream.consumed = 1
    state = copy.deepcopy(checkpoint(model, opt, stream, ident, 1, .5))
    if mutation == 'mode': state['identity'] = identity(mode='ffn_lora')
    elif mutation == 'cursor': state['data']['consumed_batches'] = 0
    elif mutation == 'schedule': state['scheduler']['next_lr'] *= 2
    elif mutation == 'moment': state['optimizer']['state'].pop(0)
    elif mutation == 'rng': state['rng'].pop('numpy')
    elif mutation == 'unsafe': state['safe_batch_boundary'] = False
    elif mutation == 'nonfinite': next(iter(state['model'].values())).flatten()[0] = float('nan')
    elif mutation == 'names': state['optimizer_names'][0].reverse()
    elif mutation == 'dtype': state['model']['embedding.weight'] = state['model']['embedding.weight'].float()
    elif mutation == 'lr': state['optimizer']['param_groups'][0]['lr'] *= 2
    before = copy.deepcopy(model.state_dict()); before_rng = rng_state()
    with pytest.raises((RuntimeError, FloatingPointError, KeyError)): restore(state, model, opt, stream, ident)
    equal_tree(before, model.state_dict()); equal_tree(before_rng, rng_state()); assert stream.consumed == 1


@pytest.mark.parametrize('family', FAMILIES)
def test_real_loop_interruption_restore_and_final_state(family, tmp_path):
    ident = identity(family, 'qkv_ffn_lora')
    continuous = tmp_path/'continuous'; resumed = tmp_path/'resumed'
    run_training(continuous, ident, Dataset(), Dataset('dev'), diagnostic_windows=2)
    with pytest.raises(KeyboardInterrupt):
        run_training(resumed, ident, Dataset(), Dataset('dev'), diagnostic_windows=2, fixture_interrupt_after=2)
    result = run_training(resumed, ident, Dataset(), Dataset('dev'), diagnostic_windows=2, resume=True)
    a, b = load_checkpoint(continuous/'final.pt'), load_checkpoint(resumed/'final.pt')
    for key in ('model', 'optimizer', 'rng', 'data', 'scheduler', 'opening', 'diagnostics_done'):
        equal_tree(a[key], b[key])
    assert result['tokens'] == 80 and result['steps'] == 5
    assert not (resumed/'writer.lock').exists()
    with pytest.raises(FileExistsError): run_training(resumed, ident, Dataset(), Dataset('dev'), resume=True)


def test_all_interventions_unique_same_shape_modes_cannot_collide():
    rows = [identity(f, m) for f in FAMILIES for m in MODES]
    assert len({r['sha256'] for r in rows}) == 33
    for row in rows: validate_identity(row)
    assert intervention('HC', 'qkv_ffn_lora')['factorial_cell'] == dict(mqkv_read=1, attention_output_lora=1, ffn_down_lora=1)
    assert intervention('HC', 'qkv_ffn_only_lora')['attention_lora']['rank'] is None
    assert intervention('GR', 'merged')['factorial_cell'] is None


def mock_receipts():
    return [{**j, 'status': 'passed', 'seconds_per_step_repeats': [1, 1.1, 1.2] if j['micro_batch'] == 32 else [2, 2.1, 2.2],
        'dev_prefix_seconds': 10, 'full_dev_seconds': 80, 'checkpoint_seconds': 2,
        'diagnostic_seconds': 3, 'audit_seconds': 4, 'final_bytes': 1000}
        for j in qualification_plan()['jobs']]


def test_common_choice_requires_all33_and_both_candidate_attempts():
    receipts = mock_receipts(); assert common_runtime(receipts) == 32
    receipts[0]['status'] = 'finite_numerical_failure'; assert common_runtime(receipts) == 16
    receipts[33]['status'] = 'oom'
    with pytest.raises(RuntimeError): common_runtime(receipts)
    with pytest.raises(RuntimeError): common_runtime(receipts[1:])
    with pytest.raises(RuntimeError): common_runtime(receipts+[receipts[0]])


def test_quote_counts_every_run_and_all_overhead_not_legacy81():
    quote = complete_quote(mock_receipts(), 2, .001)
    each = 9155*1.2+11*10+11*2+4*3+4+80+1
    assert quote['total_hours_including_qualification'] == pytest.approx(2+1.25*99*each/3600+4)
    assert len(quote['rows']) == 99 and quote['targets'] == 29699112960
    assert quote['resource_authorized'] is False
    assert storage_estimate()['with_20percent_envelope_and_8GiB_reserve'] > 80*2**30


def test_gpu_cannot_be_launched_with_cpu_fixture_or_missing_guard(tmp_path):
    with pytest.raises(RuntimeError): build_model(identity(), 'cuda')
    with pytest.raises(RuntimeError): run_training(tmp_path, identity(), Dataset(), Dataset('dev'), device='cuda')
