"""Accepted metadata, new random CPU models, synthetic text: no old weights/tokens."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import copy
import math
import random
import sqlite3
import sys
import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from qstreams_test_v1 import common, data, evaluation, loader, statistics as stats
from qstreams_v2_32.data import BatchStream, Document
from qstreams_v2_32.training import rng_state, score

PREP = Path('D:/project/codex/i_love_encoder_artifacts/qstreams-attn-transfer/test-t1-preparation-20261013')
PLAN = common.read(PREP / 'plan.json')
IDS = common.read(PREP / 'accepted-identities.json')
ROWS = PLAN['models']
REPRESENTATIVES = [r for r in ROWS if r['seed'] == 1001]
torch.set_num_threads(2)

def state_header(row):
    return {'format': loader.FORMATS[row['batch']], 'identity': copy.deepcopy(IDS[row['run']]),
            'next_step': 9155, 'safe_batch_boundary': True, 'model': {}}

@pytest.mark.parametrize('row', ROWS, ids=lambda r: r['run'])
def test_every_accepted_header_and_execution_contract(row):
    identity, _ = loader.validate_header(state_header(row), row)
    assert identity['sha256'] == row['checkpoint']['identity_sha256']
    assert identity['parameters'] == row['parameters']
    assert len(row['reference_dev_0_7']) == 8

@pytest.mark.parametrize('row', REPRESENTATIVES, ids=lambda r: r['run'])
def test_every_structure_strict_cpu_load_and_noop_forward(row):
    state = state_header(row)
    build, _ = loader.builder(row['batch'])
    with torch.random.fork_rng(devices=[]):
        native = build(state['identity'], 'cpu').eval().requires_grad_(False)
        state['model'] = native.state_dict()
        before = rng_state()
        loaded = loader.from_state(state, row)
        assert evaluation.tree_equal(before, rng_state())
        assert type(native) is type(loaded)
        assert sum(p.numel() for p in loaded.parameters()) == row['parameters']
        assert native.state_dict().keys() == loaded.state_dict().keys()
        assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in native.state_dict().items())
        assert not loaded.runtime.compiled and loaded.runtime.prefetch == 0 and loaded.runtime.micro_batch == 1
        native.runtime = loaded.runtime
        x = torch.tensor([[11, 22, 33, 44]], dtype=torch.long)
        with torch.no_grad():
            a, b = native(x).hidden, loaded(x).hidden
        assert torch.equal(a, b)
        assert not any(p.requires_grad or p.grad is not None for p in loaded.parameters())

@pytest.mark.parametrize('batch', ['original99', 'supplement45', 'r7_18'])
@pytest.mark.parametrize('fault', ['format', 'step', 'unsafe', 'identity', 'mode', 'seed', 'parameters'])
def test_mismatched_final_rejected_before_tensor_read(batch, fault):
    row = copy.deepcopy(next(x for x in ROWS if x['batch'] == batch))
    state = state_header(row)
    if fault == 'format': state['format'] = 'old-or-other-checkpoint'
    if fault == 'step': state['next_step'] = 9154
    if fault == 'unsafe': state['safe_batch_boundary'] = False
    if fault == 'identity': row['checkpoint']['identity_sha256'] = 'wrong'
    if fault == 'mode': row['mode'] = 'wrong'
    if fault == 'seed': row['seed'] = 42
    if fault == 'parameters': row['parameters'] += 1
    with pytest.raises(RuntimeError):
        loader.from_state(state, row)

def test_no_gpu_without_new_authorization():
    row = ROWS[0]
    with pytest.raises(PermissionError):
        loader.from_state(state_header(row), row, device='cuda')

@pytest.mark.parametrize('row', REPRESENTATIVES, ids=lambda r: r['run'])
def test_allocator_isolation(row):
    contaminated = {k: 'wrong' for k in loader.ALLOCATOR_KEYS} | {'KEEP': 'yes'}
    env = loader.worker_environment(row, contaminated)
    assert {k: env[k] for k in loader.ALLOCATOR_KEYS if k in env} == loader.allocator(row)
    assert env['KEEP'] == 'yes'
    assert bool(loader.allocator(row)) == (row['family'] == 'ATTNRES_FULL')

def synthetic_index(path, table, texts):
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE ' + table + '(hash TEXT PRIMARY KEY)')
    db.executemany('INSERT INTO ' + table + ' VALUES(?)', [(data.normalized_hash(x),) for x in texts])
    db.commit(); db.close()
    return {'path': str(path), 'sha256': common.sha(path), 'table': table}

def test_union_history_holdout_normalization_duplicate_and_quota(tmp_path):
    a = synthetic_index(tmp_path / 'history.sqlite', 'excluded', ['already seen'])
    b = synthetic_index(tmp_path / 'holdout.sqlite', 'docs', ['old holdout'])
    ex = tmp_path / 'excluded.sqlite'
    evidence = data.exclusion_index(ex, [a, b])
    assert evidence['documents'] == 2
    texts = [' already\r\nseen ', 'old\tholdout', 'fresh one', 'fresh\none', 'fresh two', 'fresh three']
    docs = [Document(text, 'fixture', i) for i, text in enumerate(texts)]
    out = tmp_path / 'new'
    m = data.build_test(out, docs, lambda s: [10, 20, 30], ex, provenance={'fixture': True}, targets=10)
    assert m['excluded'] == 2 and m['duplicates'] == 1
    assert m['splits']['test']['tokens'] == 11
    tokens = np.fromfile(out / 'test/tokens-00000.bin', dtype='<u2')
    assert tokens.tolist() == [10,20,30,2,10,20,30,2,10,20,30]
    assert data.audit_test(out, ex, targets=10)['overlapping_documents'] == 0
    with pytest.raises(FileExistsError):
        data.build_test(out, [], lambda _: [], ex, provenance={})
    with pytest.raises(PermissionError):
        data.TestDataset(out, m['sha256'], {'status': 'passed', 'qualified_models': 161})
    with (out / 'test/tokens-00000.bin').open('r+b') as f: f.write(b'xx')
    with pytest.raises(RuntimeError): data.audit_test(out, ex, targets=10)

def test_insufficient_unused_documents_retained(tmp_path):
    row = synthetic_index(tmp_path / 'history.sqlite', 'docs', ['seen'])
    ex = tmp_path / 'excluded.sqlite'; data.exclusion_index(ex, [row])
    with pytest.raises(RuntimeError, match='Insufficient unused'):
        data.build_test(tmp_path / 'failed', [Document('seen','fixture',0)], lambda _: [1], ex,
                        provenance={'fixture': True}, targets=10)
    assert (tmp_path / 'failed/PREPARING.json').exists()
    assert not (tmp_path / 'failed/manifest.json').exists()

def test_source_order_is_fixed_permutation():
    names = list(PLAN['data']['source_files'])
    assert data.source_order(names) == data.source_order(list(reversed(names))) == PLAN['data']['shard_order']
    assert len(set(names)) == 14

@pytest.mark.parametrize('fault', ['nonfinite', 'over_tolerance', 'repeat', 'causal', 'state', 'rng', 'backend'])
def test_failed_qualification_is_not_waived(fault):
    row = ROWS[0]
    score = {'tokens':8192,'window_ids':list(range(8)),'sample_ce':list(row['reference_dev_0_7'])}
    kw = dict(repeat=True,causal=True,state_unchanged=True,rng_unchanged=True,backend=True)
    if fault == 'nonfinite': score['sample_ce'][0] = float('nan')
    elif fault == 'over_tolerance': score['sample_ce'][0] += 2e-7
    else: kw[{'state':'state_unchanged','rng':'rng_unchanged'}.get(fault,fault)] = False
    assert evaluation.qualification_decision(row,score,**kw)['status'] == 'failed'

def test_admission_requires_every_model_and_correct_binding():
    q = {r['run']:{'status':'passed','gates':{'all':True},'plan_sha256':PLAN['sha256'],
                    'checkpoint_sha256':r['checkpoint']['sha256']} for r in ROWS}
    data_review = {'status':'passed','manifest_sha256':'fixture'}
    assert evaluation.make_admission(PLAN,q,data_review)['qualified_models'] == 162
    q.pop(ROWS[-1]['run'])
    with pytest.raises(PermissionError): evaluation.make_admission(PLAN,q,data_review)

def test_budget_no_previous_clock_or_silent_extension():
    auth = {'approved':True,'human_instruction':'synthetic explicit approval','plan_sha256':PLAN['sha256'],
            'scope':common.VERSION,'cap_hours':36,'execution_source_sha256':common.execution_source_digest()}
    now = datetime(2030,1,1,tzinfo=timezone.utc)
    clock = {'authorization_sha256':common.digest(auth),'plan_sha256':PLAN['sha256'],
             'start':now.isoformat(),'exclusions_hours':0,'prior_budget_transfer_hours':0}
    guard = common.ResourceGuard(PLAN,auth,clock)
    assert guard.check(now=now+timedelta(hours=35))['remaining_hours'] == 1
    with pytest.raises(TimeoutError): guard.check(now=now+timedelta(hours=36))
    with pytest.raises(TimeoutError): guard.check(now=now+timedelta(hours=35),reserve_hours=2)
    with pytest.raises(PermissionError): common.ResourceGuard(PLAN,{**auth,'cap_hours':37},clock)
    with pytest.raises(PermissionError): common.ResourceGuard(PLAN,{**auth,'execution_source_sha256':'changed'},clock)
    with pytest.raises(PermissionError): common.ResourceGuard(PLAN,auth,{**clock,'prior_budget_transfer_hours':1})

def test_saved_statistics_all_seeds_contrasts_and_window_order():
    scores = {}
    for i,r in enumerate(ROWS):
        ce = 3 + i / 1000
        scores[r['run']] = {'tokens':common.TARGETS,'window_ids':list(range(8192)),
                            'sample_ce':[ce]*8192,'ce':ce,'ppl':math.exp(ce),
                            'checkpoint_sha256':r['checkpoint']['sha256'],'plan_sha256':PLAN['sha256']}
    result = stats.summarize(PLAN,scores)
    assert len(result['cells']) == 54 and len(result['contrasts']) == 279
    for row in result['contrasts'].values():
        v = list(row['by_seed'].values()); mean = sum(v)/3
        assert abs(row['mean']-mean) < 1e-12
        assert abs(row['sample_sd']-math.sqrt(sum((x-mean)**2 for x in v)/2)) < 1e-12
    scores[ROWS[0]['run']]['window_ids'][0] = 1
    with pytest.raises(ValueError): stats.summarize(PLAN,scores)

def test_score_wrapper_reuses_original_token_ce_and_float64_reduction():
    row = ROWS[0]
    build,_ = loader.builder(row['batch'])
    with torch.random.fork_rng(devices=[]):
        native = build(IDS[row['run']],'cpu').eval().requires_grad_(False)
        from dataclasses import replace
        native.runtime = replace(native.runtime,micro_batch=1,compiled=False,prefetch=0)
        class Toy:
            split='dev'
            def __len__(self): return 2
            def window(self,i):
                x=np.arange(i*4+1,i*4+6,dtype=np.int64)
                return x[:-1],x[1:]
        before=evaluation.state_digest(native); rng=rng_state()
        a=evaluation.full_sequence_score(native,Toy(),1001)
        b=score(native,BatchStream(Toy(),1001,1,shuffle=False,prefetch=0),collect=True)
        assert a['ce']==b['ce'] and a['sample_ce']==b['sample_ce'].tolist()
        assert before==evaluation.state_digest(native) and evaluation.tree_equal(rng,rng_state())
