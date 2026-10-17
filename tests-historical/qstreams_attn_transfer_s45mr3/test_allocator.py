import pytest
from qstreams_attn_transfer_s45mr3 import runtime as r

def test_only_full_attnres_gets_allocator_override():
    base={'PATH':'unchanged','OMP_NUM_THREADS':'4'}
    for index in range(15):
        value=r.environment_for(index,base)
        assert value['PATH']==base['PATH'] and value['OMP_NUM_THREADS']=='4'
        assert value.get(r.ENV_KEYS[0])==(r.CONFIG if index==7 else None)
        assert all(k not in value for k in r.ENV_KEYS[1:])
    assert base=={'PATH':'unchanged','OMP_NUM_THREADS':'4'}

@pytest.mark.parametrize('key',r.ENV_KEYS)
def test_parent_conflicting_overrides_rejected(key):
    with pytest.raises(RuntimeError):r.environment_for(7,{key:'unbound-setting'})

@pytest.mark.parametrize('index',[0,7,14])
def test_worker_exact_environment(monkeypatch,index):
    for key in r.ENV_KEYS:monkeypatch.delenv(key,raising=False)
    if index==7:monkeypatch.setenv(r.ENV_KEYS[0],r.CONFIG)
    r.require_environment(index)
    monkeypatch.setenv(r.ENV_KEYS[1],'backend:cudaMallocAsync')
    with pytest.raises(RuntimeError):r.require_environment(index)

def test_actual_native_expandable_settings_and_block_summary(monkeypatch):
    cuda=r.torch.cuda
    monkeypatch.setattr(cuda,'is_initialized',lambda:True)
    monkeypatch.setattr(cuda.memory,'get_allocator_backend',lambda:'native')
    snapshot={'allocator_settings':{'expandable_segments':True},'segments':[{'device':0,'is_expandable':True,
        'total_size':100,'allocated_size':30,'active_size':40,'blocks':[{'size':60,'state':'inactive'},
        {'size':30,'state':'active_allocated'},{'size':10,'state':'active_awaiting_free'}]}]}
    monkeypatch.setattr(cuda.memory,'_snapshot',lambda:snapshot)
    monkeypatch.setattr(cuda,'memory_stats',lambda:{'inactive_split_bytes.all.peak':10})
    for name in ('max_memory_allocated','max_memory_reserved','memory_allocated','memory_reserved'):
        monkeypatch.setattr(cuda,name,lambda:100)
    value=r.allocator_receipt()
    assert value['settings']['expandable_segments'] and value['backend']=='native'
    assert value['segments'][0]['block_bytes_by_state']=={'inactive':60,'active_allocated':30,'active_awaiting_free':10}
    snapshot['allocator_settings']['expandable_segments']=False
    with pytest.raises(RuntimeError,match='not observed'):r.allocator_receipt()
    assert r.allocator_receipt(require_expandable=False)['settings']['expandable_segments'] is False
