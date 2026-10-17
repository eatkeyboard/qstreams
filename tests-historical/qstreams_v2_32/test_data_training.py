import copy
from dataclasses import replace
from pathlib import Path
import random
import sqlite3
import numpy as np
import pytest
import torch

from qstreams_v2_32.artifacts import atomic_checkpoint, load_checkpoint, read_json
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig, scientific_identity, GROUPS, decay_parameter
from qstreams_v2_32.data import BatchStream, TokenDataset, TokenWriter, document_split, normalized_hash, verify_data
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.training import checkpoint_state, optimizer_for, restore_training, rng_state, train_step, run_training


def assert_nested(a,b):
    if isinstance(a,torch.Tensor):
        assert torch.equal(a,b)
    elif isinstance(a,np.ndarray):
        np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: assert_nested(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b): assert_nested(x,y)
    else:
        assert a==b


def test_data_integrity_splits_and_sealed_test(tiny_data):
    manifest=verify_data(tiny_data/"data")
    assert manifest["seed"]==20260913 and manifest["context"]==1024
    assert normalized_hash(" e\u0301\r\n x ")==normalized_hash("\u00e9 x")
    with sqlite3.connect(tiny_data/"data/documents.sqlite") as db:
        rows=db.execute("SELECT hash,split FROM docs").fetchall()
        assert len(rows)==len(set(k for k,_ in rows))
        assert all(document_split(k)==s for k,s in rows)
    with pytest.raises(PermissionError):
        TokenDataset(tiny_data/"data","test",128,context=8)
    path=tiny_data/"data/train/tokens-00000.bin"
    with path.open("r+b") as f:
        f.write(b"\xff\xff")
    with pytest.raises(RuntimeError,match="checksum"):
        verify_data(tiny_data/"data")


def test_cross_shard_right_shift(tmp_path):
    from qstreams_v2_32.artifacts import atomic_json
    writer=TokenWriter(tmp_path/"train",32,shard_tokens=5)
    writer.append(list(range(33)))
    atomic_json(tmp_path/"manifest.json",{"splits":{"train":writer.finish()}})
    ds=TokenDataset(tmp_path,"train",32,context=8)
    for i in range(4):
        x,y=ds.window(i)
        np.testing.assert_array_equal(x,np.arange(i*8,(i+1)*8))
        np.testing.assert_array_equal(y,np.arange(i*8+1,(i+1)*8+1))


def test_builder_deduplicates_normalized_text_but_encodes_raw_and_appends_eos(tmp_path):
    from qstreams_v2_32.data import Document,build_documents
    choices={}
    for i in range(10000):
        raw=f"  e\u0301 document {i}\r\n  end "
        choices.setdefault(document_split(normalized_hash(raw)),raw)
        if len(choices)==3:break
    original=choices["train"]
    duplicate=original.replace("e\u0301","\u00e9").replace("\r\n"," ").strip()
    calls=[]
    def encoder(raw):
        calls.append(raw);return [3,4]
    docs=[Document(original,"a",0),Document(duplicate,"b",0),
          Document(choices["dev"],"b",1),Document(choices["test"],"c",0)]
    m=build_documents(tmp_path,docs,encoder,targets={"train":2,"dev":2,"test":2})
    assert m["duplicates"]==1
    assert calls==[original,choices["dev"],choices["test"]]
    x,y=TokenDataset(tmp_path,"train",2,context=2).window(0)
    np.testing.assert_array_equal(x,[3,4])
    np.testing.assert_array_equal(y,[4,2])


def test_prefix_then_shuffle_committed_cursor(tiny_data):
    ds=TokenDataset(tiny_data/"data","train",256,context=8)
    a,b=BatchStream(ds,111,4),BatchStream(ds,111,4)
    assert a.order_hash==b.order_hash and sorted(a.order.tolist())==list(range(32))
    next(iter(a))
    assert a.consumed==0
    a.consumed=2
    b.restore(a.state_dict())
    assert torch.equal(next(iter(a))[0].token_ids,next(iter(b))[0].token_ids)
    with pytest.raises(RuntimeError):
        BatchStream(ds,222,4).restore(a.state_dict())


@pytest.mark.parametrize("v",GROUPS)
def test_effective_batch_accumulation(v):
    c=ModelConfig.tiny()
    a=Decoder(c,v,19,RuntimeConfig(precision="fp64",micro_batch=1))
    b=Decoder(c,v,19,RuntimeConfig(precision="fp64",micro_batch=4))
    x,y=torch.randint(0,41,(4,8)),torch.randint(0,41,(4,8))
    cfg=TrainConfig(variant=v,nominal_tokens=128,batch=4,context=8)
    oa,ob=optimizer_for(a,cfg),optimizer_for(b,cfg)
    train_step(a,oa,x,y,cfg,0);train_step(b,ob,x,y,cfg,0)
    for p,q in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(p,q,atol=1e-9,rtol=1e-7)
        torch.testing.assert_close(p.grad,q.grad,atol=1e-9,rtol=1e-7)
    for g in oa.param_groups:
        for p in g["params"]:
            name=next(n for n,q in a.named_parameters() if p is q)
            assert g["weight_decay"]==(0 if not decay_parameter(name) else .1)


@pytest.mark.parametrize("v",GROUPS)
def test_exact_serialized_resume(tiny_data,v):
    c=ModelConfig.tiny();r=RuntimeConfig(precision="fp64",micro_batch=2)
    cfg=TrainConfig(variant=v,nominal_tokens=128,batch=2,context=8)
    m=Decoder(c,v,19,r);opt=optimizer_for(m,cfg)
    ds=TokenDataset(tiny_data/"data","train",cfg.actual_tokens,context=8)
    stream=BatchStream(ds,19,2)
    identity=scientific_identity(c,cfg,r)
    for i in range(2):
        x,y,_=stream._read(i);train_step(m,opt,x,y,cfg,i);stream.consumed+=1
    atomic_checkpoint(tiny_data/"resume.pt",checkpoint_state(m,opt,stream,2,identity,1.))
    expected_random=(random.random(),np.random.rand(),torch.rand(3))
    for i in range(2,4):
        x,y,_=stream._read(i);train_step(m,opt,x,y,cfg,i);stream.consumed+=1
    n=Decoder(c,v,19,r);op=optimizer_for(n,cfg);other=BatchStream(ds,19,2)
    state=load_checkpoint(tiny_data/"resume.pt")
    step,_=restore_training(state,n,op,other,identity)
    assert step==2
    assert_nested(expected_random,(random.random(),np.random.rand(),torch.rand(3)))
    for i in range(2,4):
        x,y,_=other._read(i);train_step(n,op,x,y,cfg,i);other.consumed+=1
    assert_nested(m.state_dict(),n.state_dict())
    assert_nested(opt.state_dict(),op.state_dict())
    assert_nested(stream.state_dict(),other.state_dict())
    with pytest.raises(RuntimeError):
        restore_training(state,n,op,other,{**identity,"different":True})


def test_nonfinite_never_advances_weights():
    c=ModelConfig.tiny();r=RuntimeConfig(precision="fp64",micro_batch=2)
    m=Decoder(c,"B",19,r);cfg=TrainConfig(nominal_tokens=32,batch=2,context=8);opt=optimizer_for(m,cfg)
    original=copy.deepcopy(m.state_dict())
    handle=m.embedding.weight.register_hook(lambda g:g*float("nan"))
    with pytest.raises(FloatingPointError):
        train_step(m,opt,torch.ones(2,8,dtype=torch.long),torch.ones(2,8,dtype=torch.long),cfg,0)
    handle.remove()
    assert_nested(original,m.state_dict())
    assert not opt.state


def test_training_pipeline_completion_and_identity(tiny_data):
    c=ModelConfig.tiny();r=RuntimeConfig(precision="fp64",micro_batch=2)
    cfg=TrainConfig(variant="F_B_bal",nominal_tokens=64,batch=2,context=8)
    path=tiny_data/"formal/DQ-19"
    result=run_training(tiny_data,path,cfg,r,model_config=c,ledger=None,phase="train",device="cpu")
    assert result["status"]=="complete"
    final=load_checkpoint(path/"final.pt")
    assert final["next_step"]==4 and final["data"]["consumed_batches"]==4
    assert not (path/"compute.pt").exists()
    assert list(path.glob("step-*.pt"))
    with pytest.raises(RuntimeError,match="identity"):
        run_training(tiny_data,path,replace(cfg,lr=6e-4),r,model_config=c,ledger=None,phase="train",device="cpu")


def test_run_interruption_resumes_committed_cursor_and_weights(tiny_data,monkeypatch):
    import qstreams_v2_32.training as training
    c=ModelConfig.tiny();r=RuntimeConfig(precision="fp64",micro_batch=2)
    cfg=TrainConfig(variant="F_B_bal",nominal_tokens=128,batch=2,context=8)
    straight=tiny_data/"straight";resumed=tiny_data/"resumed"
    training.run_training(tiny_data,straight,cfg,r,model_config=c,ledger=None,phase="train",device="cpu")
    original=training.train_step
    count=0
    def interrupted(*args,**kwargs):
        nonlocal count
        count+=1
        if count==4:raise KeyboardInterrupt("simulated infrastructure interruption")
        return original(*args,**kwargs)
    monkeypatch.setattr(training,"train_step",interrupted)
    with pytest.raises(KeyboardInterrupt):
        training.run_training(tiny_data,resumed,cfg,r,model_config=c,ledger=None,phase="train",device="cpu")
    assert not load_checkpoint(resumed/"interrupted.pt")["safe_batch_boundary"]
    monkeypatch.setattr(training,"train_step",original)
    training.run_training(tiny_data,resumed,cfg,r,model_config=c,ledger=None,phase="train",device="cpu",resume=True)
    a,b=load_checkpoint(straight/"final.pt"),load_checkpoint(resumed/"final.pt")
    for key in ("model","optimizer","rng","data","scheduler"):
        assert_nested(a[key],b[key])
