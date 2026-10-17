"""Bounded model reuse and deferred output projection for audit-only caches."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
import gc
import hashlib
import json
import torch
from .model import Decoder
_models=ContextVar('qstreams_v2_audit_models',default=None)
def engine_manifest():
    from .artifacts import source_manifest
    return source_manifest()
@contextmanager
def audit_session():
    if _models.get() is not None:raise RuntimeError('Nested audit sessions are prohibited')
    pool={};token=_models.set(pool)
    torch.compiler.reset()
    try:yield
    finally:
        pool.clear();_models.reset(token);gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
        torch.compiler.reset()
def model_for(config,variant,state,runtime,device,reference=False):
    pool=_models.get()
    if pool is None:raise RuntimeError('Audit model outside an explicit session')
    key=(str(variant),tuple(asdict(config).items()),tuple(asdict(runtime).items()),str(device),reference)
    if key not in pool:
        model=Decoder(config,variant,19,runtime).to(device)
        model.load_state_dict(state);model.reference_attention=reference
        pool[key]=model
    return pool[key]
def cleanup():
    # Every retained gradient has already been copied to CPU; clearing .grad avoids
    # retaining backward storage while preserving the compiled graph across cases.
    pool=_models.get()
    if pool is not None:
        for model in pool.values():model.zero_grad(set_to_none=True)
@torch.no_grad()
def cached_logits(model,ids,parts,*,check=lambda:None,head_chunk=2048):
    """Run every original cache step, then project the collected hidden states.
    The head is token-independent and has no effect on subsequent KV. Batching it
    can change GEMM rounding, so strict CPU/GPU parity evidence is required before
    production adoption. There is no shortened sequence or omitted token.
    """
    if sum(parts)!=ids.shape[1] or min(parts)<1:raise ValueError('Cache partition must cover the full sequence')
    cache=None;offset=0;hidden=[]
    for count in parts:
        check()
        out=model(ids[:,offset:offset+count],cache=cache,use_cache=True)
        hidden.append(out.hidden);cache=out.cache;offset+=count
        if ids.is_cuda and torch.cuda.max_memory_allocated()>=26*2**30:
            raise torch.cuda.OutOfMemoryError('V2 cache audit exceeded 26 GiB allocated cap')
    features=torch.cat(hidden,dim=1);flat=features.flatten(0,1);logits=[]
    for start in range(0,len(flat),head_chunk):
        check();logits.append(model.logits(flat[start:start+head_chunk]).cpu())
        if ids.is_cuda and torch.cuda.max_memory_allocated()>=26*2**30:
            raise torch.cuda.OutOfMemoryError('V2 head audit exceeded 26 GiB allocated cap')
    return torch.cat(logits,dim=0).reshape(*ids.shape,-1),cache
