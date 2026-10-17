"""Independent evaluation copies; old scientific modules are never patched."""
from __future__ import annotations
import copy
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator
import torch
from torch import Tensor
from torch.nn import functional as F
from qstreams_attn_transfer.model import TransferDecoder
from qstreams_v2_32.model import attend, rope
from qstreams_v2_32.types import KV
from qstreams_v2_32.training import rng_state, restore_rng

SCOPES={'early':(1,5),'middle':(6,10),'late':(11,16),'all':(1,16)}

@dataclass(frozen=True)
class Intervention:
    kind: str = 'none'
    scope: str = 'all'
    matched_rms: bool = False

    def __post_init__(self) -> None:
        if self.kind not in ('none','read','write') or self.scope not in SCOPES:
            raise ValueError('Unknown intervention')
        if self.kind=='none' and self.matched_rms:
            raise ValueError('No-op cannot carry an RMS intervention')

    def active(self, zero_based_layer: int) -> bool:
        lo,hi=SCOPES[self.scope]
        return self.kind!='none' and lo<=zero_based_layer+1<=hi

    @property
    def name(self) -> str:
        return 'baseline' if self.kind=='none' else f'{self.kind}-{self.scope}-'+('rms' if self.matched_rms else 'raw')


class UndefinedRMS(ValueError):
    def __init__(self,count: int):
        self.count=count
        super().__init__(f'RMS substitution undefined for {count} zero replacement vectors')


def match_rms(replacement: Tensor, original: Tensor) -> Tensor:
    """Per token and stream; no epsilon or arbitrary zero-norm convention."""
    calc=torch.float64 if replacement.dtype==torch.float64 else torch.float32
    with torch.autocast(replacement.device.type,enabled=False):
        a=replacement.to(calc);b=original.to(calc)
        den=a.square().mean(-1,keepdim=True).sqrt()
        zero=den==0
        if bool(zero.any()):raise UndefinedRMS(int(zero.sum()))
        result=a*(b.square().mean(-1,keepdim=True).sqrt()/den)
        if not bool(torch.isfinite(result).all()):raise FloatingPointError('Nonfinite RMS substitution')
        return result.to(replacement.dtype)


def replace_reads(normalized: Tensor, original_mode: str, matched: bool) -> tuple[Tensor,Tensor]:
    if normalized.shape[-2]!=3 or original_mode not in ('qkv','merged'):
        raise ValueError('Read experiment requires exactly three normalized QKV slots')
    merged=normalized.mean(-2,keepdim=True).expand_as(normalized)
    original,replacement=(normalized,merged) if original_mode=='qkv' else (merged,normalized)
    return original,match_rms(replacement,original) if matched else replacement


def replace_outputs(outputs: Tensor, matched: bool) -> Tensor:
    if outputs.shape[-2]!=4:raise ValueError('Four full output vectors required')
    replacement=outputs.mean(-2,keepdim=True).expand_as(outputs)
    return match_rms(replacement,outputs) if matched else replacement


def geometry(x: Tensor) -> dict:
    """Saved scalar summaries, with explicit defined-pair counts."""
    y=x.detach().double();norm=y.square().sum(-1).sqrt();pairs=[]
    for i in range(y.shape[-2]):
        for j in range(i+1,y.shape[-2]):
            den=norm[...,i]*norm[...,j];valid=den>0
            dot=(y[...,i,:]*y[...,j,:]).sum(-1)
            pairs.append({'slots':[i,j],'defined':int(valid.sum()),'undefined':int((~valid).sum()),
                          'cosine_mean':float((dot[valid]/den[valid]).mean()) if bool(valid.any()) else None})
    r=norm/(y.shape[-1]**.5)
    return {'rms_mean_per_slot':r.reshape(-1,r.shape[-1]).mean(0).tolist(),
            'zero_count_per_slot':(r==0).reshape(-1,r.shape[-1]).sum(0).tolist(),
            'stream_difference_energy':float((y-y.mean(-2,keepdim=True)).square().sum(-1).mean()),
            'pairs':pairs}


@contextmanager
def preserved_evaluation(model: TransferDecoder) -> Iterator[None]:
    state=rng_state();flags={m:m.training for m in model.modules()}
    try:
        model.eval()
        with torch.no_grad():yield
    finally:
        for m,flag in flags.items():m.training=flag
        restore_rng(state)


class MechanismDecoder(TransferDecoder):
    """Only the three fixed modes in this protocol; no cache execution API."""
    intervention: Intervention
    measurements: list[dict]

    def forward(self,inputs,*,cache=None,use_cache=False,return_logits=False,trace=False):
        if cache is not None or use_cache:raise ValueError('Mechanism v1 is full-sequence only')
        self.measurements=[]
        return super().forward(inputs,return_logits=return_logits,trace=trace)

    def _attention_from_inputs(self,layer,vectors,positions):
        c=self.config
        tensors=[F.linear(vectors[...,i,:],layer.qkv.weight[i*c.width:(i+1)*c.width]) for i in range(3)]
        q,k,v=[x.reshape(*x.shape[:2],c.heads,c.width//c.heads).transpose(1,2) for x in tensors]
        q0,k0,v0=q,k,v;q,k=rope(q,positions,c.rope_theta),rope(k,positions,c.rope_theta)
        a=attend(q,k,v,0,reference=self.reference_attention).transpose(1,2).flatten(-2)
        return a,KV(k,v),{'q':q0,'k':k0,'v':v0,'rotated_q':q,'visible_k':k}

    def _generic_layer(self,layer,h,positions,past,offset,trace):
        if past is not None or offset:raise ValueError('No cache interventions')
        mode=self.attention_mode;spec=self.intervention
        if mode not in ('qkv','merged','qkv_o'):raise ValueError('Unplanned mode')
        reads,res,write,ac=layer.controllers[0](h)
        # Diagnostic read materialization is observational. The no-op uses the
        # exact original attention method, including original normalization order.
        if mode=='merged':
            normalized=layer.attention_norm(reads[..., [1,2,3], :])
            original=normalized.mean(-2,keepdim=True).expand_as(normalized)
        else:
            normalized=torch.stack([layer.attention_norm(reads[...,i,:]) for i in (1,2,3)],-2)
            original=normalized
        used=original
        if spec.kind=='read' and spec.active(layer.index):
            original,used=replace_reads(normalized,mode,spec.matched_rms)
            a,kv,detail=self._attention_from_inputs(layer,used,positions)
        elif mode=='merged':a,kv,detail=super()._merged_attention(layer,reads,positions,past,offset)
        else:a,kv,detail=super()._attention(layer,reads,positions,past,offset,True)
        out=layer.output(a).to(h.dtype)
        projected=(torch.stack([out,*(m(a).to(h.dtype) for m in layer.side_outputs)],-2)
                   if mode=='qkv_o' else out[...,None,:].expand_as(h))
        projected_before=projected
        if spec.kind=='write' and spec.active(layer.index):projected=replace_outputs(projected,spec.matched_rms)
        updates=write[...,None]*projected
        after=res+updates
        read,res,fw,fc=layer.controllers[1](after)
        f=layer.ffns['0'](layer.ffn_norm(read)).to(h.dtype)
        fu=fw[...,None]*f[...,None,:];result=res+fu
        self.measurements.append({'layer':layer.index+1,'intervened':spec.active(layer.index),
            'read_original':geometry(original),'read_used':geometry(used),
            'output_original':geometry(projected_before),'output_used':geometry(projected),
            'residual_before':geometry(h),'attention_update':geometry(updates),'ffn_update':geometry(fu)})
        if trace:detail.update(streams_before=h,streams_after_attention=after,streams_after=result,
                    attention_updates=updates,ffn_updates=fu,ffn_outputs=f[...,None,:].expand_as(h),
                    attention_controller=ac,ffn_controller=fc,side_writes_active=True)
        return result,kv,detail


def evaluation_copy(model: TransferDecoder, intervention: Intervention) -> MechanismDecoder:
    if model.attention_mode not in ('qkv','merged','qkv_o') or str(model.variant) not in ('HC','MHC','GR'):
        raise ValueError('Checkpoint outside frozen 27-model scope')
    if intervention.kind=='write' and model.attention_mode!='qkv_o':raise ValueError('Full-output mode required')
    if intervention.kind=='read' and model.attention_mode not in ('qkv','merged'):raise ValueError('Read scope is qkv/merged only')
    if model.runtime.compiled:raise ValueError('Eager models required')
    result=copy.deepcopy(model)
    result.__class__=MechanismDecoder
    result.intervention=intervention;result.measurements=[]
    return result
