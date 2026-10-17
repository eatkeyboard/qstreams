"""One dense causal attention per layer; role streams are token-local hidden states."""
from __future__ import annotations
import math
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .config import ModelConfig,RuntimeConfig,Variant,namespace_seed,spec
from .controllers import HC,MHC,GR,MUDDAggregator,AffineRMS,rms,stat_dtype
from .boundaries import materialize_read
from .compile_guard import compilation_guard
from .types import Cache,LayerCache,KV,ForwardResult,ModelInputs,LMTargets,LossResult

statistics_dtype=stat_dtype
unit_rms=rms

class RMSNorm(nn.Module):
    def __init__(self,width,eps):
        super().__init__(); self.weight=nn.Parameter(torch.ones(width)); self.eps=eps
    def forward(self,x): return rms(x,self.eps)*self.weight

def rope(x,positions,theta):
    dtype=stat_dtype(x)
    freq=theta**(-torch.arange(0,x.shape[-1],2,device=x.device,dtype=dtype)/x.shape[-1])
    angles=positions.to(dtype)[:,None]*freq[None,:]
    cos,sin=angles.cos()[None,None],angles.sin()[None,None]
    a,b=x[...,0::2].to(dtype),x[...,1::2].to(dtype)
    return torch.stack((a*cos-b*sin,a*sin+b*cos),-1).flatten(-2).to(x.dtype)

def attend(q,k,v,offset,*,reference=False):
    nq,nk=q.shape[-2],k.shape[-2]; square=offset==0 and nq==nk
    mask=None if square else torch.arange(nk,device=q.device)[None,:]<=(offset+torch.arange(nq,device=q.device))[:,None]
    if reference:
        with torch.autocast(q.device.type,enabled=False):
            dtype=stat_dtype(q); scores=q.to(dtype)@k.to(dtype).transpose(-1,-2)/math.sqrt(q.shape[-1])
            if square: mask=torch.ones(nq,nk,device=q.device,dtype=torch.bool).tril()
            return (scores.masked_fill(~mask,-torch.inf).softmax(-1)@v.to(dtype)).to(q.dtype)
    return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=square,dropout_p=0.)

class FFN(nn.Module):
    def __init__(self,d,width):
        super().__init__(); self.up=nn.Linear(d,width,bias=False); self.down=nn.Linear(width,d,bias=False)
    def forward(self,x): return self.down(F.gelu(self.up(x),approximate='tanh'))

class Layer(nn.Module):
    def __init__(self,c,variant,index):
        super().__init__(); self.index=index; self.spec=spec(variant); self.last=index==c.layers-1
        self.qkv=nn.Linear(c.width,3*c.width,bias=False)
        self.output=nn.Linear(c.width,c.width,bias=False)
        self.attention_norm=RMSNorm(c.width,c.norm_eps) if self.spec.family!='gr' else nn.Identity()
        self.ffn_norm=RMSNorm(c.width,c.norm_eps) if self.spec.family!='gr' else nn.Identity()
        self.kv_norms=nn.ModuleList([RMSNorm(c.width,c.norm_eps) for _ in range(2)] if self.spec.family=='mudd' else [])
        self.widths=c.ffn_widths(variant,index)
        self.ffns=nn.ModuleDict({str(i):FFN(c.width,w) for i,w in enumerate(self.widths) if w})
        self.side_outputs=nn.ModuleList()
        self.broadcast_gates=nn.ModuleList([nn.Linear(c.width,1,bias=True) for _ in range(3)]
                    if self.spec.route=='gated' and not self.last else [])
        self.mudd=MUDDAggregator(c.width,index+1,self.last,c.norm_eps) if self.spec.family=='mudd' else None
        if self.spec.family=='role' and not self.last:
            self.side_outputs.extend(nn.Linear(c.width,c.width,bias=False) for _ in range(3))
        self.controllers=nn.ModuleList()
        for sub in range(2):
            if self.spec.family=='hc': ctrl=HC(c.width,4,2*index+sub,c.norm_eps)
            elif self.spec.family=='mhc': ctrl=MHC(c.width,4,c.norm_eps,c.sinkhorn_iterations)
            elif self.spec.family=='gr': ctrl=GR(c.width,4,c.norm_eps)
            else: continue
            self.controllers.append(ctrl)

class Decoder(nn.Module):
    def __init__(self,config:ModelConfig,variant='B',seed=19,runtime=None):
        super().__init__(); config.validate()
        self.config=config; self.variant=Variant(variant); self.spec=spec(variant); self.seed=seed
        self.runtime=runtime or RuntimeConfig()
        self.embedding=nn.Embedding(config.vocab,config.width)
        self.layers=nn.ModuleList(Layer(config,str(self.variant),i) for i in range(config.layers))
        self.final_norm=RMSNorm(config.width,config.norm_eps)
        self.embedding_history_norm=AffineRMS(config.width,config.norm_eps) if self.spec.family=='mudd' else None
        self.reference_attention=False
        self.gate_mode='dynamic'
        self.gate_constants=None
        self._compiled_shapes=set()
        self._initialize()
        if self.runtime.precision=='fp64': self.double()
        if self.runtime.compiled and self.spec.family=='gr':
            for layer in self.layers:
                for ctrl in layer.controllers: ctrl.materialize=True
        self._compiled_hidden=torch.compile(self._hidden,fullgraph=True,dynamic=False) if self.runtime.compiled else None
        self._compiled_inference=(torch.compile(self._pre_norm,fullgraph=True,dynamic=False)
             if self.runtime.compiled and self.spec.family in ('hc','mhc','gr') else None)

    def _random(self,shape,name,scaled=False):
        g=torch.Generator().manual_seed(namespace_seed(self.seed,name))
        return torch.randn(shape,generator=g)*self.config.init_std/(math.sqrt(2*self.config.layers) if scaled else 1)

    @torch.no_grad()
    def _initialize(self):
        if self.embedding.weight.is_meta: return
        c=self.config;d=c.width
        self.embedding.weight.copy_(self._random(self.embedding.weight.shape,'embedding'))
        self.final_norm.weight.fill_(1)
        for i,layer in enumerate(self.layers):
            prefix=f'layers.{i}'
            layer.qkv.weight.copy_(self._random(layer.qkv.weight.shape,prefix+'.qkv'))
            layer.output.weight.copy_(self._random((d,d),prefix+'.output',True))
            for m in (layer.attention_norm,layer.ffn_norm):
                if isinstance(m,RMSNorm): m.weight.fill_(1)
            for m in layer.side_outputs: m.weight.copy_(layer.output.weight)
            for gate in layer.broadcast_gates: gate.weight.zero_(); gate.bias.zero_()
            for norm in layer.kv_norms: norm.weight.fill_(1)
            if layer.mudd is not None:
                mod=layer.mudd
                mod.up.weight.copy_(self._random(mod.up.weight.shape,prefix+'.mudd.up')/(c.init_std*math.sqrt(d)))
                mod.down.weight.zero_();mod.static.zero_()
                mod.history_norm.weight.fill_(1);mod.controller_norm.weight.fill_(1);mod.post_norm.weight.fill_(.001)
            up=self._random((4*d,d),prefix+'.ffn.up'); down=self._random((d,4*d),prefix+'.ffn.down',True)
            offset=0
            for key,ffn in layer.ffns.items():
                w=ffn.up.out_features
                if w<=4*d:
                    ffn.up.weight.copy_(up[offset:offset+w]); ffn.down.weight.copy_(down[:,offset:offset+w]); offset+=w
                else:
                    ffn.up.weight[:4*d].copy_(up);ffn.down.weight[:,:4*d].copy_(down)
                    ffn.up.weight[4*d:].copy_(self._random((w-4*d,d),prefix+'.ffn.extra.up'))
                    ffn.down.weight[:,4*d:].zero_()
            for j,ctrl in enumerate(layer.controllers):
                cp=prefix+f'.controllers.{j}'
                if isinstance(ctrl,HC):
                    ctrl.norm.weight.fill_(1);ctrl.norm.bias.zero_();ctrl.static_alpha.zero_()
                    ctrl.static_alpha[ctrl.index%4,0]=1;ctrl.static_alpha[:,1:].copy_(torch.eye(4))
                    ctrl.static_beta.fill_(1);ctrl.alpha_projection.zero_();ctrl.beta_projection.zero_()
                    ctrl.alpha_scale.fill_(.01);ctrl.beta_scale.fill_(.01)
                elif isinstance(ctrl,MHC):
                    ctrl.dynamic_projection.copy_(self._random(ctrl.dynamic_projection.shape,cp+'.dynamic_projection'))
                    ctrl.scales.fill_(.01);ctrl.bias.zero_()
                else:
                    ctrl.norm_gain.fill_(1)
                    for n,p in ctrl.named_parameters():
                        if n!='norm_gain': p.copy_(self._random(p.shape,cp+'.'+n))

    def _attention(self,layer,reads,positions,past,offset,role):
        c=self.config
        if role:
            if layer.spec.read=='merged':
                normalized=layer.attention_norm(reads[...,1:,:].mean(-2))
                tensors=[F.linear(normalized,layer.qkv.weight[i*c.width:(i+1)*c.width]) for i in range(3)]
            elif layer.spec.family=='mudd':
                norms=[layer.attention_norm,*layer.kv_norms]
                tensors=[F.linear(norms[i](reads[...,i,:]),layer.qkv.weight[i*c.width:(i+1)*c.width]) for i in range(3)]
            else:
                tensors=[F.linear(layer.attention_norm(reads[...,i+1,:]),layer.qkv.weight[i*c.width:(i+1)*c.width]) for i in range(3)]
        else:
            tensors=layer.qkv(layer.attention_norm(reads)).chunk(3,-1)
        q,k,v=[t.reshape(*t.shape[:2],c.heads,c.width//c.heads).transpose(1,2) for t in tensors]
        q0,k0,v0=q,k,v
        q,k=rope(q,positions,c.rope_theta),rope(k,positions,c.rope_theta)
        if past is not None: k,v=torch.cat((past.key,k),-2),torch.cat((past.value,v),-2)
        a=attend(q,k,v,offset,reference=self.reference_attention).transpose(1,2).flatten(-2)
        return a,KV(k,v),{'q':q0,'k':k0,'v':v0,'rotated_q':q,'visible_k':k}

    def _role_layer(self,layer,h,positions,past,offset,trace):
        a,kv,detail=self._attention(layer,h,positions,past,offset,True)
        main=layer.output(a).to(h.dtype)
        updates=[main]
        for j in range(3):
            if layer.last: value=torch.zeros_like(main)
            else: value=layer.side_outputs[j](a).to(h.dtype)
            updates.append(value)
        after=h+torch.stack(updates,-2)
        # All FFNs consume this same after-attention snapshot, never each other's outputs.
        normalized={int(key):layer.ffn_norm(after[...,int(key),:]) for key in layer.ffns}
        f={int(key):module(normalized[int(key)]).to(h.dtype) for key,module in layer.ffns.items()}
        fu=[f[0]]
        gates=[]
        for j in range(1,4):
            own=f.get(j,torch.zeros_like(main))
            gate=None
            if layer.spec.route=='gated' and not layer.last:
                with torch.autocast(h.device.type,enabled=False):
                    if self.gate_mode=='dynamic': gate=2*torch.sigmoid(layer.broadcast_gates[j-1](normalized[j]))
                    elif self.gate_mode=='one': gate=torch.ones_like(main[...,:1])
                    elif self.gate_mode=='zero': gate=torch.zeros_like(main[...,:1])
                    elif self.gate_mode=='constant': gate=torch.ones_like(main[...,:1])*self.gate_constants[layer.index,j-1]
                    else: raise ValueError('Unknown gate diagnostic mode')
                fu.append(own+gate*f[0]);gates.append(gate)
            else: fu.append(own+(f[0] if layer.spec.route=='broadcast' and not layer.last else 0))
        result=after+torch.stack(fu,-2)
        if trace:
            detail.update(streams_before=h,streams_after_attention=after,streams_after=result,
                          attention_updates=torch.stack(updates,-2),ffn_updates=torch.stack(fu,-2),
                          ffn_outputs=torch.stack([f.get(j,torch.zeros_like(main)) for j in range(4)],-2),
                          side_writes_active=not layer.last)
            if gates: detail['broadcast_gates']=torch.cat(gates,-1)
        return result,kv,detail

    def _mudd_layer(self,layer,h,history,positions,past,offset,trace):
        before=h
        a,kv,detail=self._attention(layer,h,positions,past,offset,True)
        update=layer.output(a).to(h.dtype)
        after=h[...,3,:]+update
        f=layer.ffns['0'](layer.ffn_norm(after)).to(h.dtype)
        current=after+f
        result,history,controller=layer.mudd(current,history)
        if trace:
            # Internally MUDD uses Q,K,V,R; exported role order is main,Q,K,V.
            shown=result[..., [3,0,1,2],:] if not layer.last else result[...,None,:]
            detail.update(streams_before=before[..., [3,0,1,2],:],streams_after_attention=after[...,None,:],
                          streams_after=shown,attention_updates=update[...,None,:],ffn_updates=f[...,None,:],
                          ffn_outputs=f[...,None,:],attention_controller=controller,side_writes_active=not layer.last)
        return result,history,kv,detail

    def _generic_layer(self,layer,h,positions,past,offset,trace):
        read,res,write,ac=layer.controllers[0](h)
        a,kv,detail=self._attention(layer,read,positions,past,offset,False)
        out=layer.output(a).to(h.dtype)
        updates=write[...,None]*out[...,None,:]
        after=res+updates
        read,res,write,fc=layer.controllers[1](after)
        f=layer.ffns['0'](layer.ffn_norm(read)).to(h.dtype)
        fu=write[...,None]*f[...,None,:]; result=res+fu
        if trace:
            detail.update(streams_before=h,streams_after_attention=after,streams_after=result,
                          attention_updates=updates,ffn_updates=fu,ffn_outputs=f[...,None,:].expand_as(h),
                          attention_controller=ac,ffn_controller=fc,side_writes_active=True)
        return result,kv,detail

    def _run(self,ids,past,use_cache,trace):
        offset=0 if past is None else past.length
        positions=offset+torch.arange(ids.shape[1],device=ids.device)
        caches=[];traces=[]
        with torch.autocast(ids.device.type,dtype=torch.bfloat16,enabled=self.runtime.precision=='bf16'):
            h=self.embedding(ids)
            history=[self.embedding_history_norm(h)] if self.spec.family=='mudd' else None
            if self.spec.family!='single': h=torch.stack([h]*4,-2)
            for i,layer in enumerate(self.layers):
                prior=None if past is None else past.layers[i].main
                if self.spec.family=='role': h,kv,detail=self._role_layer(layer,h,positions,prior,offset,trace)
                elif self.spec.family=='mudd': h,history,kv,detail=self._mudd_layer(layer,h,history,positions,prior,offset,trace)
                elif self.spec.family!='single': h,kv,detail=self._generic_layer(layer,h,positions,prior,offset,trace)
                else:
                    before=h;a,kv,detail=self._attention(layer,h,positions,prior,offset,False)
                    update=layer.output(a).to(h.dtype);after=h+update
                    f=layer.ffns['0'](layer.ffn_norm(after)).to(h.dtype);h=after+f
                    if trace: detail.update(streams_before=before[...,None,:],streams_after_attention=after[...,None,:],
                        streams_after=h[...,None,:],attention_updates=update[...,None,:],ffn_updates=f[...,None,:],
                        ffn_outputs=f[...,None,:],side_writes_active=False)
                if use_cache: caches.append(LayerCache(kv))
                if trace: traces.append(detail)
            if self.spec.family=='role': h=h[...,0,:]
            elif self.spec.family not in ('single','mudd'): h=h.sum(-2)
            h=self.final_norm(h)
        return h,Cache(caches,offset+ids.shape[1]) if use_cache else None,traces if trace else None

    def _hidden(self,ids): return self._run(ids,None,False,False)[0]

    def _pre_norm(self,ids):
        positions=torch.arange(ids.shape[1],device=ids.device)
        with torch.autocast(ids.device.type,dtype=torch.bfloat16,enabled=self.runtime.precision=='bf16'):
            h=torch.stack([self.embedding(ids)]*4,-2)
            for layer in self.layers:
                read,res,write,_=layer.controllers[0](h)
                read=materialize_read(read)
                a,_,_=self._attention(layer,read,positions,None,0,False)
                after=res+write[...,None]*layer.output(a).to(h.dtype)[...,None,:]
                read,res,write,_=layer.controllers[1](after)
                read=materialize_read(read)
                f=layer.ffns['0'](layer.ffn_norm(read)).to(h.dtype)
                h=res+write[...,None]*f[...,None,:]
            return h.sum(-2)

    def forward(self,inputs,*,cache=None,use_cache=False,return_logits=False,trace=False):
        ids=inputs if isinstance(inputs,Tensor) else inputs.token_ids
        if ids.ndim!=2 or ids.dtype!=torch.long or ids.shape[1]<1: raise ValueError('Expected nonempty [B,T] int64 input')
        offset=0 if cache is None else cache.length
        if offset+ids.shape[1]>self.config.context: raise ValueError('Context limit exceeded')
        if isinstance(inputs,ModelInputs) and inputs.positions is not None:
            if not torch.equal(inputs.positions,torch.arange(offset,offset+ids.shape[1],device=ids.device)):
                raise ValueError('Contiguous absolute positions required')
        if cache is not None:
            if len(cache.layers)!=self.config.layers or not isinstance(offset,int) or offset<1:
                raise ValueError('Cache layer count mismatch')
            for item in cache.layers:
                kv=item.main;shape=(ids.shape[0],self.config.heads,offset,self.config.width//self.config.heads)
                if kv.key.shape!=shape or kv.value.shape!=shape or kv.key.device!=ids.device or kv.value.device!=ids.device or kv.key.dtype!=kv.value.dtype:
                    raise ValueError('Cache shape/device/dtype mismatch')
        if (self._compiled_inference is not None and not torch.is_grad_enabled() and cache is None and not use_cache and not trace):
            hidden,next_cache,traces=self.final_norm(self._compiled_call(self._compiled_inference,ids,'inference')),None,None
        elif self._compiled_hidden is not None and cache is None and not use_cache and not trace:
            hidden,next_cache,traces=self._compiled_call(self._compiled_hidden,ids,'hidden'),None,None
        else: hidden,next_cache,traces=self._run(ids,cache,use_cache,trace)
        return ForwardResult(hidden,self.logits(hidden) if return_logits else None,next_cache,traces)

    def _compiled_call(self,fn,ids,name):
        key=(name,tuple(ids.shape),tuple(ids.stride()),torch.is_grad_enabled(),self.training)
        if key not in self._compiled_shapes:
            with compilation_guard(True):result=fn(ids)
            self._compiled_shapes.add(key);return result
        return fn(ids)

    def output_head(self,hidden,weight=None):
        if self.runtime.head_precision!='fp32': raise ValueError('Production output head must be FP32')
        weight=self.embedding.weight if weight is None else weight
        dtype=torch.float64 if self.runtime.precision=='fp64' else torch.float32
        with torch.autocast(hidden.device.type,enabled=False): return F.linear(hidden.to(dtype),weight.to(dtype))
    def logits(self,hidden): return self.output_head(hidden)
    def loss(self,inputs,targets):
        target=targets if isinstance(targets,Tensor) else targets.token_ids
        hidden=self(inputs).hidden
        if target.shape!=hidden.shape[:-1]: raise ValueError('Target shape mismatch')
        hidden,target=hidden.flatten(0,1),target.flatten()
        def head_loss(h,w,y): return F.cross_entropy(self.output_head(h,w),y,reduction='sum')
        chunks=[]
        for start in range(0,len(target),self.runtime.output_chunk):
            h,y=hidden[start:start+self.runtime.output_chunk],target[start:start+self.runtime.output_chunk]
            if self.runtime.checkpoint_head and self.training and torch.is_grad_enabled():
                chunks.append(checkpoint(head_loss,h,self.embedding.weight,y,use_reentrant=False))
            else: chunks.append(head_loss(h,self.embedding.weight,y))
        ce=torch.stack(chunks).sum()/target.numel()
        return LossResult(ce,ce)
