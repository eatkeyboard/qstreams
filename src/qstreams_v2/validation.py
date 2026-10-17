"""Same-precision execution correctness before a compiled candidate is eligible."""
from dataclasses import replace
import torch
from .model import Decoder
from .config import protocol
from .numerical_helpers import tensor_errors,gradient_errors,ce_errors,_window_ce
from .backend import backend_receipt
from .compile_guard import compilation_guard

class CandidateRejected(RuntimeError): pass

def execution_check(model,x,y,check=lambda:None):
    model.train();check()
    def gradient(m):
        m.zero_grad(set_to_none=True)
        with compilation_guard(m.runtime.compiled):loss=m.loss(x,y).loss;loss.backward()
        g={n:p.grad.detach().cpu().clone() for n,p in m.named_parameters() if p.grad is not None}
        if not bool(torch.isfinite(loss)) or any(not bool(torch.isfinite(v).all()) for v in g.values()):
            raise FloatingPointError('Nonfinite execution-check loss or gradients')
        return float(loss),g
    first,g=gradient(model);check();second,h=gradient(model)
    repeated=first==second and g.keys()==h.keys() and all(torch.equal(g[k],h[k]) for k in g)
    del h
    if not repeated: raise CandidateRejected('Identical-input repeated loss/gradients differ')
    reference=Decoder(model.config,model.variant,19,replace(model.runtime,compiled=False)).to(x.device)
    reference.load_state_dict(model.state_dict());refce,refg=gradient(reference)
    settings=protocol()['audits'];gradient=gradient_errors(g,refg,settings['gpu_bf16'],settings['cpu_fp32'])
    del g,refg
    rows=[];model.eval();reference.eval()
    with torch.no_grad():
        for count in sorted({1,min(8,len(x)),len(x)}):
            check();ids=x[:count];target=y[:count].cpu()
            with compilation_guard(model.runtime.compiled):full=model(ids,return_logits=True).logits.cpu()
            repeat=model(ids,return_logits=True).logits.cpu()
            modified=ids.clone();middle=ids.shape[1]//2
            modified[:,middle:]=(modified[:,middle:]+13)%model.config.vocab
            future=model(modified,return_logits=True).logits[:,:middle].cpu()
            ref=reference(ids,return_logits=True).logits.cpu()
            causal=torch.equal(future,full[:,:middle]);exact=torch.equal(full,repeat)
            errors=tensor_errors(full,ref,**settings['cpu_fp32'])
            ce=ce_errors(_window_ce(full,target),_window_ce(ref,target),settings['gpu_bf16']['mean_CE_abs'])
            if not causal or not exact: raise CandidateRejected('Repeated inference or future-prefix causality differs')
            if errors['logits_relative_l2']>settings['gpu_bf16']['logits_relative_l2'] or not ce['passed']:
                raise CandidateRejected('Execution differs from trusted same-precision eager reference')
            rows.append({'batch':count,'repeat_exact':exact,'causality_exact':causal,'logits':errors,'CE':ce})
    del reference
    if not gradient['passed']: raise CandidateRejected('Compiled backward differs from trusted same-precision eager')
    model.train();model.zero_grad(set_to_none=True)
    return {'passed':True,'repeated_gradients_exact':True,'loss':first,'eager_loss':refce,
            'gradients_vs_eager':gradient,'inference':rows,'backend':backend_receipt(model,x,y)}

@torch.no_grad()
def inference_backend(model,ids):
    """Record actual selected, cached, FP32 and FP64 reference operators separately."""
    model.eval();rows={}
    for name,kwargs,precision,explicit in [('full',{},None,False),('cache',{'use_cache':True},None,False),
                 ('fp32_native',{},'fp32',False),('fp64_native',{},'fp64',False),('fp64_explicit',{},'fp64',True)]:
        reference=model if precision is None else Decoder(model.config,model.variant,19,
                   replace(model.runtime,compiled=False,precision=precision)).to(ids.device)
        if precision is not None:reference.load_state_dict(model.state_dict())
        old=reference.reference_attention;reference.reference_attention=explicit;reference.eval()
        current=ids
        if name=='cache':
            end=max(1,min(896,ids.shape[1]-1))
            past=reference(ids[:,:end],use_cache=True).cache
            current=ids[:,end:end+1];kwargs={**kwargs,'cache':past}
        try:
            reference(current,**kwargs)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
                reference(current,**kwargs)
            keys=sorted({e.key for e in p.key_averages() if any(s in e.key.lower() for s in ('attention','flash','fmha','sdpa','matmul','bmm','softmax'))})
            if not keys:raise RuntimeError('No observed inference attention backend')
            rows[name]={'operators':keys,'precision':reference.runtime.precision,
                        'compiled':reference.runtime.compiled and not kwargs.get('use_cache',False),
                        'input_shape':list(current.shape),'cache_length':kwargs.get('cache').length if kwargs.get('cache') else 0}
        finally:
            reference.reference_attention=old
            if precision is not None:del reference
    return rows
