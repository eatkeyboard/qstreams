"""Paper-equation adaptations. All controller arithmetic is FP32, or FP64 in reference."""
import torch
from torch import nn
from torch.nn import functional as F
from .boundaries import gr_barrier

def stat_dtype(x): return torch.float64 if x.dtype==torch.float64 else torch.float32

def rms(x,eps):
    x=x.to(stat_dtype(x))
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)

class HC(nn.Module):
    def __init__(self,d,n,index,eps):
        super().__init__(); self.n=n; self.index=index
        self.norm=nn.LayerNorm(d,eps=eps)
        self.static_alpha=nn.Parameter(torch.zeros(n,n+1))
        self.static_beta=nn.Parameter(torch.ones(n))
        self.alpha_projection=nn.Parameter(torch.zeros(d,n+1))
        self.beta_projection=nn.Parameter(torch.zeros(d))
        self.alpha_scale=nn.Parameter(torch.tensor(.01))
        self.beta_scale=nn.Parameter(torch.tensor(.01))
    def forward(self,h):
        with torch.autocast(h.device.type,enabled=False):
            h=h.to(stat_dtype(h)); z=self.norm(h)
            alpha=self.static_alpha+self.alpha_scale*torch.tanh(z@self.alpha_projection)
            beta=self.static_beta+self.beta_scale*torch.tanh(z@self.beta_projection)
            mixed=alpha.transpose(-1,-2)@h
            return mixed[...,0,:],mixed[...,1:,:],beta,{'read':alpha[...,0],'write':beta,'mix':alpha[...,1:].transpose(-1,-2)}

class MHC(nn.Module):
    def __init__(self,d,n,eps,iterations):
        super().__init__(); self.n=n; self.eps=eps; self.iterations=iterations
        self.dynamic_projection=nn.Parameter(torch.empty(n*d,n*n+2*n))
        self.scales=nn.Parameter(torch.full((3,),.01))
        self.bias=nn.Parameter(torch.zeros(n*n+2*n))
    def forward(self,h):
        with torch.autocast(h.device.type,enabled=False):
            h=h.to(stat_dtype(h)); z=rms(h.flatten(-2),self.eps)@self.dynamic_projection
            pre,post,res=z.split((self.n,self.n,self.n*self.n),-1)
            bpre,bpost,bres=self.bias.split((self.n,self.n,self.n*self.n))
            pre=torch.sigmoid(self.scales[0]*pre+bpre)
            post=2*torch.sigmoid(self.scales[1]*post+bpost)
            logp=(self.scales[2]*res+bres).reshape(*h.shape[:-2],self.n,self.n)
            # Exactly column then row normalization, twenty times. Log-space avoids overflow.
            for _ in range(self.iterations):
                logp=logp-torch.logsumexp(logp,dim=-2,keepdim=True)
                logp=logp-torch.logsumexp(logp,dim=-1,keepdim=True)
            mix=logp.exp()
            return (pre[...,None]*h).sum(-2),mix@h,post,{'read':pre,'write':post,'mix':mix}

class GR(nn.Module):
    def __init__(self,d,n,eps):
        super().__init__(); self.n=n; self.d=d; self.eps=eps; self.materialize=False
        self.norm_gain=nn.Parameter(torch.ones(n,d))
        self.read_down=nn.Linear(n*d,d//8,bias=False)
        self.read_up=nn.Linear(d//8,n*d,bias=False)
        self.write=nn.Linear(n*d,n,bias=False)
    def forward(self,h):
        with torch.autocast(h.device.type,enabled=False):
            h=h.to(stat_dtype(h)); z=rms(h,self.eps)*self.norm_gain
            if self.materialize: z=gr_barrier(z)
            flat=z.flatten(-2)
            gates=torch.sigmoid(self.read_up(F.silu(self.read_down(flat)/self.n))).reshape_as(h)
            write=2*torch.sigmoid(self.write(flat)/self.n)
            return (gates*z).mean(-2),h,write,{'read':gates,'write':write}

class AffineRMS(nn.Module):
    def __init__(self,d,eps,gain=1.):
        super().__init__(); self.weight=nn.Parameter(torch.full((d,),gain)); self.eps=eps
    def forward(self,x): return rms(x,self.eps)*self.weight

class MUDDAggregator(nn.Module):
    """Pinned authors' Compose: normalized history; post-DA Norm on R only."""
    def __init__(self,d,depth,last,eps):
        super().__init__(); self.depth=depth; self.ways=1 if last else 4
        self.controller_norm=AffineRMS(d,eps)
        self.history_norm=AffineRMS(d,eps)
        self.post_norm=AffineRMS(d,eps,.001)
        self.up=nn.Linear(d,4*(depth+1),bias=False)
        self.down=nn.Linear(4*(depth+1),self.ways*(depth+1),bias=False)
        self.static=nn.Parameter(torch.zeros(self.ways,depth+1))
    def forward(self,current,history):
        with torch.autocast(current.device.type,enabled=False):
            current=current.to(stat_dtype(current))
            weights=(self.down(F.gelu(self.up(self.controller_norm(current)),approximate='tanh'))
                     .reshape(*current.shape[:-1],self.ways,self.depth+1)+self.static)
            history=[*history,self.history_norm(current)]
            values=torch.stack(history,-2)
            mixed=weights@values
            if self.ways==1: result=current+self.post_norm(mixed[...,0,:])
            else:
                result=torch.stack([current+mixed[...,i,:] for i in range(3)]+
                                   [current+self.post_norm(mixed[...,3,:])],-2)
            return result,history,{'depth_weights':weights}
