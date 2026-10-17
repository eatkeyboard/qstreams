"""Preregistered v2 science; the formal budget is a separate approval input."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from enum import StrEnum
import hashlib
import json
import math
from pathlib import Path

VERSION = 'qstreams-v2-32-d3'
INITIALIZATION_NAMESPACE = 'qstreams-v2.0'
DATA_REVISION = '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
TOKENIZER_REVISION = '27d67f1b5f57dc0953326b2601d68371d40ea8da'
MUDD_REVISION = '43400701dc77f9f666ea4223b7cfd3c64ad2f485'
SEEDS = (1001, 2002, 3003)
DEV_SEED = 19
DEV_TARGETS = 1_048_576
FINAL_TARGETS = 8_388_608
FORMAL_TOKENS = 999_981_056
PILOT_TOKENS = 49_971_200
LEARNING_RATES = (3e-4, 6e-4, 1e-3)

@dataclass(frozen=True)
class VariantSpec:
    name: str
    family: str
    route: str = 'broadcast'
    read: str = 'separate'
    label: str = ''
    write: str = 'full'

SPECS = {
    'B': VariantSpec('B','single',label='标准单流'),
    'B_FULL': VariantSpec('B_FULL','single',label='等资源加宽单流'),
    'F_B_bal': VariantSpec('F_B_bal','role',label='四流均分·广播'),
    'F_I_bal': VariantSpec('F_I_bal','role','independent',label='四流均分·独立'),
    'F_G_bal': VariantSpec('F_G_bal','role','gated',label='四流均分·门控广播'),
    'HC': VariantSpec('HC','hc',label='动态 HC 适配'),
    'MHC': VariantSpec('MHC','mhc',label='mHC 适配'),
    'GR': VariantSpec('GR','gr',label='GR 适配'),
    'MUDD': VariantSpec('MUDD','mudd',label='MUDDFormer 深窄适配'),
    'F_B_merge': VariantSpec('F_B_merge','role',read='merged',label='四流均分·广播·合并读取'),
}
Variant = StrEnum('Variant', {name:name for name in SPECS})
GROUPS = tuple(SPECS)
MAIN = tuple(SPECS)[:9]
MECHANISM = ('B_FULL','F_B_bal','F_I_bal','F_B_merge')

def spec(variant): return SPECS[str(variant)]
def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def namespace_seed(seed,name):
    return int.from_bytes(hashlib.sha256(f'{INITIALIZATION_NAMESPACE}/{seed}/{name}'.encode()).digest()[:8],'little')%(2**63-1)
def protocol():
    return json.loads((Path(__file__).resolve().parents[2]/'protocol/qstreams-v2-32.json').read_text(encoding='utf-8'))

@dataclass(frozen=True)
class Condition:
    layers: int
    variant: str
    @property
    def key(self): return f'L{self.layers}_{self.variant}'
    @property
    def lr_family(self):
        return self.key if spec(self.variant).family in ('hc','mhc','gr','mudd') else f'L{self.layers}_shared'
    @property
    def label(self): return f'{self.layers}层·{spec(self.variant).label}'
    def model_config(self): return ModelConfig(layers=self.layers)

CONDITIONS = tuple(Condition(32,v) for v in MAIN)+tuple(Condition(16,v) for v in MECHANISM)
BY_KEY = {c.key:c for c in CONDITIONS}
assert len(CONDITIONS)==13
def formal_order():
    rows=[]
    for seed_index,seed in enumerate(SEEDS):
        for layers,variants in ((32,MAIN),(16,MECHANISM)):
            seq=list(variants)
            if seed_index==1: seq.reverse()
            if seed_index==2:
                shift=len(seq)//2; seq=seq[shift:]+seq[:shift]
            rows.extend({'condition':Condition(layers,v).key,'variant':v,'layers':layers,'seed':seed} for v in seq)
    return rows

@dataclass(frozen=True)
class ModelConfig:
    layers: int = 32
    width: int = 256
    heads: int = 4
    context: int = 1024
    vocab: int = 32000
    rope_theta: float = 10000.
    norm_eps: float = 1e-6
    init_std: float = .02
    streams: int = 4
    sinkhorn_iterations: int = 20
    @classmethod
    def tiny(cls): return cls(layers=3,width=16,heads=2,context=8,vocab=41)
    def validate(self):
        if min(self.layers,self.width,self.heads,self.context,self.vocab)<1: raise ValueError('Positive dimensions required')
        if self.width%8 or self.width%self.heads or (self.width//self.heads)%2: raise ValueError('Invalid dimensions')
        if self.streams!=4 or self.sinkhorn_iterations!=20: raise ValueError('Fixed expansion and Sinkhorn count required')
    def ffn_widths(self,variant,layer):
        d=self.width
        if layer==self.layers-1: return (4*d,0,0,0)
        if spec(variant).family=='role': return (5*d//2,d//2,d//2,d//2)
        return (11*d//2 if variant=='B_FULL' else 4*d,0,0,0)
    def parameters(self,variant):
        d,l,n=self.width,self.layers,4; s=spec(variant)
        base=self.vocab*d+l*(12*d*d+2*d)+d
        if s.family=='role': return base+(l-1)*(3*d*d+(3*(d+1) if s.route=='gated' else 0))
        if variant=='B_FULL': return base+(l-1)*3*d*d
        if s.family=='hc': return base+2*l*(d*(n+1)+d+2*d+n*(n+1)+n+2)
        if s.family=='mhc': return base+2*l*(n*d*(n*n+2*n)+(n*n+2*n)+3)
        if s.family=='gr': return base+2*l*(2*n*d*(d//8)+n*n*d+(n-1)*d)
        if s.family=='mudd':
            # Two additional attention Norm gains; embedding/history, controller,
            # and residual post-DA gains. Final DA produces only R, with full hidden width.
            extra=2*l*d+d
            for i in range(1,l+1):
                k=4*(i+1); out=(i+1)*(1 if i==l else 4)
                extra+=d*k+k*out+out+3*d
            return base+extra
        return base
    def forward_ops(self,variant):
        d,l,n=self.width,self.layers,4; s=spec(variant)
        ops=2*self.vocab*d+2*l*(self.context+1)*d
        for i in range(l):
            ops+=8*d*d+4*d*sum(self.ffn_widths(variant,i))
            if s.family=='role' and i<l-1:
                ops+=6*d*d+(6*d if s.route=='gated' else 0)
        if s.family=='hc': ops+=2*l*(2*n*d*(n+2)+2*n*n*d+4*n*d)
        if s.family=='mhc': ops+=2*l*(2*n*d*(n*n+2*n)+2*n*n*d+4*n*d)
        if s.family=='gr': ops+=2*l*(4*n*d*(d//8)+2*n*n*d+4*n*d)
        if s.family=='mudd':
            for i in range(1,l+1):
                k=4*(i+1);out=(i+1)*(1 if i==l else 4)
                ops+=2*(d*k+k*out+d*out)
        return ops
    def train_ops(self,variant): return 3*self.forward_ops(variant)+2*self.vocab*self.width

@dataclass(frozen=True)
class RuntimeConfig:
    micro_batch: int = 1
    compiled: bool = False
    precision: str = 'bf16'
    head_precision: str = 'fp32'
    output_chunk: int = 2048
    checkpoint_head: bool = True
    prefetch: int = 0
    def validate(self,batch=32,*,scientific=False):
        if self.micro_batch<1 or batch%self.micro_batch or self.output_chunk<1: raise ValueError('Invalid micro batch')
        if self.precision not in ('bf16','fp32','fp64') or self.head_precision!='fp32' or self.prefetch!=0: raise ValueError('Unsupported execution')
        if scientific and (self.micro_batch not in (1,2,4,8,16,32) or self.precision!='bf16' or self.output_chunk!=2048 or not self.checkpoint_head):
            raise ValueError('Scientific execution constants changed')

@dataclass(frozen=True)
class TrainConfig:
    variant: str = 'B'
    seed: int = 19
    lr: float = 3e-4
    nominal_tokens: int = FORMAL_TOKENS
    batch: int = 32
    context: int = 1024
    weight_decay: float = .1
    clip: float = 1.
    @property
    def steps(self): return self.nominal_tokens//(self.batch*self.context)
    @property
    def actual_tokens(self): return self.steps*self.batch*self.context
    def validate(self):
        spec(self.variant)
        if self.steps<1 or self.lr<=0 or self.batch<1 or self.context<1: raise ValueError('Invalid training config')
    def learning_rate(self,step):
        warm=max(1,math.ceil(self.steps*.05))
        if step<warm: return self.lr*(step+1)/warm
        p=(step-warm)/max(1,self.steps-warm-1)
        return self.lr*(.1+.9*(1+math.cos(math.pi*min(p,1)))/2)

def scientific_identity(model,train,runtime):
    return {'version':VERSION,'protocol':digest(protocol()),'model':asdict(model),'train':asdict(train),'runtime':asdict(runtime)}
def decay_parameter(name):
    return 'norm' not in name and (name.endswith('.weight') or name.endswith('_projection'))
