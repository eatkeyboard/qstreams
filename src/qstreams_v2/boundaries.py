"""Independent copies of the validated S6/S7 compiler boundaries; identities only."""
import torch
from torch import Tensor

@torch.library.custom_op('qstreams_v2::materialize_read',mutates_args=())
def materialize_read(x: Tensor)->Tensor:
    return x.clone(memory_format=torch.contiguous_format)
@materialize_read.register_fake
def _read_fake(x): return torch.empty_like(x,memory_format=torch.contiguous_format)

@torch.library.custom_op('qstreams_v2::gr_barrier',mutates_args=())
def gr_barrier(x: Tensor)->Tensor:
    return x.clone(memory_format=torch.contiguous_format)
@gr_barrier.register_fake
def _gr_fake(x): return torch.empty_like(x,memory_format=torch.contiguous_format)
def _backward(ctx,g): return gr_barrier(g)
gr_barrier.register_autograd(_backward)
