import torch
from .model import Decoder
from torch import Tensor
from .training import rng_state,restore_rng
from .config import digest
from .compile_guard import compilation_guard
def backend_receipt(model: Decoder, x: Tensor, y: Tensor) -> dict:
    """Observe the actual forward AND backward operators after compilation warmup."""
    saved_rng = rng_state()
    try:
        model.train()
        model.zero_grad(set_to_none=True)
        with compilation_guard(model.runtime.compiled):model.loss(x,y).loss.backward()
        if x.is_cuda:
            torch.cuda.synchronize()
        activities = [torch.profiler.ProfilerActivity.CPU]
        if x.is_cuda:
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        model.zero_grad(set_to_none=True)
        with torch.profiler.profile(activities=activities) as prof:
            model.loss(x,y).loss.backward()
            if x.is_cuda:
                torch.cuda.synchronize()
        keys = sorted({entry.key for entry in prof.key_averages()
                       if any(word in entry.key.lower() for word in ("attention","flash","fmha","sdpa"))})
        if str(model.variant)=='GR' and model.runtime.compiled:
            if not any(e.key=='qstreams_v2::gr_barrier' for e in prof.key_averages()):raise RuntimeError('GR training materialization missing')
            keys=sorted(set(keys)|{'qstreams_v2::gr_barrier'})
        if not keys:
            raise RuntimeError("Actual SDPA backend could not be identified; qualification is not inherited")
        result = {"operators": keys, "compiled": model.runtime.compiled,
                  "input_shape": list(x.shape), "precision": model.runtime.precision,
                  "head_precision": model.runtime.head_precision,
                  "deterministic": torch.are_deterministic_algorithms_enabled()}
        result["sha256"] = digest(result)
        return result
    finally:
        model.zero_grad(set_to_none=True)
        restore_rng(saved_rng)
