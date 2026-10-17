"""Frozen cache arithmetic with the already-approved uniform28/30GiB guards."""
import torch


def memory_check():
    if torch.cuda.is_initialized() and (torch.cuda.max_memory_allocated() >= 28*2**30 or
                                       torch.cuda.max_memory_reserved() >= 30*2**30):
        raise torch.cuda.OutOfMemoryError('R7 whole-worker28/30GiB memory cap')


@torch.no_grad()
def cached_logits(model, ids, parts, *, check=lambda: None, head_chunk=2048):
    if sum(parts) != ids.shape[1] or min(parts) < 1:
        raise ValueError('Invalid cache partition')
    cache = None; offset = 0; hidden = []
    for count in parts:
        check()
        out = model(ids[:, offset:offset+count], cache=cache, use_cache=True)
        hidden.append(out.hidden); cache = out.cache; offset += count
        if ids.is_cuda: memory_check()
    features = torch.cat(hidden, dim=1); flat = features.flatten(0, 1); logits = []
    for start in range(0, len(flat), head_chunk):
        check(); logits.append(model.logits(flat[start:start+head_chunk]).cpu())
        if ids.is_cuda: memory_check()
    return torch.cat(logits, dim=0).reshape(*ids.shape, -1), cache
