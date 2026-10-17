"""R3 with only the final readout changed to stream zero; CPU prototype.

Initialization and every layer come directly from the immutable R3 model.
The forward loop is kept explicit to avoid retaining traces or installing a
runtime hook for readout. An AST test checks that only its final read differs.
"""
import torch
from torch.nn import functional as F

from qstreams_attn_transfer.config import QKV_SLOTS
from qstreams_attn_transfer_r3.model import JointFFNDecoder
from qstreams_v2_32.model import attend, rope
from qstreams_v2_32.types import Cache, KV, LayerCache
from .config import MODE, VERSION, readout_gradient_contract


class MainReadoutJointFFNDecoder(JointFFNDecoder):
    def method_identity(self) -> dict:
        identity = super().method_identity()
        identity.update(version=VERSION, mode=MODE,
                        final_read='stream_zero_then_final_norm',
                        readout_gradient_contract=readout_gradient_contract(self.config))
        return identity

    def _run(self, ids, past, use_cache, trace):
        offset = 0 if past is None else past.length
        positions = offset + torch.arange(ids.shape[1], device=ids.device)
        caches, traces = [], []
        c = self.config
        with torch.autocast(ids.device.type, dtype=torch.bfloat16,
                            enabled=self.runtime.precision == 'bf16'):
            h = torch.stack([self.embedding(ids)]*4, -2)
            for i, layer in enumerate(self.layers):
                before = h
                tensors = [F.linear(layer.attention_norm(h[..., slot, :]),
                                    layer.qkv.weight[j*c.width:(j+1)*c.width])
                           for j, slot in enumerate(QKV_SLOTS)]
                q, k, v = [t.reshape(*t.shape[:2], c.heads, c.width//c.heads).transpose(1, 2)
                           for t in tensors]
                q0, k0, v0 = q, k, v
                q, k = rope(q, positions, c.rope_theta), rope(k, positions, c.rope_theta)
                if past is not None:
                    prior = past.layers[i].main
                    k, v = torch.cat((prior.key, k), -2), torch.cat((prior.value, v), -2)
                a = attend(q, k, v, offset, reference=self.reference_attention).transpose(1, 2).flatten(-2)
                updates = torch.stack([m(a).to(h.dtype) for m in (layer.output, *layer.side_outputs)], -2)
                after = h + updates
                ffn_updates = layer.joint_ffn(layer.ffn_norm(after)).to(h.dtype)
                h = after + ffn_updates
                if use_cache:
                    caches.append(LayerCache(KV(k, v)))
                if trace:
                    traces.append({'q': q0, 'k': k0, 'v': v0, 'rotated_q': q, 'visible_k': k,
                                   'streams_before': before, 'streams_after_attention': after,
                                   'streams_after': h, 'attention_updates': updates,
                                   'ffn_updates': ffn_updates, 'ffn_outputs': ffn_updates,
                                   'attention_read_slots': QKV_SLOTS, 'side_writes_active': True})
            hidden = self.final_norm(h[..., 0, :])
        return hidden, Cache(caches, offset+ids.shape[1]) if use_cache else None, traces if trace else None
