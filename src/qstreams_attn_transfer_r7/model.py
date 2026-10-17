"""Isolated main-head counterparts; no mutation of the accepted/running models."""
from __future__ import annotations

import torch
from torch import nn

from qstreams_attn_transfer.model import TransferDecoder
from qstreams_attn_transfer_r2.model import FullOutputFFNDecoder
from qstreams_v2_32.config import ModelConfig, RuntimeConfig
from qstreams_v2_32.types import Cache, LayerCache
from .config import VERSION, FULL_PARENT, PARENTS, parameter_count, removed_parameters, validate_choice
from .controllers import terminal_controller


class _MainReadout:
    def _trim_terminal(self, mode: str) -> None:
        self.main_mode = mode
        last = self.layers[-1]
        last.controllers[1] = terminal_controller(last.controllers[1])
        if hasattr(last, 'ffn_lora'):
            last.ffn_lora = nn.ModuleList()

    def transfer_identity(self) -> dict:
        identity = super().transfer_identity()
        full = PARENTS[self.main_mode] == FULL_PARENT
        identity.update(version=VERSION, mode=self.main_mode, parent_mode=PARENTS[self.main_mode],
            attention_mode=self.main_mode, family=str(self.variant),
            final_read='stream_zero_then_final_norm',
            post_write='host_unchanged_except_terminal_dead_outputs_removed',
            terminal_pruning={
                'last_ffn_only': True, 'attention_side_outputs_retained': full,
                'ffn_output_slots': [0], 'controller_output_slots': [0],
                'mhc_all_residual_logits_and_20_iterations_retained': str(self.variant) == 'MHC',
                'physical_removed_parameters': removed_parameters(
                    self.config, str(self.variant), self.main_mode, self.lora_rank or 16),
                'initializer': 'exact_parent_slices_no_resampling_or_scaling',
                'old_sum_or_untrimmed_checkpoint_accepted': False,
                'GPU_equivalence_pending': True},
            ffn_low_rank_branch_count_by_layer=[3 if full else 0]*(self.config.layers-1)+[0],
            ffn_low_rank_branch_count=3 if full and self.config.layers > 1 else 0,
            main_stream_is_fixed_slot_not_semantic_guarantee=True,
            parameters=parameter_count(self.config, str(self.variant), self.main_mode, self.lora_rank or 16),
            production_training_ready=False)
        return identity

    def _run(self, ids, past, use_cache, trace):
        offset = 0 if past is None else past.length
        positions = offset+torch.arange(ids.shape[1], device=ids.device)
        caches, traces = [], []
        with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=self.runtime.precision == 'bf16'):
            h = torch.stack([self.embedding(ids)]*4, -2)
            for i, layer in enumerate(self.layers):
                prior = None if past is None else past.layers[i].main
                h, kv, detail = self._generic_layer(layer, h, positions, prior, offset, trace)
                if use_cache:
                    caches.append(LayerCache(kv))
                if trace:
                    last = i == self.config.layers-1
                    if last:
                        detail['ffn_outputs'] = detail['ffn_outputs'][..., :1, :]
                    detail.update(streams_after_slots=[0] if last else [0, 1, 2, 3],
                        ffn_output_slots=[0] if last else [0, 1, 2, 3],
                        streams_after_attention_slots=[0, 1, 2, 3],
                        terminal_pruned=last, final_read='stream_zero_then_final_norm')
                    traces.append(detail)
            hidden = self.final_norm(h[..., 0, :])
        return hidden, Cache(caches, offset+ids.shape[1]) if use_cache else None, traces if trace else None


class BaseMainDecoder(_MainReadout, TransferDecoder):
    def __init__(self, config: ModelConfig, family: str, seed: int, runtime: RuntimeConfig) -> None:
        super().__init__(config, family, 'base', seed, runtime)
        self._trim_terminal('base_main')


class FullMainDecoder(_MainReadout, FullOutputFFNDecoder):
    def __init__(self, config: ModelConfig, family: str, seed: int, runtime: RuntimeConfig,
                 rank: int) -> None:
        super().__init__(config, family, FULL_PARENT, seed, runtime, lora_rank=rank)
        self._trim_terminal(FULL_PARENT+'_main')


def build_model(config: ModelConfig, family: str, mode: str, seed: int = 1001,
                runtime: RuntimeConfig | None = None, *, rank: int = 16) -> nn.Module:
    validate_choice(family, mode)
    config.validate()
    parameter_count(config, family, mode, rank)
    runtime = runtime or RuntimeConfig(micro_batch=32)
    # Pair old initialization exactly while preserving the caller's CPU RNG.
    with torch.random.fork_rng(devices=[]):
        if mode == 'base_main':
            return BaseMainDecoder(config, family, seed, runtime)
        return FullMainDecoder(config, family, seed, runtime, rank)
