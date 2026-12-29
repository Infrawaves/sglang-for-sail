"""Kimi-K3 attention-input AllGather + BF16 projection on PPU."""

from __future__ import annotations

import logging
from contextvars import ContextVar
from typing import NamedTuple

import torch

from sglang.srt.layers.layer_boundary.layout import TokenAxis
from sglang.srt.runtime_context import (
    get_forward,
    get_schedule,
    max_prefill_buffer_tokens,
)

logger = logging.getLogger(__name__)


class FusedQKVProjOutput(NamedTuple):
    hidden_states: torch.Tensor
    output: torch.Tensor


_FUSED_QKV_PROJECTION = ContextVar("k3_fused_qkv_projection", default=None)


def fused_qkv_projection(hidden_states: torch.Tensor):
    fused = _FUSED_QKV_PROJECTION.get()
    if fused is not None and hidden_states is fused.hidden_states:
        return fused.output
    return None


def clear_fused_qkv_projection():
    _FUSED_QKV_PROJECTION.set(None)


class K3SPAgGemmFusionManager:
    """One symmetric workspace shared by this model's attention layers."""

    def __init__(self, group, token_axis: TokenAxis, hidden_size: int):
        self.group = group
        self.token_axis = token_axis
        self.hidden_size = hidden_size
        self.workspace = None
        self.dispatch_tables = {}
        self._projections = {}

    def prepare(self):
        if self.workspace is not None:
            return
        import deep_gemm

        from sglang.srt.distributed.parallel_state import in_the_same_node_as

        if not all(in_the_same_node_as(self.group.cpu_group, source_rank=0)):
            logger.warning("K3 AG + GEMM requires a single-node group, using native AG")
            return
        capacity = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
        if self.token_axis is TokenAxis.ATTN_CP:
            from sglang.srt.layers.cp.padding import get_cp_padding_align_size
            from sglang.srt.utils.common import round_up

            capacity = round_up(
                capacity, self.group.world_size * get_cp_padding_align_size()
            )
        with torch.inference_mode(False), torch.cuda.device(self.group.device):
            self.workspace = deep_gemm.get_workspace_for_all_gather_gemm(
                self.group.device_group, capacity, self.hidden_size
            )
        logger.info(
            "K3 AG + GEMM prepared for %s, %d ranks, %d tokens",
            self.token_axis,
            self.group.world_size,
            capacity,
        )

    def _dispatch_for(self, m, n):
        if n not in self.dispatch_tables:
            from sglang.kernels.ops.communication.ag_gemm import load_dispatch_table

            device = (
                torch.cuda.get_device_name(self.group.device)
                .replace(" ", "_")
                .replace("/", "_")
            )
            self.dispatch_tables[n] = load_dispatch_table(
                self.group.world_size, self.hidden_size, n, device
            )
        table = self.dispatch_tables[n]
        return None if table is None else table.select(m)

    def projection(self, m, n):
        if self.workspace is None or m > self.workspace.num_max_rows:
            return None
        key = (m, n)
        if key not in self._projections:
            # A new plan rendezvous and CE priming belong to eager warmup.
            if torch.cuda.is_current_stream_capturing():
                return None
            # Bucket only the decision. CE addresses, flags and the GEMM still
            # use the exact number of rows passed to this invocation.
            if self._dispatch_for(m, n) is None:
                self._projections[key] = None
                return None
            with torch.inference_mode(False):
                self._projections[key] = self.workspace.prepare_bf16_projection(
                    m, n, interleave=self.token_axis is TokenAxis.ATTN_CP
                )
        return self._projections[key]


class FusedAttnInputGather:
    def __init__(self, manager, attn, *, is_kda):
        self.manager = manager
        self.attn = attn
        self.is_kda = is_kda

    def _weight(self):
        # The merged buffer is installed after layer construction, during load.
        if self.is_kda:
            if self.attn._bfa_scale is not None or self.attn._bfa_w is None:
                return None
            if self.attn.use_fused_input_projection:
                return self.attn._bfa_w

        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        proj = (
            self.attn.fused_qkvg_proj
            if self.is_kda
            else self.attn.fused_qkv_a_proj_with_mqa
        )
        if (
            not isinstance(proj.quant_method, UnquantizedLinearMethod)
            or proj.bias is not None
            or proj.skip_bias_add
            or proj.scheme is not None
        ):
            return None
        return proj.weight

    def prepare(self, local, forward_batch):
        if (
            not forward_batch.forward_mode.is_context_parallel_extend()
            or get_forward().sp_active
            or local.dtype != torch.bfloat16
            or not local.shape[0]
        ):
            return None
        m = local.shape[0] * self.manager.group.world_size
        if self.manager.token_axis is TokenAxis.ATTN_CP:
            from sglang.srt.layers.cp.interleave import is_interleave_extend

            meta = forward_batch.attn_cp_metadata
            if (
                not is_interleave_extend(forward_batch)
                or meta.gather_index is not None
                or not 0 < meta.total_seq_lens <= m
            ):
                return None
        # Reuse the dense safety checks. Only the AG table decides whether
        # to fuse: the dense table measures a different pair of operations.
        from sglang.srt.layers.quantization.unquant import (
            _is_k_major_bf16_dense,
            _is_ppu_bf16_dense_arch_allowed,
            _ppu_bf16_dense_enabled,
        )

        weight = self._weight()
        if (
            weight is None
            or not _ppu_bf16_dense_enabled()
            or not _is_ppu_bf16_dense_arch_allowed()
            or not _is_k_major_bf16_dense(local, weight, None)
        ):
            return None
        if self.is_kda and not self.attn.use_fused_input_projection:
            if not _is_k_major_bf16_dense(local, self.attn._bfa_w, None):
                return None
        return self.manager.projection(m, weight.shape[0])

    def gather(self, projection):
        x = projection.gathered_input
        weight = self._weight()
        output = x.new_empty((x.shape[0], weight.shape[0]))
        projection(weight, output)
        _FUSED_QKV_PROJECTION.set(FusedQKVProjOutput(x, output))
        return x
