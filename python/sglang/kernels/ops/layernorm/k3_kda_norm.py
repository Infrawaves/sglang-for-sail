"""K3.1 PPU sigmoid-gated RMSNorm with rank-major CP output."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _jit_module():
    return load_jit(
        "kimi_k3_kda_norm_interleave",
        cuda_files=["kimi_k3/kda_norm_interleave.cuh"],
        cuda_wrappers=[("run", "kda_norm_interleave")],
    )


def can_use_kda_norm_interleave(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor
) -> bool:
    return (
        weight.numel() == 128
        and x.dtype == gate.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and gate.stride(1) == 1
        and (gate.stride(0) | gate.storage_offset() | x.storage_offset()) % 8 == 0
    )


def kimi_k3_kda_norm_interleave(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    cp_size: int,
    eps: float,
) -> torch.Tensor:
    """Fuse sigmoid-gated RMSNorm and rank-major store for unpadded CP shards."""
    out = torch.empty_like(x)
    if x.numel():
        _jit_module().run(x, gate, weight, out, cp_size, eps)
    return out
