"""K3.1 PPU sigmoid-gated RMSNorm with rank-major CP output."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.common import is_sail_runtime


@cache_once
def _jit_module():
    return load_jit(
        "kimi_k3_kda_norm_interleave",
        cuda_files=["kimi_k3/kda_norm_interleave.cuh"],
        cuda_wrappers=[("run", "kda_norm_interleave")],
    )


def kimi_k3_kda_norm_interleave(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    cp_size: int,
    eps: float,
) -> torch.Tensor | None:
    """Fuse sigmoid-gated RMSNorm and rank-major store for unpadded CP shards."""
    if not (
        is_sail_runtime()
        and x.is_cuda
        and x.dtype == gate.dtype == weight.dtype == torch.bfloat16
        and x.ndim == 2
        and gate.shape == x.shape
        and weight.shape == (128,)
        and x.shape[1] % 128 == 0
        and cp_size > 0
        and x.shape[0] % cp_size == 0
        and x.is_contiguous()
        and weight.is_contiguous()
        and gate.stride(1) == 1
        and gate.stride(0) % 8 == 0
        and (x.data_ptr() | gate.data_ptr() | weight.data_ptr()) % 16 == 0
    ):
        return None
    out = torch.empty_like(x)
    if x.numel():
        _jit_module().run(x, gate, weight, out, cp_size, eps)
    return out
