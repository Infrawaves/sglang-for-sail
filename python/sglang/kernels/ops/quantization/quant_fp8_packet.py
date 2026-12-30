from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_quant_fp8_packet_module(k: int, world: int, num_sms: int) -> Module:
    import deep_gemm

    args = make_cpp_args(k, world, num_sms)
    include = Path(deep_gemm.__file__).parent / "include"
    return load_jit(
        "quant_fp8_packet",
        *args,
        cuda_files=["gemm/quant_fp8_packet.cuh"],
        cuda_wrappers=[("quant_fp8_packet", f"quant_fp8_packet<{args}>")],
        extra_cuda_cflags=["-DSGL_PER_TOKEN_QUANT_SAIL"],
        extra_include_paths=[str(include), *map(str, include.glob("actlize_*"))],
    )


@register_custom_op(
    op_name="quant_fp8_packet",
    mutates_args=["packet", "state"],
)
def quant_fp8_packet(
    input: torch.Tensor,
    packet: torch.Tensor,
    state: torch.Tensor,
    rank: int,
    world: int,
    num_sms: int,
    ready_chunks: int,
) -> None:
    """Write the local E4M3 rows and scales and prepare CE in one launch."""
    module = _jit_quant_fp8_packet_module(input.shape[1], world, num_sms)
    module.quant_fp8_packet(input, packet, state, rank, ready_chunks)
