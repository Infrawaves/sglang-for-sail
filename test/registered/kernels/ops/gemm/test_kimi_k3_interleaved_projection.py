"""KDA consumes all four projection outputs in sequence order."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.utils.common import is_sail
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def test_projection_requires_dense_weights():
    from sglang.srt.models import kimi_k3

    eligible = kimi_k3.KimiK3DeltaAttention._can_project_rank_major
    x = torch.empty(16, 64)
    layer = SimpleNamespace(
        use_full_rank_gate=False,
        use_fused_input_projection=True,
        _bfa_w=torch.empty(32, 64),
        _bfa_scale=None,
    )
    assert not eligible(layer, x)
    layer.use_full_rank_gate = True
    layer._bfa_scale = torch.ones(1)
    assert not eligible(layer, x)
    layer._bfa_scale = layer._bfa_w = None
    assert not eligible(layer, x)


@pytest.mark.skipif(not is_sail(), reason="PPU DeepGEMM required")
@pytest.mark.parametrize(
    "tokens,cp_size", [(2048, 2), (2048, 4), (2048, 8), (16384, 8)]
)
@pytest.mark.parametrize("fused", [True, False])
@torch.inference_mode()
def test_interleaved_projection(tokens, cp_size, fused):
    from sglang.srt.models import kimi_k3

    if torch.cuda.get_device_name() != "ZW-M890P":
        pytest.skip("requires the DeepGEMM interleaved epilogue on M890P")

    torch.manual_seed(42)

    # Small integer operands keep the dot products exact across reduction orders.
    def operand(rows, cols):
        return torch.randint(
            -1, 2, (rows, cols), device="cuda", dtype=torch.int8
        ).bfloat16()

    layer = SimpleNamespace(
        use_full_rank_gate=True,
        use_fused_input_projection=fused,
        _bfa_alt_stream=None,
        _bfa_scale=None,
        _bfa_w=operand(6288 if fused else 144, 7168),
        _bfa_fa_size=128,
        _bfa_b_size=12,
        _bfa_f_b_w=operand(1536, 128),
        split_sizes=[4608, 1536],
    )
    if not fused:
        weight = operand(6144, 7168)
        layer.fused_qkvg_proj = Mock(
            weight=weight, side_effect=lambda x: (x @ weight.T, None)
        )
    x = operand(tokens, 7168)
    seq = x.view(cp_size, tokens // cp_size, -1).transpose(0, 1).reshape_as(x)
    project = kimi_k3.KimiK3DeltaAttention.forward_qkvbfg_fused
    expected = project(layer, seq)
    actual = project(layer, x, interleave_cp_size=cp_size)
    for got, ref in zip(actual, expected, strict=True):
        assert got.stride() == ref.stride()
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
