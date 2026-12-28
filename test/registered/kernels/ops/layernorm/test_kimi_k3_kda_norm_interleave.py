"""Compare fused KDA gated RMSNorm with explicit CP row reordering."""

import sys

import pytest
import torch

from sglang.srt.utils.common import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=10, suite="stage-a-test-1-gpu-ppu")

pytestmark = pytest.mark.skipif(
    not is_sail() or torch.cuda.get_device_capability() != (8, 9),
    reason="K3.1 PPU kernels require ZW-M890P",
)


def _random(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize(
    "cp,rows,heads,eps",
    [(2, 17, 3, 1e-6), (4, 129, 8, 1e-5), (8, 2048, 12, 1e-5)],
)
@torch.inference_mode()
def test_gated_norm_interleave(cp, rows, heads, eps):
    from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
    from sglang.kernels.ops.layernorm.k3_kda_norm import kimi_k3_kda_norm_interleave

    torch.manual_seed(42)
    width = heads * 128
    packed = (4 * width + 128 + heads + 15) // 16 * 16
    gate = _random(cp * rows, packed)[:, 3 * width : 4 * width]
    norm = FusedRMSNormGated(128, eps=eps, activation="sigmoid").cuda().bfloat16()
    norm.weight.normal_()
    data = _random(cp * rows, width)
    got = kimi_k3_kda_norm_interleave(data, gate, norm.weight, cp_size=cp, eps=eps)
    ref = norm(data.view(-1, heads, 128), gate.view(-1, heads, 128))
    ref = ref.view(rows, cp, -1).transpose(0, 1).reshape_as(data)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
