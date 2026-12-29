"""Check PPU KDA prefill output planes and convolution state against Triton."""

import sys
from itertools import accumulate

import pytest
import torch

from sglang.srt.utils.common import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=20, suite="stage-a-test-1-gpu-ppu")

pytestmark = pytest.mark.skipif(
    not is_sail() or torch.cuda.get_device_capability() != (8, 9),
    reason="K3.1 PPU kernels require ZW-M890P",
)


def _random(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize("has_state", [True, False])
@pytest.mark.parametrize(
    "lens,width,stride",
    [
        ([16384], 1536, 6288),
        ([512], 1536, 6288),
        ([257], 512, 2048),
        ([1, 2, 127], 384, 1152),
        ([17, 127, 511, 1023], 1024, 4224),
        ([4096, 4096], 1536, 6288),
    ],
)
def test_strided_conv_state(has_state, lens, width, stride):
    from sglang.kernels.ops.mamba._ppu_kda_conv import _try_ppu_kda_conv4
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

    torch.manual_seed(616)
    channels = width * 3
    x = _random(sum(lens), stride)[:, :channels]
    x[::11].zero_()
    w = torch.randn(channels, 4, device="cuda", dtype=torch.float32)
    state = _random(len(lens) + 2, 3, channels)
    ref_state = state.clone()
    indices = torch.arange(len(lens), 0, -1, device="cuda", dtype=torch.int32)
    initial = torch.full((len(lens),), has_state, device="cuda", dtype=torch.bool)
    initial[1::2] = not has_state
    offsets = torch.tensor([0, *accumulate(lens)], device="cuda", dtype=torch.int32)
    actual = _try_ppu_kda_conv4(
        x=x,
        weight=w,
        states=state,
        indices=indices,
        initial=initial,
        query_start_loc=offsets,
        seq_lens_cpu=lens,
    )
    expected = causal_conv1d_fn(
        x.T,
        w,
        None,
        conv_states=ref_state.transpose(-1, -2),
        query_start_loc=offsets,
        seq_lens_cpu=lens,
        cache_indices=indices,
        has_initial_state=initial,
        activation="silu",
    ).T
    for plane, ref in zip(actual.unbind(), expected.chunk(3, dim=1), strict=True):
        assert plane.is_contiguous()
        assert torch.equal(plane.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(state.view(torch.int16), ref_state.view(torch.int16))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
