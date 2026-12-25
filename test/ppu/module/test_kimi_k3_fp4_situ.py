"""Compare the small-M packed-W13 path to the original three PPU kernels."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires PPU")
def test_situ_w13_small_m():
    from sglang.srt.utils import get_device_sm, is_sail

    if not is_sail() or get_device_sm() != 89:
        pytest.skip("requires SAIL SM89")

    import deep_gemm as dg

    from sglang.kernels.ops.activation import situ_and_mul
    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import _run_fp4_situ_fc1
    from sglang.srt.layers.quantization.ppu_mxfp4_utils import downcast_to_mxfp4

    torch.manual_seed(1937)
    n, k = 768, 1792

    def random_bytes(*shape):
        return torch.randint(256, shape, device="cuda", dtype=torch.uint8)

    def raw_scales(*shape):
        return torch.randint(121, 128, shape, device="cuda", dtype=torch.uint8)

    w = random_bytes(16, n, k)
    s = raw_scales(16, n, k // 16)
    packed = dg.preprocess_weights_and_scales(
        dg.PreprocessMode.MXFP4_SITU_W13, True, w, s
    )
    x = (random_bytes(1, k), raw_scales(1, k // 16).view(torch.uint16))
    # One route per expert removes any atomic scatter ordering ambiguity.
    ids = torch.arange(15, -1, -1, device="cuda", dtype=torch.int32)[None, :]
    cfg, counts, meta, tokens, blocks, inv, experts = dg.moe_align_block_size(
        x[0], w, ids
    )
    assert cfg[1:] == (16, 64, 128, 16, 32, 3)
    ref = (w, dg.preprocess_mxfp4_scales(s))
    bf16 = torch.empty((ids.numel(), n), device="cuda", dtype=torch.bfloat16)

    def verify(actual):
        dg.m_grouped_gemm_fp4_fp4_bf16_nt_fused(
            x, ref, bf16, counts, meta, tokens, blocks, cfg
        )
        y = situ_and_mul(bf16, None, 4.0, 25.0)
        data, scales = downcast_to_mxfp4(y, axis=1)
        for expected, result in zip((data, scales, counts, inv, experts), actual):
            assert expected.stride() == result.stride()
            assert torch.equal(
                expected.contiguous().view(torch.uint8),
                result.contiguous().view(torch.uint8),
            )

    verify(_run_fp4_situ_fc1(x, packed, ids))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run_fp4_situ_fc1(x, packed, ids)
    x[0].random_(0, 256)
    graph.replay()
    verify(captured)
