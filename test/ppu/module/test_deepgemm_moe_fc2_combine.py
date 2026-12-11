"""Compare the complete routed W4A4 runner using identical weights and routes."""

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.ppu_deepgemm_moe import deep_moe_impl_fused
from sglang.srt.layers.moe.token_dispatcher.standard import Mxfp4RoutedInputPreQuant
from sglang.srt.layers.quantization.ppu_mxfp4_utils import downcast_to_mxfp4
from sglang.srt.utils import is_sail

pytestmark = pytest.mark.skipif(not is_sail(), reason="Requires PPU DeepGEMM")


def _inputs(hidden, intermediate, topk, prequantized):
    import deep_gemm

    torch.manual_seed(714)
    experts, tokens = 16, 37
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)

    def weight(n, k):
        w = torch.randint(
            0, 256, (experts, n, k // 2), device="cuda", dtype=torch.uint8
        )
        scale = torch.randint(
            119, 123, (experts, n, k // 32), device="cuda", dtype=torch.uint8
        )
        return w, deep_gemm.preprocess_mxfp4_scales(scale)

    w1, s1 = weight(2 * intermediate, hidden)
    w2, s2 = weight(hidden, intermediate)
    ids = torch.randint(0, experts, (tokens, topk), device="cuda", dtype=torch.int32)
    ids[::7] = -1
    ids[1::4, -1] = -1
    weights = torch.rand((tokens, topk), device="cuda")
    weights /= weights.sum(dim=1, keepdim=True)
    pre = None
    if prequantized:
        packed, scales = downcast_to_mxfp4(x, axis=1, enable_fused_moe=True)
        pre = Mxfp4RoutedInputPreQuant(packed, scales, hidden)
    return dict(
        hidden_states=pre.quant if pre is not None else x,
        w1=w1,
        w2=w2,
        w1_scale=s1,
        w2_scale=s2,
        topk_weights=weights,
        topk_ids=ids,
        block_shape=[0, 16],
        use_mxfp4=True,
        pre_quant_input=pre,
        activation="situ",
        gemm1_alpha=4.0,
        gemm1_limit=25.0,
        routed_scaling_factor=1.375,
    )


def _run(args, out, combine):
    with (
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.override(True),
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FC2_COMBINE_FUSED.override(combine),
    ):
        deep_moe_impl_fused(**args, out_hidden_states=out)


def _check(out, reference, ids, record_property, label):
    actual = out.float()
    ref = reference.float()
    error = actual - ref
    max_abs = error.abs().max().item()
    relative_l2 = (error.norm() / ref.norm()).item()
    record_property(label + "_max_abs", max_abs)
    record_property(label + "_relative_l2", relative_l2)
    assert relative_l2 < 0.005
    torch.testing.assert_close(
        actual, ref, rtol=0.015, atol=0.02 * ref.square().mean().sqrt().item()
    )
    assert torch.count_nonzero(actual[(ids < 0).all(dim=1)]) == 0


@pytest.mark.parametrize(
    "hidden,intermediate,topk,prequantized",
    [
        (256, 128, 2, False),
        (3584, 384, 16, True),
    ],
)
def test_full_routed_forward(hidden, intermediate, topk, prequantized, record_property):
    args = _inputs(hidden, intermediate, topk, prequantized)
    reference = torch.empty(
        (args["topk_ids"].shape[0], hidden), device="cuda", dtype=torch.bfloat16
    )
    _run(args, reference, False)
    out = torch.empty_like(reference)
    for run in range(2):
        _run(args, out, True)
        _check(out, reference, args["topk_ids"], record_property, f"run_{run}")


def test_graph_replay_with_changed_routes(record_property):
    args = _inputs(256, 128, 2, True)
    ids = args["topk_ids"]
    reference = torch.empty((ids.shape[0], 256), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(reference)
    # Warm both JIT paths before capture so the replay tests only the operator.
    _run(args, reference, False)
    _run(args, out, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(args, out, True)
    for run in range(2):
        ids.copy_(torch.where(ids >= 0, (ids + 3) % 16, ids))
        _run(args, reference, False)
        graph.replay()
        _check(out, reference, ids, record_property, f"replay_{run}")
