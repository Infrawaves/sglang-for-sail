"""CPU contracts for Kimi-K3's PPU FP4 SiTU FC1 and NoPad FC2."""

import inspect
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.deep_gemm_wrapper import compile_utils, entrypoint
from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.moe.moe_runner import ppu_deepgemm_moe as ppu
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.quantization import mxfp4
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture
def stack(monkeypatch):
    cfg = MoeRunnerConfig(
        activation="situ",
        gemm1_alpha=4.0,
        gemm1_clamp_limit=25.0,
        gate_up_interleaved=False,
        inplace=False,
    )
    method = object.__new__(mxfp4.Mxfp4MoEMethod)
    method.use_deep_gemm = True
    method.use_marlin = method.use_mega_moe = method.with_bias = False
    method.use_deepgemm_mxfp4_w4a8 = False
    method.use_deepgemm_mxfp4_w4a16_mma = method.use_deepgemm_mxfp4_w4a16_valu = False
    method.runner = SimpleNamespace(
        runner_backend=MoeRunnerBackend.DEEP_GEMM,
        fused_func=ppu.fused_experts_none_to_deep_gemm,
        lora_enabled=False,
        run=lambda x, info: ppu.fused_experts_none_to_deep_gemm(x, info, cfg),
    )
    layer = torch.nn.Module()
    layer.moe_ep_size = 1
    layer.moe_runner_config = cfg
    layer.w13_weight = torch.arange(256, dtype=torch.uint8)[None, :, None].repeat(
        2, 1, 32
    )
    layer.w13_weight_scale = torch.full((2, 256, 2), 127, dtype=torch.uint8)
    rows = torch.arange(64, dtype=torch.uint8)[None, :, None]
    layer.w2_weight = rows.repeat(2, 1, 64)
    layer.w2_weight_scale = (rows + 100).repeat(2, 1, 4)

    def preprocess(mode, fuse_activation, w, s, *, swizzle_b=False):
        assert s.dtype == torch.uint8
        if swizzle_b:
            assert mode == "mxfp4" and not fuse_activation
            idx = (
                torch.arange(w.shape[1])
                .view(-1, 2, 4, 2, 2, 2)
                .permute(0, 3, 1, 4, 2, 5)
                .flatten()
            )
            sf = s[:, idx].view(torch.uint16).transpose(1, 2).contiguous()
            return w[:, idx], sf.transpose(1, 2)

        assert mode == "situ_w13" and fuse_activation

        def pack(x):
            return (
                x.view(x.shape[0], 2, -1, 4, 4, 2, x.shape[-1])
                .permute(0, 2, 4, 5, 3, 1, 6)
                .contiguous()
                .view_as(x)
            )

        return pack(w), pack(s).view(torch.uint16)

    dg = SimpleNamespace(
        PreprocessMode=SimpleNamespace(MXFP4="mxfp4", MXFP4_SITU_W13="situ_w13"),
        preprocess_weights_and_scales=Mock(side_effect=preprocess),
        preprocess_mxfp4_scales=lambda s: s.view(torch.uint16),
        moe_align_block_size=Mock(),
        m_grouped_gemm_fp4_fp4_bf16_nt_fused=Mock(),
        m_grouped_gemm_fp4_fp4_bf16_nt_nopad=Mock(),
    )
    hf = SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"])
    monkeypatch.setattr(mxfp4, "_is_sail", True)
    monkeypatch.setattr(mxfp4.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True)
    monkeypatch.setattr(mxfp4, "get_device_sm", lambda: 89)
    monkeypatch.setattr(mxfp4, "get_moe_a2a_backend", lambda: MoeA2ABackend.NONE)
    monkeypatch.setattr(
        mxfp4, "process_model_config", lambda: SimpleNamespace(hf_config=hf)
    )
    for name in (
        "PreprocessMode",
        "preprocess_mxfp4_scales",
        "preprocess_weights_and_scales",
    ):
        monkeypatch.setattr(mxfp4, name, getattr(dg, name), raising=False)
    monkeypatch.setattr(entrypoint, "deep_gemm", dg, raising=False)
    monkeypatch.setattr(entrypoint, "_is_sail", True)
    monkeypatch.setattr(entrypoint, "tuner", Mock(), raising=False)
    monkeypatch.setattr(compile_utils, "deep_gemm", dg, raising=False)
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    monkeypatch.setattr(ppu, "SGLANG_PROFILE_NVTX", False)
    with (
        envs.SGLANG_K3_FP4_FC1_FUSE_SITU_QUANT.override(True),
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.override(True),
    ):
        yield method, layer, dg, hf


@pytest.mark.parametrize(
    "case,swizzle_b",
    [
        ("off", True),
        ("other_model", True),
        ("ep", False),
        ("non_situ", True),
        ("different_beta", True),
        ("with_bias", False),
        ("lora", False),
        ("interleaved", True),
        ("no_fused_runner", False),
        ("tp_fused_off", True),
    ],
)
def test_unselected_fc1_layout_stays_split(stack, case, swizzle_b):
    method, layer, dg, hf = stack
    assert envs.SGLANG_K3_FP4_FC1_FUSE_SITU_QUANT.default is False
    if case == "other_model":
        hf.architectures = ["DeepseekV3ForCausalLM"]
    elif case == "ep":
        layer.moe_ep_size = 8
    elif case == "non_situ":
        layer.moe_runner_config.activation = "silu"
    elif case == "different_beta":
        layer.moe_runner_config.gemm1_alpha = 2.0
    elif case == "with_bias":
        method.with_bias = True
        layer.w13_weight_bias = torch.zeros((2, 256))
        layer.w2_weight_bias = torch.zeros((2, 64))
    elif case == "lora":
        method.runner.lora_enabled = True
    elif case == "interleaved":
        layer.moe_runner_config.gate_up_interleaved = True
    elif case == "no_fused_runner":
        method.runner.fused_func = None
    w = layer.w13_weight.clone()
    with (
        envs.SGLANG_K3_FP4_FC1_FUSE_SITU_QUANT.override(case != "off"),
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.override(case != "tp_fused_off"),
    ):
        method.process_weights_after_loading(layer)
    assert dg.preprocess_weights_and_scales.call_count == int(swizzle_b)
    assert torch.equal(layer.w13_weight, w)
    assert not getattr(layer, "_ppu_fp4_situ_quant", False)
    assert getattr(layer, "_ppu_fp4_w2_swizzle_b", False) is swizzle_b
    assert getattr(layer, "_derived_weight_cache_error", None) is None


def test_interleaved_layout_does_not_block_online_weight_updates(stack):
    method, layer, _, _ = stack
    method.process_weights_after_loading(layer)
    assert layer._ppu_fp4_situ_quant
    assert getattr(layer, "_derived_weight_cache_error", None) is None


def test_reject_incompatible_deepgemm_before_repacking(stack):
    method, layer, dg, _ = stack
    del dg.PreprocessMode.MXFP4_SITU_W13
    before = layer.w13_weight.clone()
    with pytest.raises(RuntimeError, match="MXFP4_SITU_W13"):
        method.process_weights_after_loading(layer)
    dg.preprocess_weights_and_scales.assert_not_called()
    assert torch.equal(layer.w13_weight, before)


def test_disabled_jit_rejected_before_interleaving(stack):
    method, layer, dg, _ = stack
    with (
        patch.object(mxfp4.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", False),
        pytest.raises(RuntimeError, match="SGLANG_ENABLE_JIT_DEEPGEMM"),
    ):
        method.process_weights_after_loading(layer)
    dg.preprocess_weights_and_scales.assert_not_called()
    assert layer.w13_weight_scale.dtype == torch.uint8


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_swizzles_w2_and_scales_once_without_fc1_fusion(stack, tp):
    method, layer, dg, _ = stack
    layer.moe_tp_size = tp
    with (
        envs.SGLANG_K3_FP4_FC1_FUSE_SITU_QUANT.override(False),
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.override(False),
    ):
        method.process_weights_after_loading(layer)
        method.process_weights_after_loading(layer)
    dg.preprocess_weights_and_scales.assert_called_once()
    assert layer._ppu_fp4_w2_swizzle_b
    assert not getattr(layer, "_ppu_fp4_situ_quant", False)
    assert layer.w13_weight[0, :4, 0].tolist() == [0, 1, 2, 3]
    assert layer.w2_weight[0, :4, 0].tolist() == [0, 1, 8, 9]
    assert layer.w2_weight[0, 32:36, 0].tolist() == [4, 5, 12, 13]
    sf = layer.w2_weight_scale.contiguous().view(torch.uint8)
    assert sf[0, :4, 0].tolist() == [100, 101, 108, 109]
    assert sf[0, 32:36, 0].tolist() == [104, 105, 112, 113]


def test_fc1_fusion_does_not_require_swizzled_w2(stack):
    method, layer, dg, _ = stack
    layer.w2_weight = layer.w2_weight[:, :56].contiguous()
    layer.w2_weight_scale = layer.w2_weight_scale[:, :56].contiguous()
    w2 = layer.w2_weight.clone()
    method.process_weights_after_loading(layer)
    dg.preprocess_weights_and_scales.assert_called_once()
    assert layer._ppu_fp4_situ_quant
    assert not getattr(layer, "_ppu_fp4_w2_swizzle_b", False)
    assert torch.equal(layer.w2_weight, w2)
    assert layer.w2_weight_scale.dtype == torch.uint16


def test_auto_runner_swizzles_w2_without_fc1_fusion(stack):
    method, layer, _, _ = stack
    method.use_deep_gemm = False
    method.runner.run = Mock()
    with envs.SGLANG_K3_FP4_FC1_FUSE_SITU_QUANT.override(False):
        method.process_weights_after_loading(layer)
        method.apply(layer, Mock())
    info = method.runner.run.call_args.args[1]
    assert info.w2_swizzle_b
    assert not info.fuse_fp4_situ_quant


@pytest.mark.parametrize("m,prequantized", [(1, False), (3, True)])
@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize(
    "config,register",
    [
        ((39, 16, 64, 128, 16, 32, 3), False),
        ((39, 32, 128, 128, 32, 32, 2), False),
        ((39, 32, 128, 128, 32, 64, 2), True),
        ((39, 256, 256, 128, 64, 64, 3), True),
    ],
)
def test_interleaved_fc1_feeds_nopad_in_decode_and_prefill(
    stack, m, prequantized, tp, config, register
):
    method, layer, dg, _ = stack
    layer.moe_tp_size = tp
    method.process_weights_after_loading(layer)
    method.process_weights_after_loading(layer)
    assert dg.preprocess_weights_and_scales.call_count == 2
    assert layer.w13_weight[0, :4, 0].tolist() == [0, 128, 8, 136]
    x = torch.empty((m, 64), dtype=torch.bfloat16)
    q = torch.empty((m, 32), dtype=torch.uint8)
    scale = torch.empty((m, 1), dtype=torch.uint16)
    ids = torch.tensor([[0, 1]], dtype=torch.int32).repeat(m, 1)
    routes = torch.arange(2 * m, dtype=torch.int32)
    rows = torch.tensor([m, m], dtype=torch.int32)
    metadata = (rows, object(), object(), object())
    dg.moe_align_block_size.return_value = (config, *metadata, routes, routes)
    activation = torch.empty((2 * m, 128), dtype=torch.bfloat16)
    packed = (
        torch.empty((2 * m, 64), dtype=torch.uint8),
        torch.empty((2, 2 * m), dtype=torch.uint16).t(),
    )
    submit = Mock()
    dispatch = ppu.StandardDispatchOutput(
        q if prequantized else x,
        None,
        (torch.ones_like(ids, dtype=torch.float32), ids, None),
        (
            ppu.Mxfp4RoutedInputPreQuant(q, scale, 64, submit_shared_rs=submit)
            if prequantized
            else None
        ),
    )
    with (
        envs.SGLANG_K3_FP4_FC1_FUSE_SITU_QUANT.override(False),
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.override(False),
        patch.object(
            ppu,
            "grouped_gemm_nt_f4f4fp4_situ_fused",
            inspect.unwrap(ppu.grouped_gemm_nt_f4f4fp4_situ_fused),
        ),
        patch.object(
            compile_utils, "deep_gemm_execution_hook", return_value=nullcontext()
        ) as hook,
        patch(
            "sglang.srt.layers.quantization.ppu_mxfp4_utils.downcast_to_mxfp4",
            side_effect=lambda x, axis, **kw: packed if x is activation else (q, scale),
        ) as quant,
        patch(
            "sglang.kernels.ops.activation.kimi_k3_situ_and_mul.situ_and_mul",
            return_value=activation,
        ) as packed_situ,
        patch.object(ppu, "situ_and_mul") as situ,
        patch.object(
            ppu,
            "grouped_gemm_nt_f4f4bf16_nopad",
            wraps=inspect.unwrap(ppu.grouped_gemm_nt_f4f4bf16_nopad),
        ) as fc2,
        patch.object(torch.cuda, "Event") as event,
        patch.object(ppu, "ep_gather") as gather,
    ):
        result = method.apply(layer, dispatch)
    assert quant.call_count == int(not prequantized) + int(not register)
    situ.assert_not_called()
    assert hook.call_args_list[0].kwargs["top_k"] == 2
    assert hook.call_args.kwargs == {"swizzle_b": True}
    dg.moe_align_block_size.assert_called_once_with(q, layer.w13_weight, ids)
    dg.m_grouped_gemm_fp4_fp4_bf16_nt_fused.assert_called_once()
    launch = dg.m_grouped_gemm_fp4_fp4_bf16_nt_fused.call_args
    assert launch.args[0][0] is q and launch.args[0][1] is scale
    assert launch.args[3:7] == metadata and launch.args[7] is config
    if register:
        packed_situ.assert_not_called()
        assert launch.kwargs["activation_type"] == "situ_w13"
        assert (launch.kwargs["situ_beta"], launch.kwargs["situ_linear_beta"]) == (
            4.0,
            25.0,
        )
        expected = launch.args[2], launch.kwargs["out_scale"]
    else:
        assert not launch.kwargs
        bf16 = launch.args[2]
        assert bf16.dtype == torch.bfloat16 and bf16.shape == (2 * m, 256)
        packed_situ.assert_called_once_with(bf16, None, 4.0, 25.0, packed_w13=True)
        quant.assert_called_with(activation, axis=1)
        expected = packed
    dg.m_grouped_gemm_fp4_fp4_bf16_nt_nopad.assert_called_once()
    nopad = dg.m_grouped_gemm_fp4_fp4_bf16_nt_nopad.call_args
    out, sf = nopad.args[0]
    assert nopad.args[1][0] is layer.w2_weight
    assert nopad.args[1][1] is layer.w2_weight_scale
    assert nopad.args[-1] is rows
    assert nopad.kwargs["swizzle_b"]
    if prequantized:
        fc2.assert_not_called()
        assert nopad.kwargs["layout_ready_event"] is event.return_value
        submit.assert_called_once_with(event.return_value)
    else:
        fc2.assert_called_once()
        assert "layout_ready_event" not in nopad.kwargs
        submit.assert_not_called()
    assert out is expected[0] and sf is expected[1]
    assert out.dtype == torch.uint8 and out.shape == (2 * m, 64)
    assert (
        sf.dtype == torch.uint16
        and sf.shape == (2 * m, 2)
        and sf.stride() == (1, 2 * m)
    )
    assert gather.call_args.kwargs["input_index"].shape == ids.shape
    assert result.hidden_states.shape == x.shape


def test_fc2_precompile_key_distinguishes_swizzled_weights():
    kind = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F4F4BF16_NOPAD
    with (
        patch.object(compile_utils, "_INITIALIZATION_DICT", {}),
        patch.object(compile_utils, "_BUILTIN_M_LIST", [1, 16384]),
        patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", True),
        patch.object(compile_utils, "_DO_COMPILE_ALL", True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(
            compile_utils, "_local_rank_compile_lock", return_value=nullcontext()
        ),
        patch.object(compile_utils, "_compile_deep_gemm_one_type_all") as compile_all,
    ):
        for options in ({}, {"swizzle_b": True}, {"swizzle_b": True}):
            compile_utils._maybe_compile_deep_gemm_one_type_all(
                kind, 3584, 192, 896, **options
            )
    assert compile_all.call_count == 2
    plain, swizzled = compile_all.call_args_list
    assert "swizzle_b" not in plain.kwargs and swizzled.kwargs["swizzle_b"]
    assert plain.kwargs["m_list"] == [1, 16384]
    assert swizzled.kwargs["m_list"] == [1, 16384, 896 * 128]


def test_situ_warmup_and_fake_shapes(stack):
    _, layer, dg, _ = stack
    kind = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F4F4FP4_SITU_FUSED
    kwargs = dict(max_m=3, n=256, k=32, num_groups=2, top_k=2)
    assert compile_utils._BaseWarmupExecutor.get_memory_requirement(kind, **kwargs) > 0
    large = (39, 256, 256, 128, 64, 64, 3)
    small = (39, 16, 64, 128, 16, 32, 3)
    dg.moe_align_block_size.side_effect = [
        (large, None, None, None, None, None, None),
        (small, None, None, None, None, None, None),
    ]
    empty, randint = torch.empty, torch.randint

    def on_cpu(fn):
        def call(*args, **kwargs):
            kwargs["device"] = "cpu"
            return fn(*args, **kwargs)

        return call

    with (
        patch.object(torch, "empty", on_cpu(empty)),
        patch.object(torch, "randint", on_cpu(randint)),
        patch.object(torch, "zeros", on_cpu(torch.zeros)),
    ):
        executor = compile_utils._BaseWarmupExecutor.create(kind, **kwargs)
        fc2_kind = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F4F4BF16_NOPAD
        fc2 = compile_utils._BaseWarmupExecutor.create(
            fc2_kind, max_m=6, n=64, k=64, num_groups=2, swizzle_b=True
        )
    fc2.execute(6)
    fc2.execute(7)
    dg.m_grouped_gemm_fp4_fp4_bf16_nt_nopad.assert_called_once()
    assert dg.m_grouped_gemm_fp4_fp4_bf16_nt_nopad.call_args.kwargs["swizzle_b"]
    executor.execute(3)
    assert not dg.moe_align_block_size.call_args.kwargs
    dg.m_grouped_gemm_fp4_fp4_bf16_nt_fused.assert_called_once()
    call = dg.m_grouped_gemm_fp4_fp4_bf16_nt_fused.call_args
    assert call.kwargs["activation_type"] == "situ_w13"
    assert call.args[2].shape == (6, 64) and call.kwargs["out_scale"].shape == (6, 2)
    executor.execute(1)
    call = dg.m_grouped_gemm_fp4_fp4_bf16_nt_fused.call_args
    assert not call.kwargs and call.args[-1] is small
    assert call.args[2].dtype == torch.bfloat16 and call.args[2].shape == (2, 256)
    fake = ppu._grouped_gemm_nt_f4f4fp4_situ_fused_fake(
        executor.lhs_q,
        executor.lhs_s,
        layer.w13_weight,
        layer.w13_weight_scale,
        executor.topk_ids,
    )
    assert fake[0].shape == (6, 64) and fake[1].stride() == (1, 6)
    assert [t.numel() for t in fake[2:]] == [2, 6, 6]


@pytest.mark.parametrize("m", [1, 2048, 16384])
def test_fp4_situ_registered_op_k31_tp8_layout(m):
    # Use the dispatcher to cover the registered fake, with no expert allocation.
    def meta(*shape, dtype):
        return torch.empty(shape, device="meta", dtype=dtype)

    out, sf, counts, inverse, ids = torch.ops.sglang.grouped_gemm_nt_f4f4fp4_situ_fused(
        meta(m, 1792, dtype=torch.uint8),
        meta(m, 56, dtype=torch.uint16),
        meta(896, 768, 1792, dtype=torch.uint8),
        meta(896, 56, 768, dtype=torch.uint16).transpose(1, 2),
        meta(m, 16, dtype=torch.int32),
    )
    assert out.shape == (16 * m, 192) and out.is_contiguous()
    assert sf.shape == (16 * m, 6) and sf.stride() == (1, 16 * m)
    assert out.dtype == torch.uint8 and sf.dtype == torch.uint16
    assert counts.shape == (896,)
    assert ids.shape == inverse.shape == (16 * m,)
    w2 = meta(896, 3584, 192, dtype=torch.uint8)
    sfb = meta(896, 6, 3584, dtype=torch.uint16).transpose(1, 2)
    result = meta(16 * m, 3584, dtype=torch.bfloat16)
    torch.ops.sglang.grouped_gemm_nt_f4f4bf16_nopad(
        out, sf, w2, sfb, None, result, ids, counts, swizzle_b=True
    )


def test_empty_situ_batch_skips_launch(stack):
    method, layer, dg, _ = stack
    method.process_weights_after_loading(layer)
    dispatch = ppu.StandardDispatchOutput(
        torch.empty((0, 64), dtype=torch.bfloat16),
        None,
        (torch.empty(0, 2), torch.empty((0, 2), dtype=torch.int32), None),
    )
    result = method.apply(layer, dispatch)
    assert result.hidden_states.shape == (0, 64)
    dg.moe_align_block_size.assert_not_called()
    dg.m_grouped_gemm_fp4_fp4_bf16_nt_fused.assert_not_called()
