import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call, patch, sentinel

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner import ppu_deepgemm_moe as moe
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo
from sglang.srt.layers.moe.token_dispatcher.standard import (
    Mxfp4RoutedInputPreQuant,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "tp_fused,combine,w4a4,bias,use_atomic",
    [
        (True, True, True, None, True),
        (True, False, True, None, False),
        (False, True, True, None, False),
        (True, True, False, None, False),
        (True, True, True, torch.zeros(2, 64), False),
    ],
)
def test_fc2_dispatch(tp_fused, combine, w4a4, bias, use_atomic):
    x = torch.empty(2, 64, dtype=torch.bfloat16)
    q = torch.empty(2, 32, dtype=torch.uint8)
    scales = torch.empty(2, 1, dtype=torch.uint16)
    weight = torch.empty(2, 128, 32, dtype=torch.uint8)
    ids = torch.tensor([[0], [1]], dtype=torch.int32)
    weights = torch.ones(2, 1)
    rows = torch.tensor([1, 1], dtype=torch.int32)
    old_metadata = rows, ids.flatten(), ids.flatten()
    with (
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.override(tp_fused),
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FC2_COMBINE_FUSED.override(combine),
        patch.object(moe, "SGLANG_PROFILE_NVTX", False),
        patch(
            "sglang.srt.layers.quantization.ppu_mxfp4_utils.downcast_to_mxfp4",
            return_value=(q, scales),
        ),
        patch.object(moe, "situ_and_mul", return_value=x),
        patch.object(
            moe,
            "deepgemm_moe_permute",
            return_value=(q, scales, ids.flatten(), ids, rows),
        ),
        patch.object(moe, "grouped_gemm_nt_f4f4bf16_fused", return_value=old_metadata),
        patch.object(
            moe, "grouped_gemm_nt_bf16bf16bf16_fused", return_value=old_metadata
        ),
        patch.object(moe, "grouped_gemm_nt_f4f4bf16_nopad") as old_fp4,
        patch.object(moe, "grouped_gemm_nt_bf16bf16bf16_nopad"),
        patch.object(moe, "ep_gather") as gather,
        patch.object(
            moe,
            "grouped_gemm_nt_f4f4bf16_fused_with_topk",
            return_value=(
                rows,
                sentinel.offsets,
                sentinel.token_ids,
                sentinel.topk_ids,
                sentinel.counters,
            ),
        ) as fc1,
        patch.object(moe, "grouped_gemm_nt_f4f4bf16_fc2_combine") as fc2,
    ):
        moe.deep_moe_impl_fused(
            x,
            weight,
            weight[:, :64],
            scales,
            scales,
            weights,
            ids,
            block_shape=[0, 16],
            use_mxfp4=w4a4,
            b2=bias,
            activation="situ",
        )
    if use_atomic:
        fc1.assert_called_once()
        assert fc1.call_args.args[-1] is ids
        fc2.assert_called_once()
        (
            _,
            _,
            _,
            _,
            actual_rows,
            actual_offsets,
            actual_token_ids,
            actual_topk_ids,
            actual_weights,
            actual_accum,
            out,
            actual_counters,
            scale,
        ) = fc2.call_args.args
        assert actual_rows is rows
        assert actual_offsets is sentinel.offsets
        assert actual_token_ids is sentinel.token_ids
        assert actual_topk_ids is sentinel.topk_ids
        assert actual_weights is weights
        assert actual_accum.dtype == torch.float32 and actual_accum.shape == x.shape
        assert out is x
        assert actual_counters is sentinel.counters
        assert scale == 1.0
        old_fp4.assert_not_called()
        gather.assert_not_called()
    else:
        fc1.assert_not_called()
        fc2.assert_not_called()
        gather.assert_called_once()


@pytest.mark.parametrize(
    "prequantized,inplace", [(False, False), (False, True), (True, True), (True, False)]
)
def test_runner_output_buffer(prequantized, inplace):
    x = torch.empty(2, 64, dtype=torch.bfloat16)
    q = torch.empty(2, 32, dtype=torch.uint8)
    scale = torch.empty(2, 1, dtype=torch.uint16)
    callback = Mock()
    pre = Mxfp4RoutedInputPreQuant(q, scale, 64, submit_shared_rs=callback)
    topk = StandardTopKOutput(
        torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int32), None
    )
    dispatch = StandardDispatchOutput(
        q if prequantized else x, None, topk, pre if prequantized else None
    )
    config = MoeRunnerConfig(
        layer=SimpleNamespace(moe_ep_size=1, moe_tp_size=8), inplace=inplace
    )
    quant = DeepGemmMoeQuantInfo(
        w13_weight=torch.empty(2, 128, 32, dtype=torch.uint8),
        w2_weight=torch.empty(2, 64, 32, dtype=torch.uint8),
        use_mxfp4=True,
        block_shape=[0, 16],
        w13_scale=scale,
        w2_scale=scale,
    )
    with patch.object(moe, "deep_moe_impl_fused") as impl:
        out = moe.fused_experts_none_to_deep_gemm(dispatch, quant, config).hidden_states
    assert out.shape == x.shape and out.dtype == torch.bfloat16
    assert out is impl.call_args.kwargs["out_hidden_states"]
    assert (out is dispatch.hidden_states) == (inplace and not prequantized)
    assert impl.call_args.kwargs["pre_quant_input"] is dispatch.hidden_states_pre_quant


def test_switch_off_keeps_legacy_fc2_and_shared_rs():
    q = torch.empty((2, 32), dtype=torch.uint8)
    scales = torch.empty((2, 1), dtype=torch.uint16)
    out = torch.empty((2, 64), dtype=torch.bfloat16)
    w1 = torch.empty((2, 128, 32), dtype=torch.uint8)
    ids = torch.tensor([[0], [1]], dtype=torch.int32)
    rows = torch.tensor([1, 1], dtype=torch.int32)
    calls = Mock()
    pre = Mxfp4RoutedInputPreQuant(q, scales, 64, submit_shared_rs=calls.shared_rs)
    with (
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.override(True),
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FC2_COMBINE_FUSED.override(False),
        patch.object(
            moe,
            "grouped_gemm_nt_f4f4bf16_fused",
            return_value=(rows, ids.flatten(), ids.flatten()),
        ),
        patch.object(moe, "situ_and_mul", return_value=out),
        patch(
            "sglang.srt.layers.quantization.ppu_mxfp4_utils.downcast_to_mxfp4",
            return_value=(q, scales),
        ),
        patch.object(torch.cuda, "Event", return_value=sentinel.ready),
        patch.object(
            moe.deep_gemm_wrapper, "grouped_gemm_nt_f4f4bf16_nopad", calls.nopad
        ),
        patch.object(moe, "ep_gather", calls.gather),
    ):
        moe.deep_moe_impl_fused(
            q,
            w1,
            w1[:, :64],
            scales,
            scales,
            torch.ones(2, 1),
            ids,
            activation="situ",
            block_shape=[0, 16],
            use_mxfp4=True,
            pre_quant_input=pre,
            out_hidden_states=out,
        )
    assert [item[0] for item in calls.mock_calls] == ["nopad", "shared_rs", "gather"]
    assert calls.nopad.call_args.kwargs["layout_ready_event"] is sentinel.ready
    calls.shared_rs.assert_called_once_with(sentinel.ready)
    assert (
        calls.gather.call_args.kwargs["input_tensor"] is calls.nopad.call_args.args[3]
    )
    assert calls.gather.call_args.kwargs["output_tensor"] is out


def test_shared_rs_submitted_after_fc2_launch():
    q = torch.empty((2, 32), dtype=torch.uint8)
    scales = torch.empty((2, 1), dtype=torch.uint16)
    out = torch.empty((2, 64), dtype=torch.bfloat16)
    w1 = torch.empty((2, 128, 32), dtype=torch.uint8)
    w2 = w1[:, :64]
    ids = torch.tensor([[0], [1]], dtype=torch.int32)
    weights = torch.ones(2, 1)
    rows = torch.tensor([1, 1], dtype=torch.int32)
    calls = Mock()
    pre = Mxfp4RoutedInputPreQuant(q, scales, 64, submit_shared_rs=calls.submit)
    with (
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.override(True),
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FC2_COMBINE_FUSED.override(True),
        patch.object(
            moe,
            "grouped_gemm_nt_f4f4bf16_fused_with_topk",
            return_value=(
                rows,
                sentinel.offsets,
                sentinel.token_ids,
                sentinel.topk_ids,
                sentinel.counters,
            ),
        ),
        patch.object(moe, "situ_and_mul", return_value=out),
        patch(
            "sglang.srt.layers.quantization.ppu_mxfp4_utils.downcast_to_mxfp4",
            return_value=(q, scales),
        ),
        patch.object(
            moe.deep_gemm_wrapper,
            "grouped_gemm_nt_f4f4bf16_fc2_combine",
            calls.launch,
        ),
        patch.object(torch.cuda, "Event", return_value=sentinel.ready),
    ):
        moe.deep_moe_impl_fused(
            q,
            w1,
            w2,
            scales,
            scales,
            weights,
            ids,
            routed_scaling_factor=1.5,
            activation="situ",
            block_shape=[0, 16],
            use_mxfp4=True,
            pre_quant_input=pre,
            out_hidden_states=out,
        )
    accumulator = calls.launch.call_args.args[7]
    assert accumulator.dtype == torch.float32 and accumulator.shape == out.shape
    assert calls.mock_calls == [
        call.launch(
            (q, scales),
            (w2, scales),
            rows,
            sentinel.offsets,
            sentinel.token_ids,
            sentinel.topk_ids,
            weights,
            accumulator,
            out,
            sentinel.counters,
            1.5,
            layout_ready_event=sentinel.ready,
        ),
        call.submit(sentinel.ready),
    ]


@pytest.mark.parametrize(
    "a_dtype,b_dtype,perchannel,config,fuse,lhs_group,rhs_block",
    [
        (torch.float8_e4m3fn, torch.int32, False, None, False, 16, 128),
        (torch.int8, torch.int8, True, None, False, 0, 0),
        (torch.uint8, torch.uint8, False, (8, 32, 64, 128, 16, 32, 2), True, 0, 0),
    ],
)
def test_metadata_forwards_native_options(
    a_dtype, b_dtype, perchannel, config, fuse, lhs_group, rhs_block
):
    from sglang.srt.layers.deep_gemm_wrapper import entrypoint

    a = torch.empty((3, 64), dtype=a_dtype)
    b = torch.empty(
        (2, 2, 256) if b_dtype == torch.int32 else (2, 64, 64), dtype=b_dtype
    )
    ids = torch.zeros((3, 2), dtype=torch.int32)
    native = Mock()
    with (
        patch.object(entrypoint, "_is_sail", True),
        patch.object(entrypoint, "deep_gemm", native, create=True),
        patch.object(entrypoint, "tuner", create=True) as tuner,
        patch.object(
            entrypoint.compile_utils,
            "deep_gemm_execution_hook",
            return_value=nullcontext(),
        ),
    ):
        result = entrypoint.moe_align_block_size_with_topk(
            a,
            b,
            ids,
            perchannel,
            configs=config,
            enable_act_and_quant_fusing=fuse,
            lhs_scale_group_size=lhs_group,
            rhs_scale_block_size=rhs_block,
        )
    native.moe_align_block_size_with_topk.assert_called_once_with(
        a,
        b,
        ids,
        perchannel_quant=perchannel,
        config=config,
        enable_act_and_quant_fusing=fuse,
        lhs_scale_group_size=lhs_group,
        rhs_scale_block_size=rhs_block,
    )
    assert result is native.moe_align_block_size_with_topk.return_value
    tuner.get_deep_gemm_config.assert_not_called()


def test_fc1_uses_the_same_permutation_for_both_gemms():
    from sglang.srt.layers.deep_gemm_wrapper import entrypoint

    a = torch.empty((3, 64), dtype=torch.uint8)
    b = torch.empty((2, 128, 64), dtype=torch.uint8)
    ids = torch.zeros((3, 2), dtype=torch.int32)
    requested_tile = (8, 32, 64, 128, 16, 32, 2)
    native = Mock()
    with (
        patch.object(entrypoint, "_is_sail", True),
        patch.object(entrypoint, "deep_gemm", native, create=True),
        patch.object(entrypoint, "tuner", create=True) as tuner,
        patch.object(
            entrypoint.compile_utils,
            "deep_gemm_execution_hook",
            return_value=nullcontext(),
        ) as warmup,
    ):
        tuner.get_deep_gemm_config.return_value = requested_tile
        result = entrypoint.moe_align_block_size_with_topk(
            a, b, ids, perchannel_quant=False
        )
        assert entrypoint.moe_align_fp4_block_m(a, b, ids) == requested_tile[1]
    warmup.assert_called_once_with(
        3,
        128,
        64,
        2,
        entrypoint.compile_utils.DeepGemmKernelType.MOE_ALIGN_BLOCK_SIZE_WITH_TOPK_FP4,
    )
    assert tuner.get_deep_gemm_config.call_args_list == [
        call(3, 128, 64, num_groups=2, nopad=True, dtype="fp4"),
        call(3, 128, 64, num_groups=2, nopad=True, dtype="fp4"),
    ]
    native.moe_align_block_size_with_topk.assert_called_once_with(
        a,
        b,
        ids,
        perchannel_quant=False,
        config=requested_tile,
        enable_act_and_quant_fusing=False,
        lhs_scale_group_size=0,
        rhs_scale_block_size=0,
    )
    assert result is native.moe_align_block_size_with_topk.return_value


def test_compile_utils_registers_fc2_combine_kernel_types():
    from sglang.srt.layers.deep_gemm_wrapper import compile_utils as cu

    for kt in (
        cu.DeepGemmKernelType.MOE_ALIGN_BLOCK_SIZE_WITH_TOPK_FP4,
        cu.DeepGemmKernelType.GROUPED_GEMM_NT_F4F4BF16_FC2_COMBINE,
    ):
        mem = cu._BaseWarmupExecutor.get_memory_requirement(
            kt, max_m=128, n=3584, k=192, num_groups=128
        )
        assert mem > 0


def test_registered_fc2_ops_trace_as_one_graph():
    from torch._subclasses.fake_tensor import FakeTensorMode

    # An explicit fc1 config makes the padded map shape independent of device discovery.
    def forward(a, sa, w1, sw1, out1, ids, a2, sa2, w2, sw2, weights, out):
        (
            m_rows,
            padded_expert_offsets,
            sorted_token_ids,
            sorted_topk_ids,
            barrier_counters,
        ) = moe.grouped_gemm_nt_f4f4bf16_fused_with_topk(
            a, sa, w1, sw1, out1, ids, [1, 32, 64, 128, 16, 32, 2]
        )
        accumulator = torch.empty_like(out, dtype=torch.float32)
        moe.grouped_gemm_nt_f4f4bf16_fc2_combine(
            a2,
            sa2,
            w2,
            sw2,
            m_rows,
            padded_expert_offsets,
            sorted_token_ids,
            sorted_topk_ids,
            weights,
            accumulator,
            out,
            barrier_counters,
            1.5,
        )
        return sorted_topk_ids, out

    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    with FakeTensorMode():
        m, e, h, k, topk = 19, 4, 128, 64, 2
        a = torch.empty((m, h // 2), dtype=torch.uint8)
        w1 = torch.empty((e, 2 * k, h // 2), dtype=torch.uint8)
        sa = torch.empty((m, h // 64), dtype=torch.uint16)
        sw1 = torch.empty((e, 2 * k, h // 64), dtype=torch.uint16)
        out1 = torch.empty((m * topk, 2 * k), dtype=torch.bfloat16)
        ids = torch.empty((m, topk), dtype=torch.int32)
        weights = torch.empty_like(ids, dtype=torch.float32)
        a2 = torch.empty((m * topk, k // 2), dtype=torch.uint8)
        sa2 = torch.empty((m * topk, k // 64), dtype=torch.uint16)
        w2 = torch.empty((e, h, k // 2), dtype=torch.uint8)
        sw2 = torch.empty((e, h, k // 64), dtype=torch.uint16)
        out = torch.empty((m, h), dtype=torch.bfloat16)
        compiled = torch.compile(forward, backend=backend, fullgraph=True)
        slots, result = compiled(
            a, sa, w1, sw1, out1, ids, a2, sa2, w2, sw2, weights, out
        )
        assert slots.shape == (e - 1 + (ids.numel() + 32 - e) // 32, 32)
        assert result is out
    assert len(graphs) == 1
    ops = [
        str(node.target) for node in graphs[0].graph.nodes if node.op == "call_function"
    ]
    for op in (
        "grouped_gemm_nt_f4f4bf16_fused_with_topk",
        "grouped_gemm_nt_f4f4bf16_fc2_combine",
    ):
        assert sum(name.startswith("sglang." + op) for name in ops) == 1


def test_fc2_combine_reserved_sms_budget():
    from sglang.srt.layers.deep_gemm_wrapper import entrypoint

    assert envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FC2_COMBINE_RESERVED_SMS.default == 2

    with (
        patch.object(entrypoint, "_is_sail", True),
        patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(multi_processor_count=140),
        ),
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FC2_COMBINE_RESERVED_SMS.override(2),
    ):
        assert entrypoint._fc2_combine_max_num_sms.__wrapped__() == 138
    with (
        patch.object(entrypoint, "_is_sail", True),
        patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(multi_processor_count=140),
        ),
        envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FC2_COMBINE_RESERVED_SMS.override(8),
    ):
        assert entrypoint._fc2_combine_max_num_sms.__wrapped__() == 132
    with patch.object(entrypoint, "_is_sail", False):
        assert entrypoint._fc2_combine_max_num_sms.__wrapped__() is None

    state = {"num_sms": 140}
    native = Mock()
    native.get_num_sms.side_effect = lambda: state["num_sms"]
    native.set_num_sms.side_effect = lambda n: state.__setitem__("num_sms", n)

    with (
        patch.object(entrypoint, "_fc2_combine_max_num_sms", return_value=138),
        patch.object(entrypoint, "deep_gemm", native, create=True),
    ):
        # Full device budget is reduced to max_num_sms and restored on exit.
        with entrypoint._configure_fc2_combine_deep_gemm_num_sms():
            assert state["num_sms"] == 138
        assert state["num_sms"] == 140

        # Stay under an outer smaller budget without calling set_num_sms.
        state["num_sms"] = 96
        native.set_num_sms.reset_mock()
        with entrypoint._configure_fc2_combine_deep_gemm_num_sms():
            assert state["num_sms"] == 96
        native.set_num_sms.assert_not_called()

        # Restore SM budget even if kernel launch raises.
        state["num_sms"] = 140
        with pytest.raises(RuntimeError, match="launch failed"):
            with entrypoint._configure_fc2_combine_deep_gemm_num_sms():
                assert state["num_sms"] == 138
                raise RuntimeError("launch failed")
        assert state["num_sms"] == 140


def test_fc2_combine_entrypoint_applies_reserved_sms():
    from sglang.srt.layers.deep_gemm_wrapper import entrypoint

    state = {"num_sms": 140}
    observed_sms = []
    native = Mock()
    native.get_num_sms.side_effect = lambda: state["num_sms"]
    native.set_num_sms.side_effect = lambda n: state.__setitem__("num_sms", n)
    native.m_grouped_fp4_gemm_nt_fc2_combine.side_effect = (
        lambda *args, **kwargs: observed_sms.append(state["num_sms"])
    )

    lhs = (torch.empty((6, 64), dtype=torch.uint8), sentinel.sa)
    rhs = (torch.empty((2, 128, 64), dtype=torch.uint8), sentinel.sb)
    weights = torch.ones((3, 2), dtype=torch.float32)
    tuner_tile = (140, 64, 128, 128, 32, 64, 2, (0, 0, 0))
    with (
        patch.object(entrypoint, "_is_sail", True),
        patch.object(entrypoint, "_fc2_combine_max_num_sms", return_value=138),
        patch.object(entrypoint, "deep_gemm", native, create=True),
        patch.object(entrypoint, "tuner", create=True) as tuner,
        patch.object(
            entrypoint.compile_utils,
            "deep_gemm_execution_hook",
            side_effect=lambda *args, **kwargs: (
                observed_sms.append(state["num_sms"]),
                nullcontext(),
            )[1],
        ) as warmup,
    ):
        tuner.get_deep_gemm_config.return_value = tuner_tile
        entrypoint.grouped_gemm_nt_f4f4bf16_fc2_combine(
            lhs,
            rhs,
            sentinel.m_rows,
            sentinel.offsets,
            sentinel.token_ids,
            sentinel.topk_ids,
            weights,
            sentinel.accum,
            sentinel.out,
            sentinel.counters,
            1.5,
        )
    warmup.assert_called_once()
    assert observed_sms == [138, 138]
    assert state["num_sms"] == 140
    assert (
        native.m_grouped_fp4_gemm_nt_fc2_combine.call_args.kwargs["configs"]
        == tuner_tile
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
