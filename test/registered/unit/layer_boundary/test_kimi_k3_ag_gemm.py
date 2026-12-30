"""K3 AllGather projection binding and fallback without a PPU."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from test_kimi_k3_stage_kernels import CONFIG, declare, k3_planning, moe_layer

from sglang.kernels.ops.communication.ag_gemm import DispatchTable, load_dispatch_table
from sglang.srt.layers.communication import k3_sp_collective
from sglang.srt.layers.communication import k3_sp_gemm_fusion as fusion
from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
from sglang.srt.layers.layer_boundary import BatchVariant, TokenAxis, layer_stack
from sglang.srt.layers.layer_boundary.facts import facts_of
from sglang.srt.layers.layer_boundary.residual.attn_bank import AttnBank
from sglang.srt.models import kimi_k3
from sglang.test.boundary_fixtures import parallel_of
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestK3AgGemm(CustomTestCase):
    def test_cp_kda_stage_uses_local_bank_and_skips_second_gather(self):
        parallel = parallel_of(
            attn_dp=1,
            attn_tp=1,
            attn_cp=8,
            enable_prefill_cp=True,
            enable_cp_tp_group_sharing=True,
        )
        config = SimpleNamespace(**vars(CONFIG), attn_res_block_size=4)
        config.is_kda_layer = lambda idx: True
        bank = AttnBank()
        layers = [
            moe_layer(bank=True, sp_moe=False, all_reduce_fusion=False)
            for _ in range(2)
        ]
        gather = Mock()
        gather.manager.token_axis = TokenAxis.ATTN_CP
        layers[1]._fused_attn_input_gather = gather
        with (
            k3_planning(parallel, dsa_cp=True),
            patch.object(kimi_k3, "_shards_moe_rows", return_value=False),
            patch.object(kimi_k3, "_is_sail", True),
            patch.object(kimi_k3, "linear_attn_parallel_group", return_value="tp"),
            patch.object(k3_sp_collective, "enabled", return_value=False),
            layer_stack(),
        ):
            for idx, layer in enumerate(layers, start=1):
                layer._declare_stages(config, idx, bank)
        attn = layers[1].attn_boundary
        self.assertFalse(facts_of(attn.declaration).gathering_read_fusions)
        entry = attn.plan.paths[BatchVariant.CONTEXT_PARALLEL].entry
        x = torch.ones(2, 4)
        local = torch.empty_like(x)
        full = torch.ones(16, 4)
        gather.manager.use_fp8_gemm = False
        gather.prepare.return_value.local_input = local
        gather.gather.return_value = full
        bank.current = Mock(block_residual=x, num_valid_blocks=1)
        bank.current.forward.return_value = (local, x)
        batch = object()
        got, residual = entry.prepare(x, None, batch, None)
        self.assertIs(got, full)
        self.assertIs(residual, x)
        self.assertIs(bank.current.forward.call_args.kwargs["out"], local)
        gather.prepare.assert_called_once_with(x, batch)
        gather.gather.assert_called_once_with(gather.prepare.return_value, local)

        gather.manager.use_fp8_gemm = True
        gather.gather.reset_mock()
        entry.prepare(x, None, batch, None)
        self.assertIsNone(bank.current.forward.call_args.kwargs["out"])
        gather.gather.assert_called_once_with(gather.prepare.return_value, local)

    def test_tp_stage_preserves_fallback_gather(self):
        layers = {
            i: moe_layer(bank=True, sp_moe=True, all_reduce_fusion=False)
            for i in (1, 2)
        }
        gather = Mock()
        gather.manager.token_axis = TokenAxis.ATTN_TP
        layers[2]._fused_attn_input_gather = gather
        declare(layers, sp_moe=True, carries=True)
        entry = layers[2].attn_boundary.plan.paths[BatchVariant.ORDINARY].entry
        read = entry.prepare.keywords["step"]
        self.assertEqual(len(read.keywords["stage_gathers"]), 1)
        self.assertEqual(len(read.keywords["read_gathers"]), 1)
        self.assertIs(entry.input_move.keywords["gather"], k3_sp_collective.all_gather)

    def test_cp_declines_before_mutating_input(self):
        manager = Mock(token_axis=TokenAxis.ATTN_CP)
        manager.group.world_size = 8
        attn = SimpleNamespace(
            use_fused_input_projection=True,
            _bfa_scale=None,
            _bfa_w=torch.empty(16, 32, dtype=torch.bfloat16),
        )
        gather = fusion.FusedAttnInputGather(manager, attn, is_kda=True)
        x = torch.empty(2, 32, dtype=torch.bfloat16)
        meta = InterleaveContextParallelMetadata(total_seq_lens=17)
        batch = SimpleNamespace(
            forward_mode=kimi_k3.ForwardMode.EXTEND, attn_cp_metadata=meta
        )
        self.assertIsNone(gather.prepare(x, batch))
        meta.total_seq_lens = 16
        meta.gather_index = torch.arange(16)
        self.assertIsNone(gather.prepare(x, batch))
        meta.gather_index = None
        attn._bfa_scale = torch.ones(16)
        self.assertIsNone(gather.prepare(x, batch))
        attn._bfa_scale = None
        batch.forward_mode = kimi_k3.ForwardMode.DECODE
        self.assertIsNone(gather.prepare(x, batch))
        manager.projection.assert_not_called()

    def test_fp8_bfa_rows_and_scales_follow_projection_layout(self):
        def projection(rows, value):
            return SimpleNamespace(
                weight=torch.full((rows, 8), value).to(torch.float8_e4m3fn),
                weight_scale=torch.full((rows, 1), value, dtype=torch.float32),
                quant_method=kimi_k3.PpuChannelwiseFp8LinearMethod(),
            )

        for merged in (False, True):
            attn = SimpleNamespace(
                use_fused_input_projection=merged,
                fused_qkvg_proj=projection(12, 2),
                f_a_proj=projection(2, 3),
                b_proj=projection(1, 4),
                f_b_proj=SimpleNamespace(weight=torch.ones(3, 2)),
            )
            self.assertTrue(kimi_k3.KimiK3DeltaAttention._merge_scaled_bfa_weights(attn))
            rows = ([2] * 12 if merged else []) + [3, 3, 4]
            padding = (16 if merged else 8) - len(rows)
            self.assertEqual(attn._bfa_w[:, 0].float().tolist(), rows + [0] * padding)
            self.assertEqual(attn._bfa_scale[:, 0].tolist(), rows + [1] * padding)
            self.assertEqual((attn._bfa_fa_size, attn._bfa_b_size), (2, 1))

    def test_fp8_cp_split_reuses_gathered_input(self):
        local = torch.ones((2, 8), dtype=torch.bfloat16)
        group = SimpleNamespace(world_size=2, rank_in_group=1)
        manager = fusion.K3SPAgGemmFusionManager(
            group, TokenAxis.ATTN_CP, 8, use_fp8_gemm=True
        )
        attn = SimpleNamespace(
            use_fused_input_projection=False,
            fused_qkvg_proj=SimpleNamespace(
                weight=torch.empty((4, 8), dtype=torch.float8_e4m3fn),
                weight_scale=torch.ones(4, 1),
            ),
            _bfa_w=torch.empty((2, 8), dtype=torch.float8_e4m3fn),
            _bfa_scale=torch.ones(2, 1),
        )
        projection = Mock(side_effect=lambda rhs, out: out.fill_(7))
        boundary = fusion.FusedAttnInputGather(manager, attn, is_kda=True)
        dense = Mock(side_effect=lambda lhs, rhs, out, cp_size: out.fill_(3))
        try:
            with (
                patch.dict("sys.modules", deep_gemm=SimpleNamespace(fp8_gemm_nt=dense)),
                patch(
                    "sglang.kernels.ops.quantization.quant_fp8_packet.quant_fp8_packet"
                ) as pack,
            ):
                full = boundary.gather(projection, local)
            pack.assert_called_once_with(
                local,
                projection.local_packet,
                projection.epoch_state,
                1,
                2,
                projection.workspace.num_sms,
                projection.ready_chunks,
            )
            qkvg, bfa = fusion.fused_input_projection(full)
            self.assertIs(full, qkvg)
            self.assertEqual(full.shape, (4, 4))
            self.assertTrue((full == 7).all())
            self.assertTrue((bfa == 3).all())
            dense.assert_called_once_with(
                projection.gathered_input, (attn._bfa_w, attn._bfa_scale), bfa, cp_size=2
            )
            self.assertEqual(fusion.fused_input_projection(local), (None, None))
        finally:
            fusion.clear_fused_qkv_projection()

    def test_fp8_cp_uses_its_own_plan_and_exact_rows(self):
        manager = fusion.K3SPAgGemmFusionManager(
            None, TokenAxis.ATTN_CP, 64, use_fp8_gemm=True
        )
        manager.workspace = Mock(num_max_rows=4096)
        manager.dispatch_tables[128] = DispatchTable((1024,), ("ce",))
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            self.assertIsNone(manager.projection(512, 128))
            p = manager.projection(1032, 128)
            self.assertIs(manager.projection(1032, 128), p)
        manager.workspace.prepare_fp8_projection.assert_called_once_with(
            1032, 128, interleave=True
        )
        manager.workspace.prepare_bf16_projection.assert_not_called()

    def test_regular_cp_tail_is_trimmed_after_projection(self):
        x = torch.randn(16, 4)
        meta = InterleaveContextParallelMetadata(total_seq_lens=13)
        batch = SimpleNamespace(
            forward_mode=kimi_k3.ForwardMode.EXTEND,
            logical_forward_mode=kimi_k3.ForwardMode.EXTEND,
            attn_cp_metadata=meta,
        )
        attn = SimpleNamespace(
            _shared_weight_stream=None,
            _kda_hip_fused_decode_ready=False,
            _kda_fused_decode_ready=False,
            use_full_rank_gate=True,
            do_fuse_qkvbfg=True,
            head_dim=4,
            forward_qkvbfg_fused=Mock(return_value=(x, x, x, x)),
            attn=Mock(return_value=torch.empty(1, 13, 1, 4)),
            o_norm=Mock(side_effect=lambda y, g: y),
            all_reduce_fusion=False,
            o_proj=Mock(side_effect=lambda y: (y, None)),
        )
        parallel = SimpleNamespace(attn_cp_size=8)
        with (
            patch.object(kimi_k3, "get_parallel", return_value=parallel),
            patch.object(fusion, "fused_qkv_projection", return_value=x),
            patch.object(
                kimi_k3, "cp_sequence_to_interleave_order", side_effect=lambda y, *_: y
            ),
        ):
            for live in (13, 16):
                meta.graph_num_tokens = None if live == 13 else live
                kimi_k3.KimiK3DeltaAttention.forward(attn, x, None, batch, None)
                self.assertEqual(
                    attn.forward_qkvbfg_fused.call_args.kwargs["interleave_cp_size"], 8
                )
                self.assertEqual(attn.attn.call_args.kwargs["mixed_qkv"].shape[0], live)
                self.assertEqual(attn.attn.call_args.kwargs["a"].shape[1], live)
                self.assertEqual(attn.attn.call_args.kwargs["b"].shape[1], live)
                self.assertEqual(attn.o_norm.call_args.args[1].shape[0], live)

    def test_floor_m_only_selects_the_route(self):
        manager = fusion.K3SPAgGemmFusionManager(None, TokenAxis.ATTN_CP, 64)
        manager.workspace = Mock(num_max_rows=4096)
        manager.dispatch_tables[128] = DispatchTable(
            (512, 1024, 2048, 4096), ("baseline", "ce", "baseline", "ce")
        )
        manager.dispatch_tables[256] = None
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            for m in (8, 512, 1016, 2048, 4088, 4104):
                self.assertIsNone(manager.projection(m, 128))
            self.assertIsNone(manager.projection(1024, 256))
            manager.workspace.prepare_bf16_projection.assert_not_called()
            plan = manager.projection(1032, 128)
            self.assertIs(manager.projection(1032, 128), plan)
            manager.workspace.prepare_bf16_projection.assert_called_once_with(
                1032, 128, interleave=True
            )
        self.assertIsNone(load_dispatch_table(8, 64, 128, "missing_device"))

    def test_m890p_tables_keep_independent_projection_buckets(self):
        split, merged = (
            load_dispatch_table(8, 7168, n, "ZW-M890P") for n in (6144, 6288)
        )
        for table in (split, merged):
            self.assertIsNone(table.select(504))
            self.assertEqual(table.select(512), "ce")
            self.assertIsNone(table.select(1024))
            self.assertIsNone(table.select(3072))
            self.assertEqual(table.select(8200), "ce")
            self.assertEqual(table.select(16384), "ce")
        for m in (2048, 2056, 3064, 4096):
            self.assertIsNone(split.select(m))
            self.assertEqual(merged.select(m), "ce")

    def test_capture_never_creates_a_plan(self):
        manager = fusion.K3SPAgGemmFusionManager(None, TokenAxis.ATTN_CP, 64)
        manager.workspace = Mock(num_max_rows=2048)
        manager.dispatch_tables[128] = DispatchTable((1024,), ("ce",))
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            self.assertIsNone(manager.projection(2048, 128))
        manager.workspace.prepare_bf16_projection.assert_not_called()
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            plan = manager.projection(2048, 128)
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            self.assertIs(plan, manager.projection(2048, 128))
        manager.workspace.prepare_bf16_projection.assert_called_once_with(
            2048, 128, interleave=True
        )

    def test_empty_bank_and_ineligible_batches_do_not_write(self):
        bank = AttnBank()
        bank.current = Mock(num_valid_blocks=0)
        gather = Mock()
        gather.prepare.return_value = None
        state = kimi_k3.AttnBankState(
            bank,
            None,
            None,
            None,
            None,
            writes_block=True,
            fused_attn_input_gather=gather,
        )
        read = state.read_and_gather_attn_input_into_fused_projection
        x = torch.ones(2, 4)
        self.assertIsNone(read(x, None, None, None))
        gather.prepare.assert_not_called()
        bank.current.num_valid_blocks = 1
        self.assertIsNone(read(x, None, None, None))
        bank.current.forward.assert_not_called()

    def test_mla_uses_projection_only_for_its_gathered_input(self):
        layer = kimi_k3.KimiK3MLAAttention.__new__(kimi_k3.KimiK3MLAAttention)
        x, y = torch.ones(4, 2), torch.ones(4, 3)
        fused = fusion.FusedQKVProjOutput(x, y)
        try:
            fusion._FUSED_QKV_PROJECTION.set(fused)
            self.assertIs(layer.prepare_qkv_latent(x, None), y)
            self.assertIsNone(fusion.fused_qkv_projection(x.clone()))
        finally:
            fusion.clear_fused_qkv_projection()
        self.assertIsNone(fusion.fused_qkv_projection(x))
