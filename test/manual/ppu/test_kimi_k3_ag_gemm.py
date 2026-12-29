"""TP8 KDA projection correctness on M890P, with real CE and Graph replay.

Run with DG_AG_2STAGE=1 SGLANG_SAIL_DEEPGEMM_DENSE_BF16=1
SGLANG_K3_SP_GEMM_FUSION=1 torchrun --standalone --nproc-per-node=8
test/manual/ppu/test_kimi_k3_ag_gemm.py
"""

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.layers.communication import k3_sp_gemm_fusion as fusion
from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
from sglang.srt.layers.layer_boundary import TokenAxis
from sglang.srt.layers.layer_boundary.boundary import _select_entry_step
from sglang.srt.layers.layer_boundary.contracts import (
    CpMoves,
    GatheringReadFusion,
    InputContract,
    OutputContract,
)
from sglang.srt.layers.layer_boundary.layout import Layout
from sglang.srt.layers.layer_boundary.prepare import _then_attn_cp_gather
from sglang.srt.layers.layer_boundary.residual.attn_bank import AttnBank, AttnBankState
from sglang.srt.layers.quantization import unquant
from sglang.srt.models import kimi_k3 as k3


def check(manager, m, merged):
    world, k = manager.group.world_size, manager.hidden_size
    rows = m // world

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    attn = k3.KimiK3DeltaAttention.__new__(k3.KimiK3DeltaAttention)
    torch.nn.Module.__init__(attn)
    attn.use_full_rank_gate = True
    attn.use_fused_input_projection = merged
    attn.split_sizes = [4608, 1536]
    attn._bfa_scale = attn._bfa_alt_stream = None
    attn._bfa_fa_size, attn._bfa_b_size = 128, 12
    attn._bfa_f_b_w = rand(1536, 128)
    attn._bfa_w = rand(6288 if merged else 144, k)
    if not merged:
        attn.fused_qkvg_proj = SimpleNamespace(
            quant_method=unquant.UnquantizedLinearMethod(),
            weight=rand(6144, k),
            skip_bias_add=False,
            bias=None,
            scheme=None,
        )

    gather = fusion.FusedAttnInputGather(manager, attn, is_kda=True)
    x = rand(rows, k)
    residual = rand(rows, k) if merged else None
    bank = AttnBank()
    bank.open(x, 2, rand(rows, 1, k))
    norm = SimpleNamespace(weight=rand(k), variance_epsilon=1e-5)
    proj = SimpleNamespace(weight=rand(1, k))
    state = AttnBankState(bank, proj, norm, None, None, fused_attn_input_gather=gather)
    axis = TokenAxis.ATTN_CP
    layout = Layout(frozenset({axis}))
    batch = SimpleNamespace(
        forward_mode=k3.ForwardMode.EXTEND,
        attn_cp_metadata=InterleaveContextParallelMetadata(total_seq_lens=m),
    )
    entry = _select_entry_step(
        OutputContract(layout),
        residual=layout,
        residual_to=layout,
        need=InputContract(Layout(frozenset()), read=state.residual_ops().attn_readout),
        is_plain_add=True,
        fusions=(),
        residual_joins_sum=False,
        cp_moves=CpMoves(_then_attn_cp_gather, None),
        enters_stack=False,
        gathering_read_fusions=(
            GatheringReadFusion(
                axis, state.read_and_gather_attn_input_into_fused_projection
            ),
        ),
    )

    def run():
        try:
            full, head = entry.step(x, residual, batch, norm)
            assert fusion.fused_qkv_projection(full) is not None
            return full, head, attn.forward_qkvbfg_fused(full, interleave_cp_size=world)
        finally:
            fusion.clear_fused_qkv_projection()

    def verify(result):
        full, head, outputs = result
        local, reference_head = state.update_and_read_attn_input(x, residual, norm)
        reference = torch.empty_like(full)
        dist.all_gather_into_tensor(reference, local)
        assert torch.equal(full, reference) and torch.equal(head, reference_head)
        expected = attn.forward_qkvbfg_fused(reference, interleave_cp_size=world)
        for value, target in zip(outputs, expected, strict=True):
            torch.testing.assert_close(value, target, atol=0, rtol=0)

    verify(run())
    weight = gather._weight()
    assert manager.workspace._context.bf16_route(
        m, weight.shape[0], projection=True
    ) == (
        "ce",
        "two_stage",
    )
    # Switch the same workspace to rank-major output for TP, then back to CP.
    tp = manager.workspace.prepare_bf16_projection(m, weight.shape[0])
    local, _ = state.update_and_read_attn_input(x, residual, norm)
    tp.local_input.copy_(local)
    y = x.new_empty((m, weight.shape[0]))
    tp(weight, y)
    import deep_gemm

    ref = torch.empty_like(y)
    deep_gemm.bf16_gemm_nt(tp.gathered_input, weight, ref)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    for _ in range(2):
        x.normal_()
        graph.replay()
        verify(result)
    if dist.get_rank() == 0:
        print("PASS", m, "merged" if merged else "split", flush=True)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 8
    assert k3._ag_gemm_enabled()
    torch.manual_seed(776 + rank)
    group = SimpleNamespace(
        device=torch.device("cuda", rank),
        device_group=dist.group.WORLD,
        cpu_group=dist.new_group(backend="gloo"),
        world_size=dist.get_world_size(),
    )
    manager = fusion.K3SPAgGemmFusionManager(group, TokenAxis.ATTN_CP, 7168)
    try:
        with (
            torch.inference_mode(),
            patch.object(fusion, "max_prefill_buffer_tokens", return_value=16384),
            patch(
                "sglang.srt.layers.cp.padding.get_cp_padding_align_size",
                return_value=group.world_size,
            ),
            patch.object(unquant, "_PPU_BF16_DENSE_ARCH_ALLOWED", True),
        ):
            manager.prepare()
            for merged in (True, False):
                for m in (512, 6144, 8200, 16384):
                    check(manager, m, merged)
            assert manager.projection(2048, 6144) is None
            assert manager.projection(2056, 6144) is None
            check(manager, 2056, True)
        manager.workspace.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
