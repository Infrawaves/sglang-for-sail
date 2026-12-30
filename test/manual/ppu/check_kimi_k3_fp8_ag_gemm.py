"""Run with torchrun on TP8, with DeepGEMM-for-sail/tests on PYTHONPATH."""

import os
from unittest.mock import patch

import deep_gemm
import torch
import torch.distributed as dist
from test_all_gather_gemm import check_output, make_weight

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.kernels.ops.quantization.quant_fp8_packet import quant_fp8_packet


def check_projection(ws, shapes):
    tp, k = ws.world, ws.k
    rng = torch.Generator(device=ws.device).manual_seed(98221 + ws.rank)
    graphs = []
    for m, n, cp in shapes:
        p = ws.prepare_fp8_projection(m, n, interleave=cp)
        assert p is not None
        with patch.object(
            ws._storage, "check_plan", side_effect=AssertionError("duplicate FP8 plan")
        ):
            other = ws.prepare_fp8_projection(m, n, interleave=not cp)
        assert other.local_packet.data_ptr() == p.local_packet.data_ptr()
        x = torch.randn(
            (m // tp, k), device=ws.device, dtype=torch.bfloat16, generator=rng
        )
        b = make_weight(n, k, "channelwise", rng)
        storage = x.new_full((m * n + 128,), 11)
        out = storage[64:-64].view(m, n)
        tail = make_weight(144, k, "channelwise", rng)
        bfa = x.new_empty((m, tail[0].size(0)))

        def run():
            quant_fp8_packet(
                x,
                p.local_packet,
                p.epoch_state,
                ws.rank,
                tp,
                ws.num_sms,
                p.ready_chunks,
            )
            p(b, out)
            deep_gemm.fp8_gemm_nt(p.gathered_input, tail, bfa, cp_size=tp if cp else 1)

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        graphs.append((graph, p, x, b, out, storage, tail, bfa))

    # Revisit earlier captures after changing both the packet offsets and the chunk count.
    for graph, p, x, b, out, storage, tail, bfa in graphs + graphs[::-1]:
        m, n = out.shape
        x.normal_(generator=rng)
        x[0].zero_()
        # This exact BF16 pair straddles an E4M3 rounding boundary if the
        # scale is computed by multiplying by a rounded reciprocal of 448.
        x[1].zero_()
        x[1, 0], x[1, 1] = 3.25, 1.21875
        out.fill_(float("nan"))
        bfa.fill_(float("nan"))
        graph.replay()
        codes, scales = sglang_per_token_quant_fp8(x)
        assert torch.equal(p.local_packet[:, :k], codes.view(torch.uint8))
        assert torch.equal(p.local_packet[:, k : k + 4].view(torch.float32), scales)

        a = x.new_empty((m, k))
        dist.all_gather_into_tensor(a, x, group=ws.group)
        if p.interleave:
            a = a.view(tp, -1, k).transpose(0, 1).reshape(m, k)
        expected = torch.empty_like(out)
        quantized = sglang_per_token_quant_fp8(a)
        deep_gemm.fp8_gemm_nt(quantized, b, expected)
        check_output(out, expected)
        ref_bfa = torch.empty_like(bfa)
        deep_gemm.fp8_gemm_nt(quantized, tail, ref_bfa)
        check_output(bfa, ref_bfa)
        assert (storage[:64] == 11).all() and (storage[-64:] == 11).all()
        if not ws.rank:
            print("PASS", m, n, p.interleave, flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    shapes = [
        (16384, 6144, True),
        (16384, 6288, True),
        (2056, 6144, True),
        (2048, 6144, False),
        (2048, 6144, True),
    ]
    workspace = deep_gemm.get_workspace_for_all_gather_gemm(
        dist.group.WORLD, max(m for m, _, _ in shapes), 7168, mode="channelwise"
    )
    try:
        check_projection(workspace, shapes)
    finally:
        workspace.close()
        dist.destroy_process_group()
