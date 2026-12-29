"""TP8 K3 CP input projection table generator input. Run with torchrun.

Set PYTHONPATH to include DeepGEMM-for-sail/tests for the production timer.
Use the same split/merged forward and AttnResidual on both sides. Only the
boundary changes: PCCL + interleaved dense, or prepared TwoStage + interleave.
"""

import argparse
import json
import os
import statistics
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import deep_gemm
import torch
import torch.distributed as dist
from test_all_gather_gemm import check_output, measure

from sglang.srt.layers.communication import k3_sp_gemm_fusion as fusion
from sglang.srt.layers.layer_boundary.residual.attn_bank import AttnBank
from sglang.srt.layers.quantization import unquant
from sglang.srt.models import kimi_k3 as k3


def benchmark(workspace, m, merged):
    rank, tp, k = workspace.rank, workspace.world, workspace.k
    rows = m // tp
    rng = torch.Generator(device="cuda").manual_seed(98221 + rank)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device="cuda", dtype=torch.bfloat16)

    x = rand(rows, k)
    weight = rand(6288 if merged else 6144, k)
    n = weight.shape[0]
    attn = k3.KimiK3DeltaAttention.__new__(k3.KimiK3DeltaAttention)
    torch.nn.Module.__init__(attn)
    attn.use_full_rank_gate = True
    attn.use_fused_input_projection = merged
    attn.split_sizes = [4608, 1536]
    attn._bfa_scale = attn._bfa_alt_stream = None
    attn._bfa_fa_size, attn._bfa_b_size = 128, 12
    attn._bfa_f_b_w = rand(1536, 128)
    attn._bfa_w = weight if merged else rand(144, k)
    if not merged:
        attn.fused_qkvg_proj = SimpleNamespace(
            quant_method=unquant.UnquantizedLinearMethod(),
            weight=weight,
            skip_bias_add=False,
            bias=None,
            scheme=None,
        )
    residual = rand(rows, k)
    bank = AttnBank().open(x, 2, rand(rows, 1, k))
    norm = SimpleNamespace(weight=rand(k), variance_epsilon=1e-5)
    score = SimpleNamespace(weight=rand(1, k))
    gather = fusion.FusedAttnInputGather(None, attn, is_kda=True)
    projection = workspace.prepare_bf16_projection(m, n, interleave=True)
    assert projection is not None
    gathered = x.new_empty((m, k))

    def baseline():
        local, head = bank.forward(x, residual, score, norm, norm)
        dist.all_gather_into_tensor(gathered, local)
        return (head, *attn.forward_qkvbfg_fused(gathered, interleave_cp_size=tp))

    def optimized():
        _, head = bank.forward(
            x, residual, score, norm, norm, out=projection.local_input
        )
        try:
            full = gather.gather(projection)
            return (head, *attn.forward_qkvbfg_fused(full, interleave_cp_size=tp))
        finally:
            fusion.clear_fused_qkv_projection()

    def validate(expected, actual):
        assert torch.equal(gathered, projection.gathered_input)
        for ref, result in zip(expected, actual, strict=True):
            check_output(result, ref)

    def capture(function, repetitions):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repetitions):
                values = function()
        return graph, values

    def replay_and_check(pair):
        for _, values in pair:
            for value in values:
                value.fill_(float("nan"))
        for graph, _ in pair:
            graph.replay()
        torch.cuda.synchronize()
        validate(pair[0][1], pair[1][1])

    functions = {"baseline": baseline, "optimized": optimized}
    for fn in functions.values():
        for _ in range(3):
            result = fn()
        if fn is baseline:
            reference = result
    torch.cuda.synchronize()
    validate(reference, result)
    del reference, result
    route = workspace._context.bf16_route(m, n, projection=True)
    assert route == ("ce", "two_stage"), route
    single = [capture(fn, 1) for fn in functions.values()]
    for _ in range(3):
        x.normal_(generator=rng)
        replay_and_check(single)
    del single

    iterations, repeats, captures, samples = 10, 8, 3, 9
    graphs = {
        name: [capture(fn, repeats) for _ in range(captures)]
        for name, fn in functions.items()
    }
    for collection in graphs.values():
        for graph, _ in collection:
            for _ in range(3):
                graph.replay()
    torch.cuda.synchronize()
    validate(graphs["baseline"][-1][1], graphs["optimized"][-1][1])
    x.normal_(generator=rng)
    for i in range(captures):
        replay_and_check([graphs[name][i] for name in functions])
    times = {name: [] for name in functions}
    for i in range(samples):
        order = ("baseline", "optimized") if i % 2 == 0 else ("optimized", "baseline")
        for name in order:
            dist.barrier()
            times[name].append(
                measure(graphs[name][i % captures][0], iterations, repeats)
            )
    x.normal_(generator=rng)
    replay_and_check([graphs[name][0] for name in functions])
    return dict(
        m=m,
        n=n,
        k=k,
        tp=tp,
        merged=merged,
        route=route,
        baseline_us=statistics.median(times["baseline"]),
        optimized_us=statistics.median(times["optimized"]),
        iterations=iterations,
        repeats=repeats,
        captures=captures,
        samples=samples,
        samples_us=times,
        changed_input_graph=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ms", type=int, nargs="+", required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 8
    ws = deep_gemm.get_workspace_for_all_gather_gemm(
        dist.group.WORLD, max(args.ms), 7168
    )
    try:
        with (
            torch.inference_mode(),
            patch.object(unquant, "_PPU_BF16_DENSE_ARCH_ALLOWED", True),
        ):
            results = []
            for merged in (False, True):
                for m in args.ms:
                    record = benchmark(ws, m, merged)
                    results.append(record)
                    if not rank:
                        print(
                            m,
                            record["n"],
                            record["baseline_us"],
                            record["optimized_us"],
                            flush=True,
                        )
                        args.output.write_text(
                            json.dumps(
                                dict(
                                    device=torch.cuda.get_device_name(),
                                    package=deep_gemm.__file__,
                                    validation="PASS",
                                    results=results,
                                ),
                                indent=2,
                            )
                            + "\n"
                        )
        ws.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
