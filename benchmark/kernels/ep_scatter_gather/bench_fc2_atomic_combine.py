"""Paired rank-local K3 MXFP4 fc2 benchmark, for use after PPU correctness checks.

Use --save-baseline on the unmodified extension to save a small fc2/ep_gather
reference. Otherwise --output receives raw CUDA event pairs for one session.
Pass the checkpoint's expert count and its TP-sharded intermediate dimension.
"""

import argparse
import hashlib
import inspect
import json
import os
import statistics
from pathlib import Path

import torch


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def main():
    import deep_gemm
    from sglang.kernels.ops.moe.ep_moe_kernels import ep_gather
    from sglang.srt.layers import deep_gemm_wrapper

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--experts", type=int, required=True)
    parser.add_argument("--local-intermediate", type=int, required=True)
    parser.add_argument("--hidden", type=int, default=3584)
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--seed", type=int, default=310)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--save-baseline", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    m, e, h, k, topk = (
        args.tokens,
        args.experts,
        args.hidden,
        args.local_intermediate,
        args.topk,
    )
    if min(m, k, h, topk, args.pairs, args.warmup) < 1 or topk > e or k % 32:
        parser.error(
            "Require positive sizes, topk <= experts and local-intermediate divisible by 32"
        )

    gen = torch.Generator(device="cuda").manual_seed(args.seed)

    def random_bytes(shape, low=0, high=256):
        return torch.randint(
            low, high, shape, generator=gen, dtype=torch.uint8, device="cuda"
        )

    scores = torch.rand((m, e), generator=gen, device="cuda")
    weights, ids = scores.topk(topk)
    weights /= weights.sum(dim=1, keepdim=True)
    ids = ids.int()
    # Alignment reads the shapes of fc1's packed operands and the routing IDs.
    byte = torch.empty(1, device="cuda", dtype=torch.uint8)
    fc1_lhs, fc1_rhs = byte.expand(m, h // 2), byte.expand(e, 2 * k, h // 2)
    if args.save_baseline:
        layout = deep_gemm_wrapper.moe_align_block_size(fc1_lhs, fc1_rhs, ids)
    else:
        requested_fc1 = deep_gemm_wrapper.get_mxfp4_nopad_config(m, 2 * k, h // 2, e)
        layout = deep_gemm_wrapper.moe_align_block_size_with_topk(
            fc1_lhs, fc1_rhs, ids, configs=requested_fc1
        )
    fc1_config, counts, _, sorted_tokens, _, inverse, expert_ids = layout[:7]
    # Generate activations in token/slot order, then apply this launch's actual
    # permutation. Independent align launches may assign different compact rows.
    order = inverse.flatten().argsort()
    a = random_bytes((m * topk, k // 2))[order]
    sa = random_bytes((m * topk, k // 32), 122, 128)[order]
    lhs = (a, deep_gemm.preprocess_mxfp4_scales(sa))
    b = random_bytes((e, h, k // 2))
    sb = random_bytes((e, h, k // 32), 122, 128)
    rhs = deep_gemm.preprocess_weights_and_scales(
        deep_gemm.PreprocessMode.MXFP4, False, b, sb
    )
    out = torch.empty((m, h), device="cuda", dtype=torch.bfloat16)
    del sa, sb, scores, order

    def legacy():
        rows = out.new_empty((m * topk, h))
        deep_gemm_wrapper.grouped_gemm_nt_f4f4bf16_nopad(
            lhs, rhs, None, rows, expert_ids, counts
        )
        ep_gather(rows, ids, weights, inverse.view_as(ids), out, 1.0)
        return rows

    run_info = {
        "args": {**vars(args), "output": str(args.output)},
        "deep_gemm": deep_gemm.__file__,
        "extension_sha256": digest(deep_gemm._C.__file__),
        "script_sha256": digest(__file__),
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "wrapper_sha256": digest(
            inspect.getsourcefile(deep_gemm_wrapper.grouped_gemm_nt_f4f4bf16_nopad)
        ),
        "legacy_nopad_source_sha256": hashlib.sha256(
            inspect.getsource(deep_gemm_wrapper.grouped_gemm_nt_f4f4bf16_nopad).encode()
        ).hexdigest(),
        "fc1_config": fc1_config,
        "routing_sha256": {
            name: hashlib.sha256(
                tensor.cpu().contiguous().numpy().tobytes()
            ).hexdigest()
            for name, tensor in (
                ("ids", ids),
                ("weights", weights),
                ("inverse", inverse),
                ("counts", counts),
            )
        },
        "env": {
            key: val
            for key, val in os.environ.items()
            if key.startswith(("SGLANG_SAIL_DEEPGEMM", "DG_"))
        },
    }
    if args.save_baseline:
        rows = legacy()
        torch.save(
            {
                "run": run_info,
                "ids": ids.cpu(),
                "weights": weights.cpu(),
                "inv_perm": inverse.cpu(),
                "fc2": rows.cpu(),
                "output": out.cpu(),
            },
            args.output,
        )
        return

    slots, counters, offsets = layout[7:]
    # Snapshot the production resolver outside timing. Both wrappers below use
    # this same resolver for these operand shapes. Keep native layout setup and
    # workspace allocation inside each captured fc2 call, including E >= 128.
    rows, packed_k = lhs[0].shape
    request_config = deep_gemm_wrapper.get_mxfp4_nopad_config(rows, h, packed_k, e)
    config, expand, overlap = deep_gemm.get_m_grouped_fp4_nopad_config(
        rows, h, packed_k, e, configs=request_config
    )
    sms, bm, bn, bk, wm, wn, stages, smem = config
    run_info["fc2_selection"] = {
        "shape": {
            "compact_rows": rows,
            "n": h,
            "packed_k_bytes": packed_k,
            "experts": e,
        },
        "requested_config": request_config,
        "resolved_config": config,
        "selected_cus": sms,
        "tile_mnk": [bm, bn, bk],
        "warp_mn": [wm, wn],
        "threads_per_cta": (bm // wm) * (bn // wn) * 32,
        "stages": stages,
        "dynamic_smem_bytes": smem[0],
        "n_expand": expand,
        "overlap_prologue": overlap,
    }
    run_info["atomic_entrypoint_sha256"] = digest(
        inspect.getsourcefile(deep_gemm_wrapper.grouped_gemm_nt_f4f4bf16_fc2_combine)
    )

    def atomic():
        accumulator = torch.empty_like(out, dtype=torch.float32)
        deep_gemm_wrapper.grouped_gemm_nt_f4f4bf16_fc2_combine(
            lhs,
            rhs,
            counts,
            offsets,
            sorted_tokens,
            slots,
            weights,
            accumulator,
            out,
            counters,
            1.0,
        )

    runs = {"legacy": legacy, "atomic": atomic}
    graphs, pool_bytes = {}, {}
    for name, op in runs.items():
        for _ in range(args.warmup):
            op()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op()
        pool_bytes[name] = torch.cuda.max_memory_allocated() - before
        graphs[name] = graph
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize()
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    pairs = []
    for i in range(args.pairs):
        order = ("atomic", "legacy") if i % 2 else ("legacy", "atomic")
        sample = {"order": order}
        for name in order:
            start.record()
            graphs[name].replay()
            stop.record()
            stop.synchronize()
            sample[name] = start.elapsed_time(stop) * 1000
        pairs.append(sample)
    run_info.update(
        raw_pairs_us=pairs,
        capture_peak_extra_allocated_bytes=pool_bytes,
        median_paired_saving_us=statistics.median(
            p["legacy"] - p["atomic"] for p in pairs
        ),
    )
    args.output.write_text(json.dumps(run_info, indent=2) + "\n")


if __name__ == "__main__":
    main()
