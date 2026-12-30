"""Generate PPU K3 floor-M tables from two paired bench_kimi_k3_ag_gemm runs."""

import argparse
import json
from pathlib import Path
from statistics import median


def load(path):
    run = json.loads(path.read_text())
    assert run["validation"] == "PASS"
    records = {}
    for r in run["results"]:
        assert r["route"] == ["ce", "two_stage"] and r["changed_input_graph"]
        assert (r["iterations"], r["repeats"], r["captures"], r["samples"]) == (
            10,
            8,
            3,
            9,
        )
        for name in ("baseline", "optimized"):
            samples = r["samples_us"][name]
            assert len(samples) == r["samples"] and median(samples) == r[name + "_us"]
        key = (r["tp"], r["k"], r["n"], r["merged"])
        bucket = records.setdefault(key, {})
        assert r["m"] not in bucket
        bucket[r["m"]] = r
    return run["device"], run.get("dtype", "bfloat16"), records


def build(first, second, dest):
    device, dtype, a = load(first)
    device2, dtype2, b = load(second)
    assert device == device2 and dtype == dtype2 and a.keys() == b.keys()
    if dtype == "float8_e4m3fn":
        dest = dest / "fp8"
    dest.mkdir(parents=True, exist_ok=True)
    for key, buckets in a.items():
        world, k, n, merged = key
        assert buckets.keys() == b[key].keys()
        configs = {}
        for m in sorted(buckets):
            pair = [buckets[m], b[key][m]]
            fused = all(r["optimized_us"] < r["baseline_us"] for r in pair)
            configs[str(m)] = dict(
                mode="ce" if fused else "baseline",
                enabled=True,
                status="measured" if fused else "native_baseline",
                baseline_us=[round(r["baseline_us"], 3) for r in pair],
                fused_us=[round(r["optimized_us"], 3) for r in pair],
            )
        table = dict(
            schema_version=1,
            match=dict(
                device_name=device, world_size=world, k=k, n=n, dtype=dtype
            ),
            selection=dict(rule="floor_m", fallback="baseline"),
            source=dict(
                device=device,
                gpus_per_node=world,
                consumer="KDA merged input projection"
                if merged
                else "KDA fused_qkvg_proj",
                note=(
                    "CP8, DG_FP8_CHANNELWISE_PROMOTION=0. AttnResidual and KDA tail "
                    "included. PCCL + interleave + FP8 "
                    "vs quantize + TwoStage CE + FP8 interleaved. "
                    "Use CE only when faster in both runs."
                    if dtype == "float8_e4m3fn"
                    else "B02 CP8. AttnResidual and KDA tail included. PCCL + DeepGEMM interleaved vs TwoStage CE. Use CE only when faster in both runs. DeepGEMM selects the math tile."
                ),
            ),
            validation=dict(
                shared_workspace_gpu_validated=True,
                note="Changed inputs and replayed all three CUDA graphs per path on every rank.",
            ),
            configs=configs,
        )
        name = f"world={world},K={k},N={n},device_name={device}.json"
        (dest / name).write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    build(args.first, args.second, args.dest)
