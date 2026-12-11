"""MODEL_PATH=/path/to/Kimi-K3.1-MXFP4 pytest -s test/ppu/e2e/test_kimi_k31_fc2_atomic_combine.py

Check the first routed layer of the full checkpoint on TP8. Its inputs have
not passed through an earlier candidate MoE. Raw per-rank tensors are saved
in pytest's temporary directory. This instrumented test measures accuracy only.
"""
import json
import os
from pathlib import Path

import requests
import torch

from sglang.srt.utils import kill_process_tree
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, popen_launch_server


PATCHES = """
patches:
  - target: sglang.srt.models.kimi_k3.KimiK3MoE._forward_token_shard
    edits:
      - match: "topk_output = StandardTopKOutput(topk_weights, topk_ids, router_logits=None)"
        append: |
          dumper.set_ctx(fc2_layer=self.layer_idx)
          dumper.dump("k3_input", routed_input)
          if pre_quantized:
              dumper.dump("k3_scale", scale)
          dumper.dump("k3_routes", topk_ids)
          dumper.dump("k3_weights", topk_weights)
      - match: "expert_output = shard.reduce_scatter(expert_output)"
        replacement: |
          dumper.dump("k3_before_rs", expert_output)
          expert_output = shard.reduce_scatter(expert_output)
          dumper.dump("k3_after_rs", expert_output)
          dumper.set_ctx(fc2_layer=None)
  - target: sglang.srt.layers.moe.moe_runner.ppu_deepgemm_moe.deep_moe_impl_fused
    edits:
      - match: "ep_gather("
        prepend: 'dumper.dump("k3_legacy_fc2", True)'
  - target: sglang.srt.layers.deep_gemm_wrapper.entrypoint.grouped_gemm_nt_f4f4bf16_fc2_combine
    edits:
      - match: "deep_gemm.m_grouped_fp4_gemm_nt_fc2_combine("
        prepend: 'dumper.dump("k3_atomic_fc2", True)'
"""

COMMON_ARGS = [
    "--tp-size", "8", "--ep-size", "1", "--trust-remote-code",
    "--moe-a2a-backend", "none", "--moe-runner-backend", "deep_gemm",
    "--disable-cuda-graph", "--cuda-graph-backend-prefill", "disabled",
    "--disable-radix-cache", "--chunked-prefill-size", "-1",
    "--max-running-requests", "1", "--random-seed", "312",
]
FIXED_REQUEST = {
    "input_ids": list(range(101, 165)),
    "sampling_params": {"temperature": 0, "max_new_tokens": 1},
}


def collect(model, folder, first_moe, use_atomic):
    env = {
        "SGLANG_K3_TP_SP": "1",
        "SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED": "1",
        "SGLANG_SAIL_DEEPGEMM_MOE_TP_FC2_COMBINE_FUSED": str(int(use_atomic)),
        "SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8": "0",
        "SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16": "0",
        "SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA": "0",
        "DUMPER_ENABLE": "0",
        "DUMPER_SERVER_PORT": "reuse",
        "DUMPER_DIR": str(folder),
        "DUMPER_EXP_NAME": "startup",
        "DUMPER_SOURCE_PATCHER_CONFIG": str(folder.parent / "patch.yaml"),
        "DUMPER_FILTER": f"fc2_layer == {first_moe} and name.startswith('k3_')",
        "DUMPER_ENABLE_OUTPUT_CONSOLE": "0",
        "DUMPER_NON_INTRUSIVE_MODE": "off",
    }
    proc = popen_launch_server(str(model), DEFAULT_URL_FOR_TEST, timeout=24000,
                               other_args=COMMON_ARGS.copy(), env=env)
    try:
        for run in ("run1", "run2"):
            for endpoint, body in (
                ("dumper/configure", {"enable": True, "exp_name": run}),
                ("generate", FIXED_REQUEST),
                ("dumper/configure", {"enable": False}),
            ):
                response = requests.post(f"{DEFAULT_URL_FOR_TEST}/{endpoint}", json=body, timeout=1800)
                response.raise_for_status()
    finally:
        kill_process_tree(proc.pid)


def load_run(folder, marker, layer):
    result = {}
    for file in folder.glob("*.pt"):
        record = torch.load(file, map_location="cpu", weights_only=False)
        meta = record["meta"]
        parallel = meta["sglang_parallel_info"]
        assert (meta["fc2_layer"], parallel["tp_size"], parallel["moe_ep_size"]) == (layer, 8, 1)
        key = (parallel["tp_rank"], meta["name"])
        assert key not in result, f"Multiple forwards captured for {key} in {folder}"
        result[key] = record["value"]
    fields = {"k3_input", "k3_scale", "k3_routes", "k3_weights", "k3_before_rs", "k3_after_rs", marker}
    assert set(result) == {(rank, field) for rank in range(8) for field in fields}, folder
    for rank in range(8):
        assert result[rank, marker] is True
        assert result[rank, "k3_routes"].shape == (len(FIXED_REQUEST["input_ids"]), 16)
        assert result[rank, "k3_before_rs"].shape == (len(FIXED_REQUEST["input_ids"]), 3584)
        assert result[rank, "k3_after_rs"].shape == (len(FIXED_REQUEST["input_ids"]) // 8, 3584)
    return result


def compare(reference, candidate):
    metrics = {}
    for rank in range(8):
        for field in ("k3_input", "k3_scale", "k3_routes", "k3_weights"):
            assert torch.equal(reference[rank, field], candidate[rank, field]), (rank, field)
        for field in ("k3_before_rs", "k3_after_rs"):
            old, new = reference[rank, field], candidate[rank, field]
            assert old.dtype == new.dtype == torch.bfloat16
            old, new = old.float(), new.float()
            diff = (new - old).abs()
            assert old.abs().max() > 0 and torch.isfinite(diff).all()
            rel_l2 = (diff.norm() / old.norm()).item()
            scaled_max = (diff.max() / old.abs().max()).item()
            metrics[f"rank{rank}/{field}"] = dict(
                max_abs=diff.max().item(), relative_l2=rel_l2, peak_relative=scaled_max
            )
            assert rel_l2 <= .01 and scaled_max <= .025, (rank, field, rel_l2, scaled_max)
    return metrics


def test_kimi_k31_fc2_atomic_tp8(tmp_path: Path):
    model = Path(os.environ["MODEL_PATH"]).resolve()
    config = json.loads((model / "config.json").read_text())
    assert "KimiK31ForConditionalGeneration" in config["architectures"]
    text = config["text_config"]
    assert text["num_experts_per_token"] == 16
    first_dense = text.get("first_k_dense_replace", 0)
    cadence = text.get("moe_layer_freq", 1)
    first_moe = ((first_dense + cadence - 1) // cadence) * cadence
    (tmp_path / "patch.yaml").write_text(PATCHES)
    print(f"Rank dumps and comparisons: {tmp_path}")
    (tmp_path / "case.json").write_text(json.dumps({
        "model": str(model), "layer": first_moe, "args": COMMON_ARGS, "request": FIXED_REQUEST,
    }, indent=2))
    collect(model, tmp_path / "legacy", first_moe, False)
    collect(model, tmp_path / "atomic", first_moe, True)
    legacy = [load_run(tmp_path / "legacy" / run, "k3_legacy_fc2", first_moe) for run in ("run1", "run2")]
    atomic = [load_run(tmp_path / "atomic" / run, "k3_atomic_fc2", first_moe) for run in ("run1", "run2")]
    pairs = {
        "legacy_repeat": (legacy[0], legacy[1]), "atomic_repeat": (atomic[0], atomic[1]),
        "pair1": (legacy[0], atomic[0]), "pair2": (legacy[1], atomic[1]),
    }
    (tmp_path / "errors.json").write_text(json.dumps({
        name: compare(left, right) for name, (left, right) in pairs.items()
    }, indent=2))
