"""Floor-M dispatch for K3 all-gather + GEMM. DeepGEMM selects the math tile."""

from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path
from typing import NamedTuple

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs" / "ag_gemm"


class DispatchTable(NamedTuple):
    ms: tuple[int, ...]
    modes: tuple[str, ...]

    def select(self, m: int) -> str | None:
        # A disabled bucket also stops the preceding fused range.
        i = bisect_right(self.ms, m) - 1
        if i < 0 or self.modes[i] == "baseline":
            return None
        return self.modes[i]


def load_dispatch_table(
    world_size: int, k: int, n: int, device_name: str, *, use_fp8_gemm: bool = False
) -> DispatchTable | None:
    directory = _CONFIG_DIR / "fp8" if use_fp8_gemm else _CONFIG_DIR
    path = directory / f"world={world_size},K={k},N={n},device_name={device_name}.json"
    if not path.is_file():
        return None
    with path.open() as f:
        table = json.load(f)
    configs = sorted(
        (int(m), config["mode"] if config["enabled"] else "baseline")
        for m, config in table["configs"].items()
    )
    return DispatchTable(
        tuple(m for m, _ in configs), tuple(mode for _, mode in configs)
    )
