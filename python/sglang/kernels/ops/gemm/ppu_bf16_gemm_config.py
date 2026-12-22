from __future__ import annotations

import bisect
import functools
import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_CONFIGS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "configs")
_VALID_BACKENDS = ("deepgemm", "torch")


@dataclass(frozen=True)
class PpuBf16DenseDispatchTable:
    """Parsed per-device dispatch table for PPU BF16 dense GEMM routing.

    ``shapes`` maps ``(N, K)`` to ``(sorted_ms, use_deepgemm_flags)`` so hot-path
    lookups only perform a dict lookup and ``bisect_right`` with zero I/O or
    allocations.
    """

    min_m: int
    shapes: Dict[Tuple[int, int], Tuple[Tuple[int, ...], Tuple[bool, ...]]]


def _parse_dispatch_table(
    raw: dict, config_file_path: str
) -> PpuBf16DenseDispatchTable:
    min_m = int(raw.get("min_m", 0))
    raw_shapes = raw.get("shapes", {})
    if not isinstance(raw_shapes, dict):
        raise ValueError(
            f"Expected 'shapes' object in {config_file_path}, got {type(raw_shapes).__name__}"
        )

    shapes: Dict[Tuple[int, int], Tuple[Tuple[int, ...], Tuple[bool, ...]]] = {}
    for nk_key, m_map in raw_shapes.items():
        parts = nk_key.split(",")
        if len(parts) != 2:
            raise ValueError(
                f"Invalid (N,K) key {nk_key!r} in {config_file_path}; expected 'N,K'"
            )
        n, k = int(parts[0].strip()), int(parts[1].strip())
        if not isinstance(m_map, dict):
            raise ValueError(
                f"Expected M->backend map for shape {nk_key!r} in {config_file_path}"
            )
        entries = []
        for m_key, backend in m_map.items():
            if backend not in _VALID_BACKENDS:
                raise ValueError(
                    f"Invalid backend {backend!r} for shape {nk_key!r} M={m_key!r} "
                    f"in {config_file_path}; expected one of {_VALID_BACKENDS}"
                )
            entries.append((int(m_key), backend == "deepgemm"))
        entries.sort(key=lambda item: item[0])
        shapes[(n, k)] = (
            tuple(m for m, _ in entries),
            tuple(flag for _, flag in entries),
        )
    return PpuBf16DenseDispatchTable(min_m=min_m, shapes=shapes)


@functools.lru_cache(maxsize=4)
def get_ppu_bf16_dense_dispatch_table(
    device_name: Optional[str] = None,
) -> Optional[PpuBf16DenseDispatchTable]:
    """Load and cache the per-device BF16 dense GEMM dispatch table.

    Config files live under ``configs/`` with the name
    ``device_name={DEVICE_NAME},dtype=bf16_dense.json``. A missing file caches
    ``None`` so callers fall back to native ``F.linear`` / ``torch.mm`` without
    re-checking the filesystem on subsequent calls.
    """
    from sglang.srt.utils import get_device_name, log_info_on_rank0

    if device_name is None:
        device_name = get_device_name()
    if not device_name:
        return None

    normalized_device = device_name.replace(" ", "_")
    json_file_name = f"device_name={normalized_device},dtype=bf16_dense.json"
    config_file_path = os.path.join(_CONFIGS_DIR, json_file_name)
    if not os.path.exists(config_file_path):
        log_info_on_rank0(
            logger,
            f"No PPU BF16 dense GEMM config found at {config_file_path}; "
            "keeping native torch.mm/F.linear.",
        )
        return None

    with open(config_file_path) as f:
        raw = json.load(f)
    table = _parse_dispatch_table(raw, config_file_path)
    log_info_on_rank0(
        logger,
        f"Loaded PPU BF16 dense GEMM dispatch table from {config_file_path} "
        f"(min_m={table.min_m}, shapes={len(table.shapes)}).",
    )
    return table


def use_ppu_deepgemm_bf16(
    m: int,
    n: int,
    k: int,
    *,
    device_name: Optional[str] = None,
) -> bool:
    """Return whether ``(m, n, k)`` should route to ``deep_gemm.bf16_gemm_nt``.

    ``m`` is floored to the largest configured M bucket ``<= m`` for ``(n, k)``.
    Any ``m < min_m``, ``m`` below the smallest configured bucket, unlisted
    ``(n, k)``, or device without a config file returns ``False`` (keep native
    ``F.linear`` / ``torch.mm``).
    """
    if torch.compiler.is_compiling():
        return False

    table = get_ppu_bf16_dense_dispatch_table(device_name)
    if table is None or m < table.min_m:
        return False

    entry = table.shapes.get((n, k))
    if entry is None:
        return False

    ms, use_dg = entry
    idx = bisect.bisect_right(ms, m) - 1
    if idx < 0:
        return False
    return use_dg[idx]
