"""Persistent PCCL receive window for K3.1 shared-expert CE AllGather."""

import logging
import math

import torch

from sglang.srt.layers.cp.padding import get_cp_padding_align_size
from sglang.srt.runtime_context import (
    get_buffer,
    get_parallel,
    get_schedule,
    max_prefill_buffer_tokens,
)
from sglang.srt.utils.common import round_up
from sglang.srt.utils.cuda_vmm_utils import tensor_from_pointer

logger = logging.getLogger(__name__)


def prepare_shared_ce_gather(
    local: torch.Tensor, shard, group, *, capturing: bool = False
) -> torch.Tensor:
    """Register before the fork in eager mode; reuse registered storage in capture."""
    if group is None or group.ranks != shard.group.ranks:
        raise ValueError("Shared-expert CE AllGather requires full shared TP")
    return shared_ce_gather_output(
        local, group, rows=shard.padded_size, capturing=capturing
    )


def shared_ce_gather_output(
    local: torch.Tensor, group, *, rows: int, capturing: bool = False
) -> torch.Tensor:
    """The first ``rows`` rows of ``group``'s process-lifetime registered
    receive window for gathers of ``local``-shaped rows."""
    comm = group.pynccl_comm
    if comm is None or not comm.available:
        raise RuntimeError("Shared-expert CE AllGather requires a PCCL communicator")
    key = (
        f"k3_shared_ce_ag:{group.unique_name}:{local.device}:"
        f"{local.dtype}:{tuple(local.shape[1:])}"
    )

    def allocate() -> torch.Tensor:
        """Allocate a process-lifetime window before graph capture."""
        if capturing:
            raise RuntimeError("Shared-expert CE AllGather must allocate during warmup")
        ceiling = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
        alignment = group.world_size
        if get_parallel().enable_cp_tp_group_sharing:
            alignment *= get_cp_padding_align_size()
        capacity = round_up(ceiling, alignment)
        if rows > capacity:
            raise RuntimeError(
                f"Shared-expert CE AllGather needs {rows} rows, capacity is {capacity}"
            )
        shape = (capacity, *local.shape[1:])
        nbytes = math.prod(shape) * local.element_size()
        with torch.cuda.device(local.device), torch.inference_mode(False):
            ptr = comm.nccl.ncclMemAlloc(nbytes)
            if not comm.register_comm_window_raw(ptr, nbytes):
                raise RuntimeError(
                    "PCCL did not register a symmetric receive window for CE AllGather"
                )
            output = tensor_from_pointer(
                ptr,
                nbytes,
                shape=shape,
                dtype=local.dtype,
                device_id=local.device.index,
            )
        logger.info(
            "K3 shared-expert CE AG receive buffer on %s: %d rows, %.1f MiB",
            group.unique_name,
            capacity,
            nbytes / (1024 * 1024),
        )
        return output

    output = get_buffer(key, allocate)
    if rows > output.shape[0]:
        raise RuntimeError(
            f"Shared-expert CE AllGather needs {rows} rows, capacity is {output.shape[0]}"
        )
    return output[:rows]
