"""Shared-expert weight streaming must stage exactly the TP1 shared MLP weights."""

import unittest

import torch

from sglang.srt.layers.communication.k3_shared_weight_stream import (
    WEIGHT_STREAM_AUTO,
    WEIGHT_STREAM_OFF,
    WEIGHT_STREAM_ON,
    rank_major_act,
    rank_major_slot_views,
    slot_copy_plan,
    weight_stream_policy,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _rank_pool(gate_ups, downs, rank, world):
    """Rank r's weight-stream pool: per layer its MergedColumnParallel gate_up
    shard [gate_r; up_r], then its RowParallel down shard."""
    parts = []
    for gate_up, down in zip(gate_ups, downs):
        full = down.shape[1]
        cols = slice(rank * full // world, (rank + 1) * full // world)
        parts += [gate_up[:full][cols], gate_up[full:][cols], down[:, cols]]
    return torch.cat([p.reshape(-1) for p in parts])


class TestSharedWeightStreamPlan(CustomTestCase):
    def test_staging_matches_tp1_weights(self):
        # Pitched pull copies of every rank's shards must rebuild the TP1
        # gate_up ([gate; up] rows) and down (columns) of the requested slot,
        # on every destination rank.
        hidden, full, layers = 8, 12, 3
        for world in (2, 4):
            gate_ups = [torch.randn(2 * full, hidden) for _ in range(layers)]
            downs = [torch.randn(hidden, full) for _ in range(layers)]
            pools = [_rank_pool(gate_ups, downs, r, world) for r in range(world)]
            for slot in range(layers):
                for rank in range(world):
                    with self.subTest(world=world, slot=slot, rank=rank):
                        staging = {
                            "gate_up": torch.full((2 * full, hidden), float("nan")),
                            "down": torch.full((hidden, full), float("nan")),
                        }
                        plan = slot_copy_plan(
                            slot=slot,
                            rank=rank,
                            world_size=world,
                            shard=full // world,
                            hidden=hidden,
                        )
                        # Each op is one CPU launch on a launch-bound path.
                        self.assertEqual(len(plan), 2 * world)
                        for op in plan:
                            dst = staging[op.dst].view(-1)
                            for row in range(op.height):
                                d = op.dst_offset + row * op.dst_pitch
                                s = op.src_offset + row * op.src_pitch
                                dst[d : d + op.width] = pools[op.src_rank][
                                    s : s + op.width
                                ]
                        torch.testing.assert_close(staging["gate_up"], gate_ups[slot])
                        torch.testing.assert_close(staging["down"], downs[slot])

    def test_local_copies_last(self):
        # The copy stream runs the plan serially and the same-GPU pitched
        # copies are SM kernels that wait for free SMs; queued ahead, they hold
        # the copy-engine peer pulls behind them into memory-bound attention.
        for world in (2, 4, 8):
            for rank in range(world):
                with self.subTest(world=world, rank=rank):
                    plan = slot_copy_plan(
                        slot=0, rank=rank, world_size=world, shard=2, hidden=4
                    )
                    sources = [op.src_rank for op in plan]
                    self.assertEqual(sources[-2:], [rank, rank])
                    self.assertNotIn(rank, sources[:-2])


def _gated_silu(x):
    d = x.shape[-1] // 2
    return torch.nn.functional.silu(x[..., :d]) * x[..., d:]


class TestRankMajorLayout(CustomTestCase):
    """PPU backend: AllGathered rank-major shards feed the full-width MLP
    directly, and the same pool keeps serving the TP activation path."""

    def test_gathered_and_sharded_mlps_match_tp1(self):
        hidden, full, layers, rows = 8, 12, 3, 5
        for world in (2, 4):
            shard = full // world
            gate_ups = [torch.randn(2 * full, hidden, dtype=torch.float64) for _ in range(layers)]
            downs = [torch.randn(hidden, full, dtype=torch.float64) for _ in range(layers)]
            pools = []
            for rank in range(world):
                cols = slice(rank * shard, (rank + 1) * shard)
                pool = torch.full((3 * shard * hidden * layers,), float("nan"), dtype=torch.float64)
                for slot in range(layers):
                    gate_up, down_t = rank_major_slot_views(
                        pool, slot=slot, shard=shard, hidden=hidden
                    )
                    # MergedColumnParallel [gate_r; up_r], RowParallel down_r.
                    gate_up.copy_(
                        torch.cat(
                            [gate_ups[slot][:full][cols], gate_ups[slot][full:][cols]]
                        )
                    )
                    down_t.copy_(downs[slot][:, cols].t())
                pools.append(pool)
            x = torch.randn(rows, hidden, dtype=torch.float64)
            for slot in range(layers):
                with self.subTest(world=world, slot=slot):
                    want = _gated_silu(x @ gate_ups[slot].t()) @ downs[slot].t()
                    views = [
                        rank_major_slot_views(p, slot=slot, shard=shard, hidden=hidden)
                        for p in pools
                    ]
                    # AllGather output = rank-major concatenation.
                    staged_gate_up = torch.cat([v[0] for v in views])
                    staged_down = torch.cat([v[1] for v in views]).t()
                    act = rank_major_act(
                        x @ staged_gate_up.t(), _gated_silu, world_size=world
                    )
                    torch.testing.assert_close(act @ staged_down.t(), want)
                    # Activation path: per-rank partials (down param is the
                    # transposed view) summed by the reduce-scatter.
                    partial = sum(
                        _gated_silu(x @ gate_up.t()) @ down_t.t().t()
                        for gate_up, down_t in views
                    )
                    torch.testing.assert_close(partial, want)

    def test_empty_rows(self):
        out = rank_major_act(torch.empty(0, 16), _gated_silu, world_size=4)
        self.assertEqual(out.shape, (0, 8))


class TestWeightStreamPolicy(CustomTestCase):
    def test_prefill_pulls_weights_decode_pulls_activations(self):
        cases = {
            # (disaggregation_mode, env): policy
            ("prefill", None): WEIGHT_STREAM_AUTO,
            ("prefill", True): WEIGHT_STREAM_ON,
            ("prefill", False): WEIGHT_STREAM_OFF,
            ("decode", None): WEIGHT_STREAM_OFF,
            ("decode", True): WEIGHT_STREAM_OFF,
            ("decode", False): WEIGHT_STREAM_OFF,
            ("null", None): WEIGHT_STREAM_OFF,
            ("null", True): WEIGHT_STREAM_ON,
        }
        for (mode, env), want in cases.items():
            with self.subTest(mode=mode, env=env):
                self.assertEqual(
                    weight_stream_policy(disaggregation_mode=mode, env_value=env),
                    want,
                )


if __name__ == "__main__":
    unittest.main()
