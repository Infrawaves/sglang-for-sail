"""Correctness coverage for the Kimi-K3 PPU SM8x attention-residual path."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.attn_res import attn_res_fused_sm8x
from sglang.srt.layers.attn_residual import (
    AttnResidual,
    _aggregate_fused,
    _use_sm8x_fused,
    aggregate_stream_torch,
    get_cw,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")
# backend-specific: PPU Triton must preserve the uncached FP32 reduction order.
register_ppu_ci(est_time=120, suite="stage-a-test-1-gpu-ppu")

_H = 7168
_EPS = 1e-6


def _make_modules(seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    norm = RMSNorm(_H, eps=_EPS).to(device="cuda", dtype=torch.bfloat16)
    proj = ReplicatedLinear(
        _H, 1, bias=False, params_dtype=torch.bfloat16, quant_config=None
    ).to(device="cuda")
    with torch.no_grad():
        norm.weight.copy_(1 + 0.1 * torch.randn(_H, generator=gen, device="cuda"))
        proj.weight.copy_(torch.randn(1, _H, generator=gen, device="cuda") * _H**-0.5)
    return proj, norm


def _make_inputs(T: int, seed: int, num_bank_slots: int = 9):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    prefix = torch.randn(T, _H, generator=gen, device="cuda").to(torch.bfloat16)
    bank = torch.randn(T, num_bank_slots, _H, generator=gen, device="cuda").to(
        torch.bfloat16
    )
    return prefix, bank


def _sm8x_reference(prefix, delta, bank, nvb, proj, score_norm, out_norm):
    if delta is not None:
        prefix = (prefix.float() + delta.float()).to(prefix.dtype)
    rows = torch.cat([bank[:, :nvb], prefix.unsqueeze(1)], dim=1).float()
    cw = get_cw(proj, score_norm)
    scores = (rows * cw.float()).sum(-1)
    scores *= torch.rsqrt(rows.square().mean(-1) + _EPS)
    probs = torch.softmax(scores, dim=-1)
    mixed = (probs.unsqueeze(-1) * rows).sum(dim=1)
    normed = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + _EPS)
    return normed * out_norm.weight.float(), prefix


class TestKimiK3AttentionResidualSM8x(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        cls.proj, cls.norm = _make_modules(seed=0)

    def test_sm8x_fused_matches_reference_and_writes_bank(self):
        out_norm = RMSNorm(_H, eps=_EPS).to(device="cuda", dtype=torch.bfloat16)
        gen = torch.Generator(device="cuda").manual_seed(5)
        with torch.no_grad():
            out_norm.weight.copy_(
                1 + 0.1 * torch.randn(_H, generator=gen, device="cuda")
            )

        for nvb in range(1, 9):
            for T, use_delta, write_bank in (
                (1, False, False),
                (17, False, True),
                (17, True, True),
                (257, True, False),
            ):
                with self.subTest(nvb=nvb, T=T, delta=use_delta, write=write_bank):
                    prefix, bank = _make_inputs(T, 1000 * nvb + 10 * T + use_delta)
                    delta = torch.randn_like(prefix) if use_delta else None
                    prefix_ref, bank_ref = prefix.clone(), bank.clone()

                    out, updated_prefix = attn_res_fused_sm8x(
                        prefix,
                        bank,
                        nvb,
                        get_cw(self.proj, self.norm),
                        out_norm.weight,
                        self.norm.variance_epsilon,
                        delta=delta,
                        write_bank_row=write_bank,
                    )
                    ref, expected_prefix = _sm8x_reference(
                        prefix_ref,
                        delta,
                        bank_ref,
                        nvb,
                        self.proj,
                        self.norm,
                        out_norm,
                    )
                    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=4e-2)
                    torch.testing.assert_close(updated_prefix, expected_prefix)

                    eager = out_norm(
                        aggregate_stream_torch(
                            expected_prefix,
                            bank_ref,
                            nvb,
                            self.proj,
                            self.norm,
                        )
                    )
                    fallback = _aggregate_fused(
                        expected_prefix,
                        bank_ref,
                        nvb,
                        self.proj,
                        self.norm,
                        out_norm,
                    )
                    torch.testing.assert_close(
                        out.float(), eager.float(), rtol=2e-2, atol=4e-2
                    )
                    torch.testing.assert_close(
                        out.float(), fallback.float(), rtol=2e-2, atol=4e-2
                    )
                    self.assertTrue(torch.equal(bank[:, :nvb], bank_ref[:, :nvb]))
                    if write_bank:
                        self.assertTrue(torch.equal(bank[:, nvb], expected_prefix))
                    else:
                        self.assertTrue(torch.equal(bank[:, nvb], bank_ref[:, nvb]))
                    self.assertTrue(
                        torch.equal(bank[:, nvb + 1 :], bank_ref[:, nvb + 1 :])
                    )
                    if use_delta:
                        self.assertTrue(torch.equal(prefix, prefix_ref))
                    else:
                        self.assertIs(updated_prefix, prefix)

    def test_sm8x_fuses_initial_snapshot(self):
        out_norm = RMSNorm(_H, eps=_EPS).to(device="cuda", dtype=torch.bfloat16)
        gen = torch.Generator(device="cuda").manual_seed(6)
        with torch.no_grad():
            out_norm.weight.copy_(
                1 + 0.1 * torch.randn(_H, generator=gen, device="cuda")
            )

        hidden_states, _ = _make_inputs(17, seed=7)
        residual = AttnResidual(hidden_states, block_num=2)
        with (
            patch("sglang.srt.layers.attn_residual._use_sm8x_fused", return_value=True),
            patch.object(
                residual,
                "write",
                side_effect=AssertionError("initial snapshot must be fused"),
            ),
        ):
            out, prefix = residual.forward(
                hidden_states,
                None,
                self.proj,
                self.norm,
                out_norm,
                write=True,
            )

        torch.testing.assert_close(
            out.float(), out_norm(hidden_states).float(), rtol=2e-2, atol=4e-2
        )
        self.assertIs(prefix, hidden_states)
        self.assertEqual(residual.num_valid_blocks, 1)
        self.assertIsNone(residual._inv_rms_cache.values)
        self.assertTrue(torch.equal(residual.block_residual[:, 0], hidden_states))

    @patch("sglang.srt.layers.attn_residual._use_sm8x_fused", return_value=True)
    def test_snapshot_reuse_matches_uncached_reductions(self, _):
        other_proj, other_norm = _make_modules(seed=13)
        other_norm.variance_epsilon = 1e-2
        for T, slots, inherited in ((256, 4, 0), (257, 6, 4), (511, 8, 4)):
            with self.subTest(T=T, slots=slots, inherited=inherited):
                x, bank = _make_inputs(T, seed=T, num_bank_slots=slots)
                residual = AttnResidual(x, slots, bank[:, :inherited])
                residual.block_residual[:, inherited:].copy_(bank[:, inherited:])
                out = torch.empty_like(x)
                delta = torch.randn_like(x)

                def check(proj, norm, write=False, add=False):
                    nvb = residual.num_valid_blocks
                    expected, prefix = attn_res_fused_sm8x(
                        x,
                        bank,
                        nvb,
                        get_cw(proj, norm, torch.bfloat16),
                        norm.weight,
                        norm.variance_epsilon,
                        delta=delta if add else None,
                        write_bank_row=write,
                    )
                    actual, updated = residual.forward(
                        delta if add else x,
                        x if add else None,
                        proj,
                        norm,
                        norm,
                        write=write,
                        out=out,
                    )
                    self.assertIs(actual, out)
                    for a, b in (
                        (actual, expected),
                        (updated, prefix),
                        (residual.block_residual, bank),
                    ):
                        self.assertTrue(
                            torch.equal(a.view(torch.int16), b.view(torch.int16))
                        )

                for n in range(inherited, slots):
                    check(self.proj, self.norm, write=True, add=n > 0)
                    check(self.proj, self.norm)
                # An epsilon change must rebuild every row, both for this read
                # and for the next read that reuses the refreshed scalars.
                residual._inv_rms_cache.values.fill_(float("nan"))
                check(other_proj, other_norm)
                check(other_proj, other_norm, add=True)
                check(self.proj, self.norm, add=True)

    @patch("sglang.srt.layers.attn_residual._use_sm8x_fused", return_value=True)
    def test_standalone_write_and_slice_reads(self, _):
        x, bank = _make_inputs(513, seed=42, num_bank_slots=6)
        residual = AttnResidual(x, 6, bank[:, :4])
        cw = get_cw(self.proj, self.norm, torch.bfloat16)
        residual.forward(x, None, self.proj, self.norm, self.norm)
        residual.write(bank[:, 4])
        for rows in (None, slice(256, 513), slice(0, 255), None):
            with self.subTest(rows=rows):
                local = x if rows is None else x[rows]
                expected, _ = attn_res_fused_sm8x(
                    local,
                    bank if rows is None else bank[rows],
                    5,
                    cw,
                    self.norm.weight,
                    _EPS,
                )
                actual, _ = residual.forward(
                    local,
                    None,
                    self.proj,
                    self.norm,
                    self.norm,
                    rows=rows,
                )
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                )

    def test_sm8x_dispatch_is_sail_only(self):
        with (
            patch("sglang.srt.layers.attn_residual.is_sail", return_value=False),
            patch(
                "sglang.srt.layers.attn_residual.torch.cuda.get_device_capability",
                return_value=(8, 9),
            ),
            patch.object(torch.version, "hip", None),
            patch("sglang.srt.layers.attn_residual._SM8X_FUSED_SUPPORTED", None),
        ):
            self.assertFalse(_use_sm8x_fused(_H))

        with (
            patch("sglang.srt.layers.attn_residual.is_sail", return_value=True),
            patch(
                "sglang.srt.layers.attn_residual.torch.cuda.get_device_capability",
                return_value=(8, 9),
            ),
            patch.object(torch.version, "hip", None),
            patch("sglang.srt.layers.attn_residual._SM8X_FUSED_SUPPORTED", None),
        ):
            self.assertTrue(_use_sm8x_fused(_H))
            self.assertFalse(_use_sm8x_fused(4096))


if __name__ == "__main__":
    unittest.main()
