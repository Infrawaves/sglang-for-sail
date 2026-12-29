"""PPU K3.1 sparse prefill and paged decode over one FP8 DSA KV cache."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.utils.common import is_sail
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@pytest.mark.skipif(not is_sail(), reason="PPU FlashMLA kernels are required")
def test_sparse_prefill_and_kv_decode_share_fp8_cache():
    from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
        dequantize_k_cache_paged_dsa as dequantize_k_cache_paged,
    )
    from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache
    from sglang.srt.hardware_backend.ppu.attention.flash_mla import (
        FlashMLASchedMeta,
        flash_mla_sparse_fwd,
        flash_mla_with_kvcache,
    )

    torch.manual_seed(17)
    kv = (torch.randn(4, 64, 1, 576, device="cuda") * 0.25).to(torch.bfloat16)
    q = (torch.randn(16, 64, 576, device="cuda") * 0.25).to(torch.bfloat16)
    fp8_cache = quantize_k_cache(kv, pow2_scale=True)
    slots = torch.arange(1, 129, device="cuda", dtype=torch.int32)
    selected_kv = dequantize_k_cache_paged(fp8_cache, slots)
    topk = torch.arange(128, device="cuda", dtype=torch.int32)
    indices = topk.view(1, 1, 128).expand(16, 1, 128).contiguous()
    lengths = torch.full((16,), 128, device="cuda", dtype=torch.int32)
    scale = 576**-0.5

    prefill, _, _ = flash_mla_sparse_fwd(
        q, selected_kv, indices, scale, d_v=512, topk_length=lengths
    )
    keys = selected_kv[:, 0].float()
    reference = torch.softmax(q.float() @ keys.T * scale, dim=-1) @ keys[:, :512]
    torch.testing.assert_close(prefill.float(), reference, atol=0.02, rtol=0.02)

    decode, _ = flash_mla_with_kvcache(
        q[:1, None],
        fp8_cache,
        torch.empty((1, 0), device="cuda", dtype=torch.int32),
        torch.tensor([256], device="cuda", dtype=torch.int32),
        512,
        FlashMLASchedMeta(),
        softmax_scale=scale,
        indices=slots.view(1, 1, 128),
        topk_length=lengths[:1],
        is_fp8_kvcache=False,
        kv_format="V32",
    )
    torch.testing.assert_close(
        decode.reshape(64, 512).float(), reference[0], atol=0.02, rtol=0.02
    )


@pytest.mark.skipif(
    not is_sail() or torch.cuda.get_device_capability() != (8, 9),
    reason="quantized sparse prefill requires ZW-M890P",
)
def test_native_fp8_prefill_matches_paged_bytes():
    from sglang.kernels.ops.attention.dsa.dequant_k_cache import concat_cast_kv_fp8_pad

    torch.manual_seed(17)
    fresh = torch.randn(129, 1, 576, dtype=torch.bfloat16, device="cuda")
    fresh[0].zero_()
    fresh[1, :, :128] = 448.0
    slots = torch.arange(129, device="cuda", dtype=torch.int64).roll(5)
    cache = torch.full((130, 1, 576), 42, device="cuda", dtype=torch.uint8)
    expected = cache.clone()
    packed = fresh.to(torch.float8_e4m3fn).view(torch.uint8)
    valid = slots != 0
    expected[slots[valid]] = packed[valid]
    # Padding rows have no corresponding slot and must only zero the flat tail.
    flat = torch.full((137, 576), 42, device="cuda", dtype=torch.uint8)
    concat_cast_kv_fp8_pad(
        out=flat.view(torch.float8_e4m3fn),
        num_tokens=len(fresh),
        k=fresh[..., :512],
        k_rope=fresh[..., 512:],
        loc=slots,
        cache=cache.view(torch.float8_e4m3fn),
    )
    assert torch.equal(cache, expected)
    assert torch.equal(flat[: len(fresh)], packed[:, 0])
    assert not flat[len(fresh) :].any()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="native E4M3 casts require SM89 or newer",
)
@pytest.mark.parametrize(
    "case,gather,writer",
    [
        ("direct", None, "fused"),
        ("strided", None, "fused"),
        ("prefix", [3, 7, 13], "pool"),
        ("pcp_subset", [13], "pool"),
        ("indirect", None, "pool"),
        ("padded", None, "pool"),
        ("no_save", None, None),
        ("too_many_slots", None, None),
        ("missing_rope", None, None),
    ],
)
def test_native_fp8_forward_extend(monkeypatch, case, gather, writer):
    """Write each logical slot once, never reading beyond the supplied K rows."""
    from sglang.srt.layers.attention import dsa_backend
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    loc = torch.tensor([7, 90, 13, 91], device="cuda")[::2]
    if case not in ("strided", "prefix"):
        loc = loc.contiguous()
    rows = {"padded": 3, "too_many_slots": 1}.get(case, 2)
    fresh = torch.randn(rows, 1, 576, device="cuda", dtype=torch.bfloat16)
    cache = torch.full((16, 1, 576), 42, device="cuda", dtype=torch.uint8)
    expected = cache.clone()
    packed = fresh.to(torch.float8_e4m3fn).view(torch.uint8)
    if writer:
        expected[[7, 13]] = packed[:2]

    writes = []
    cast = dsa_backend.concat_cast_kv_fp8_pad

    def record_cast(*args, cache, loc):
        if cache is not None:
            writes.append("fused")
            assert loc.is_contiguous() and loc.tolist() == [7, 13]
        return cast(*args, cache=cache, loc=loc)

    def pool_write(layer, slots, k, k_rope):
        writes.append("pool")
        assert slots.is_contiguous() and slots.tolist() == [7, 13]
        assert len(k) == len(k_rope) == len(slots)
        cache[slots] = (
            torch.cat((k, k_rope), -1).to(torch.float8_e4m3fn).view(torch.uint8)
        )

    # Return the actual flat KV input instead of running FlashMLA.
    monkeypatch.setitem(
        sys.modules,
        "flash_mla",
        SimpleNamespace(
            flash_mla_sparse_quantized_fwd=lambda kv, **kw: (kv, None, None)
        ),
    )
    monkeypatch.setattr(dsa_backend, "concat_cast_kv_fp8_pad", record_cast)
    backend = dsa_backend.DeepseekSparseAttnBackend.__new__(
        dsa_backend.DeepseekSparseAttnBackend
    )
    backend.dsa_prefill_impl = "flashmla_sparse_quantized"
    backend._fuse_dsa_fp8_store = case != "indirect"
    backend.dsa_kv_cache_store_fp8 = False
    backend.use_mha = backend.use_fused_topk = False
    backend.hisparse_coordinator = None
    backend.attn_dcp_size = backend.dsa_index_kpool = 1
    backend.device_sm_major = 8
    backend.kimi_k31 = True
    backend.token_to_kv_pool = SimpleNamespace(
        get_key_buffer=lambda _: cache.view(torch.float8_e4m3fn),
        set_mla_kv_buffer=pool_write,
    )
    backend.forward_metadata = SimpleNamespace(
        page_table_1_flattened=torch.tensor(gather, device="cuda") if gather else None,
        topk_indices_offset=torch.zeros(1, device="cuda", dtype=torch.int32),
        dsa_cache_seqlens_int32=torch.ones(1, device="cuda", dtype=torch.int32),
    )
    layer = SimpleNamespace(
        layer_id=0,
        is_cross_attention=False,
        tp_q_head_num=1,
        head_dim=576,
        v_head_dim=512,
        scaling=1.0,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        out_cache_loc=loc,
        extend_prefix_lens_cpu=[int(case == "prefix")],
    )

    def forward():
        return backend.forward_extend(
            fresh[:1],
            fresh[..., :512],
            fresh[..., :512],
            layer,
            batch,
            save_kv_cache=case != "no_save",
            k_rope=None if case == "missing_rope" else fresh[..., 512:],
            topk_indices=torch.zeros(1, 1, device="cuda", dtype=torch.int32),
        )

    if case in ("too_many_slots", "missing_rope"):
        with pytest.raises(
            ValueError, match="cache_loc" if case == "too_many_slots" else "k_rope"
        ):
            forward()
    else:
        flat = forward().view(torch.uint8)
        assert torch.equal(flat, expected[gather] if gather else packed)
    assert writes == ([writer] if writer else [])
    assert torch.equal(cache, expected)


@pytest.mark.skipif(
    not is_sail() or torch.cuda.get_device_capability() != (8, 9),
    reason="quantized sparse prefill requires ZW-M890P",
)
@pytest.mark.parametrize(
    "heads,has_prefix,native",
    [(12, False, False), (12, False, True), (96, True, False), (96, True, True)],
)
def test_quantized_prefill(heads, has_prefix, native):
    from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
        dequantize_k_cache_paged_dsa as dequantize_k_cache_paged,
    )
    from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    torch.manual_seed(17)
    kv = (torch.randn(2, 64, 1, 576, device="cuda") * 0.5).bfloat16()
    fresh = kv.view(-1, 1, 576)
    kv_cache = (
        fresh.to(torch.float8_e4m3fn)
        if native
        else quantize_k_cache(kv, pow2_scale=True).view(-1, 1, 656)
    )
    slots = None
    if has_prefix:
        # Two requests can reference the same physical slot in different ragged rows.
        slots = (torch.arange(128, device="cuda", dtype=torch.int32) * 17) % 97
        keys = (
            fresh[slots.long()] if native else dequantize_k_cache_paged(kv_cache, slots)
        )
    else:
        keys = fresh

    q = (torch.randn(3, heads, 576, device="cuda") * 0.5).bfloat16()
    cols = torch.arange(128, dtype=torch.int32, device="cuda")
    indices = cols.roll(13).expand(len(q), -1).contiguous()
    indices[:, 11] = -1
    lengths = torch.tensor([32, 95, 128], dtype=torch.int32, device="cuda")
    layer = SimpleNamespace(scaling=192**-0.5, v_head_dim=512)
    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend.device_sm_major = torch.cuda.get_device_capability()[0]
    backend.kimi_k31 = True
    backend.dsa_kv_cache_store_fp8 = not native
    backend.attn_dcp_size = 1
    backend.forward_metadata = SimpleNamespace(
        page_table_1_flattened=slots, dsa_cache_seqlens_int32=lengths
    )
    store_loc = None
    if native and not has_prefix:
        store_loc = torch.arange(1, 129, device="cuda", dtype=torch.int32).roll(3)
        kv_cache = kv_cache.new_zeros((129, 1, 576))
    result = backend._forward_flashmla_sparse_quantized(
        q,
        kv_cache,
        fresh[..., :512],
        fresh[..., 512:],
        indices,
        layer,
        fused_store_loc=store_loc,
    )
    if store_loc is not None:
        assert torch.equal(
            kv_cache.view(torch.uint8)[store_loc.long()],
            fresh.to(kv_cache.dtype).view(torch.uint8),
        )

    keys = keys[:, 0].to(torch.float8_e4m3fn).float()[indices.clamp_min(0).long()]
    scores = (q.to(torch.float8_e4m3fn).float() @ keys.transpose(1, 2)) * layer.scaling
    valid = (indices >= 0) & (cols < lengths[:, None])
    weights = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
    expected = weights @ keys[..., :512]
    assert result.shape == (len(q), heads, 512)
    assert result.dtype == torch.bfloat16
    assert (result.float() - expected).norm() < 0.04 * expected.norm()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
