"""Width-four KDA prefill with dense Q, K and V planes on PPU."""

import torch
import triton
import triton.language as tl


@triton.jit
def _accumulate_pair(acc, x, w):
    # Match the generic PPU kernel: only even channels contract the last two taps.
    return tl.inline_asm_elementwise(
        "ppu.fma.rn.f32 $0, $4, $6, $2; "
        "ppu.mul.rn.f32 $1, $5, $7; "
        "ppu.add.rn.f32 $1, $1, $3;",
        constraints="=&f,=&f,f,f,f,f,f,f",
        dtype=tl.float32,
        args=[acc, x.to(tl.float32), w],
        is_pure=True,
        pack=2,
    )


@triton.jit
def _ppu_kda_conv4_kernel(
    X,
    W,
    States,
    Slot,
    Init,
    Y,
    num_slots,
    N,
    Offsets,
    batch_size,
    SEARCH_STEPS: tl.constexpr,
    MULTI: tl.constexpr,
    MASK: tl.constexpr,
    C: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    tl.static_assert(T >= 4)
    pid = tl.program_id(0)
    tile = pid // (C // B)
    channel = pid % (C // B)
    width: tl.constexpr = C // 3
    plane = channel // (width // B)
    # PLA consumes contiguous planes. Their pitch uses the whole batch length.
    Y += plane * N.to(tl.int64) * width
    if SEARCH_STEPS:
        # Reserve floor(start / T) + seq for each sequence's first tile.
        # One extra tile per boundary suffices even for misaligned starts.
        seq = 0
        for j in tl.static_range(SEARCH_STEPS):
            step = 1 << (SEARCH_STEPS - j - 1)
            mid = tl.minimum(seq + step, batch_size - 1)
            seq = tl.where(tl.load(Offsets + mid) // T + mid <= tile, mid, seq)
        tile -= tl.load(Offsets + seq) // T + seq
    else:
        seq = tl.program_id(1)
    if MULTI:
        start = tl.load(Offsets + seq).to(tl.int64)
        length = tl.load(Offsets + seq + 1) - start
        X += start * S
        Y += start * width
    else:
        length = N
    t = tile.to(tl.int64) * T
    if t >= length:
        return
    slot = tl.load(Slot + seq).to(tl.int64)
    if (slot < 0) | (slot >= num_slots):
        return
    d = channel * B + tl.arange(0, B)
    p = X + t * S + d
    wd = tl.load(W + channel * (B * 4) + tl.arange(0, B * 4))
    even, odd = tl.split(tl.reshape(wd, (B * 2, 2)))
    w0, w2 = tl.split(tl.reshape(even, (B, 2)))
    w1, w3 = tl.split(tl.reshape(odd, (B, 2)))
    if t == 0:
        # Only the first tile consumes the old state, so it also owns the update.
        ps = States + slot * 3 * C + d
        use = tl.load(Init + seq).to(tl.int1)
        a = tl.load(ps, use, 0.0).to(X.dtype.element_ty)
        b = tl.load(ps + C, use, 0.0).to(X.dtype.element_ty)
        c = tl.load(ps + 2 * C, use, 0.0).to(X.dtype.element_ty)
        if MASK and length < 3:
            z = tl.load(X + d)
            if length == 1:
                tl.store(ps, b)
                tl.store(ps + C, c)
                tl.store(ps + 2 * C, z)
            else:
                tl.store(ps, c)
                tl.store(ps + C, z)
                tl.store(ps + 2 * C, tl.load(X + S + d))
        else:
            for i in tl.static_range(3):
                tl.store(ps + i * C, tl.load(X + (length - 3 + i) * S + d))
    else:
        a = tl.load(p - 3 * S)
        b = tl.load(p - 2 * S)
        c = tl.load(p - S)
    dst = Y + d % width
    for i in tl.static_range(T):
        valid = t + i < length if MASK else None
        z = tl.load(p + i * S, valid, other=0.0 if MASK else None)
        # The reference starts from +0. Dropping that add can preserve -0 instead.
        first = tl.inline_asm_elementwise(
            "ppu.add.rn.f32 $0, $1, $2;",
            constraints="=f,f,f",
            dtype=tl.float32,
            args=[a * w0, tl.full((B,), 0.0, tl.float32)],
            is_pure=True,
            pack=1,
        )
        acc = tl.fma(b.to(tl.float32), w1, first)
        acc = _accumulate_pair(acc, c, w2)
        acc = _accumulate_pair(acc, z, w3)
        tl.store(dst + (t + i) * width, acc / (1 + tl.exp2(-1.44269504 * acc)), valid)
        a, b, c = b, c, z


def _try_ppu_kda_conv4(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    states: torch.Tensor,
    indices: torch.Tensor,
    initial: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: list[int],
) -> torch.Tensor | None:
    tokens, channels = x.shape
    batch = len(seq_lens_cpu)
    # Below these measured crossover points the generic launch is cheaper.
    if not batch or tokens < (8 if batch == 1 else 128):
        return None
    if not (
        x.dtype == states.dtype == torch.bfloat16
        and x.stride(1) == 1
        and weight.dtype == torch.float32
        and weight.shape == (channels, 4)
        and weight.is_contiguous()
        and states.shape[1:] == (3, channels)
        and states.is_contiguous()
        and query_start_loc.numel() == batch + 1
        and indices.numel() >= batch
        and initial.numel() >= batch
        and indices.is_contiguous()
        and initial.is_contiguous()
        and query_start_loc.is_contiguous()
    ):
        return None

    # Smaller tiles expose more parallel work on short prefills.
    if tokens <= 160:
        block_t, block_c = 4, 64
    elif tokens <= 320:
        block_t, block_c = 6, 128
    elif tokens <= 640:
        block_t, block_c = 8, 128
    else:
        block_t, block_c = 16, 128
    if channels % (3 * block_c):
        return None

    longest = max(seq_lens_cpu)
    # Avoid launching mostly empty tiles on batches dominated by one long request.
    compact = batch * longest > 2 * tokens
    tiles = (
        triton.cdiv(tokens, block_t) + batch - 1
        if compact
        else triton.cdiv(longest, block_t)
    )
    grid = (tiles * (channels // block_c), 1 if compact else batch)
    out = x.new_empty((3, tokens, channels // 3))
    _ppu_kda_conv4_kernel[grid](
        x,
        weight,
        states,
        indices,
        initial,
        out,
        states.shape[0],
        tokens,
        query_start_loc,
        batch,
        (batch - 1).bit_length() if compact else 0,
        batch > 1,
        any(n % block_t for n in seq_lens_cpu),
        channels,
        x.stride(0),
        block_c,
        block_t,
        num_warps=1,
    )
    return out
