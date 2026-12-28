"""PPU KDA gated RMSNorm with a strided gate and rank-major CP output."""

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.kernels.ops.attention.fla.fused_norm_gate import rms_norm_gated
from sglang.kernels.ops.layernorm.k3_kda_norm import kimi_k3_kda_norm_interleave
from sglang.kernels.ops.memory.interleave_rows import interleave_rows
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=15, suite="stage-a-test-1-gpu-ppu")


@marker.parametrize("tokens", [2048, 8192, 16384])
@marker.benchmark("impl", ["separate", "fused"])
def benchmark(tokens: int, impl: str):
    if not is_sail_runtime():
        marker.skip("PPU only")
    cp, heads, dim = 8, 12, 128
    width = heads * dim
    x = create_random(tokens, width)
    packed = create_random(tokens, 6288)
    weight = create_random(dim)

    def run(x, packed, weight):
        # Slice after rotating the packed allocation so cloning preserves gate stride.
        gate = packed[:, 3 * width : 4 * width]
        if impl == "fused":
            return kimi_k3_kda_norm_interleave(x, gate, weight, cp_size=cp, eps=1e-5)
        y = rms_norm_gated(
            x.view(tokens, heads, dim),
            gate.view(tokens, heads, dim),
            weight,
            bias=None,
            activation="sigmoid",
            eps=1e-5,
        )
        return interleave_rows(y.flatten(1), cp, tokens, to_rank_major=True)

    return marker.do_bench(
        run,
        input_args=(x, packed, weight),
        memory_args=(x, packed[:, 3 * width : 4 * width], weight),
    )


if __name__ == "__main__":
    benchmark.run()
