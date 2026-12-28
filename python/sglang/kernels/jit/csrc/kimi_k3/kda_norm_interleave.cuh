#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {
namespace details {

constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kThreads = 128;
constexpr uint32_t kItems = 2;
constexpr uint32_t kPack = 8;
constexpr uint32_t kLanes = kHeadDim / kPack;

__global__ void kda_norm_interleave_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ gate,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ out,
    uint32_t row_packs,
    int64_t gate_stride,
    uint32_t rank_packs,
    float eps) {
  using Vec = device::AlignedVector<bf16_t, kPack>;
  const uint32_t base = blockIdx.x * kThreads * kItems + threadIdx.x;
  Vec xv[kItems], gv[kItems], w;
  w.load(weight, device::get_lane_id<kLanes>());
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const uint32_t i = base + j * kThreads;
    // Each grid row writes one rank's shard. Keep both half-warps in the shuffle on a partial tail.
    if (i < rank_packs) {
      const uint32_t row = i / row_packs;
      const uint32_t col = i % row_packs;
      const int64_t token = row * gridDim.y + blockIdx.y;
      xv[j].load(x, token * row_packs + col);
      gv[j].load(gate, token * gate_stride + col);
    } else {
      xv[j].fill(bf16_t(0.0f));
      gv[j].fill(bf16_t(0.0f));
    }
  }
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    float sum = 0.0f;
#pragma unroll
    for (int l = 0; l < kPack; ++l) {
      const float v = static_cast<float>(xv[j][l]);
      sum += v * v;
    }
    sum = device::warp::reduce_sum<kLanes>(sum);
    // Match Triton's div.full and exp2 lowering before rounding to BF16.
    const float rms = __fsqrt_rn(sum * (1.0f / kHeadDim) + eps);
    float inv;
    asm("div.full.f32 %0, %1, %2;" : "=f"(inv) : "f"(1.0f), "f"(rms));
    Vec y;
#pragma unroll
    for (int l = 0; l < kPack; ++l) {
      const float sigmoid = __fdividef(1.0f, 1.0f + __exp2f(-1.44269504f * static_cast<float>(gv[j][l])));
      y[l] = static_cast<float>(xv[j][l]) * inv * static_cast<float>(w[l]) * sigmoid;
    }
    const uint32_t i = base + j * kThreads;
    if (i < rank_packs) {
      y.store(out, static_cast<int64_t>(blockIdx.y) * rank_packs + i);
    }
  }
}
}  // namespace details

/// \brief Write K3.1 sigmoid-gated RMSNorm output in CP rank order.
inline void kda_norm_interleave(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView out,
    int64_t cp_size,
    double eps) {
  host::SymbolicSize tokens, width, gate_stride;
  host::SymbolicDevice dev;
  host::TensorMatcher({tokens, width})
      .with_device<kDLCUDA>(dev)
      .with_dtype<bf16_t>()
      .ensure_alignment(16)
      .verify(x)
      .verify(out);
  host::TensorMatcher({tokens, width})
      .with_strides({gate_stride, 1})
      .with_device<kDLCUDA>(dev)
      .with_dtype<bf16_t>()
      .ensure_alignment(16)
      .verify(gate);
  host::TensorMatcher({details::kHeadDim})
      .with_device<kDLCUDA>(dev)
      .with_dtype<bf16_t>()
      .ensure_alignment(16)
      .verify(weight);
  CHECK_HOST(cp_size > 0 && tokens.unwrap() % cp_size == 0);
  CHECK_HOST(width.unwrap() % details::kHeadDim == 0);
  const auto row_packs = width.unwrap() / details::kPack;
  const auto rank_packs = tokens.unwrap() / cp_size * row_packs;
  CHECK_HOST(rank_packs <= UINT32_MAX);
  constexpr uint32_t block = details::kThreads * details::kItems;
  const dim3 grid(host::div_ceil(rank_packs, block), cp_size);
  host::LaunchKernel(grid, details::kThreads, dev.unwrap())(
      details::kda_norm_interleave_kernel,
      static_cast<const bf16_t*>(x.data_ptr()),
      static_cast<const bf16_t*>(gate.data_ptr()),
      static_cast<const bf16_t*>(weight.data_ptr()),
      static_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(row_packs),
      gate_stride.unwrap() / details::kPack,
      static_cast<uint32_t>(rank_packs),
      static_cast<float>(eps));
}
}  // namespace sglang
