#include <deep_gemm/gemm_comm/all_gather.cuh>

#include "per_token_quant_fp8.cuh"

namespace sglang {

// Fuse SGLang per-token quantization with DeepGEMM's CE AllGather preparation.
// In both kernels, CTA 0 clears incoming ready flags and exchanges peer grants
// for the new epoch. Other CTAs write [K E4M3 bytes | FP32 scale | padding]
// directly into the local symmetric shard. CE streams wait for this kernel
// to finish, so packing and the handshake can run concurrently.
template <int World, int NumSms, int kTokensPerCTA, bool useAIU, int kVecSize = 16>
__global__ void quant_fp8_packet_kernel(
    const bf16_t* __restrict__ input,
    uint8_t* __restrict__ packet,
    const int64_t hidden_dim,
    const int64_t num_tokens,
    const int64_t row_bytes,
    deep_gemm::gemm_comm::AgEpochParams epoch) {
  if (blockIdx.x == 0) {
    if (threadIdx.x < kPerTokenQuantWarpSize) {
      deep_gemm::gemm_comm::advance_peer_epoch<World, NumSms, true, true>(epoch);
    }
    return;
  }

  const int warp_id = threadIdx.x / kPerTokenQuantWarpSize;
  const int lane_id = threadIdx.x & (kPerTokenQuantWarpSize - 1);
  // Exclude the epoch CTA from both the first token and the persistent stride.
  const int64_t first_token = static_cast<int64_t>(blockIdx.x - 1) * kTokensPerCTA + warp_id;
  const int64_t stride = static_cast<int64_t>(gridDim.x - 1) * kTokensPerCTA;

  // 128B aligned per-warp stride (cp.async friendly + bank-conflict avoidance)
  extern __shared__ __align__(16) char smem_buffer[];
  const int warp_smem_stride = (hidden_dim * static_cast<int>(sizeof(bf16_t)) + 127) / 128 * 128;
  bf16_t* smem_buf = reinterpret_cast<bf16_t*>(smem_buffer + warp_id * warp_smem_stride);

  // Number of 16B copies per kVecSize-element chunk (compile-time constant)
  constexpr int kCopiesPerVec = kVecSize * static_cast<int>(sizeof(bf16_t)) / 16;

  using vec_t = PerTokenQuantVector<bf16_t, kVecSize>;
  const int32_t num_vec_elems = hidden_dim / kVecSize;

  // Main persistent loop: each iteration handles one token per warp
  for (int64_t token_id = first_token; token_id < num_tokens; token_id += stride) {
    const bf16_t* src = input + token_id * hidden_dim;
#if defined(SGL_PER_TOKEN_QUANT_SAIL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if constexpr (useAIU) {
      constexpr int AIU_CHUNK_SLISE_4 = 16 * 64;
      for (int aiu_cp_offset = 0; aiu_cp_offset < hidden_dim; aiu_cp_offset += AIU_CHUNK_SLISE_4) {
        load_128b_aiu<bf16_t, false>(smem_buf + aiu_cp_offset, src + aiu_cp_offset, 64, 16, 64, 16, 0, 0);
      }
    } else
#endif
    {
      for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
#pragma unroll
        for (int j = 0; j < kCopiesPerVec; ++j) {
          __pipeline_memcpy_async(
              reinterpret_cast<char*>(smem_buf + i * kVecSize) + j * 16,
              reinterpret_cast<const char*>(src + i * kVecSize) + j * 16,
              16);
        }
      }
    }
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncwarp();

    // Pass 1: packed BF16 absolute maximum over one token.
    uint32_t max_bits = 0;  // two bf16 zeros packed

    for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
      const uint32_t* chunk = reinterpret_cast<const uint32_t*>(smem_buf + i * kVecSize);
#pragma unroll
      for (uint32_t j = 0; j < kVecSize / 2; ++j) {
        uint32_t val_bits = chunk[j];
        uint32_t abs_bits;
        asm("abs.bf16x2 %0, %1;\n" : "=r"(abs_bits) : "r"(val_bits));
        asm("max.bf16x2 %0, %1, %2;\n" : "=r"(max_bits) : "r"(max_bits), "r"(abs_bits));
      }
    }

    // Warp reduce in bf16x2
#pragma unroll
    for (int offset = kPerTokenQuantWarpSize / 2; offset > 0; offset >>= 1) {
      uint32_t tmp = __shfl_xor_sync(0xffffffff, max_bits, offset);
      asm("max.bf16x2 %0, %1, %2;\n" : "=r"(max_bits) : "r"(max_bits), "r"(tmp));
    }

    // Final conversion to fp32
    __nv_bfloat162 max_bf2 = *reinterpret_cast<__nv_bfloat162*>(&max_bits);
    const float warp_max_result = fmaxf(__bfloat162float(max_bf2.x), __bfloat162float(max_bf2.y));

    auto* token_output = reinterpret_cast<fp8_e4m3_t*>(packet + token_id * row_bytes);
    const float scale = warp_max_result / device::math::FP8_E4M3_MAX;
    if (lane_id == 0) {
      *reinterpret_cast<float*>(token_output + hidden_dim) = scale;
    }
    const float scale_inv = (scale == 0.f) ? 0.f : 1.0f / scale;

    // Pass 2: re-read SMEM and store E4M3 directly in the symmetric packet.
    for (int i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
      vec_t input_vec;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        input_vec[j] = smem_buf[i * kVecSize + j];
      }

      per_token_quant_store(input_vec, scale_inv, token_output, i);
    }
    __syncwarp();
  }
}

// Small batches use the same one-token-per-CTA reduction as per_token_quant_fp8.
template <int World, int NumSms, int kVecSize = 16>
__global__ void quant_fp8_packet_small_batch_kernel(
    const bf16_t* __restrict__ input,
    uint8_t* __restrict__ packet,
    const int64_t hidden_dim,
    const int64_t row_bytes,
    deep_gemm::gemm_comm::AgEpochParams epoch) {
  if (blockIdx.x == 0) {
    if (threadIdx.x < kPerTokenQuantWarpSize) {
      deep_gemm::gemm_comm::advance_peer_epoch<World, NumSms, true, true>(epoch);
    }
    return;
  }
  const int token_idx = blockIdx.x - 1;
  const int tid = threadIdx.x;
  const int block_dim = blockDim.x;

  const bf16_t* token_input = input + token_idx * hidden_dim;
  auto* token_output = reinterpret_cast<fp8_e4m3_t*>(packet + token_idx * row_bytes);

  float max_value = 0.0f;

  // Use template parameter for vector size
  using vec_t = PerTokenQuantVector<bf16_t, kVecSize>;
  const int32_t num_vec_elems = hidden_dim / kVecSize;

  // Find max using vectorized loads
  for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
    vec_t input_vec;
    input_vec.cast_load(token_input + i * kVecSize);

#pragma unroll
    for (uint32_t j = 0; j < kVecSize; ++j) {
      float val = static_cast<float>(input_vec[j]);
      max_value = fmaxf(max_value, fabsf(val));
    }
  }

  max_value = per_token_quant_block_max(max_value);

  __shared__ float scale;
  if (tid == 0) {
    scale = max_value / device::math::FP8_E4M3_MAX;
    *reinterpret_cast<float*>(token_output + hidden_dim) = scale;
  }
  __syncthreads();

  const float scale_inv = (scale == 0.f) ? 0.f : 1.0f / scale;

  // Quantize using vectorized loads
  for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
    vec_t input_vec;
    input_vec.cast_load(token_input + i * kVecSize);

    per_token_quant_store(input_vec, scale_inv, token_output, i);
  }
}

template <int World, int NumSms, bool kUseAIU>
bool launch_quant_fp8_packet_persistent(
    DLDevice device,
    const bf16_t* input,
    uint8_t* packet,
    uint32_t hidden_dim,
    uint32_t num_tokens,
    int64_t row_bytes,
    deep_gemm::gemm_comm::AgEpochParams epoch,
    uint32_t sm_count) {
  const size_t stride = (static_cast<size_t>(hidden_dim) * sizeof(bf16_t) + 127) / 128 * 128;
  int max_smem = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device.device_id));
  int best_cta = 0, best_score = 0, best_blocks = 0;
  size_t best_smem = 0;
  auto consider = [&](auto kernel, int cta) {
    const size_t smem = stride * cta;
    if (smem > static_cast<size_t>(max_smem)) return;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) !=
        cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    const int blocks = host::runtime::get_blocks_per_sm(kernel, cta * kPerTokenQuantWarpSize, smem);
    const int score = blocks * cta;
    if (score > best_score || (score == best_score && cta > best_cta)) {
      best_cta = cta;
      best_score = score;
      best_blocks = blocks;
      best_smem = smem;
    }
  };
  consider(quant_fp8_packet_kernel<World, NumSms, 2, kUseAIU>, 2);
  consider(quant_fp8_packet_kernel<World, NumSms, 4, kUseAIU>, 4);
  consider(quant_fp8_packet_kernel<World, NumSms, 8, kUseAIU>, 8);
  if (best_score == 0) return false;
  const uint32_t grid = std::min(sm_count * best_blocks, host::div_ceil(num_tokens, static_cast<uint32_t>(best_cta)));
  // Use the selected typed kernel with the JIT stream and launch error checking.
  auto launch = [&](auto kernel) {
    host::LaunchKernel(grid + 1, best_cta * kPerTokenQuantWarpSize, device, best_smem)(
        kernel, input, packet, static_cast<int64_t>(hidden_dim), static_cast<int64_t>(num_tokens), row_bytes, epoch);
  };
  switch (best_cta) {
    case 2:
      launch(quant_fp8_packet_kernel<World, NumSms, 2, kUseAIU>);
      break;
    case 4:
      launch(quant_fp8_packet_kernel<World, NumSms, 4, kUseAIU>);
      break;
    case 8:
      launch(quant_fp8_packet_kernel<World, NumSms, 8, kUseAIU>);
      break;
  }
  return true;
}

template <int K, int World, int NumSms>
void quant_fp8_packet(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView packet,
    tvm::ffi::TensorView state,
    int rank,
    int ready_chunks) {
  using namespace host;
  auto M = SymbolicSize{"num_tokens"};
  auto row_bytes = SymbolicSize{"row_bytes"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(input);
  TensorMatcher({M, row_bytes}).with_dtype<uint8_t>().with_device(device).verify(packet);
  TensorMatcher({5}).with_dtype<int64_t>().with_device(device).verify(state);
  CHECK_HOST(row_bytes.unwrap() >= K + sizeof(float) && row_bytes.unwrap() % alignof(uint4) == 0);

  const auto* src = static_cast<const bf16_t*>(input.data_ptr());
  auto* dst = static_cast<uint8_t*>(packet.data_ptr());
  const deep_gemm::gemm_comm::AgEpochParams epoch{static_cast<const int64_t*>(state.data_ptr()), rank, ready_chunks};
  const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
  const uint32_t sm_count = host::runtime::get_sm_count(device.unwrap().device_id);
  const bool use_large_batch = num_tokens >= sm_count * 2 * kPerTokenQuantTokensPerCTA;
  if (use_large_batch && launch_quant_fp8_packet_persistent<World, NumSms, K % 1024 == 0>(
                             device.unwrap(), src, dst, K, num_tokens, row_bytes.unwrap(), epoch, sm_count))
    return;

  constexpr uint32_t kBlockSize = 256;
  host::LaunchKernel(num_tokens + 1, kBlockSize, device.unwrap())(
      quant_fp8_packet_small_batch_kernel<World, NumSms>,
      src,
      dst,
      static_cast<int64_t>(K),
      static_cast<int64_t>(row_bytes.unwrap()),
      epoch);
}

}  // namespace sglang
