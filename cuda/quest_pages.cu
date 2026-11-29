#include <cstdint>
#include <limits>
#include <tuple>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <torch/extension.h>

namespace {

constexpr int page_tokens = 64;
constexpr int kv_heads = 8;
constexpr int query_heads_per_kv = 4;
constexpr int padded_query_heads = 8;
constexpr int dimension = 128;
constexpr int warp_size = 32;

// One CTA per page and one warp per KV head. Each warp reuses its extrema
// across the four query heads. The shared page plan ranks by the largest bound.
template<bool grouped>
__global__ void score_pages(const __half* bounds, const __half* query, float* scores)
{
    const int lane = threadIdx.x % warp_size;
    const int head = threadIdx.x / warp_size;
    const auto offset = (static_cast<std::int64_t>(blockIdx.x) * kv_heads + head) *
                        2 * dimension;
    float low[dimension / warp_size], high[dimension / warp_size];
    #pragma unroll
    for (int i = 0; i < dimension / warp_size; ++i) {
        const int channel = lane + i * warp_size;
        low[i] = __half2float(bounds[offset + channel]);
        high[i] = __half2float(bounds[offset + dimension + channel]);
    }
    float best = -CUDART_INF_F;
    #pragma unroll
    for (int group = 0; group < query_heads_per_kv; ++group) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < dimension / warp_size; ++i) {
            const auto index = (head * padded_query_heads + group) * dimension +
                               lane + i * warp_size;
            const float q = __half2float(query[index]);
            sum += q * (q < 0.0f ? low[i] : high[i]);
        }
        #pragma unroll
        for (int delta = warp_size / 2; delta > 0; delta /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, delta);
        }
        best = fmaxf(best, sum);
    }
    __shared__ float head_scores[kv_heads];
    if (lane == 0) {
        if constexpr (grouped) {
            scores[head * gridDim.x + blockIdx.x] = best;
        }
        head_scores[head] = best;
    }
    if constexpr (!grouped) {
      __syncthreads();
      if (threadIdx.x == 0) {
        #pragma unroll
        for (int i = 1; i < kv_heads; ++i) {
            best = fmaxf(best, head_scores[i]);
        }
        scores[blockIdx.x] = best;
      }
    }
}

__global__ void write_plan(const std::int64_t* ranked, const std::int32_t* source,
                           std::int32_t* output, std::int32_t* length,
                           int budget, int tail, int active_tokens)
{
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < budget) {
        const auto logical = slot == budget - 1 ? tail : ranked[slot];
        output[slot] = source[logical];
    }
    if (slot == 0) {
        length[0] = active_tokens;
    }
}

__global__ void write_group_plans(const std::int64_t* ranked, const std::int32_t* source,
                                  std::int32_t* output, std::int32_t* lengths,
                                  int budget, int tail, int active_tokens)
{
    const int head = blockIdx.y;
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < budget) {
        const auto logical = slot == budget - 1 ? tail : ranked[head * (budget - 1) + slot];
        output[head * budget + slot] = source[logical] * kv_heads + head;
    }
    if (slot == 0) {
        lengths[head] = active_tokens;
    }
}

at::Tensor score_impl(const at::Tensor& bounds, const at::Tensor& query, bool grouped)
{
    TORCH_CHECK(bounds.is_cuda() && bounds.is_contiguous() &&
                    bounds.scalar_type() == at::kHalf && bounds.dim() == 4 &&
                    bounds.size(0) > 0 && bounds.size(1) == kv_heads &&
                    bounds.size(2) == 2 && bounds.size(3) == dimension,
                "expected contiguous CUDA FP16 bounds [pages, 8, 2, 128]");
    TORCH_CHECK(query.device() == bounds.device() && query.is_contiguous() &&
                    query.scalar_type() == at::kHalf && query.dim() == 4 &&
                    query.size(0) == 1 && query.size(1) == kv_heads &&
                    query.size(2) == padded_query_heads && query.size(3) == dimension,
                "expected contiguous CUDA FP16 query [1, 8, 8, 128]");
    TORCH_CHECK(bounds.size(0) <= std::numeric_limits<std::int32_t>::max() / page_tokens,
                "too many pages");
    const c10::cuda::CUDAGuard guard(bounds.device());
    const auto options = bounds.options().dtype(at::kFloat);
    const auto pages = bounds.size(0);
    auto scores = grouped ? at::empty({kv_heads, pages}, options) : at::empty({pages}, options);
    const auto* extrema = reinterpret_cast<const __half*>(bounds.data_ptr<at::Half>());
    const auto* q = reinterpret_cast<const __half*>(query.data_ptr<at::Half>());
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (grouped) {
        score_pages<true><<<pages, kv_heads * warp_size, 0, stream>>>(extrema, q, scores.data_ptr<float>());
    } else {
        score_pages<false><<<pages, kv_heads * warp_size, 0, stream>>>(extrema, q, scores.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

at::Tensor quest_scores(const at::Tensor& bounds, const at::Tensor& query)
{
    return score_impl(bounds, query, false);
}

std::tuple<at::Tensor, at::Tensor> quest_plan(const at::Tensor& bounds,
    const at::Tensor& query, const at::Tensor& table, std::int64_t valid_tokens,
    std::int64_t budget, bool grouped = false)
{
    TORCH_CHECK(table.device() == bounds.device() && table.is_contiguous() &&
                    table.scalar_type() == at::kInt && table.dim() == 2 &&
                    table.size(0) == 1 && table.size(1) == bounds.size(0),
                "expected contiguous CUDA int32 block table [1, pages]");
    const auto pages = table.size(1);
    TORCH_CHECK(pages > 0 && pages <= std::numeric_limits<std::int32_t>::max() / page_tokens &&
                    valid_tokens > (pages - 1) * page_tokens &&
                    valid_tokens <= pages * page_tokens && budget > 0 && budget <= pages,
                "inconsistent page count, valid length, or budget");
    const c10::cuda::CUDAGuard guard(table.device());
    const auto scores = score_impl(bounds, query, grouped);
    auto ranked = std::get<1>(scores.narrow(-1, 0, pages - 1).topk(budget - 1, -1, true, false));
    ranked = std::get<0>(ranked.sort());
    const int rows = grouped ? kv_heads : 1;
    auto output = at::empty({rows, budget}, table.options());
    auto length = at::empty({rows}, table.options());
    const int active_tokens = (budget - 1) * page_tokens + valid_tokens -
                              (pages - 1) * page_tokens;
    constexpr int threads = 128;
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto blocks = (budget + threads - 1) / threads;
    if (grouped) {
        write_group_plans<<<dim3(blocks, kv_heads), threads, 0, stream>>>(
            ranked.data_ptr<std::int64_t>(), table.data_ptr<std::int32_t>(),
            output.data_ptr<std::int32_t>(), length.data_ptr<std::int32_t>(),
            budget, pages - 1, active_tokens);
    } else {
        write_plan<<<blocks, threads, 0, stream>>>(
            ranked.data_ptr<std::int64_t>(), table.data_ptr<std::int32_t>(),
            output.data_ptr<std::int32_t>(), length.data_ptr<std::int32_t>(),
            budget, pages - 1, active_tokens);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output, length};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("scores", &quest_scores);
    module.def("plan", &quest_plan, pybind11::arg("bounds"), pybind11::arg("query"),
               pybind11::arg("table"), pybind11::arg("valid_tokens"),
               pybind11::arg("budget"), pybind11::arg("grouped") = false);
    module.def("group_scores", [](const at::Tensor& bounds, const at::Tensor& query) {
        return score_impl(bounds, query, true);
    });
}
