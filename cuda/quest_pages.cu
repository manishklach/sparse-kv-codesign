#include <cstdint>
#include <limits>
#include <tuple>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <math_constants.h>
#include <torch/extension.h>

namespace {

constexpr int page_tokens = 64;
constexpr int kv_heads = 8;
constexpr int query_heads_per_kv = 4;
constexpr int padded_query_heads = 8;
constexpr int dimension = 128;
constexpr int warp_size = 32;
constexpr int centroid_max_pages = 1024;
constexpr int selection_threads = 128;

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

template<int channels, bool shortlist, bool physical = false>
__global__ void score_centroids(const __half* means, const __half* query,
                                const std::int32_t* candidates, float* scores,
                                const std::int32_t* table = nullptr, const std::int32_t* live_length = nullptr)
{
    const int lane = threadIdx.x % warp_size;
    const int head = threadIdx.x / warp_size;
    const int rank = blockIdx.x;
    const int row = head * gridDim.x + rank;
    if (live_length && (rank + 2) * page_tokens >= *live_length) {
        if (lane == 0) scores[row] = -CUDART_INF_F;
        return;
    }
    const int page = physical ? table[rank + 1] : shortlist ? candidates[row] : rank;
    const auto* mean = means + (page * kv_heads + head) * channels;
    float data[channels / warp_size];
    #pragma unroll
    for (int i = 0; i < channels / warp_size; ++i) {
        data[i] = __half2float(mean[lane + i * warp_size]);
    }
    float best = -CUDART_INF_F;
    #pragma unroll
    for (int group = 0; group < query_heads_per_kv; ++group) {
        const auto* q = query + (head * padded_query_heads + group) * dimension;
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < channels / warp_size; ++i) {
            const int channel = (lane + i * warp_size) * (dimension / channels);
            sum += __half2float(q[channel]) * data[i];
        }
        #pragma unroll
        for (int delta = warp_size / 2; delta > 0; delta /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, delta);
        }
        best = fmaxf(best, sum);
    }
    if (lane == 0) {
        scores[row] = best;
    }
}

// Sort candidate scores in one block per head. For the final plan scan the
// selected logical IDs in ascending order so the partial tail stays last.
template<int items, bool final_plan, bool shortlist = false, bool first_pinned = false>
__global__ void pick_centroids(const float* scores, int row_size,
    const std::int32_t* candidates, const std::int32_t* table, int wanted,
    int tail, int active_tokens, std::int32_t* output, std::int32_t* lengths,
    const std::int32_t* live_length = nullptr)
{
    using Sort = cub::BlockRadixSort<float, selection_threads, items, int>;
    __shared__ typename Sort::TempStorage sort_storage;
    const int head = blockIdx.x;
    const int thread = threadIdx.x;
    const int stride = wanted + 1 + int(first_pinned);
    if (live_length) {
        const int tokens = *live_length;
        CUDA_KERNEL_ASSERT(tokens >= 0 && tokens <= (tail + 1) * page_tokens);
        const int pages = (tokens + page_tokens - 1) / page_tokens;
        // Match the eager dense fallback for short inputs; capture uses a
        // one-token placeholder. Only entries covered by lengths are consumed.
        if (pages <= 40) {
            if (thread < pages) output[head * stride + thread] = table[thread] * kv_heads + head;
            if (thread == 0) lengths[head] = tokens;
            return;
        }
        const int budget = (pages + 19) / 20;
        wanted = budget - 2;
        tail = pages - 1;
        active_tokens = tokens - (pages - budget) * page_tokens;
    }
    float keys[items];
    int ids[items];
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int slot = thread * items + i;
        const auto index = head * row_size + slot;
        keys[i] = slot < row_size ? scores[index] : -CUDART_INF_F;
        ids[i] = shortlist && slot < row_size ? candidates[index] : slot + int(first_pinned);
    }
    Sort(sort_storage).SortDescending(keys, ids);
    if constexpr (!final_plan) {
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            const int rank = thread * items + i;
            if (rank < wanted) {
                output[head * wanted + rank] = ids[i];
            }
        }
    } else {
        using Scan = cub::BlockScan<int, selection_threads>;
        __shared__ typename Scan::TempStorage scan_storage;
        __shared__ unsigned char chosen[centroid_max_pages];
        constexpr int pages_per_thread = centroid_max_pages / selection_threads;
        const int start = thread * pages_per_thread;
        #pragma unroll
        for (int i = 0; i < pages_per_thread; ++i) {
            chosen[start + i] = 0;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            if (thread * items + i < wanted) {
                chosen[ids[i]] = 1;
            }
        }
        __syncthreads();
        int local_count = 0;
        #pragma unroll
        for (int i = 0; i < pages_per_thread; ++i) {
            local_count += chosen[start + i];
        }
        int offset;
        Scan(scan_storage).ExclusiveSum(local_count, offset);
        auto* row = output + head * stride;
        #pragma unroll
        for (int i = 0; i < pages_per_thread; ++i) {
            const int page = start + i;
            if (chosen[page]) {
                row[offset++ + int(first_pinned)] = table[page] * kv_heads + head;
            }
        }
        if (thread == 0) {
            if constexpr (first_pinned) {
                row[0] = table[0] * kv_heads + head;
            }
            row[wanted + int(first_pinned)] = table[tail] * kv_heads + head;
            lengths[head] = active_tokens;
        }
    }
}

std::tuple<at::Tensor, at::Tensor> centroid_plan(
    const at::Tensor& full, const at::Tensor& coarse, const at::Tensor& query,
    const at::Tensor& table, int valid_tokens, int budget, int candidates)
{
    TORCH_CHECK(full.is_cuda() && full.is_contiguous() && full.scalar_type() == at::kHalf &&
                    full.dim() == 3 && full.size(1) == kv_heads && full.size(2) == dimension,
                "expected contiguous CUDA FP16 centroids [pages, 8, 128]");
    const int pages = full.size(0);
    TORCH_CHECK(pages > 1 && pages <= centroid_max_pages && budget > 1 && budget <= pages &&
                    valid_tokens > (pages - 1) * page_tokens && valid_tokens <= pages * page_tokens &&
                    (candidates == 0 || (candidates >= budget && candidates <= pages && candidates <= 128)),
                "invalid page length, budget, or centroid shortlist size");
    TORCH_CHECK(query.device() == full.device() && query.is_contiguous() &&
                    query.scalar_type() == at::kHalf && query.sizes() == at::IntArrayRef({1, 8, 8, 128}),
                "expected contiguous CUDA FP16 query [1, 8, 8, 128]");
    TORCH_CHECK(table.device() == full.device() && table.is_contiguous() &&
                    table.scalar_type() == at::kInt && table.sizes() == at::IntArrayRef({1, pages}),
                "expected contiguous CUDA int32 block table [1, pages]");
    if (candidates) {
        TORCH_CHECK(coarse.device() == full.device() && coarse.is_contiguous() &&
                        coarse.scalar_type() == at::kHalf && coarse.sizes() == at::IntArrayRef({pages, 8, 32}),
                    "expected contiguous CUDA FP16 coarse centroids [pages, 8, 32]");
    }
    const c10::cuda::CUDAGuard guard(full.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto scores = at::empty({kv_heads, pages - 1}, full.options().dtype(at::kFloat));
    auto output = at::empty({kv_heads, budget}, table.options());
    auto lengths = at::empty({kv_heads}, table.options());
    const auto* q = reinterpret_cast<const __half*>(query.data_ptr<at::Half>());
    const auto* means = reinterpret_cast<const __half*>(full.data_ptr<at::Half>());
    const int active = (budget - pages) * page_tokens + valid_tokens;
    constexpr int lanes = kv_heads * warp_size;
    constexpr int items = centroid_max_pages / selection_threads;
    if (candidates) {
        auto shortlist = at::empty({kv_heads, candidates - 1}, table.options());
        auto refined = at::empty({kv_heads, candidates - 1}, scores.options());
        const auto* summary = reinterpret_cast<const __half*>(coarse.data_ptr<at::Half>());
        score_centroids<32, false><<<pages - 1, lanes, 0, stream>>>(
            summary, q, nullptr, scores.data_ptr<float>());
        pick_centroids<items, false><<<kv_heads, selection_threads, 0, stream>>>(
            scores.data_ptr<float>(), pages - 1, nullptr, nullptr, candidates - 1,
            0, 0, shortlist.data_ptr<std::int32_t>(), nullptr);
        score_centroids<128, true><<<candidates - 1, lanes, 0, stream>>>(
            means, q, shortlist.data_ptr<std::int32_t>(), refined.data_ptr<float>());
        pick_centroids<1, true, true><<<kv_heads, selection_threads, 0, stream>>>(
            refined.data_ptr<float>(), candidates - 1, shortlist.data_ptr<std::int32_t>(),
            table.data_ptr<std::int32_t>(), budget - 1, pages - 1, active,
            output.data_ptr<std::int32_t>(), lengths.data_ptr<std::int32_t>());
    } else {
        score_centroids<128, false><<<pages - 1, lanes, 0, stream>>>(
            means, q, nullptr, scores.data_ptr<float>());
        pick_centroids<items, true><<<kv_heads, selection_threads, 0, stream>>>(
            scores.data_ptr<float>(), pages - 1, nullptr, table.data_ptr<std::int32_t>(),
            budget - 1, pages - 1, active, output.data_ptr<std::int32_t>(),
            lengths.data_ptr<std::int32_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output, lengths};
}

// Only closed pages are scored. The packed writer has finished before this
// stream-ordered launch, and the newest page stays in the sparse attention plan.
__global__ void finalize_centroids(const std::uint8_t* packed, const std::int64_t* slots,
    const int* key_word, const std::uint32_t* key_bits, const int* scale_pos,
    float tensor_scale, __half* means)
{
    const auto slot = slots[blockIdx.x];
    if (slot < 0 || slot % page_tokens != page_tokens - 1) {
        return;
    }
    const int d = threadIdx.x;
    const auto entry = (slot / page_tokens) * kv_heads + blockIdx.y;
    const auto* bytes = packed + entry * 9216;
    const auto* words = reinterpret_cast<const std::uint32_t*>(bytes);
    const auto bits = key_bits[d];
    const auto word = key_word[d];
    constexpr float magnitudes[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    float sum = 0.0f;
    for (int token = 0; token < page_tokens; ++token) {
        const auto packed_word = words[token * 16 + word];
        int code = 0;
        #pragma unroll
        for (int bit = 0; bit < 4; ++bit) {
            code |= ((packed_word >> ((bits >> (5 * bit)) & 31)) & 1) << bit;
        }
        __nv_fp8_e4m3 scale;
        scale.__x = bytes[4096 + scale_pos[token * 8 + d / 16]];
        const float value = code & 8 ? -magnitudes[code & 7] : magnitudes[code & 7];
        sum += value * (static_cast<float>(scale) * tensor_scale);
    }
    means[entry * dimension + d] = __float2half_rn(sum / page_tokens);
}

void update_centroids(const at::Tensor& packed, const at::Tensor& slots,
    const at::Tensor& key_word, const at::Tensor& key_bits, const at::Tensor& scale_pos,
    float scale, at::Tensor means)
{
    TORCH_CHECK(packed.is_cuda() && packed.is_contiguous() && packed.scalar_type() == at::kByte &&
                    packed.dim() == 3 && packed.size(1) == kv_heads && packed.size(2) == 9216,
                "expected the 8-head NVFP4 page pool");
    TORCH_CHECK(slots.device() == packed.device() && slots.is_contiguous() &&
                    slots.scalar_type() == at::kLong && slots.dim() == 1,
                "expected contiguous physical slot IDs");
    TORCH_CHECK(means.device() == packed.device() && means.is_contiguous() &&
                    means.scalar_type() == at::kHalf &&
                    means.sizes() == at::IntArrayRef({packed.size(0), kv_heads, dimension}),
                "expected one centroid per physical page and KV head");
    for (const auto* map : {&key_word, &key_bits, &scale_pos}) {
        TORCH_CHECK(map->device() == packed.device() && map->is_contiguous() &&
                        map->scalar_type() == at::kInt, "invalid NVFP4 packing table");
    }
    TORCH_CHECK(key_word.numel() == dimension && key_bits.numel() == dimension &&
                    scale_pos.numel() == page_tokens * 8, "invalid NVFP4 packing table size");
    if (slots.numel() == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(packed.device());
    finalize_centroids<<<dim3(slots.numel(), kv_heads), dimension, 0, at::cuda::getCurrentCUDAStream()>>>(
        packed.data_ptr<std::uint8_t>(), slots.data_ptr<std::int64_t>(),
        key_word.data_ptr<int>(), reinterpret_cast<const std::uint32_t*>(key_bits.data_ptr<int>()),
        scale_pos.data_ptr<int>(), scale, reinterpret_cast<__half*>(means.data_ptr<at::Half>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<at::Tensor, at::Tensor> online_centroid_plan(
    const at::Tensor& means, const at::Tensor& query, const at::Tensor& table, int valid_tokens,
    const at::Tensor& live_length = {})
{
    TORCH_CHECK(valid_tokens > 0 && valid_tokens <= 1025 * page_tokens, "unsupported context");
    const int pages = (valid_tokens + page_tokens - 1) / page_tokens;
    const int budget = (pages + 19) / 20;
    TORCH_CHECK(budget >= 3, "centroid mode needs at least one optional page");
    TORCH_CHECK(means.is_cuda() && means.scalar_type() == at::kHalf && means.is_contiguous() &&
                    means.dim() == 3 && means.size(1) == kv_heads && means.size(2) == dimension,
                "invalid physical centroid pool");
    TORCH_CHECK(query.device() == means.device() && query.is_contiguous() &&
                    query.scalar_type() == at::kHalf && query.sizes() == at::IntArrayRef({1, 8, 8, 128}),
                "invalid prepared centroid query");
    TORCH_CHECK(table.device() == means.device() && table.is_contiguous() &&
                    table.scalar_type() == at::kInt && table.dim() == 2 &&
                    table.size(0) == 1 && table.size(1) >= pages, "invalid block table");
    const c10::cuda::CUDAGuard guard(means.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto scores = at::empty({kv_heads, pages - 2}, means.options().dtype(at::kFloat));
    auto output = at::empty({kv_heads, budget}, table.options());
    auto lengths = at::empty({kv_heads}, table.options());
    const auto* q = reinterpret_cast<const __half*>(query.data_ptr<at::Half>());
    const auto* centroids = reinterpret_cast<const __half*>(means.data_ptr<at::Half>());
    const int* live = nullptr;
    if (live_length.defined()) {
        TORCH_CHECK(live_length.device() == means.device() && live_length.scalar_type() == at::kInt &&
                    live_length.numel() == 1, "expected one device sequence length");
        live = live_length.data_ptr<int>();
    }
    score_centroids<128, false, true><<<pages - 2, kv_heads * warp_size, 0, stream>>>(
        centroids, q, nullptr, scores.data_ptr<float>(), table.data_ptr<std::int32_t>(), live);
    pick_centroids<8, true, false, true><<<kv_heads, selection_threads, 0, stream>>>(
        scores.data_ptr<float>(), pages - 2, nullptr, table.data_ptr<std::int32_t>(),
        budget - 2, pages - 1, (budget - pages) * page_tokens + valid_tokens,
        output.data_ptr<std::int32_t>(), lengths.data_ptr<std::int32_t>(), live);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output, lengths};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("scores", &quest_scores);
    module.def("centroid_plan", &centroid_plan);
    module.def("update_centroids", &update_centroids);
    module.def("online_centroid_plan", [](const at::Tensor& m, const at::Tensor& q, const at::Tensor& t, int n) {
        return online_centroid_plan(m, q, t, n);
    });
    module.def("graph_centroid_plan", [](const at::Tensor& m, const at::Tensor& q, const at::Tensor& t,
                                         const at::Tensor& n) {
        return online_centroid_plan(m, q, t, 1025 * page_tokens, n);
    });
    module.def("plan", &quest_plan, pybind11::arg("bounds"), pybind11::arg("query"),
               pybind11::arg("table"), pybind11::arg("valid_tokens"),
               pybind11::arg("budget"), pybind11::arg("grouped") = false);
    module.def("group_scores", [](const at::Tensor& bounds, const at::Tensor& query) {
        return score_impl(bounds, query, true);
    });
}
