#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include <torch/extension.h>

namespace {

constexpr std::int64_t page_tokens = 64;

// Build only the index table. The Hopper decode kernel consumes the physical
// page IDs and loads packed K/V directly from the original cache allocation.
std::tuple<at::Tensor, at::Tensor> compact_pages(
    const at::Tensor& block_table, std::int64_t valid_tokens,
    const std::vector<std::int64_t>& selected)
{
    TORCH_CHECK(block_table.is_cuda() && block_table.scalar_type() == at::kInt &&
                    block_table.dim() == 2 && block_table.size(0) == 1,
                "expected one CUDA int32 block-table row");
    TORCH_CHECK(valid_tokens > 0 &&
                    valid_tokens <= std::numeric_limits<std::int32_t>::max(),
                "invalid token count");
    const auto page_count = (valid_tokens + page_tokens - 1) / page_tokens;
    TORCH_CHECK(page_count <= block_table.size(1) && !selected.empty(),
                "block table is too short or selection is empty");

    std::int64_t previous = -1;
    for (const auto page : selected) {
        TORCH_CHECK(page > previous && page < page_count,
                    "page IDs must be in range and strictly increasing");
        previous = page;
    }

    auto compact_tokens = static_cast<std::int64_t>(selected.size()) * page_tokens;
    if (selected.back() == page_count - 1) {
        compact_tokens -= page_count * page_tokens - valid_tokens;
    }
    const auto indices = at::tensor(selected, at::TensorOptions().dtype(at::kLong))
                             .to(block_table.device());
    auto table = block_table.index_select(1, indices).contiguous();
    auto lengths = at::full({1}, compact_tokens, block_table.options());
    return {table, lengths};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("compact_pages", &compact_pages);
}
