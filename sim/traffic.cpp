#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include <nlohmann/json.hpp>

namespace {

using Bytes = std::uint64_t;
using Json = nlohmann::json;

Bytes read_integer(const Json& value, const std::string& name, Bytes minimum)
{
    if (!value.is_number_unsigned() || value.get<Bytes>() < minimum) {
        throw std::invalid_argument(name + " must be an unsigned integer >= " +
                                    std::to_string(minimum));
    }
    return value.get<Bytes>();
}

Bytes multiply(Bytes count, Bytes bytes)
{
    if (bytes != 0 && count > std::numeric_limits<Bytes>::max() / bytes) {
        throw std::overflow_error("byte count exceeds 64-bit range");
    }
    return count * bytes;
}

Bytes add(Bytes first, Bytes second)
{
    if (second > std::numeric_limits<Bytes>::max() - first) {
        throw std::overflow_error("byte count exceeds 64-bit range");
    }
    return first + second;
}

Json estimate(const Json& trace)
{
    if (!trace.is_object() || trace.value("schema_version", Json{}) != 1 ||
        !trace.at("schema_version").is_number_unsigned()) {
        throw std::invalid_argument("expected a version 1 trace object");
    }
    const auto field = [&trace](const char* name, Bytes minimum) {
        return read_integer(trace.at(name), name, minimum);
    };
    const auto page_count = field("page_count", 1);
    const auto weights = field("weight_read_bytes", 0);
    const auto fp8_page = field("fp8_page_bytes", 1);
    const auto nvfp4_page = field("nvfp4_page_bytes", 1);
    const auto metadata_page = field("metadata_bytes_per_page", 0);
    const auto& pages = trace.at("selected_page_ids");
    if (!pages.is_array()) {
        throw std::invalid_argument("selected_page_ids must be an array");
    }
    std::unordered_set<Bytes> seen;
    for (const auto& value : pages) {
        const auto page = read_integer(value, "page ID", 0);
        if (page >= page_count || !seen.insert(page).second) {
            throw std::invalid_argument("selected page IDs must be in range and unique");
        }
    }

    const auto dense_fp8 = add(weights, multiply(page_count, fp8_page));
    const auto dense_nvfp4 = add(weights, multiply(page_count, nvfp4_page));
    const auto sparse_payload = multiply(pages.size(), nvfp4_page);
    const auto sparse_metadata = multiply(page_count, metadata_page);
    const auto sparse_nvfp4 = add(weights, add(sparse_payload, sparse_metadata));
    Json ratio = nullptr;
    if (sparse_nvfp4 != 0) {
        ratio = static_cast<double>(dense_fp8) / static_cast<double>(sparse_nvfp4);
    }
    return {
        {"page_count", page_count},
        {"selected_pages", pages.size()},
        {"weight_read_bytes", weights},
        {"sparse_payload_read_bytes", sparse_payload},
        {"sparse_metadata_read_bytes", sparse_metadata},
        {"total_read_bytes", {{"dense_fp8", dense_fp8}, {"dense_nvfp4", dense_nvfp4},
                              {"sparse_nvfp4", sparse_nvfp4}}},
        {"dense_fp8_to_sparse_nvfp4_byte_ratio", ratio},
    };
}

}  // namespace

int main(int argc, char* argv[])
{
    if (argc != 2) {
        std::cerr << "Usage: kv_traffic TRACE.json\n";
        return 2;
    }
    try {
        std::ifstream input(argv[1]);
        if (!input) {
            throw std::runtime_error("cannot open " + std::string(argv[1]));
        }
        std::cout << estimate(Json::parse(input)).dump(2) << '\n';
    } catch (const std::exception& error) {
        std::cerr << "kv_traffic: " << error.what() << '\n';
        return 2;
    }
}
