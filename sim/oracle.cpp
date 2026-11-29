#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int dimension = 128;
constexpr int groups = 8;
constexpr int heads = 4;
constexpr int page_size = 64;
constexpr int sinks = 4;
const double scale = 1.0 / std::sqrt(dimension);
using Row = std::array<float, dimension>;
using Queries = std::array<Row, heads>;
using Scores = std::vector<double>;
using Ids = std::vector<std::size_t>;

struct Attention {
    double peak = -std::numeric_limits<double>::infinity();
    double mass = 0.0;
    std::array<double, dimension> values{};

    void append(double logit, const Row& value)
    {
        const double next_peak = std::max(peak, logit);
        const double old_scale = std::exp(peak - next_peak);
        const double weight = std::exp(logit - next_peak);
        for (int d = 0; d < dimension; ++d) {
            values[d] = values[d] * old_scale + weight * value[d];
        }
        mass = mass * old_scale + weight;
        peak = next_peak;
    }

    void merge(const Attention& other)
    {
        const double next_peak = std::max(peak, other.peak);
        const double old_scale = std::exp(peak - next_peak);
        const double new_scale = std::exp(other.peak - next_peak);
        for (int d = 0; d < dimension; ++d) {
            values[d] = values[d] * old_scale + other.values[d] * new_scale;
        }
        mass = mass * old_scale + other.mass * new_scale;
        peak = next_peak;
    }
};

using HeadAttention = std::array<Attention, heads>;

struct Summary {
    const char* name;
    std::size_t words;
};

constexpr std::array<Summary, 6> summaries{{
    {"centroid16", 16}, {"centroid32", 32}, {"centroid128", 128},
    {"extrema16", 32}, {"quarter_centroid16", 64}, {"quarter_centroid32", 128},
}};

struct Group {
    HeadAttention sink;
    std::vector<HeadAttention> pages;
    Scores bounds;
    std::array<Scores, summaries.size()> summary_scores;
};

double dot(const Row& a, const Row& b)
{
    double sum = 0.0;
    for (int d = 0; d < dimension; ++d) {
        sum += static_cast<double>(a[d]) * b[d];
    }
    return sum * scale;
}

// The newest page is mandatory and counts against the budget.
Ids select_pages(const Scores& score, std::size_t count)
{
    if (count == 0 || count > score.size()) {
        throw std::invalid_argument("invalid page budget");
    }
    Ids ids(score.size() - 1);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + (count - 1), ids.end(),
        [&score](std::size_t a, std::size_t b) {
            return score[a] == score[b] ? a < b : score[a] > score[b];
        });
    ids.resize(count - 1);
    std::sort(ids.begin(), ids.end());
    ids.push_back(score.size() - 1);
    return ids;
}

double round_half(double value)
{
    int exponent;
    std::frexp(value, &exponent);
    const int step = std::max(-24, exponent - 11);
    return std::ldexp(std::nearbyint(std::ldexp(value, -step)), step);
}

template<std::size_t Size>
double projected_score(const Queries& query, const std::array<double, Size>& mean)
{
    double best = -std::numeric_limits<double>::infinity();
    for (const auto& q : query) {
        double score = 0.0;
        for (std::size_t channel = 0; channel < Size; ++channel) {
            score += q[channel * (dimension / Size)] * mean[channel];
        }
        best = std::max(best, score);
    }
    return best;
}

template<std::size_t Size, std::size_t SourceSize>
std::array<double, Size> sampled_mean(const std::array<double, SourceSize>& sum,
                                      std::size_t count)
{
    static_assert(SourceSize % Size == 0);
    std::array<double, Size> result{};
    for (std::size_t channel = 0; channel < Size; ++channel) {
        result[channel] = round_half(sum[channel * (SourceSize / Size)] / count);
    }
    return result;
}

template<class Read>
Group build_group(const Queries& query, std::size_t context, Read read,
                  const Queries* sink_query = nullptr, bool sweep = false)
{
    Group output;
    Row key{}, value{};
    for (int i = 0; i < sinks; ++i) {
        read(i, key, value);
        for (int h = 0; h < heads; ++h) {
            output.sink[h].append(dot(sink_query ? (*sink_query)[h] : query[h], key), value);
        }
    }
    for (std::size_t start = sinks; start < context; start += page_size) {
        Row low, high;
        low.fill(std::numeric_limits<float>::infinity());
        high.fill(-std::numeric_limits<float>::infinity());
        std::array<double, 16> centroid{};
        std::array<double, dimension> full_centroid{};
        std::array<std::array<double, 32>, 4> quarters{};
        const auto end = std::min(start + page_size, context);
        auto& partials = output.pages.emplace_back();
        for (std::size_t i = start; i < end; ++i) {
            read(i, key, value);
            for (int d = 0; d < dimension; ++d) {
                low[d] = std::min(low[d], key[d]);
                high[d] = std::max(high[d], key[d]);
            }
            if (sweep) {
                for (int channel = 0; channel < dimension; ++channel) {
                    full_centroid[channel] += key[channel];
                }
                auto& quarter = quarters[(i - start) / 16];
                for (std::size_t channel = 0; channel < quarter.size(); ++channel) {
                    quarter[channel] += key[channel * (dimension / quarter.size())];
                }
            } else if (sink_query) {
                for (std::size_t channel = 0; channel < centroid.size(); ++channel) {
                    centroid[channel] += key[channel * (dimension / centroid.size())];
                }
            }
            for (int h = 0; h < heads; ++h) {
                partials[h].append(dot(query[h], key), value);
            }
        }
        if (sink_query) {
            for (auto& value : low) {
                value = static_cast<float>(round_half(value));
            }
            for (auto& value : high) {
                value = static_cast<float>(round_half(value));
            }
            const auto count = end - start;
            const auto mean16 = sweep ? sampled_mean<16>(full_centroid, count) :
                                        sampled_mean<16>(centroid, count);
            output.summary_scores[0].push_back(projected_score(query, mean16));
            if (sweep) {
                output.summary_scores[1].push_back(projected_score(query, sampled_mean<32>(full_centroid, count)));
                output.summary_scores[2].push_back(projected_score(query, sampled_mean<128>(full_centroid, count)));
                double extrema16 = -std::numeric_limits<double>::infinity();
                for (const auto& q : query) {
                    double score = 0.0;
                    for (int d = 0; d < dimension; d += 8) {
                        score += static_cast<double>(q[d]) * (q[d] < 0.0f ? low[d] : high[d]);
                    }
                    extrema16 = std::max(extrema16, score);
                }
                output.summary_scores[3].push_back(extrema16);
                double quarter16 = -std::numeric_limits<double>::infinity(), quarter32 = quarter16;
                for (std::size_t i = 0; i * 16 < count; ++i) {
                    const auto tokens = std::min<std::size_t>(16, count - i * 16);
                    quarter16 = std::max(quarter16, projected_score(query, sampled_mean<16>(quarters[i], tokens)));
                    quarter32 = std::max(quarter32, projected_score(query, sampled_mean<32>(quarters[i], tokens)));
                }
                output.summary_scores[4].push_back(quarter16);
                output.summary_scores[5].push_back(quarter32);
            }
        }
        double bound = -std::numeric_limits<double>::infinity();
        for (const auto& q : query) {
            Row extrema{};
            for (int d = 0; d < dimension; ++d) {
                extrema[d] = q[d] < 0.0f ? low[d] : high[d];
            }
            bound = std::max(bound, dot(q, extrema));
        }
        output.bounds.push_back(bound);
    }
    return output;
}

std::vector<Group> synthetic(std::size_t context, unsigned seed, bool focused)
{
    std::mt19937 engine(seed);
    std::normal_distribution<float> normal;
    const auto random_row = [&] {
        Row row{};
        for (auto& value : row) {
            value = normal(engine);
        }
        return row;
    };
    std::vector<Group> result;
    const auto pages = (context - sinks + page_size - 1) / page_size;
    for (int group = 0; group < groups; ++group) {
        // Distinct remote targets per KV group expose the shared-list tradeoff.
        const auto anchor = sinks + page_size * (pages * (group + 1) / (groups + 2)) + 17;
        const auto target = random_row();
        Queries query{};
        for (auto& row : query) {
            row = random_row();
            if (focused) {
                for (int d = 0; d < dimension; ++d) {
                    row[d] += 2.0f * target[d];
                }
            }
        }
        result.push_back(build_group(query, context, [&](std::size_t i, Row& k, Row& v) {
            k = random_row();
            v = random_row();
            if (focused && i == anchor) {
                k = target;
            }
        }));
    }
    return result;
}

void read_row(std::ifstream& input, Row& row, bool bf16)
{
    std::array<std::uint16_t, dimension> words;
    const auto size = bf16 ? sizeof(words) : dimension * sizeof(float);
    auto* buffer = bf16 ? reinterpret_cast<char*>(words.data()) :
                         reinterpret_cast<char*>(row.data());
    if (!input.read(buffer, size)) {
        throw std::runtime_error("short QKV trace");
    }
    if (bf16) {
        for (int d = 0; d < dimension; ++d) {
            const std::uint32_t bits = static_cast<std::uint32_t>(words[d]) << 16;
            std::memcpy(&row[d], &bits, sizeof(bits));
        }
    }
    for (const auto value : row) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("non-finite QKV value");
        }
    }
}

std::vector<Group> load_trace(const char* path, std::size_t context, bool bf16, bool nvfp4, bool sweep)
{
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const std::uint16_t endian = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian) != 1) {
        throw std::runtime_error("QKV trace reader requires a little-endian host");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not open QKV trace");
    }
    std::vector<Group> result;
    for (int group = 0; group < groups; ++group) {
        Queries query{};
        for (auto& row : query) {
            read_row(input, row, bf16);
        }
        Queries sink_query{};
        if (nvfp4) {
            for (auto& row : sink_query) {
                read_row(input, row, false);
            }
        }
        result.push_back(build_group(query, context, [&](std::size_t, Row& key, Row& value) {
            read_row(input, key, bf16);
            read_row(input, value, bf16);
        }, nvfp4 ? &sink_query : nullptr, sweep));
    }
    if (input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("QKV trace has trailing data");
    }
    return result;
}

HeadAttention sum_pages(const Group& group, const Ids& ids)
{
    auto result = group.sink;
    for (const auto id : ids) {
        for (int h = 0; h < heads; ++h) {
            result[h].merge(group.pages[id][h]);
        }
    }
    return result;
}

struct Metrics {
    double retained = 0.0;
    double min_retained = 1.0;
    double error = 0.0;
    double norm = 0.0;
    std::size_t head_pages = 0;
    std::size_t union_pages = 0;
};

double fraction(const Attention& part, const Attention& all)
{
    return std::exp(part.peak - all.peak) * part.mass / all.mass;
}

Ids shortlist_rerank(const Group& group, const Ids& candidates, std::size_t budget)
{
    // The normalizer uses only shortlisted pages and BF16 sinks.
    Scores scores(candidates.size(), 0.0);
    for (int h = 0; h < heads; ++h) {
        double peak = group.sink[h].peak;
        for (const auto id : candidates) {
            peak = std::max(peak, group.pages[id][h].peak);
        }
        const auto weight = [peak](const Attention& partial) {
            return std::exp(partial.peak - peak) * partial.mass;
        };
        double total = weight(group.sink[h]);
        for (const auto id : candidates) {
            total += weight(group.pages[id][h]);
        }
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            scores[i] += weight(group.pages[candidates[i]][h]) / total;
        }
    }
    auto selected = select_pages(scores, budget);
    for (auto& id : selected) {
        id = candidates[id];
    }
    return selected;
}

Ids restrict_ranking(const Scores& scores, const Ids& candidates, std::size_t budget)
{
    Scores restricted;
    restricted.reserve(candidates.size());
    for (const auto id : candidates) {
        restricted.push_back(scores[id]);
    }
    auto selected = select_pages(restricted, budget);
    for (auto& id : selected) {
        id = candidates[id];
    }
    return selected;
}

Metrics metrics(const std::vector<Group>& data, const std::vector<HeadAttention>& dense,
                const std::vector<Ids>& selections)
{
    Metrics result;
    std::vector<bool> seen(data.front().pages.size());
    for (std::size_t g = 0; g < data.size(); ++g) {
        const auto out = sum_pages(data[g], selections[g]);
        result.head_pages += selections[g].size();
        for (const auto id : selections[g]) {
            seen[id] = true;
        }
        for (int h = 0; h < heads; ++h) {
            const auto& reference = dense[g][h];
            const auto retained = std::min(1.0, fraction(out[h], reference));
            result.retained += retained;
            result.min_retained = std::min(result.min_retained, retained);
            for (int d = 0; d < dimension; ++d) {
                const double target = reference.values[d] / reference.mass;
                const double error = out[h].values[d] / out[h].mass - target;
                result.norm += target * target;
                result.error += error * error;
            }
        }
    }
    result.retained /= data.size() * heads;
    result.union_pages = std::count(seen.begin(), seen.end(), true);
    return result;
}

void compare(const std::vector<Group>& data, std::size_t context, const char* workload,
             unsigned seed, bool sweep = false)
{
    const auto pages = data.front().pages.size();
    Ids all(pages);
    std::iota(all.begin(), all.end(), 0);
    std::vector<HeadAttention> dense;
    std::vector<Scores> oracle;
    Scores shared(pages, -std::numeric_limits<double>::infinity());
    for (const auto& group : data) {
        dense.push_back(sum_pages(group, all));
        auto& score = oracle.emplace_back(pages, 0.0);
        for (std::size_t page = 0; page < pages; ++page) {
            for (int h = 0; h < heads; ++h) {
                score[page] += fraction(group.pages[page][h], dense.back()[h]);
            }
            shared[page] = std::max(shared[page], group.bounds[page]);
        }
    }
    for (const unsigned percent : {5, 10}) {
        if (sweep && percent != 5) {
            break;
        }
        const auto budget = (pages * percent + 99) / 100;
        std::vector<Ids> shared_lists(data.size(), select_pages(shared, budget));
        std::vector<Ids> grouped_lists, oracle_lists, shortlist_lists;
        for (std::size_t g = 0; g < data.size(); ++g) {
            grouped_lists.push_back(select_pages(data[g].bounds, budget));
            oracle_lists.push_back(select_pages(oracle[g], budget));
            if (!sweep && !data[g].summary_scores[0].empty()) {
                const auto candidates = select_pages(data[g].summary_scores[0], std::min(pages, budget * 2));
                shortlist_lists.push_back(shortlist_rerank(data[g], candidates, budget));
            }
        }
        const auto oracle_result = metrics(data, dense, oracle_lists);
        const auto shared_result = metrics(data, dense, shared_lists);
        const auto grouped_result = metrics(data, dense, grouped_lists);
        if (oracle_result.retained + 1e-12 < std::max(shared_result.retained, grouped_result.retained)) {
            throw std::logic_error("oracle failed to maximize mean retained mass");
        }
        const auto print = [&](const char* name, const Metrics& m, std::size_t count = 0,
                               std::size_t selector_bytes = 0, double ceiling = 0.0) {
            std::cout << context << ',' << workload << ',' << seed << ',' << percent << ','
                      << name << ',' << budget << ',' << pages << ',' << m.head_pages << ','
                      << m.union_pages << ',' << m.retained << ',' << m.min_retained << ',';
            if (m.norm > 0.0) {
                std::cout << std::sqrt(m.error / m.norm);
            }
            if (sweep) {
                std::cout << ',' << count << ',';
                if (selector_bytes) {
                    std::cout << selector_bytes;
                }
                std::cout << ',';
                if (count) {
                    std::cout << ceiling;
                }
            }
            std::cout << '\n';
        };
        const auto quest_bytes = pages * data.size() * 2 * dimension * 2;
        print("dense_mass_oracle", oracle_result);
        print("quest_shared", shared_result, 0, quest_bytes);
        print("quest_per_kv_head", grouped_result, 0, quest_bytes);
        if (!shortlist_lists.empty()) {
            const auto shortlist = metrics(data, dense, shortlist_lists);
            if (shortlist.retained > oracle_result.retained + 1e-12) {
                throw std::logic_error("shortlist exceeded the exact mass oracle");
            }
            print("centroid_shortlist_qk", shortlist);
        }
        if (sweep) {
            Ids counts{budget};
            for (const std::size_t count : {56, 64, 80, 96, 104, 112, 128}) {
                if (count > budget && count <= pages) {
                    counts.push_back(count);
                }
            }
            for (std::size_t s = 0; s <= summaries.size(); ++s) {
                const bool metadata_rerank = s == summaries.size();
                const auto& summary = summaries[metadata_rerank ? 1 : s];
                for (const auto count : counts) {
                    std::vector<Ids> selected, candidate_oracle;
                    for (std::size_t g = 0; g < data.size(); ++g) {
                        const auto& scores = data[g].summary_scores;
                        const auto candidates = select_pages(scores[metadata_rerank ? 1 : s], count);
                        if (count == budget) {
                            selected.push_back(candidates);
                            candidate_oracle.push_back(candidates);
                            continue;
                        }
                        selected.push_back(metadata_rerank ? restrict_ranking(scores[2], candidates, budget) :
                                                            shortlist_rerank(data[g], candidates, budget));
                        candidate_oracle.push_back(restrict_ranking(oracle[g], candidates, budget));
                    }
                    const auto actual = metrics(data, dense, selected);
                    const auto ceiling = metrics(data, dense, candidate_oracle).retained;
                    if (actual.retained > ceiling + 1e-12 || ceiling > oracle_result.retained + 1e-12) {
                        throw std::logic_error("invalid shortlist mass ceiling");
                    }
                    // At a shortlist equal to the budget, reranking cannot change any ID.
                    constexpr std::size_t packed_key_bytes = 72 * page_size;
                    const auto metadata = summary.words * 2 * pages;
                    const auto bytes_per_candidate = metadata_rerank ? 2 * dimension : packed_key_bytes;
                    const auto refinement = count > budget ? count * bytes_per_candidate : 0;
                    print(metadata_rerank ? "centroid32_then128" : summary.name, actual, count,
                          data.size() * (metadata + refinement), ceiling);
                }
            }
        }
    }
}

void self_test()
{
    const auto expect = [](bool condition) {
        if (!condition) {
            throw std::logic_error("oracle self-test failed");
        }
    };
    expect(select_pages({1, 3, 3, -1}, 2) == Ids({1, 3}));
    expect(select_pages({1, 3, 3, -1}, 1) == Ids({3}));
    expect(select_pages({1, 3, 3, -1}, 4) == Ids({0, 1, 2, 3}));
    Row a{}, b{};
    a[0] = 1.0f;
    b[0] = 5.0f;
    Attention direct, first, second;
    direct.append(1000, a);
    direct.append(1000 + std::log(3.0), b);
    first.append(1000, a);
    second.append(1000 + std::log(3.0), b);
    first.merge(second);
    expect(std::abs(first.values[0] / first.mass - 4.0) < 1e-12);
    expect(std::abs(first.values[0] / first.mass - direct.values[0] / direct.mass) < 1e-12);
    expect(std::abs(fraction(second, direct) - 0.75) < 1e-12);
    Group group;
    group.pages.resize(4);
    for (int h = 0; h < heads; ++h) {
        group.sink[h].append(0.0, a);
        for (int p = 0; p < 4; ++p) {
            group.pages[p][h].append(p == 2 ? 20.0 : p, b);
        }
    }
    expect(shortlist_rerank(group, {0, 1, 3}, 2) == Ids({1, 3}));
    expect(shortlist_rerank(group, {0, 2, 3}, 2) == Ids({2, 3}));
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        const bool bf16 = argc == 4 && std::string(argv[1]) == "--trace-bf16";
        const bool sweep = argc == 4 && std::string(argv[1]) == "--sweep-nvfp4";
        const bool nvfp4 = sweep || (argc == 4 && std::string(argv[1]) == "--trace-nvfp4");
        const bool trace = bf16 || nvfp4 || (argc == 4 && std::string(argv[1]) == "--trace");
        if (argc != 1 && !trace) {
            throw std::invalid_argument("usage: kv_oracle [--self-test | "
                                        "{--trace,--trace-bf16,--trace-nvfp4,--sweep-nvfp4} PATH CONTEXT]");
        }
        std::cout << std::setprecision(10)
                  << "context,workload,seed,budget_percent,selector,pages_per_kv_head,total_pages,"
                     "kv_head_pages,union_pages,mean_mass,min_head_mass,relative_output_l2";
        if (sweep) {
            std::cout << ",shortlist_pages_per_kv_head,modeled_selector_bytes,candidate_oracle_mean_mass";
        }
        std::cout << '\n';
        if (trace) {
            std::size_t parsed = 0;
            const std::string length = argv[3];
            const auto context = std::stoull(length, &parsed);
            if (parsed != length.size() || context <= sinks || context > 131072) {
                throw std::invalid_argument("context must be an integer in [5, 131072]");
            }
            compare(load_trace(argv[2], context, bf16, nvfp4, sweep),
                    context, nvfp4 ? "nvfp4" : "trace", 0, sweep);
        } else {
            for (const auto context : {65536u, 131072u}) {
                for (const bool focused : {false, true}) {
                    for (const auto seed : {101u, 102u, 103u}) {
                        compare(synthetic(context, seed, focused), context,
                                focused ? "focused" : "diffuse", seed);
                    }
                }
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "kv_oracle: " << error.what() << '\n';
        return 2;
    }
}
