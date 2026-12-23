#include <neohnsw/brute_force.hpp>
#include <neohnsw/io.hpp>
#include <neohnsw/mutable_hnsw.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {

using Dataset = neohnsw::VectorDataset<float>;
using Clock = std::chrono::steady_clock;

constexpr std::size_t k = 10;
constexpr std::size_t live_count = 8'000;
constexpr std::size_t edits_per_round = 500;
constexpr std::size_t rounds = 4;

auto row(const Dataset& data, std::size_t id) -> std::span<const float>
{
    return std::span{data.data}.subspan(id * data.dim, data.dim);
}

auto micros(Clock::time_point start) -> double
{
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

auto percentile(std::span<const double> sorted, std::size_t percent) -> double
{
    return sorted[(percent * sorted.size() - 1) / 100];
}

void report_recall(const neohnsw::MutableHnswIndex& index, const Dataset& vectors,
                   const Dataset& queries, std::size_t first_live)
{
    auto exact = neohnsw::BruteForceIndex<neohnsw::L2Simd>::create(vectors.dim).value();
    auto exact_ctx = neohnsw::SearchContext::create(vectors.dim).value();
    auto ctx = neohnsw::HnswSearchContext::create(vectors.dim).value();
    for (auto i = first_live; i < first_live + live_count; ++i)
        exact.add(i, row(vectors, i)).value();

    std::vector<std::vector<neohnsw::SearchResult>> truth;
    for (std::size_t i = 0; i < queries.count; ++i)
        truth.push_back(exact.search(row(queries, i), k, exact_ctx).value());

    for (std::size_t ef : {16u, 32u, 64u, 128u}) {
        std::size_t hits = 0;
        std::vector<double> times;
        times.reserve(queries.count);
        for (std::size_t i = 0; i < queries.count; ++i) {
            const auto start = Clock::now();
            const auto results = index.search(row(queries, i), k, ctx, {.ef_search = ef}).value();
            times.push_back(micros(start));
            for (const auto& candidate : results) {
                if (candidate.id < first_live || candidate.id >= first_live + live_count)
                    throw std::runtime_error("Search returned an ID outside the live set");
                hits += std::ranges::find(truth[i], candidate.id, &neohnsw::SearchResult::id) != truth[i].end();
            }
        }
        std::ranges::sort(times);
        std::printf("  ef=%-3zu recall@10=%.3f  query p50=%6.2f us  p99=%6.2f us\n",
                    ef, static_cast<double>(hits) / (k * queries.count),
                    percentile(times, 50), percentile(times, 99));
    }

    if (index.size() != live_count || index.slot_count() != live_count || !index.check_invariants())
        throw std::runtime_error("Mutable graph invariant failed");
}

void replay(const Dataset& base, const Dataset& queries, bool row_only)
{
    auto index = neohnsw::MutableHnswIndex::create(base.dim, {.graph = {}, .row_only_upserts = row_only}).value();
    for (std::size_t id = 0; id < live_count; ++id)
        index.insert(id, row(base, id)).value();

    std::vector<std::size_t> ids(live_count);
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 random{42};
    std::shuffle(ids.begin(), ids.end(), random);
    Dataset updated = base;
    std::vector<double> update_times;
    update_times.reserve(edits_per_round * rounds);
    std::vector<double> row_times;
    std::vector<double> relink_times;

    for (std::size_t round = 0; round < rounds; ++round) {
        for (const auto id : std::span{ids}.first(edits_per_round)) {
            const auto anchor = row(base, live_count + id % (base.count - live_count));
            auto vector = std::span{updated.data}.subspan(id * base.dim, base.dim);
            for (std::size_t j = 0; j < vector.size(); ++j)
                vector[j] = std::lerp(vector[j], anchor[j], 0.001f);
            const auto start = Clock::now();
            const auto path = index.upsert(id, vector).value();
            const auto elapsed = micros(start);
            update_times.push_back(elapsed);
            if (path == neohnsw::UpsertResult::RowOnly)
                row_times.push_back(elapsed);
            else if (path == neohnsw::UpsertResult::Relinked)
                relink_times.push_back(elapsed);
        }
    }
    std::ranges::sort(update_times);
    std::printf("%s after %zu nearby updates, row-only=%zu, write p50=%.2f us  p99=%.2f us\n",
                row_only ? "interval gate" : "full relink", update_times.size(), row_times.size(),
                percentile(update_times, 50), percentile(update_times, 99));
    if (row_only && !row_times.empty() && !relink_times.empty()) {
        std::ranges::sort(row_times);
        std::ranges::sort(relink_times);
        std::printf("  row-only p99=%.2f us  relink p99=%.2f us\n",
                    percentile(row_times, 99), percentile(relink_times, 99));
    }
    report_recall(index, updated, queries, 0);

    const auto replacements = base.count - live_count;
    std::vector<double> delete_times;
    delete_times.reserve(replacements);
    for (std::size_t id = 0; id < replacements; ++id) {
        const auto start = Clock::now();
        if (!index.erase(id))
            throw std::runtime_error("FIFO erase failed");
        delete_times.push_back(micros(start));
        index.insert(live_count + id, row(base, live_count + id)).value();
    }
    std::ranges::sort(delete_times);
    std::printf("after %zu FIFO replacements, slots=%zu, erase p50=%.2f us  p99=%.2f us\n",
                replacements, index.slot_count(), percentile(delete_times, 50), percentile(delete_times, 99));
    report_recall(index, updated, queries, replacements);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "Usage: bench_mutable <siftsmall-directory>\n");
        return 1;
    }
    const std::filesystem::path directory{argv[1]};
    const auto base = neohnsw::load_xvecs<float>((directory / "siftsmall_base.fvecs").string());
    const auto queries = neohnsw::load_xvecs<float>((directory / "siftsmall_query.fvecs").string());
    if (!base || !queries || base->count != 10'000 || queries->count != 100 ||
        base->dim != 128 || queries->dim != base->dim) {
        std::fprintf(stderr, "Missing or invalid SIFTsmall data in %s\n", argv[1]);
        return 1;
    }
    replay(*base, *queries, false);
    replay(*base, *queries, true);
}
