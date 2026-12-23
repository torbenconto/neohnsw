#include <neohnsw/brute_force.hpp>
#include <neohnsw/io.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <random>
#include <span>

namespace {

using Dataset = neohnsw::VectorDataset<float>;

template <neohnsw::DistanceMetric Metric>
void measure(const char* name, const Dataset& base, const Dataset& queries)
{
    auto index = neohnsw::BruteForceIndex<Metric>::create(base.dim).value();
    auto ctx = neohnsw::SearchContext::create(base.dim).value();
    const std::span rows{base.data};
    for (std::size_t i = 0; i < base.count; ++i)
        index.add(i, rows.subspan(i * base.dim, base.dim)).value();

    const std::span inputs{queries.data};
    const auto run = [&] {
        neohnsw::ExternalId checksum = 0;
        for (std::size_t i = 0; i < queries.count; ++i) {
            const auto query = inputs.subspan(i * base.dim, base.dim);
            const auto results = index.search(query, 10, ctx).value();
            for (const auto& result : results)
                checksum += result.id;
        }
        return checksum;
    };

    auto checksum = run();
    std::array<double, 5> times{};
    for (auto& ns : times) {
        const auto start = std::chrono::steady_clock::now();
        checksum += run();
        const auto elapsed = std::chrono::steady_clock::now() - start;
        ns = std::chrono::duration<double, std::nano>(elapsed).count() / (queries.count * base.count);
    }
    std::ranges::sort(times);
    std::printf("%-6s dim=%3zu  %7.2f ns/row  checksum=%llu\n",
                name, base.dim, times[times.size() / 2], static_cast<unsigned long long>(checksum));
}

void compare(const Dataset& base, const Dataset& queries)
{
    const auto* kernel = neohnsw::L2Simd::kernel() == &neohnsw::l2_squared_scalar ? "fallback" : "simd";
    measure<neohnsw::L2Scalar>("scalar", base, queries);
    measure<neohnsw::L2Simd>(kernel, base, queries);
}

void synthetic(std::size_t dim)
{
    std::mt19937 rng{42};
    std::uniform_real_distribution<float> value{-1.0f, 1.0f};
    const auto generate = [&](std::size_t count) {
        Dataset data{dim, count, {}};
        data.data.resize(count * dim);
        std::ranges::generate(data.data, [&] { return value(rng); });
        return data;
    };
    const auto base = generate(32'768);
    compare(base, generate(32));
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 1) {
        std::puts("synthetic  rows=32768 queries=32 k=10 seed=42");
        for (const auto dim : {37u, 128u, 768u})
            synthetic(dim);
        return 0;
    }
    if (argc != 2) {
        std::fprintf(stderr, "Usage: bench_search [siftsmall-directory]\n");
        return 1;
    }

    const std::filesystem::path dir{argv[1]};
    const auto base = neohnsw::load_xvecs<float>((dir / "siftsmall_base.fvecs").string());
    const auto queries = neohnsw::load_xvecs<float>((dir / "siftsmall_query.fvecs").string());
    if (!base || !queries || base->dim != 128 || queries->dim != 128 ||
        base->count != 10'000 || queries->count != 100) {
        std::fprintf(stderr, "Missing or invalid SIFTsmall data in %s\n", argv[1]);
        return 1;
    }

    std::puts("SIFTsmall  rows=10000 queries=100 k=10");
    compare(*base, *queries);
}
