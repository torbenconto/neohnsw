#include <neohnsw/brute_force.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <random>
#include <span>
#include <vector>

namespace {

constexpr std::size_t rows = 32'768;
constexpr std::size_t queries = 32;

template <neohnsw::DistanceMetric Metric>
void measure(const char* name, std::size_t dim)
{
    auto index = neohnsw::BruteForceIndex<Metric>::create(dim).value();
    auto ctx = neohnsw::SearchContext::create(dim).value();
    std::mt19937 rng{42};
    std::uniform_real_distribution<float> value{-1.0f, 1.0f};
    std::vector<float> row(dim);
    for (std::size_t i = 0; i < rows; ++i) {
        std::ranges::generate(row, [&] { return value(rng); });
        index.add(i, row).value();
    }
    std::vector<float> inputs(queries * dim);
    std::ranges::generate(inputs, [&] { return value(rng); });

    const auto run = [&] {
        neohnsw::ExternalId checksum = 0;
        for (std::size_t i = 0; i < queries; ++i) {
            const auto query = std::span{inputs}.subspan(i * dim, dim);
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
        ns = std::chrono::duration<double, std::nano>(elapsed).count() / (queries * rows);
    }
    std::ranges::sort(times);
    std::printf("%-6s dim=%3zu  %7.2f ns/row  checksum=%llu\n",
                name, dim, times[times.size() / 2], static_cast<unsigned long long>(checksum));
}

} // namespace

int main()
{
    const auto* kernel = neohnsw::L2Simd::kernel() == &neohnsw::l2_squared_scalar ? "fallback" : "simd";
    for (const auto dim : {37u, 128u, 768u}) {
        measure<neohnsw::L2Scalar>("scalar", dim);
        measure<neohnsw::L2Simd>(kernel, dim);
    }
}
