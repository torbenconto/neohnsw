#include <gtest/gtest.h>
#include <neohnsw/brute_force.hpp>
#include <neohnsw/io.hpp>

#include <algorithm>
#include <filesystem>
#include <stdfloat>

namespace neohnsw {
namespace {

template <typename Metric>
class SiftSmall : public ::testing::Test {};
using Metrics = ::testing::Types<L2Scalar, L2Simd>;
TYPED_TEST_SUITE(SiftSmall, Metrics);

TYPED_TEST(SiftSmall, ExactRecallAt10)
{
    constexpr std::size_t k = 10;
    const std::filesystem::path dir{NEOHNSW_SIFTSMALL_DIR};

    // The integration test uses a separately fetched dataset.
    if (!std::filesystem::exists(dir))
        GTEST_SKIP() << "Build fetch_siftsmall or set SIFTSMALL_DIR";

    const auto base = load_xvecs<std::float32_t>((dir / "siftsmall_base.fvecs").string()).value();
    const auto queries = load_xvecs<std::float32_t>((dir / "siftsmall_query.fvecs").string()).value();
    const auto truth = load_xvecs<std::int32_t>((dir / "siftsmall_groundtruth.ivecs").string()).value();

    ASSERT_EQ(base.dim, 128u);
    ASSERT_EQ(base.count, 10'000u);
    ASSERT_EQ(queries.dim, base.dim);
    ASSERT_EQ(queries.count, 100u);
    ASSERT_EQ(truth.count, queries.count);
    ASSERT_GE(truth.dim, k);

    // Ground-truth IDs are row numbers in the base file.
    auto index = BruteForceIndex<TypeParam>::create(base.dim).value();
    auto ctx = SearchContext::create(base.dim).value();
    for (std::size_t i = 0; i < base.count; ++i)
        index.add(i, base.row(i)).value();

    // Both kernels must find all ten ground-truth neighbors for every query.
    for (std::size_t i = 0; i < queries.count; ++i) {
        SCOPED_TRACE(i);
        const auto found = index.search(queries.row(i), k, ctx).value();
        ASSERT_EQ(found.size(), k);

        for (auto id : truth.row(i).first(k)) {
            ASSERT_GE(id, 0);
            EXPECT_TRUE(std::ranges::contains(found, static_cast<ExternalId>(id), &SearchResult::id));
        }
    }
}

} // namespace
} // namespace neohnsw
