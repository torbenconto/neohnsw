#include <gtest/gtest.h>
#include <neohnsw/brute_force.hpp>
#include <neohnsw/io.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>

namespace neohnsw {
namespace {

template <DistanceMetric Metric>
void verify_recall_at_10()
{
    constexpr std::size_t k = 10;
    const std::filesystem::path dataset_dir{NEOHNSW_SIFTSMALL_DIR};
    if (!std::filesystem::exists(dataset_dir))
        GTEST_SKIP() << "Build the fetch_siftsmall target to populate " << dataset_dir << " or set SIFTSMALL_DIR in CMake.";

    const auto base_path = dataset_dir / "siftsmall_base.fvecs";
    const auto query_path = dataset_dir / "siftsmall_query.fvecs";
    const auto truth_path = dataset_dir / "siftsmall_groundtruth.ivecs";
    const auto base = load_xvecs<float>(base_path.string());
    const auto queries = load_xvecs<float>(query_path.string());
    const auto truth = load_xvecs<std::int32_t>(truth_path.string());
    ASSERT_TRUE(base.has_value()) << base_path;
    ASSERT_TRUE(queries.has_value()) << query_path;
    ASSERT_TRUE(truth.has_value()) << truth_path;

    ASSERT_EQ(base->dim, 128u);
    ASSERT_EQ(base->count, 10'000u);
    ASSERT_EQ(queries->dim, base->dim);
    ASSERT_EQ(queries->count, 100u);
    ASSERT_EQ(truth->count, queries->count);
    ASSERT_GE(truth->dim, k);

    auto index = BruteForceIndex<Metric>::create(base->dim);
    auto context = SearchContext::create(base->dim);
    ASSERT_TRUE(index.has_value());
    ASSERT_TRUE(context.has_value());

    const std::span base_values{base->data};
    for (std::size_t i = 0; i < base->count; ++i) {
        ASSERT_TRUE(index->add(static_cast<ExternalId>(i), base_values.subspan(i * base->dim, base->dim)).has_value())
            << "Base vector " << i;
    }

    const std::span query_values{queries->data};
    const std::span truth_values{truth->data};
    std::size_t total_hits = 0;
    for (std::size_t i = 0; i < queries->count; ++i) {
        SCOPED_TRACE(i);
        const auto result = index->search(query_values.subspan(i * queries->dim, queries->dim), k, *context);
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result->size(), k);

        std::size_t hits = 0;
        for (const auto id : truth_values.subspan(i * truth->dim, k)) {
            ASSERT_GE(id, 0);
            ASSERT_LT(static_cast<std::size_t>(id), base->count);
            hits += std::ranges::find(*result, static_cast<ExternalId>(id), &SearchResult::id) != result->end();
        }
        EXPECT_EQ(hits, k);
        total_hits += hits;
    }

    const auto recall = static_cast<double>(total_hits) / static_cast<double>(queries->count * k);
    ::testing::Test::RecordProperty("recall_at_10", std::to_string(recall));
    EXPECT_DOUBLE_EQ(recall, 1.0);
}

TEST(SiftSmallTest, RecallAt10)
{
    verify_recall_at_10<L2Scalar>();
}

TEST(SiftSmallTest, SimdRecallAt10)
{
    verify_recall_at_10<L2Simd>();
}

} // namespace
} // namespace neohnsw
