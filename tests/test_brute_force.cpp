#include <gtest/gtest.h>
#include <neohnsw/brute_force.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace neohnsw {
namespace {

template <typename Metric>
class BruteForceL2Test : public ::testing::Test {};

using L2Metrics = ::testing::Types<L2Scalar, L2Simd>;
TYPED_TEST_SUITE(BruteForceL2Test, L2Metrics);

TYPED_TEST(BruteForceL2Test, ReturnsNearestExternalIdsInDistanceOrder)
{
    auto index = BruteForceIndex<TypeParam>::create(3);
    auto ctx = SearchContext::create(3);
    ASSERT_TRUE(index.has_value());
    ASSERT_TRUE(ctx.has_value());
    EXPECT_EQ(index->dim(), 3u);

    constexpr ExternalId wide_id = ExternalId{1} << 40;
    ASSERT_TRUE(index->add(40, std::array{4.0f, 0.0f, 0.0f}).has_value());
    ASSERT_TRUE(index->add(10, std::array{0.0f, 3.0f, 0.0f}).has_value());
    ASSERT_TRUE(index->add(wide_id, std::array{1.0f, 0.0f, 0.0f}).has_value());
    ASSERT_TRUE(index->add(1, std::array{-1.0f, 0.0f, 0.0f}).has_value());
    EXPECT_EQ(index->size(), 4u);

    const auto nearest = index->search(std::array{0.0f, 0.0f, 0.0f}, 1, *ctx);
    ASSERT_TRUE(nearest.has_value());
    ASSERT_EQ(nearest->size(), 1u);
    EXPECT_EQ((*nearest)[0].id, wide_id);
    EXPECT_FLOAT_EQ((*nearest)[0].distance, 1.0f);

    const auto nearest_two = index->search(std::array{0.0f, 0.0f, 0.0f}, 2, *ctx);
    ASSERT_TRUE(nearest_two.has_value());
    ASSERT_EQ(nearest_two->size(), 2u);
    EXPECT_EQ((*nearest_two)[0].id, wide_id);
    EXPECT_EQ((*nearest_two)[1].id, 1u);
    EXPECT_FLOAT_EQ((*nearest_two)[1].distance, 1.0f);

    constexpr auto max_k = std::numeric_limits<std::size_t>::max();
    const auto all = index->search(std::array{4.0f, 0.0f, 0.0f}, max_k, *ctx);
    ASSERT_TRUE(all.has_value());
    ASSERT_EQ(all->size(), 4u);
    EXPECT_EQ((*all)[0].id, 40u);
    EXPECT_FLOAT_EQ((*all)[0].distance, 0.0f);
    EXPECT_EQ((*all)[1].id, wide_id);
    EXPECT_FLOAT_EQ((*all)[1].distance, 9.0f);
    EXPECT_EQ((*all)[2].id, 10u);
    EXPECT_FLOAT_EQ((*all)[2].distance, 25.0f);
    EXPECT_EQ((*all)[3].id, 1u);
    EXPECT_FLOAT_EQ((*all)[3].distance, 25.0f);
}

TYPED_TEST(BruteForceL2Test, MatchesFullSortAndReusesHeapAcrossQueries)
{
    constexpr std::size_t dim = 37;
    constexpr std::size_t count = 100;
    constexpr std::size_t k = 7;
    auto index = BruteForceIndex<TypeParam>::create(dim);
    auto ctx = SearchContext::create(dim);
    ASSERT_TRUE(index.has_value());
    ASSERT_TRUE(ctx.has_value());

    std::mt19937 random{42};
    std::uniform_int_distribution coordinates{-16, 16};
    std::array<std::array<float, dim>, count> rows;
    const auto external_id = [](std::size_t row) { return ExternalId{1000} - static_cast<ExternalId>(row); };
    for (std::size_t i = 0; i < count; ++i) {
        for (float& coordinate : rows[i])
            coordinate = static_cast<float>(coordinates(random));
        ASSERT_TRUE(index->add(external_id(i), rows[i]).has_value());
    }

    std::size_t heap_capacity = 0;
    const Candidate* heap_data = nullptr;
    for (const auto query_index : {std::size_t{0}, count - 1}) {
        SCOPED_TRACE(query_index);
        const auto& query = rows[query_index];
        std::array<std::pair<float, std::size_t>, count> expected;
        for (std::size_t i = 0; i < count; ++i) {
            float distance = 0.0f;
            for (std::size_t j = 0; j < dim; ++j) {
                const float difference = query[j] - rows[i][j];
                distance += difference * difference;
            }
            expected[i] = {distance, i};
        }
        std::sort(expected.begin(), expected.end());

        const auto results = index->search(query, k, *ctx);
        ASSERT_TRUE(results.has_value());
        ASSERT_EQ(results->size(), k);
        for (std::size_t i = 0; i < k; ++i) {
            EXPECT_EQ((*results)[i].id, external_id(expected[i].second));
            EXPECT_FLOAT_EQ((*results)[i].distance, expected[i].first);
        }

        EXPECT_EQ(ctx->top_k_heap.size(), k);
        if (query_index == 0) {
            heap_capacity = ctx->top_k_heap.capacity();
            heap_data = ctx->top_k_heap.data();
        } else {
            EXPECT_EQ(ctx->top_k_heap.capacity(), heap_capacity);
            EXPECT_EQ(ctx->top_k_heap.data(), heap_data);
        }
    }
}

TYPED_TEST(BruteForceL2Test, MatchesFullSortAcrossPageBoundaries)
{
    constexpr std::size_t dim = 37;
    constexpr auto page = VectorStore::vectorsPerPage;
    constexpr auto count = 2 * page + 1;
    constexpr std::size_t k = 10;
    auto index = BruteForceIndex<TypeParam>::create(dim);
    auto ctx = SearchContext::create(dim);
    ASSERT_TRUE(index.has_value());
    ASSERT_TRUE(ctx.has_value());

    std::mt19937 rng{72};
    std::uniform_real_distribution<float> value{-1.0f, 1.0f};
    std::vector<std::array<float, dim>> rows(count);
    for (std::size_t i = 0; i < count; ++i) {
        std::ranges::generate(rows[i], [&] { return value(rng); });
        ASSERT_TRUE(index->add(i, rows[i]).has_value());
    }
    for (const auto q : {std::size_t{0}, page - 1, page, 2 * page - 1, 2 * page}) {
        SCOPED_TRACE(q);
        std::vector<std::pair<float, std::size_t>> expected;
        for (std::size_t i = 0; i < count; ++i) {
            double distance = 0.0;
            for (std::size_t j = 0; j < dim; ++j) {
                const double diff = static_cast<double>(rows[q][j]) - rows[i][j];
                distance += diff * diff;
            }
            expected.emplace_back(static_cast<float>(distance), i);
        }
        std::ranges::sort(expected);
        const auto results = index->search(rows[q], k, *ctx);
        ASSERT_TRUE(results.has_value());
        ASSERT_EQ(results->size(), k);
        for (std::size_t i = 0; i < k; ++i) {
            EXPECT_EQ((*results)[i].id, expected[i].second);
            EXPECT_EQ((*results)[i].distance, expected[i].first);
        }
    }
}

TYPED_TEST(BruteForceL2Test, ResolvesNearTiesBeforeHeapEviction)
{
    auto index = BruteForceIndex<TypeParam>::create(16);
    auto ctx = SearchContext::create(16);
    ASSERT_TRUE(index.has_value());
    ASSERT_TRUE(ctx.has_value());
    std::array<float, 16> farther{}, closer{};
    farther[12] = closer[12] = 1.0f;
    farther[0] = farther[8] = 0x1p-12f;
    ASSERT_TRUE(index->add(0, farther).has_value());
    ASSERT_TRUE(index->add(1, closer).has_value());
    const auto result = index->search(std::array<float, 16>{}, 1, *ctx);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->size(), 1u);
    EXPECT_EQ(result->front().id, 1u);
    EXPECT_EQ(result->front().distance, 1.0f);
}

TYPED_TEST(BruteForceL2Test, KeepsContenderWhenFloatSumOverestimatesDistance)
{
    auto index = BruteForceIndex<TypeParam>::create(25);
    auto ctx = SearchContext::create(25);
    ASSERT_TRUE(index.has_value());
    ASSERT_TRUE(ctx.has_value());
    std::array<float, 25> farther{}, closer{};
    farther[0] = 1.0f + 0x1p-20f;
    // The 24 small squares each round up when successively added to 1 in float.
    closer.fill(0x1.000002p-12f);
    closer[0] = 1.0f;
    ASSERT_TRUE(index->add(0, farther).has_value());
    ASSERT_TRUE(index->add(1, closer).has_value());
    const auto result = index->search(std::array<float, 25>{}, 1, *ctx);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->size(), 1u);
    EXPECT_EQ(result->front().id, 1u);
    EXPECT_EQ(result->front().distance, 1.0f + 12.0f * std::numeric_limits<float>::epsilon());
}

TYPED_TEST(BruteForceL2Test, ValidatesDimensionsAndForwardsContextErrors)
{
    const auto zero = BruteForceIndex<TypeParam>::create(0);
    ASSERT_FALSE(zero.has_value());
    EXPECT_EQ(zero.error(), IndexError::InvalidDimensionError);

    const auto overflow = BruteForceIndex<TypeParam>::create(std::numeric_limits<std::size_t>::max());
    ASSERT_FALSE(overflow.has_value());
    EXPECT_EQ(overflow.error(), IndexError::InvalidDimensionError);

    auto index = BruteForceIndex<TypeParam>::create(2);
    auto ctx = SearchContext::create(2);
    auto wrong_ctx = SearchContext::create(3);
    ASSERT_TRUE(index.has_value());
    ASSERT_TRUE(ctx.has_value());
    ASSERT_TRUE(wrong_ctx.has_value());

    const auto wrong_vector = index->add(1, std::array{0.0f});
    ASSERT_FALSE(wrong_vector.has_value());
    EXPECT_EQ(wrong_vector.error(), IndexError::DimensionMismatchError);
    EXPECT_EQ(index->size(), 0u);
    ASSERT_TRUE(index->add(2, std::array{0.0f, 0.0f}).has_value());

    const auto wrong_query = index->search(std::array{0.0f}, 1, *ctx);
    ASSERT_FALSE(wrong_query.has_value());
    EXPECT_EQ(wrong_query.error(), IndexError::DimensionMismatchError);

    const std::array query{0.0f, 0.0f};
    const auto mismatched_ctx = index->search(query, 1, *wrong_ctx);
    ASSERT_FALSE(mismatched_ctx.has_value());
    EXPECT_EQ(mismatched_ctx.error(), IndexError::DimensionMismatchError);

    SearchContext moved{std::move(*ctx)};
    const auto moved_from_ctx = index->search(query, 1, *ctx);
    ASSERT_FALSE(moved_from_ctx.has_value());
    EXPECT_EQ(moved_from_ctx.error(), IndexError::InvalidStateError);

    const auto nearest = index->search(query, 1, moved);
    ASSERT_TRUE(nearest.has_value());
    ASSERT_EQ(nearest->size(), 1u);
    EXPECT_EQ(nearest->front().id, 2u);
}

TYPED_TEST(BruteForceL2Test, HandlesEmptyIndexAndZeroK)
{
    auto index = BruteForceIndex<TypeParam>::create(1);
    auto ctx = SearchContext::create(1);
    ASSERT_TRUE(index.has_value());
    ASSERT_TRUE(ctx.has_value());

    const std::array query{1.0f};
    const auto empty = index->search(query, 1, *ctx);
    ASSERT_TRUE(empty.has_value());
    EXPECT_TRUE(empty->empty());

    ASSERT_TRUE(index->add(1, query).has_value());
    ASSERT_TRUE(index->search(query, 1, *ctx).has_value());
    const auto zero_k = index->search(query, 0, *ctx);
    ASSERT_TRUE(zero_k.has_value());
    EXPECT_TRUE(zero_k->empty());
    EXPECT_TRUE(ctx->top_k_heap.empty());
}

TYPED_TEST(BruteForceL2Test, RanksNanDistanceAsInfinity)
{
    auto index = BruteForceIndex<TypeParam>::create(1);
    auto ctx = SearchContext::create(1);
    ASSERT_TRUE(index.has_value());
    ASSERT_TRUE(ctx.has_value());
    ASSERT_TRUE(index->add(1, std::array{std::numeric_limits<float>::quiet_NaN()}).has_value());
    ASSERT_TRUE(index->add(2, std::array{2.0f}).has_value());

    const auto results = index->search(std::array{0.0f}, 2, *ctx);
    ASSERT_TRUE(results.has_value());
    ASSERT_EQ(results->size(), 2u);
    EXPECT_EQ((*results)[0].id, 2u);
    EXPECT_FLOAT_EQ((*results)[0].distance, 4.0f);
    EXPECT_EQ((*results)[1].id, 1u);
    EXPECT_EQ((*results)[1].distance, std::numeric_limits<float>::infinity());
}

struct L1Metric {
    static auto compute(const float* a, const float* b, std::size_t dim) noexcept -> float
    {
        float distance = 0.0f;
        for (std::size_t i = 0; i < dim; ++i)
            distance += std::abs(a[i] - b[i]);
        return distance;
    }
};

TEST(BruteForceIndexTest, UsesSuppliedMetric)
{
    auto index = BruteForceIndex<L1Metric>::create(2);
    auto ctx = SearchContext::create(2);
    ASSERT_TRUE(index.has_value());
    ASSERT_TRUE(ctx.has_value());
    ASSERT_TRUE(index->add(1, std::array{2.0f, 2.0f}).has_value());
    ASSERT_TRUE(index->add(2, std::array{3.0f, 0.0f}).has_value());

    const auto results = index->search(std::array{0.0f, 0.0f}, 1, *ctx);
    ASSERT_TRUE(results.has_value());
    ASSERT_EQ(results->size(), 1u);
    EXPECT_EQ(results->front().id, 2u);
    EXPECT_FLOAT_EQ(results->front().distance, 3.0f);
}

} // namespace
} // namespace neohnsw
