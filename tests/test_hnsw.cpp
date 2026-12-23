#include <gtest/gtest.h>
#include <neohnsw/brute_force.hpp>
#include <neohnsw/hnsw.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <random>

namespace neohnsw {
namespace {

TEST(HnswTest, SearchesAfterEachInsertAndKeepsExternalIds)
{
    auto index = HnswIndex::create(3);
    auto ctx = HnswSearchContext::create(3);
    ASSERT_TRUE(index);
    ASSERT_TRUE(ctx);
    const std::array query{0.0f, 0.0f, 0.0f};
    const auto empty = index->search(query, 5, *ctx);
    ASSERT_TRUE(empty);
    EXPECT_TRUE(empty->empty());

    const auto wide_id = std::numeric_limits<ExternalId>::max();
    ASSERT_TRUE(index->insert(wide_id, std::array{1.0f, 0.0f, 0.0f}));
    const auto first = index->search(query, 5, *ctx);
    ASSERT_TRUE(first);
    ASSERT_EQ(first->size(), 1u);
    EXPECT_EQ(first->front().id, wide_id);

    ASSERT_TRUE(index->insert(22, std::array{-1.0f, 0.0f, 0.0f}));
    ASSERT_TRUE(index->insert(11, query));
    const auto nearest = index->search(query, 5, *ctx, {.ef_search = 1});
    ASSERT_TRUE(nearest);
    ASSERT_EQ(nearest->size(), 3u);
    EXPECT_EQ((*nearest)[0].id, 11u);
    EXPECT_EQ((*nearest)[1].id, wide_id);
    EXPECT_EQ((*nearest)[2].id, 22u);
    EXPECT_FLOAT_EQ((*nearest)[0].distance, 0.0f);
    EXPECT_FLOAT_EQ((*nearest)[1].distance, 1.0f);

    const auto zero_k = index->search(query, 0, *ctx);
    ASSERT_TRUE(zero_k);
    EXPECT_TRUE(zero_k->empty());
}

TEST(HnswTest, RejectsInvalidOptionsVectorsAndDuplicateIds)
{
    EXPECT_EQ(HnswIndex::create(0), std::unexpected(IndexError::InvalidDimensionError));
    EXPECT_EQ(HnswIndex::create(2, {.m = 1}), std::unexpected(IndexError::InvalidOptionsError));
    EXPECT_EQ(HnswIndex::create(2, {.m = 8, .ef_construction = 7}), std::unexpected(IndexError::InvalidOptionsError));

    auto index = HnswIndex::create(2);
    auto ctx = HnswSearchContext::create(2);
    auto wrong_ctx = HnswSearchContext::create(3);
    ASSERT_TRUE(index);
    ASSERT_TRUE(ctx);
    ASSERT_TRUE(wrong_ctx);
    const std::array valid{0.0f, 1.0f};
    const std::array invalid{0.0f, std::numeric_limits<float>::quiet_NaN()};
    const std::array wrong_dim{0.0f};
    ASSERT_TRUE(index->insert(1, valid));
    EXPECT_EQ(index->insert(1, valid), std::unexpected(IndexError::DuplicateIdError));
    EXPECT_EQ(index->insert(2, wrong_dim), std::unexpected(IndexError::DimensionMismatchError));
    EXPECT_EQ(index->insert(2, invalid), std::unexpected(IndexError::InvalidVectorError));
    EXPECT_EQ(index->size(), 1u);
    EXPECT_EQ(index->search(valid, 1, *wrong_ctx), std::unexpected(IndexError::DimensionMismatchError));
    EXPECT_EQ(index->search(wrong_dim, 1, *ctx), std::unexpected(IndexError::DimensionMismatchError));
    EXPECT_EQ(index->search(invalid, 1, *ctx), std::unexpected(IndexError::InvalidVectorError));
    EXPECT_EQ(index->search(valid, 1, *ctx, {.ef_search = 0}), std::unexpected(IndexError::InvalidOptionsError));
    ASSERT_TRUE(index->insert(2, std::array{0.0f, 2.0f}));
}

TEST(HnswTest, MaintainsRecallAgainstBruteForceAcrossPages)
{
    constexpr std::size_t dim = 19;
    constexpr std::size_t k = 10;
    constexpr std::size_t query_count = 32;
    auto index = HnswIndex::create(dim, {.m = 12, .ef_construction = 96});
    auto ctx = HnswSearchContext::create(dim);
    auto exact = BruteForceIndex<L2Scalar>::create(dim);
    auto exact_ctx = SearchContext::create(dim);
    ASSERT_TRUE(index);
    ASSERT_TRUE(ctx);
    ASSERT_TRUE(exact);
    ASSERT_TRUE(exact_ctx);

    std::mt19937 random{42};
    std::uniform_real_distribution<float> value{-1.0f, 1.0f};
    std::array<float, dim> vector{};
    for (std::size_t i = 0; i < VectorStore::vectorsPerPage + 64; ++i) {
        std::ranges::generate(vector, [&] { return value(random); });
        ASSERT_TRUE(index->insert(i + 100, vector));
        ASSERT_TRUE(exact->add(i + 100, vector));
    }

    std::size_t hits = 0;
    for (std::size_t i = 0; i < query_count; ++i) {
        std::ranges::generate(vector, [&] { return value(random); });
        const auto found = index->search(vector, k, *ctx);
        const auto truth = exact->search(vector, k, *exact_ctx);
        ASSERT_TRUE(found);
        ASSERT_TRUE(truth);
        ASSERT_EQ(found->size(), k);
        EXPECT_TRUE(std::ranges::is_sorted(*found, {}, &SearchResult::distance));
        for (const auto& neighbor : *truth)
            hits += std::ranges::find(*found, neighbor.id, &SearchResult::id) != found->end();
    }
    EXPECT_GE(hits, query_count * k * 95 / 100);
}

} // namespace
} // namespace neohnsw
