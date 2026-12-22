#include <gtest/gtest.h>
#include <neohnsw/search_context.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace neohnsw {
namespace {

TEST(SearchContextTest, RejectsInvalidDimensions)
{
    const auto zero = SearchContext::create(0);
    ASSERT_FALSE(zero.has_value());
    EXPECT_EQ(zero.error(), IndexError::InvalidDimensionError);

    constexpr auto max_aligned_dim =
        std::numeric_limits<std::size_t>::max() / cacheLineBytes * simdFloatAlign;
    const auto padded_overflow = SearchContext::create(max_aligned_dim + 1);
    ASSERT_FALSE(padded_overflow.has_value());
    EXPECT_EQ(padded_overflow.error(), IndexError::InvalidDimensionError);

    const auto rounding_overflow = SearchContext::create(std::numeric_limits<std::size_t>::max());
    ASSERT_FALSE(rounding_overflow.has_value());
    EXPECT_EQ(rounding_overflow.error(), IndexError::InvalidDimensionError);
}

TEST(SearchContextTest, ValidatesQueriesAndReusesAlignedBuffer)
{
    auto context = SearchContext::create(3);
    ASSERT_TRUE(context.has_value());
    EXPECT_EQ(context->dim(), 3u);
    EXPECT_EQ(context->padded_dim(), simdFloatAlign);

    const auto prepared = context->prepare_query(std::array{1.0f, 2.0f, 3.0f});
    ASSERT_TRUE(prepared.has_value());
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(*prepared) % cacheLineBytes, 0u);
    EXPECT_EQ((*prepared)[0], 1.0f);
    EXPECT_EQ((*prepared)[1], 2.0f);
    EXPECT_EQ((*prepared)[2], 3.0f);

    const auto short_query = context->prepare_query(std::array{4.0f, 5.0f});
    ASSERT_FALSE(short_query.has_value());
    EXPECT_EQ(short_query.error(), IndexError::DimensionMismatchError);

    const auto long_query = context->prepare_query(std::array{4.0f, 5.0f, 6.0f, 7.0f});
    ASSERT_FALSE(long_query.has_value());
    EXPECT_EQ(long_query.error(), IndexError::DimensionMismatchError);
    EXPECT_EQ((*prepared)[0], 1.0f);

    const auto next = context->prepare_query(std::array{4.0f, 5.0f, 6.0f});
    ASSERT_TRUE(next.has_value());
    EXPECT_EQ(*next, *prepared);
    EXPECT_EQ((*next)[0], 4.0f);
    EXPECT_EQ((*next)[1], 5.0f);
    EXPECT_EQ((*next)[2], 6.0f);
    for (std::size_t i = context->dim(); i < context->padded_dim(); ++i)
        EXPECT_EQ((*next)[i], 0.0f);
}

TEST(SearchContextTest, RejectsQueriesAfterMove)
{
    auto source = SearchContext::create(1);
    ASSERT_TRUE(source.has_value());

    SearchContext context{std::move(*source)};
    const auto moved_from = source->prepare_query(std::array{1.0f});
    ASSERT_FALSE(moved_from.has_value());
    EXPECT_EQ(moved_from.error(), IndexError::InvalidStateError);
    EXPECT_TRUE(context.prepare_query(std::array{1.0f}).has_value());
}

} // namespace
} // namespace neohnsw
