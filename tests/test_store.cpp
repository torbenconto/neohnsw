#include <gtest/gtest.h>
#include <neohnsw/store.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace neohnsw {
namespace {

TEST(VectorStoreTest, RejectsInvalidDimensions)
{
    const auto zero = VectorStore::create(0);
    ASSERT_FALSE(zero.has_value());
    EXPECT_EQ(zero.error(), IndexError::InvalidDimensionError);

    constexpr auto max_page_bytes = std::numeric_limits<std::size_t>::max() / VectorStore::vectorsPerPage;
    constexpr auto max_dim = max_page_bytes / cacheLineBytes * simdFloatAlign;
    EXPECT_TRUE(VectorStore::create(max_dim).has_value());

    const auto padded_overflow = VectorStore::create(max_dim + 1);
    ASSERT_FALSE(padded_overflow.has_value());
    EXPECT_EQ(padded_overflow.error(), IndexError::InvalidDimensionError);

    const auto rounding_overflow = VectorStore::create(std::numeric_limits<std::size_t>::max());
    ASSERT_FALSE(rounding_overflow.has_value());
    EXPECT_EQ(rounding_overflow.error(), IndexError::InvalidDimensionError);
}

TEST(VectorStoreTest, RejectsWrongVectorLengthsAndInvalidIds)
{
    auto store = VectorStore::create(2);
    ASSERT_TRUE(store.has_value());

    const auto short_vec = store->append(std::array{1.0f});
    ASSERT_FALSE(short_vec.has_value());
    EXPECT_EQ(short_vec.error(), IndexError::DimensionMismatchError);

    const auto long_vec = store->append(std::array{1.0f, 2.0f, 3.0f});
    ASSERT_FALSE(long_vec.has_value());
    EXPECT_EQ(long_vec.error(), IndexError::DimensionMismatchError);
    EXPECT_EQ(store->size(), 0u);

    const auto empty_lookup = store->get(0);
    ASSERT_FALSE(empty_lookup.has_value());
    EXPECT_EQ(empty_lookup.error(), IndexError::InvalidIdError);

    const auto id = store->append(std::array{1.0f, 2.0f});
    ASSERT_TRUE(id.has_value());
    EXPECT_EQ(*id, 0u);

    const auto unwritten_slot = store->get(1);
    ASSERT_FALSE(unwritten_slot.has_value());
    EXPECT_EQ(unwritten_slot.error(), IndexError::InvalidIdError);
}

TEST(VectorStoreTest, KeepsAlignedRowsReadableAcrossPageGrowth)
{
    auto store = VectorStore::create(3);
    ASSERT_TRUE(store.has_value());
    ASSERT_TRUE(store->append(std::array{1.0f, 2.0f, 3.0f}).has_value());

    const auto first = store->get(0);
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(*first) % cacheLineBytes, 0u);
    for (std::size_t i = store->dim(); i < store->padded_dim(); ++i)
        EXPECT_EQ((*first)[i], 0.0f);

    for (std::size_t i = 1; i <= VectorStore::vectorsPerPage; ++i)
    {
        const auto id = store->append(std::array{4.0f, 5.0f, 6.0f});
        ASSERT_TRUE(id.has_value());
        EXPECT_EQ(*id, i);
    }

    const auto first_after_growth = store->get(0);
    ASSERT_TRUE(first_after_growth.has_value());
    EXPECT_EQ(*first_after_growth, *first);
    EXPECT_EQ((*first_after_growth)[0], 1.0f);

    const auto next_page = store->get(static_cast<InternalId>(VectorStore::vectorsPerPage));
    ASSERT_TRUE(next_page.has_value());
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(*next_page) % cacheLineBytes, 0u);
    EXPECT_EQ((*next_page)[2], 6.0f);
}

TEST(VectorStoreTest, MoveLeavesSourceEmptyAndReusable)
{
    auto source = VectorStore::create(1);
    ASSERT_TRUE(source.has_value());
    ASSERT_TRUE(source->append(std::array{1.0f}).has_value());

    VectorStore store{std::move(*source)};
    EXPECT_EQ(store.size(), 1u);
    EXPECT_EQ(source->size(), 0u);
    EXPECT_FALSE(source->get(0).has_value());

    const auto reused_id = source->append(std::array{2.0f});
    ASSERT_TRUE(reused_id.has_value());
    EXPECT_EQ(*reused_id, 0u);

    store = std::move(*source);
    const auto row = store.get(0);
    ASSERT_TRUE(row.has_value());
    EXPECT_EQ((*row)[0], 2.0f);
    EXPECT_EQ(source->size(), 0u);
    EXPECT_FALSE(source->get(0).has_value());
}

} // namespace
} // namespace neohnsw
