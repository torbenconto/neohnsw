#include <gtest/gtest.h>
#include <neohnsw/mutable_hnsw.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <limits>
#include <random>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace neohnsw {
namespace {

TEST(MutableHnswTest, ErasesAllReferencesAndReusesSlots)
{
    auto index = MutableHnswIndex::create(3, {.graph = {.m = 4, .ef_construction = 32}});
    auto context = HnswSearchContext::create(3);
    ASSERT_TRUE(index);
    ASSERT_TRUE(context);
    const std::array zero{0.0f, 0.0f, 0.0f};
    EXPECT_FALSE(index->erase(42));
    EXPECT_EQ(index->get(42), std::unexpected(IndexError::InvalidIdError));
    ASSERT_TRUE(index->search(zero, 1, *context)->empty());
    for (ExternalId id = 0; id < 64; ++id)
        ASSERT_TRUE(index->insert(id, std::array{static_cast<float>(id), 0.0f, 0.0f}));
    ASSERT_TRUE(index->check_invariants());

    for (ExternalId id = 0; id < 64; ++id) {
        ASSERT_TRUE(index->erase(id));
        EXPECT_EQ(index->size(), 63u - id);
        EXPECT_EQ(index->get(id), std::unexpected(IndexError::InvalidIdError));
        ASSERT_TRUE(index->check_invariants());
        const auto found = index->search(zero, 12, *context);
        ASSERT_TRUE(found);
        for (const auto& candidate : *found)
            EXPECT_GT(candidate.id, id);
    }

    const auto wide = std::numeric_limits<ExternalId>::max();
    ASSERT_TRUE(index->insert(wide, zero));
    EXPECT_EQ(index->slot_count(), 64u);
    EXPECT_EQ(index->size(), 1u);
    ASSERT_TRUE(index->check_invariants());
    const auto result = index->search(zero, 1, *context);
    ASSERT_TRUE(result && result->size() == 1);
    EXPECT_EQ(result->front().id, wide);
    EXPECT_FLOAT_EQ(result->front().distance, 0.0f);
}

TEST(MutableHnswTest, RelinksLargeMovesAndPublishesSmallMoves)
{
    auto index = MutableHnswIndex::create(2);
    auto context = HnswSearchContext::create(2);
    ASSERT_TRUE(index && context);
    ASSERT_EQ(index->upsert(0, std::array{-5.0f, -2.0f}), UpsertResult::Inserted);
    ASSERT_TRUE(index->insert(1, std::array{1.0f, 0.0f}));
    ASSERT_TRUE(index->insert(2, std::array{0.0f, 1.0f}));
    ASSERT_TRUE(index->insert(3, std::array{0.0f, 0.0f}));
    const std::array small{0.01f, 0.01f};
    ASSERT_EQ(index->upsert(3, small), UpsertResult::RowOnly);
    EXPECT_EQ(index->upsert(3, small), UpsertResult::Unchanged);
    EXPECT_EQ(index->get(3), (std::vector<float>{0.01f, 0.01f}));
    ASSERT_TRUE(index->check_invariants());

    // Cumulative motion eventually forces a relink even when each step is small.
    bool relinked = false;
    for (int step = 2; step <= 10; ++step) {
        const auto offset = static_cast<float>(step) * 0.01f;
        const auto updated = index->upsert(3, std::array{offset, offset});
        ASSERT_TRUE(updated);
        relinked |= *updated == UpsertResult::Relinked;
    }
    EXPECT_TRUE(relinked);

    const std::array moved{100.0f, -90.0f};
    ASSERT_EQ(index->upsert(3, moved), UpsertResult::Relinked);
    EXPECT_EQ(index->size(), 4u);
    EXPECT_EQ(index->slot_count(), 4u);
    ASSERT_TRUE(index->check_invariants());
    const auto found = index->search(moved, 1, *context);
    ASSERT_TRUE(found && found->size() == 1);
    EXPECT_EQ(found->front().id, 3u);
    EXPECT_EQ(found->front().distance, 0.0f);
}

TEST(MutableHnswTest, RejectsInvalidWritesAndSupportsFullUpsertControl)
{
    auto index = MutableHnswIndex::create(2, {.graph = {}, .row_only_upserts = false});
    ASSERT_TRUE(index);
    const std::array valid{0.0f, 0.0f};
    const std::array invalid{std::numeric_limits<float>::infinity(), 0.0f};
    ASSERT_TRUE(index->insert(1, valid));
    EXPECT_EQ(index->insert(1, valid), std::unexpected(IndexError::DuplicateIdError));
    EXPECT_EQ(index->upsert(1, invalid), std::unexpected(IndexError::InvalidVectorError));
    EXPECT_EQ(index->upsert(1, std::span<const float>{}), std::unexpected(IndexError::DimensionMismatchError));
    EXPECT_EQ(index->get(1), (std::vector<float>{0.0f, 0.0f}));
    EXPECT_EQ(index->upsert(1, std::array{0.01f, 0.0f}), UpsertResult::Relinked);
    EXPECT_TRUE(index->check_invariants());
}

TEST(MutableHnswTest, ReusesIntervalsAndInvalidatesThemAfterANeighborMoves)
{
    auto index = MutableHnswIndex::create(2, {.graph = {}, .cache_row_intervals = true});
    ASSERT_TRUE(index);
    ASSERT_TRUE(index->insert(0, std::array{-5.0f, -2.0f}));
    ASSERT_TRUE(index->insert(1, std::array{1.0f, 0.0f}));
    ASSERT_TRUE(index->insert(2, std::array{0.0f, 1.0f}));
    ASSERT_TRUE(index->insert(3, std::array{0.0f, 0.0f}));
    for (int i = 1; i <= 4; ++i) {
        const auto step = static_cast<float>(i) * 0.001f;
        ASSERT_EQ(index->upsert(3, std::array{step, step}), UpsertResult::RowOnly);
    }
    ASSERT_EQ(index->cached_row_updates(), 1u);
    ASSERT_TRUE(index->upsert(1, std::array{1.001f, 0.001f}));
    ASSERT_TRUE(index->upsert(3, std::array{0.005f, 0.005f}));
    EXPECT_EQ(index->cached_row_updates(), 1u);
    EXPECT_TRUE(index->check_invariants());
}

TEST(MutableHnswTest, AtomicallyReplacesADocumentWithoutAllocatingARow)
{
    auto index = MutableHnswIndex::create(2);
    auto ctx = HnswSearchContext::create(2);
    ASSERT_TRUE(index && ctx);
    ASSERT_TRUE(index->insert(41, std::array{0.0f, 0.0f}));
    ASSERT_TRUE(index->insert(42, std::array{1.0f, 2.0f}));
    const std::array next{2.0f, 3.0f};
    EXPECT_EQ(index->replace(41, 42, next), std::unexpected(IndexError::DuplicateIdError));
    EXPECT_EQ(index->replace(43, 44, next), std::unexpected(IndexError::InvalidIdError));
    ASSERT_TRUE(index->replace(41, 44, next));
    EXPECT_EQ(index->get(41), std::unexpected(IndexError::InvalidIdError));
    EXPECT_EQ(index->get(44), (std::vector<float>{2.0f, 3.0f}));
    EXPECT_EQ(index->size(), 2u);
    EXPECT_EQ(index->slot_count(), 2u);
    const auto found = index->search(next, 1, *ctx);
    ASSERT_TRUE(found && found->size() == 1);
    EXPECT_EQ(found->front().id, 44u);
    EXPECT_TRUE(index->check_invariants());
}

TEST(MutableHnswTest, ReadersObserveAWholeCommittedVector)
{
    auto index = MutableHnswIndex::create(2);
    ASSERT_TRUE(index);
    constexpr std::array left{-1.0f, -1.0f};
    constexpr std::array right{1.0f, 1.0f};
    ASSERT_TRUE(index->insert(99, left));

    std::barrier start(3);
    std::atomic<bool> bad = false;
    const auto read = [&] {
        auto ctx = HnswSearchContext::create(2).value();
        start.arrive_and_wait();
        for (int i = 0; i < 512; ++i) {
            const auto result = index->search(left, 1, ctx);
            if (!result || result->size() != 1 || result->front().id != 99 ||
                (result->front().distance != 0.0f && result->front().distance != 8.0f)) {
                bad = true;
                break;
            }
        }
    };
    std::jthread first(read);
    std::jthread second(read);
    start.arrive_and_wait();
    for (int i = 0; i < 256; ++i) {
        if (!index->upsert(99, i % 2 == 0 ? right : left)) {
            bad = true;
            break;
        }
    }
    first.join();
    second.join();
    EXPECT_FALSE(bad);
    EXPECT_TRUE(index->check_invariants());
}

TEST(MutableHnswTest, ReadersSeeAtomicDocumentReplacement)
{
    auto index = MutableHnswIndex::create(2);
    ASSERT_TRUE(index);
    constexpr std::array left{-1.0f, -1.0f};
    constexpr std::array right{1.0f, 1.0f};
    ASSERT_TRUE(index->insert(1, left));
    for (ExternalId id = 100; id < 108; ++id)
        ASSERT_TRUE(index->insert(id, std::array{static_cast<float>(id), 0.0f}));
    std::barrier start(2);
    std::atomic<bool> bad = false;
    std::jthread reader([&] {
        auto ctx = HnswSearchContext::create(2).value();
        start.arrive_and_wait();
        for (int i = 0; i < 1'024; ++i) {
            const auto result = index->search(left, 9, ctx);
            if (!result || result->size() != 9) {
                bad = true;
                break;
            }
            const auto [id, distance] = result->front();
            if (!((id == 1 && distance == 0.0f) || (id == 2 && distance == 8.0f))) {
                bad = true;
                break;
            }
            for (std::size_t rank = 1; rank < result->size(); ++rank) {
                if ((*result)[rank].id != 99 + rank) {
                    bad = true;
                    break;
                }
            }
        }
    });
    start.arrive_and_wait();
    for (int i = 0; i < 256; ++i) {
        const bool even = i % 2 == 0;
        if (!index->replace(even ? 1 : 2, even ? 2 : 1, even ? right : left)) {
            bad = true;
            break;
        }
    }
    reader.join();
    EXPECT_FALSE(bad);
    EXPECT_TRUE(index->check_invariants());
}

TEST(MutableHnswTest, MixedChurnMaintainsTheLiveSetAndBothEdgeDirections)
{
    auto index = MutableHnswIndex::create(5, {.graph = {.m = 4, .ef_construction = 32}});
    auto ctx = HnswSearchContext::create(5);
    ASSERT_TRUE(index && ctx);
    std::mt19937 random{42};
    std::uniform_int_distribution<ExternalId> choose_id(0, 127);
    std::uniform_real_distribution<float> coordinate(-1.0f, 1.0f);
    std::unordered_map<ExternalId, std::vector<float>> live;

    for (int i = 0; i < 1'024; ++i) {
        const auto id = choose_id(random);
        if (i % 3 == 0) {
            EXPECT_EQ(index->erase(id), live.erase(id) != 0);
        } else {
            std::vector<float> vector(5);
            std::ranges::generate(vector, [&] { return coordinate(random); });
            ASSERT_TRUE(index->upsert(id, vector));
            live.insert_or_assign(id, std::move(vector));
        }
        ASSERT_TRUE(index->check_invariants());
        ASSERT_EQ(index->size(), live.size());
        ASSERT_LE(index->slot_count(), 128u);
        if (i % 16 == 0) {
            for (const auto& [live_id, vector] : live)
                EXPECT_EQ(index->get(live_id), vector);
            const auto results = index->search(std::array<float, 5>{}, 10, *ctx);
            ASSERT_TRUE(results);
            for (const auto& result : *results)
                ASSERT_TRUE(live.contains(result.id));
        }
    }
}

TEST(MutableHnswTest, SerializesIndependentWriterPlans)
{
    auto index = MutableHnswIndex::create(3, {.graph = {.m = 4, .ef_construction = 32}});
    ASSERT_TRUE(index);
    std::barrier start(3);
    std::atomic<bool> bad = false;
    const auto writer = [&](ExternalId first) {
        start.arrive_and_wait();
        for (ExternalId i = first; i < first + 64; ++i) {
            const auto value = static_cast<float>(i);
            if (!index->insert(i, std::array{value, 1.0f, 0.0f}) ||
                !index->replace(i, i + 128, std::array{value, 2.0f, 0.0f})) {
                bad = true;
                return;
            }
        }
    };
    std::jthread first(writer, 0);
    std::jthread second(writer, 64);
    start.arrive_and_wait();
    first.join();
    second.join();
    ASSERT_FALSE(bad);
    EXPECT_TRUE(index->check_invariants());
    EXPECT_EQ(index->size(), 128u);
    EXPECT_EQ(index->slot_count(), 128u);
    for (ExternalId i = 0; i < 128; ++i) {
        EXPECT_EQ(index->get(i), std::unexpected(IndexError::InvalidIdError));
        EXPECT_EQ(index->get(i + 128), (std::vector<float>{static_cast<float>(i), 2.0f, 0.0f}));
    }
}

} // namespace
} // namespace neohnsw
