#include <gtest/gtest.h>
#include <neohnsw/brute_force.hpp>
#include <neohnsw/mutable_hnsw.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <limits>
#include <random>
#include <stdfloat>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace neohnsw {
namespace {

TEST(Hnsw, ValidatesRequestsAndOrdersTiesByInsertion)
{
    // A graph needs a positive dimension, m >= 2, and ef_construction >= m.
    EXPECT_EQ(HnswIndex::create(0), std::unexpected(IndexError::InvalidDimensionError));
    EXPECT_EQ(HnswIndex::create(2, {.m = 1}), std::unexpected(IndexError::InvalidOptionsError));
    EXPECT_EQ(HnswIndex::create(2, {.m = 8, .ef_construction = 7}),
              std::unexpected(IndexError::InvalidOptionsError));

    auto index = HnswIndex::create(2).value();
    auto ctx = HnswSearchContext::create(2).value();
    auto wrong_ctx = HnswSearchContext::create(3).value();

    constexpr std::array zero{0.0f32, 0.0f32};
    constexpr std::array invalid{0.0f32, std::numeric_limits<std::float32_t>::quiet_NaN()};

    // The zero vector is a valid query. There are no rows to match yet.
    EXPECT_TRUE(index.search(zero, 1, ctx).value().empty());

    // Inserts require the index dimension and finite coordinates.
    EXPECT_EQ(index.insert(1, std::array{0.0f32}), std::unexpected(IndexError::DimensionMismatchError));
    EXPECT_EQ(index.insert(1, invalid), std::unexpected(IndexError::InvalidVectorError));

    // Search also checks the scratch context and requires a positive search width.
    EXPECT_EQ(index.search(zero, 1, wrong_ctx), std::unexpected(IndexError::DimensionMismatchError));
    EXPECT_EQ(index.search(zero, 1, ctx, {.ef_search = 0}), std::unexpected(IndexError::InvalidOptionsError));
    EXPECT_EQ(index.search(invalid, 1, ctx), std::unexpected(IndexError::InvalidVectorError));

    // The largest external ID is valid and follows the usual uniqueness rule.
    constexpr auto wide_id = std::numeric_limits<ExternalId>::max();
    index.insert(wide_id, std::array{1.0f32, 0.0f32}).value();
    EXPECT_EQ(index.insert(wide_id, zero), std::unexpected(IndexError::DuplicateIdError));

    index.insert(22, std::array{-1.0f32, 0.0f32}).value();
    index.insert(11, zero).value();

    // Check k = 0 with a populated index.
    EXPECT_TRUE(index.search(zero, 0, ctx).value().empty());

    // Even with ef_search = 1, k=5 returns all three rows.
    const auto found = index.search(zero, 5, ctx, {.ef_search = 1}).value();
    ASSERT_EQ(found.size(), 3u);

    // The exact match comes first. The two unit-distance rows tie and follow insertion order.
    EXPECT_EQ(found[0].id, 11u);
    EXPECT_EQ(found[1].id, wide_id);
    EXPECT_EQ(found[2].id, 22u);

    // The moved-from context fails before query validation. The new owner
    // can prepare the same query and reach the NaN check.
    auto moved_ctx = std::move(ctx);
    EXPECT_EQ(index.search(invalid, 1, ctx), std::unexpected(IndexError::InvalidStateError));
    EXPECT_EQ(index.search(invalid, 1, moved_ctx), std::unexpected(IndexError::InvalidVectorError));
}

TEST(Hnsw, MaintainsRecallAcrossPages)
{
    constexpr std::size_t dim = 19;
    constexpr std::size_t k = 10;
    constexpr std::size_t queries = 32;

    auto index = HnswIndex::create(dim, {.m = 12, .ef_construction = 96}).value();
    auto exact = BruteForceIndex<L2Scalar>::create(dim).value();
    auto ctx = HnswSearchContext::create(dim).value();
    auto exact_ctx = SearchContext::create(dim).value();

    std::mt19937 random{42};
    std::uniform_real_distribution<double> coordinate{-1.0, 1.0};
    std::array<std::float32_t, dim> row;
    const auto generate = [&] {
        std::ranges::generate(row, [&] { return static_cast<std::float32_t>(coordinate(random)); });
    };

    // Fill one storage page and spill into the next. Both indexes get the same rows.
    for (std::size_t i = 0; i < VectorStore::vectorsPerPage + 64; ++i) {
        generate();
        index.insert(i, row).value();
        exact.add(i, row).value();
    }

    // Count how many of the exact top ten appear in the HNSW results.
    std::size_t hits = 0;
    for (std::size_t i = 0; i < queries; ++i) {
        generate();

        const auto found = index.search(row, k, ctx).value();
        ASSERT_EQ(found.size(), k);
        EXPECT_TRUE(std::ranges::is_sorted(found, {}, &SearchResult::distance));

        const auto truth = exact.search(row, k, exact_ctx).value();
        for (const auto& neighbor : truth)
            hits += std::ranges::find(found, neighbor.id, &SearchResult::id) != found.end();
    }

    EXPECT_GE(hits, queries * k * 95 / 100);
}

TEST(MutableHnsw, ReusesSlotsUnderChurn)
{
    auto index = MutableHnswIndex::create(5, {.graph = {.m = 4, .ef_construction = 32}}).value();
    auto ctx = HnswSearchContext::create(5).value();

    std::mt19937 random{42};
    std::uniform_int_distribution<ExternalId> choose_id(0, 127);
    std::uniform_real_distribution<double> coordinate{-1.0, 1.0};

    // The map records which rows should be live after each operation.
    std::unordered_map<ExternalId, std::vector<std::float32_t>> live;

    for (int i = 0; i < 1024; ++i) {
        const auto id = choose_id(random);

        if (i % 3 == 0) {
            EXPECT_EQ(index.erase(id), live.erase(id) != 0);
        } else {
            std::vector<std::float32_t> row(5);
            std::ranges::generate(row, [&] { return static_cast<std::float32_t>(coordinate(random)); });
            index.upsert(id, row).value();
            live.insert_or_assign(id, std::move(row));
        }

        // At most 128 IDs can be live, so deleted slots must be reused.
        ASSERT_TRUE(index.check_invariants());
        ASSERT_EQ(index.size(), live.size());
        ASSERT_LE(index.slot_count(), 128u);

        if (i % 16 == 0) {
            for (const auto& [live_id, row] : live)
                EXPECT_EQ(index.get(live_id), row);

            const auto found = index.search(std::array<std::float32_t, 5>{}, 10, ctx).value();
            for (const auto& hit : found)
                EXPECT_TRUE(live.contains(hit.id));
        }
    }

    // Empty the graph and insert again using one of the existing slots.
    const auto slots = index.slot_count();
    for (const auto& [id, row] : live) {
        ASSERT_TRUE(index.erase(id));
        EXPECT_EQ(index.get(id), std::unexpected(IndexError::InvalidIdError));
    }

    EXPECT_TRUE(index.search(std::array<std::float32_t, 5>{}, 10, ctx).value().empty());
    EXPECT_TRUE(index.check_invariants());

    index.insert(200, std::array<std::float32_t, 5>{}).value();
    EXPECT_EQ(index.slot_count(), slots);
    EXPECT_TRUE(index.check_invariants());
}

TEST(MutableHnsw, CachesNearbyEditsAndRelinksLargerMoves)
{
    auto index = MutableHnswIndex::create(2, {.graph = {}, .cache_row_intervals = true}).value();
    auto ctx = HnswSearchContext::create(2).value();

    EXPECT_EQ(index.upsert(0, std::array{-5.0f32, -2.0f32}), UpsertResult::Inserted);
    index.insert(1, std::array{1.0f32, 0.0f32}).value();
    index.insert(2, std::array{0.0f32, 1.0f32}).value();
    index.insert(3, std::array{0.0f32, 0.0f32}).value();

    // Repeated small edits keep the links and eventually reuse a cached interval.
    for (int i = 1; i <= 4; ++i) {
        const auto step = static_cast<std::float32_t>(i) * 0.001f32;
        EXPECT_EQ(index.upsert(3, std::array{step, step}), UpsertResult::RowOnly);
    }
    EXPECT_EQ(index.cached_row_updates(), 1u);
    EXPECT_EQ(index.upsert(3, std::array{0.004f32, 0.004f32}), UpsertResult::Unchanged);

    // Editing a neighbor invalidates the interval for ID 3.
    index.upsert(1, std::array{1.001f32, 0.001f32}).value();
    index.upsert(3, std::array{0.005f32, 0.005f32}).value();
    EXPECT_EQ(index.cached_row_updates(), 1u);

    // Enough motion across successive edits eventually forces a relink.
    bool relinked = false;
    for (int i = 1; i <= 10; ++i) {
        const auto step = static_cast<std::float32_t>(i) * 0.01f32;
        relinked |= index.upsert(3, std::array{step, step}).value() == UpsertResult::Relinked;
    }
    EXPECT_TRUE(relinked);

    // Search finds the row at its new position after a large move.
    constexpr std::array moved{100.0f32, -90.0f32};
    EXPECT_EQ(index.upsert(3, moved), UpsertResult::Relinked);
    EXPECT_EQ(index.get(3), (std::vector<std::float32_t>{100.0f32, -90.0f32}));
    const auto found = index.search(moved, 1, ctx).value();
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found.front().id, 3u);
    EXPECT_EQ(found.front().distance, 0.0f32);

    EXPECT_EQ(index.slot_count(), 4u);
    EXPECT_TRUE(index.check_invariants());
}

TEST(MutableHnsw, InvalidWritesLeaveTheIndexIntact)
{
    auto index = MutableHnswIndex::create(2, {.graph = {}, .row_only_upserts = false}).value();
    constexpr std::array zero{0.0f32, 0.0f32};

    index.insert(1, zero).value();
    index.insert(2, std::array{1.0f32, 2.0f32}).value();

    // Try writes with conflicting IDs, a missing source, and a non-finite row.
    EXPECT_EQ(index.insert(1, zero), std::unexpected(IndexError::DuplicateIdError));
    EXPECT_EQ(index.replace(1, 2, zero), std::unexpected(IndexError::DuplicateIdError));
    EXPECT_EQ(index.replace(3, 4, zero), std::unexpected(IndexError::InvalidIdError));
    EXPECT_EQ(index.upsert(1, std::array{std::numeric_limits<std::float32_t>::infinity(), 0.0f32}),
              std::unexpected(IndexError::InvalidVectorError));

    // The original row is still available and can still be updated.
    EXPECT_EQ(index.get(1), (std::vector<std::float32_t>{0.0f32, 0.0f32}));
    EXPECT_EQ(index.upsert(1, std::array{0.01f32, 0.0f32}), UpsertResult::Relinked);
    EXPECT_TRUE(index.check_invariants());
}

TEST(MutableHnsw, ReadersSeeWholeUpdatesAndReplacements)
{
    // Exercise both an edit that keeps the ID and a replacement that changes it.
    for (bool replace : {false, true}) {
        SCOPED_TRACE(replace);
        auto index = MutableHnswIndex::create(2).value();
        constexpr std::array left{-1.0f32, -1.0f32};
        constexpr std::array right{1.0f32, 1.0f32};

        // The row that changes is always nearest to the query.
        index.insert(1, left).value();
        for (ExternalId id = 100; id < 108; ++id)
            index.insert(id, std::array{static_cast<std::float32_t>(id), 0.0f32}).value();

        std::barrier start(3);
        const auto read = [&] {
            auto ctx = HnswSearchContext::create(2).value();
            start.arrive_and_wait();

            for (int i = 0; i < 512; ++i) {
                const auto found = index.search(left, 9, ctx);
                ASSERT_TRUE(found);
                ASSERT_EQ(found->size(), 9u);

                // The ID and distance must come from the same committed row.
                const auto [id, distance] = found->front();
                ASSERT_TRUE((id == 1 && distance == 0.0f32) ||
                            (id == (replace ? 2u : 1u) && distance == 8.0f32));

                for (std::size_t rank = 1; rank < found->size(); ++rank)
                    ASSERT_EQ((*found)[rank].id, 99 + rank);
            }
        };
        std::jthread first(read);
        std::jthread second(read);
        start.arrive_and_wait();

        for (int i = 0; i < 256; ++i) {
            const bool to_right = i % 2 == 0;
            const auto& row = to_right ? right : left;
            if (replace)
                ASSERT_TRUE(index.replace(to_right ? 1 : 2, to_right ? 2 : 1, row));
            else
                ASSERT_TRUE(index.upsert(1, row));
        }

        first.join();
        second.join();

        EXPECT_EQ(index.slot_count(), 9u);
        EXPECT_TRUE(index.check_invariants());
    }
}

TEST(MutableHnsw, SerializesWriters)
{
    auto index = MutableHnswIndex::create(2, {.graph = {.m = 4, .ef_construction = 32}}).value();
    std::barrier start(2);

    // The writers start together and work on disjoint ID ranges.
    const auto write = [&](ExternalId base) {
        start.arrive_and_wait();

        for (auto id = base; id < base + 64; ++id) {
            const auto value = static_cast<std::float32_t>(id);
            ASSERT_TRUE(index.insert(id, std::array{value, 1.0f32}));
            ASSERT_TRUE(index.replace(id, id + 128, std::array{value, 2.0f32}));
        }
    };

    std::jthread first(write, 0);
    std::jthread second(write, 64);
    first.join();
    second.join();

    EXPECT_EQ(index.size(), 128u);
    EXPECT_EQ(index.slot_count(), 128u);
    EXPECT_TRUE(index.check_invariants());

    // The old IDs are gone and the new IDs hold the replacement rows.
    for (ExternalId id = 0; id < 128; ++id) {
        EXPECT_EQ(index.get(id), std::unexpected(IndexError::InvalidIdError));
        EXPECT_EQ(index.get(id + 128), (std::vector<std::float32_t>{static_cast<std::float32_t>(id), 2.0f32}));
    }
}

} // namespace
} // namespace neohnsw
