#include <gtest/gtest.h>
#include <neohnsw/brute_force.hpp>
#include <neohnsw/io.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdfloat>
#include <utility>

namespace neohnsw {
namespace {

TEST(VectorStore, KeepsAlignedRowsAcrossPagesAndMoves)
{
    auto store = VectorStore::create(3).value();
    constexpr std::array row{1.0f32, 2.0f32, 3.0f32};

    // Save a pointer before allocating the next page.
    store.append(row).value();
    const auto* first = store.get(0);
    for (std::size_t i = 1; i <= VectorStore::vectorsPerPage; ++i)
        store.append(row).value();

    // Both pages keep aligned rows with zero padding for SIMD.
    const auto* last = store.get(VectorStore::vectorsPerPage);
    EXPECT_EQ(first, store.get(0));

    for (const auto* data : {first, last}) {
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(data) % cacheLineBytes, 0u);
        EXPECT_TRUE(std::ranges::equal(row, std::span{data, row.size()}));
        for (std::float32_t padding : std::span{data, store.padded_dim()}.subspan(row.size()))
            EXPECT_EQ(padding, 0.0f32);
    }

    // Moving the store preserves the rows and leaves an empty, reusable source.
    auto moved = std::move(store);
    EXPECT_EQ(moved.get(0), first);
    EXPECT_EQ(store.size(), 0u);
    EXPECT_EQ(store.append(row).value(), 0u);
    EXPECT_EQ(store.at(1), std::unexpected(IndexError::InvalidIdError));
    EXPECT_EQ(store.append(std::array{1.0f32}), std::unexpected(IndexError::DimensionMismatchError));
}

TEST(VectorStore, NormalizesAcrossTheFloatRange)
{
    auto store = VectorStore::create(2, true).value();
    constexpr std::float32_t infinity = std::numeric_limits<std::float32_t>::infinity();
    constexpr std::float32_t nan = std::numeric_limits<std::float32_t>::quiet_NaN();

    // Normalization requires a positive, finite norm.
    for (std::float32_t value : {0.0f32, infinity, nan})
        EXPECT_EQ(store.append(std::array{value, 0.0f32}), std::unexpected(IndexError::InvalidVectorError));

    // The rejected rows leave slot 0 free. This vector has norm 5.
    EXPECT_EQ(store.append(std::array{3.0f32, -4.0f32}).value(), 0u);
    EXPECT_FLOAT_EQ(store.get(0)[0], 0.6f32);
    EXPECT_FLOAT_EQ(store.get(0)[1], -0.8f32);

    // Equal coordinates normalize to the same unit vector at either extreme.
    constexpr auto smallest = std::numeric_limits<std::float32_t>::min();
    constexpr auto largest = std::numeric_limits<std::float32_t>::max();
    for (auto value : {smallest, largest}) {
        const auto id = store.append(std::array{value, value}).value();
        EXPECT_FLOAT_EQ(store.get(id)[0], std::sqrt(0.5f32));
        EXPECT_FLOAT_EQ(store.get(id)[1], std::sqrt(0.5f32));
        EXPECT_EQ(store.get(id)[2], 0.0f32);
    }
}

TEST(SearchContext, ChecksDimensionsAndReusesPadding)
{
    // Reject dimensions and sizes that would overflow before allocating.
    constexpr auto overflow = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW(pad_dimension(overflow), std::bad_array_new_length);
    EXPECT_THROW(make_aligned_floats(maxFloatCount + 1), std::bad_array_new_length);

    for (auto dim : {std::size_t{0}, overflow}) {
        EXPECT_EQ(VectorStore::create(dim), std::unexpected(IndexError::InvalidDimensionError));
        EXPECT_EQ(SearchContext::create(dim), std::unexpected(IndexError::InvalidDimensionError));
    }

    auto ctx = SearchContext::create(3).value();
    const auto* buffer = ctx.prepare_query(std::array{1.0f32, 2.0f32, 3.0f32}).value();
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(buffer) % cacheLineBytes, 0u);
    EXPECT_EQ(ctx.prepare_query(std::array{1.0f32}), std::unexpected(IndexError::DimensionMismatchError));

    // The new context takes ownership of the buffer and reuses its padding.
    constexpr std::array next{4.0f32, 5.0f32, 6.0f32};
    auto moved = std::move(ctx);

    EXPECT_EQ(ctx.prepare_query(next), std::unexpected(IndexError::InvalidStateError));
    EXPECT_EQ(moved.prepare_query(next).value(), buffer);
    EXPECT_TRUE(std::ranges::equal(next, std::span{buffer, next.size()}));
    for (std::float32_t padding : std::span{buffer, moved.padded_dim()}.subspan(next.size()))
        EXPECT_EQ(padding, 0.0f32);
}

TEST(Distance, UsesTheAvailableKernel)
{
    // The build configuration and CPU features determine the active kernel.
#if defined(NEOHNSW_DISABLE_SIMD)
    EXPECT_EQ(L2Simd::kernel(), &l2_squared_scalar);
#elif defined(__x86_64__)
    const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    EXPECT_EQ(L2Simd::kernel() != &l2_squared_scalar, supported);
#else
    EXPECT_NE(L2Simd::kernel(), &l2_squared_scalar);
#endif

    // An empty distance calculation can use null pointers.
    EXPECT_EQ(L2Scalar::compute(nullptr, nullptr, 0), 0.0f32);
    EXPECT_EQ(L2Simd::compute(nullptr, nullptr, 0), 0.0f32);
}

TEST(Distance, MatchesDoubleAcrossPaddedDimensions)
{
    std::mt19937 random{42};
    std::uniform_real_distribution<double> coordinate{-1.0, 1.0};

    // Include dimensions around a 16-float SIMD block and vary the input scale.
    for (std::size_t dim : {1u, 15u, 16u, 17u, 37u, 128u, 768u, 2047u}) {
        const auto padded = pad_dimension(dim);
        auto a = make_aligned_floats(padded);
        auto b = make_aligned_floats(padded);

        for (std::float32_t scale : {1e-10f32, 1.0f32, 1e10f32}) {
            SCOPED_TRACE(dim);
            SCOPED_TRACE(scale);

            // Compute the reference over the original coordinates in double precision.
            double distance = 0.0;
            for (std::size_t i = 0; i < dim; ++i) {
                a[i] = scale * static_cast<std::float32_t>(coordinate(random));
                b[i] = scale * static_cast<std::float32_t>(coordinate(random));
                const double difference = static_cast<double>(a[i]) - b[i];
                distance += difference * difference;
            }

            std::fill(a.get() + dim, a.get() + padded, 0.0f32);
            std::fill(b.get() + dim, b.get() + padded, 0.0f32);

            EXPECT_NEAR(L2Scalar::compute(a.get(), b.get(), dim), distance, 1e-5 * distance);
            EXPECT_NEAR(L2Simd::compute(a.get(), b.get(), padded), distance, 1e-5 * distance);
        }
    }
}

template <typename Metric>
class ExactSearch : public ::testing::Test {};
using Metrics = ::testing::Types<L2Scalar, L2Simd>;
TYPED_TEST_SUITE(ExactSearch, Metrics);

TYPED_TEST(ExactSearch, MatchesFullSortAcrossPages)
{
    constexpr std::size_t dim = 37;
    constexpr auto page = VectorStore::vectorsPerPage;
    constexpr ExternalId first_id = ExternalId{1} << 40;

    auto index = BruteForceIndex<TypeParam>::create(dim).value();
    auto ctx = SearchContext::create(dim).value();

    std::mt19937 random{72};
    std::uniform_int_distribution coordinate{-8, 8};

    // Use three pages and assign external IDs in descending order.
    std::vector<std::array<std::float32_t, dim>> rows(2 * page + 1);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        std::ranges::generate(rows[i], [&] { return static_cast<std::float32_t>(coordinate(random)); });
        index.add(first_id - i, rows[i]).value();
    }

    // Fully sort distances for a query on each page to check the top-k heap.
    for (const auto& query : {rows[0], rows[page], rows.back()}) {
        std::vector<std::pair<std::float32_t, std::size_t>> expected;
        for (std::size_t i = 0; i < rows.size(); ++i)
            expected.emplace_back(l2_squared_scalar(query.data(), rows[i].data(), dim), i);
        std::ranges::sort(expected);

        const auto found = index.search(query, 10, ctx).value();
        ASSERT_EQ(found.size(), 10u);

        for (std::size_t i = 0; i < found.size(); ++i) {
            EXPECT_EQ(found[i].id, first_id - expected[i].second);
            EXPECT_EQ(found[i].distance, expected[i].first);
        }
    }
}

TYPED_TEST(ExactSearch, RescoresNearTiesAndKeepsRoundedUpContenders)
{
    // Insert the farther row first so the closer row must displace it.
    const auto check = []<std::size_t Dim>(const std::array<std::float32_t, Dim>& first,
                                         const std::array<std::float32_t, Dim>& second, std::float32_t distance) {
        auto index = BruteForceIndex<TypeParam>::create(Dim).value();
        auto ctx = SearchContext::create(Dim).value();

        index.add(0, first).value();
        index.add(1, second).value();

        const auto found = index.search(std::array<std::float32_t, Dim>{}, 1, ctx).value();
        ASSERT_EQ(found.size(), 1u);
        EXPECT_EQ(found.front().id, 1u);
        EXPECT_EQ(found.front().distance, distance);
    };

    // Two tiny squared terms make the first distance one float step above 1.
    std::array<std::float32_t, 16> farther{}, closer{};
    farther[12] = closer[12] = 1.0f32;
    farther[0] = farther[8] = 0x1p-12f32;
    check(farther, closer, 1.0f32);

    // Repeated rounding can overestimate the closer row's distance in float.
    // The pruning cutoff must leave it in contention for a precise score.
    std::array<std::float32_t, 25> first{}, second;
    first[0] = 1.0f32 + 0x1p-20f32;
    second.fill(0x1.000002p-12f32);
    second[0] = 1.0f32;
    check(first, second, 1.0f32 + 12.0f32 * std::numeric_limits<std::float32_t>::epsilon());
}

TEST(ExactSearch, OrdersTiesByInsertionAndRanksNanLast)
{
    auto index = BruteForceIndex<L2Simd>::create(1).value();
    auto ctx = SearchContext::create(1).value();
    constexpr std::array query{0.0f32};

    EXPECT_TRUE(index.search(query, 1, ctx).value().empty());

    // Insert the NaN row first and give the tied rows descending IDs.
    index.add(42, std::array{std::numeric_limits<std::float32_t>::quiet_NaN()}).value();
    index.add(22, std::array{2.0f32}).value();
    index.add(11, std::array{-2.0f32}).value();

    // A request larger than the index returns every row. NaN ranks as infinity.
    const auto found = index.search(query, std::numeric_limits<std::size_t>::max(), ctx).value();
    ASSERT_EQ(found.size(), 3u);
    EXPECT_EQ(found[0].id, 22u);
    EXPECT_EQ(found[1].id, 11u);
    EXPECT_EQ(found[2].id, 42u);
    EXPECT_EQ(found[2].distance, std::numeric_limits<std::float32_t>::infinity());

    // A zero-result search also clears the heap left by the previous query.
    EXPECT_TRUE(index.search(query, 0, ctx).value().empty());
    EXPECT_TRUE(ctx.top_k_heap.empty());

    auto wrong_ctx = SearchContext::create(2).value();
    EXPECT_EQ(index.search(query, 1, wrong_ctx), std::unexpected(IndexError::DimensionMismatchError));
}

struct L1 {
    static auto compute(const std::float32_t* a, const std::float32_t* b, std::size_t dim) noexcept -> std::float32_t
    {
        std::float32_t distance = 0.0f32;
        for (std::size_t i = 0; i < dim; ++i)
            distance += std::abs(a[i] - b[i]);
        return distance;
    }
};

TEST(ExactSearch, UsesCustomMetric)
{
    auto index = BruteForceIndex<L1>::create(2).value();
    auto ctx = SearchContext::create(2).value();

    // L1 favors {3, 0} while squared L2 favors {2, 2}.
    index.add(1, std::array{2.0f32, 2.0f32}).value();
    index.add(2, std::array{3.0f32, 0.0f32}).value();

    const auto found = index.search(std::array{0.0f32, 0.0f32}, 1, ctx).value();
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found.front().id, 2u);
    EXPECT_EQ(found.front().distance, 3.0f32);
}

TEST(Xvecs, ReadsBothTypesAndRejectsMalformedRows)
{
    struct TempFile {
        std::filesystem::path path = std::filesystem::temp_directory_path() /
            ("neohnsw-xvecs-" + std::to_string(std::random_device{}()));
        ~TempFile() { std::filesystem::remove(path); }
    } file;

    const auto path = file.path.string();
    const auto write = [&](auto bytes) {
        std::ofstream out(file.path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size_bytes()));
        EXPECT_TRUE(out.good());
    };

    EXPECT_EQ(load_xvecs<std::float32_t>(path), std::unexpected(IOError::FileOpenError));

    // Each row starts with a dimension header. Of the truncated prefixes,
    // only the one that ends at the first row boundary is a valid file.
    constexpr std::array<std::int32_t, 6> rows{2, 10, 20, 2, 30, 40};
    const auto bytes = std::as_bytes(std::span{rows});
    for (std::size_t size = 0; size < bytes.size(); ++size) {
        if (size == bytes.size() / 2)
            continue;
        write(bytes.first(size));
        EXPECT_EQ(load_xvecs<std::int32_t>(path), std::unexpected(IOError::MalformedFileError));
    }

    // A row limit loads the first record from a complete file.
    write(bytes);
    const auto ints = load_xvecs<std::int32_t>(path, 1).value();
    EXPECT_EQ(ints.dim, 2u);
    EXPECT_EQ(ints.count, 1u);
    EXPECT_EQ(ints.data, (std::vector<std::int32_t>{10, 20}));

    // Store the integer dimension header as raw bits ahead of the float payload.
    constexpr std::array floats{std::bit_cast<std::float32_t>(std::int32_t{2}), 1.0f32, -3.0f32};
    write(std::as_bytes(std::span{floats}));
    EXPECT_EQ(load_xvecs<std::float32_t>(path).value().data, (std::vector<std::float32_t>{1.0f32, -3.0f32}));

    // Change the second header while leaving the file size intact.
    constexpr std::array<std::int32_t, 6> wrong_dim{2, 10, 20, 1, 30, 40};
    write(std::as_bytes(std::span{wrong_dim}));
    EXPECT_EQ(load_xvecs<std::int32_t>(path), std::unexpected(IOError::MalformedFileError));
}

} // namespace
} // namespace neohnsw
