#include <gtest/gtest.h>
#include <neohnsw/distance.hpp>
#include <neohnsw/types.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <random>

namespace neohnsw {
namespace {

TEST(L2SquaredScalarTest, SumsSquaredDifferences)
{
    const std::array a{-1.0f, 5.0f, -2.0f, 7.0f, 1.0f};
    const std::array b{2.0f, 1.0f, -2.0f, 6.0f, -1.0f};

    EXPECT_FLOAT_EQ(l2_squared_scalar(a.data(), b.data(), a.size()), 30.0f);
    EXPECT_FLOAT_EQ(L2Scalar::compute(b.data(), a.data(), a.size()), 30.0f);
    EXPECT_FLOAT_EQ(l2_squared_scalar(a.data(), a.data(), a.size()), 0.0f);
}

TEST(L2SquaredScalarTest, EmptyVectorsHaveZeroDistance)
{
    EXPECT_FLOAT_EQ(l2_squared_scalar(nullptr, nullptr, 0), 0.0f);
}

TEST(L2SquaredSimdTest, SelectsSupportedKernel)
{
#if defined(NEOHNSW_DISABLE_SIMD)
    EXPECT_EQ(L2Simd::kernel(), &l2_squared_scalar);
#elif defined(__aarch64__)
    EXPECT_NE(L2Simd::kernel(), &l2_squared_scalar);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    EXPECT_EQ(L2Simd::kernel() != &l2_squared_scalar, supported);
#else
    EXPECT_EQ(L2Simd::kernel(), &l2_squared_scalar);
#endif
}

TEST(L2SquaredSimdTest, IncludesEveryLaneAcrossBlocks)
{
    alignas(cacheLineBytes) std::array<float, 48> zeros{};
    alignas(cacheLineBytes) std::array<float, 48> row{};
    for (std::size_t i = 0; i < row.size(); ++i) {
        SCOPED_TRACE(i);
        row[i] = -3.0f;
        EXPECT_EQ(L2Simd::compute(row.data(), zeros.data(), row.size()), 9.0f);
        row[i] = 0.0f;
    }
}

TEST(L2SquaredSimdTest, BothKernelsMatchDoublePrecisionAcrossPaddedDimensions)
{
    std::mt19937 random{42};
    std::uniform_real_distribution<float> value{-1.0f, 1.0f};

    for (std::size_t dim = 1; dim <= 2048; ++dim) {
        SCOPED_TRACE(dim);
        const auto padded_dim = pad_dimension(dim);
        const auto a = make_aligned_floats(padded_dim);
        const auto b = make_aligned_floats(padded_dim);
        std::fill(a.get() + dim, a.get() + padded_dim, 0.0f);
        std::fill(b.get() + dim, b.get() + padded_dim, 0.0f);

        for (const float scale : {1e-10f, 1e-4f, 1.0f, 1e4f, 1e10f}) {
            SCOPED_TRACE(scale);
            double reference = 0.0;
            for (std::size_t i = 0; i < dim; ++i) {
                a[i] = scale * value(random);
                b[i] = scale * value(random);
                const double difference = static_cast<double>(a[i]) - b[i];
                reference += difference * difference;
            }

            const auto scalar = L2Scalar::compute(a.get(), b.get(), dim);
            const auto simd = L2Simd::compute(a.get(), b.get(), padded_dim);
            const double tolerance = 1e-5 * reference + std::numeric_limits<float>::min();
            EXPECT_NEAR(scalar, reference, tolerance);
            EXPECT_NEAR(simd, reference, tolerance);
            EXPECT_EQ(L2Simd::compute(b.get(), a.get(), padded_dim), simd);
            EXPECT_EQ(L2Simd::compute(a.get(), a.get(), padded_dim), 0.0f);
        }
    }
}

TEST(L2SquaredSimdTest, EmptyVectorsHaveZeroDistance)
{
    EXPECT_FLOAT_EQ(L2Simd::compute(nullptr, nullptr, 0), 0.0f);
}

} // namespace
} // namespace neohnsw
