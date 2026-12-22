#include <gtest/gtest.h>
#include <neohnsw/distance.hpp>

#include <array>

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

} // namespace
} // namespace neohnsw
