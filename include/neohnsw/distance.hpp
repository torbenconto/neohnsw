#pragma once

#include <concepts>
#include <cstddef>
#include <span>
#include <stdfloat>

namespace neohnsw {

// Precondition: a and b point to at least `dim` valid floats.
[[nodiscard]] auto l2_squared_scalar(const std::float32_t* a, const std::float32_t* b, std::size_t dim) noexcept
    -> std::float32_t;

// Nonempty inputs must be 64-byte aligned and padded to a multiple of 16 floats.
[[nodiscard]] auto l2_squared_simd(
    const std::float32_t* a, const std::float32_t* b, std::size_t padded_dim) noexcept -> std::float32_t;

// Smaller distances rank closer.
template <typename M>
concept DistanceMetric = requires(const std::float32_t* a, const std::float32_t* b, std::size_t dim) {
    { M::compute(a, b, dim) } noexcept -> std::same_as<std::float32_t>;
};

struct L2Scalar {
    static auto compute(const std::float32_t* a, const std::float32_t* b, std::size_t dim) noexcept -> std::float32_t
    {
        return l2_squared_scalar(a, b, dim);
    }
};

struct L2Simd {
    // Resolve once per scan. The returned kernel has the same input requirements as compute().
    [[nodiscard]] static auto kernel() noexcept -> decltype(&l2_squared_simd);

    static auto compute(const std::float32_t* a, const std::float32_t* b, std::size_t padded_dim) noexcept
        -> std::float32_t
    {
        return l2_squared_simd(a, b, padded_dim);
    }
};

static_assert(DistanceMetric<L2Scalar>);
static_assert(DistanceMetric<L2Simd>);

namespace detail {

template <typename Sum>
auto l2_sum(std::span<const std::float32_t> a, const std::float32_t* b) noexcept -> Sum
{
    Sum distance{};
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto difference = static_cast<Sum>(a[i]) - b[i];
        distance += difference * difference;
    }
    return distance;
}

[[nodiscard]] auto l2_squared_precise(const std::float32_t* a, const std::float32_t* b, std::size_t dim) noexcept
    -> std::float32_t;

} // namespace detail

} // namespace neohnsw
