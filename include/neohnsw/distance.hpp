#pragma once

#include <concepts>
#include <cstddef>

namespace neohnsw {

// Precondition: a and b point to at least `dim` valid floats.
[[nodiscard]] auto l2_squared_scalar(
    const float* a, const float* b, std::size_t dim) noexcept -> float;

// Smaller distances rank closer.
template <typename M>
concept DistanceMetric = requires(const float* a, const float* b, std::size_t dim) {
    { M::compute(a, b, dim) } noexcept -> std::same_as<float>;
};

struct L2Scalar {
    static auto compute(const float* a, const float* b, std::size_t dim) noexcept -> float {
        return l2_squared_scalar(a, b, dim);
    }
};

static_assert(DistanceMetric<L2Scalar>);

} // namespace neohnsw
