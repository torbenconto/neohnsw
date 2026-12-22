#include <neohnsw/distance.hpp>

namespace neohnsw {

auto l2_squared_scalar(const float* a, const float* b, std::size_t dim) noexcept -> float
{
    float distance = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float difference = a[i] - b[i];
        distance += difference * difference;
    }
    return distance;
}

} // namespace neohnsw
