#include <neohnsw/distance.hpp>

#include <limits>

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

auto detail::l2_squared_precise(const float* a, const float* b, std::size_t dim) noexcept -> float
{
    double distance = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double difference = static_cast<double>(a[i]) - b[i];
        distance += difference * difference;
    }
    return distance > std::numeric_limits<float>::max()
        ? std::numeric_limits<float>::infinity() : static_cast<float>(distance);
}

} // namespace neohnsw
