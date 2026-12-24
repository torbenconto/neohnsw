#include <neohnsw/distance.hpp>

#include <limits>

namespace neohnsw {

auto l2_squared_scalar(const float* a, const float* b, std::size_t dim) noexcept -> float
{
    return detail::l2_sum<float>({a, dim}, b);
}

auto detail::l2_squared_precise(const float* a, const float* b, std::size_t dim) noexcept -> float
{
    const auto distance = l2_sum<double>({a, dim}, b);

    return distance > std::numeric_limits<float>::max()
        ? std::numeric_limits<float>::infinity()
        : static_cast<float>(distance);
}

namespace detail {
auto l2_squared_native(const float* a, const float* b, std::size_t padded_dim) noexcept -> float;
}

// Keep CPU detection separate from the code compiled with AVX2 and FMA.
auto L2Simd::kernel() noexcept -> decltype(&l2_squared_simd)
{
#if defined(NEOHNSW_DISABLE_SIMD)
    return l2_squared_scalar;
#elif defined(__x86_64__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")
        ? detail::l2_squared_native : l2_squared_scalar;
#else
    return detail::l2_squared_native;
#endif
}

auto l2_squared_simd(const float* a, const float* b, std::size_t padded_dim) noexcept -> float
{
    return L2Simd::kernel()(a, b, padded_dim);
}

} // namespace neohnsw
