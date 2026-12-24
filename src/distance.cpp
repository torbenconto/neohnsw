#include <neohnsw/distance.hpp>

#include <limits>
#include <stdfloat>

namespace neohnsw {

auto l2_squared_scalar(const std::float32_t* a, const std::float32_t* b, std::size_t dim) noexcept -> std::float32_t
{
    return detail::l2_sum<std::float32_t>({a, dim}, b);
}

auto detail::l2_squared_precise(const std::float32_t* a, const std::float32_t* b, std::size_t dim) noexcept
    -> std::float32_t
{
    const auto distance = l2_sum<double>({a, dim}, b);

    return distance > std::numeric_limits<std::float32_t>::max()
        ? std::numeric_limits<std::float32_t>::infinity()
        : static_cast<std::float32_t>(distance);
}

namespace detail {
auto l2_squared_native(const std::float32_t* a, const std::float32_t* b, std::size_t padded_dim) noexcept
    -> std::float32_t;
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

auto l2_squared_simd(const std::float32_t* a, const std::float32_t* b, std::size_t padded_dim) noexcept
    -> std::float32_t
{
    return L2Simd::kernel()(a, b, padded_dim);
}

} // namespace neohnsw
