#include <neohnsw/distance.hpp>
#include <neohnsw/types.hpp>

#include <cassert>
#include <cstdint>
#include <experimental/simd>
#include <stdfloat>

namespace neohnsw::detail {

namespace simd = std::experimental;

auto l2_squared_native(const std::float32_t* a, const std::float32_t* b, std::size_t padded_dim) noexcept
    -> std::float32_t
{
    using Block = simd::fixed_size_simd<std::float32_t, simdFloatAlign>;
    static_assert(cacheLineBytes % simd::memory_alignment_v<Block> == 0);

    assert(padded_dim % Block::size() == 0);
    if (padded_dim == 0)
        return 0.0f32;

    assert(a != nullptr && reinterpret_cast<std::uintptr_t>(a) % cacheLineBytes == 0);
    assert(b != nullptr && reinterpret_cast<std::uintptr_t>(b) % cacheLineBytes == 0);

    Block sums{0.0f32};

    for (std::size_t i = 0; i < padded_dim; i += Block::size()) {
        const Block left(a + i, simd::vector_aligned);
        const Block right(b + i, simd::vector_aligned);
        const auto difference = left - right;
        sums = simd::fma(difference, difference, sums);
    }

    return simd::reduce(sums);
}

} // namespace neohnsw::detail
