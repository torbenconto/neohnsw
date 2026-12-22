#include <neohnsw/distance.hpp>
#include <neohnsw/types.hpp>

#include <cassert>
#include <cstdint>
#include <memory>

#if !defined(NEOHNSW_DISABLE_SIMD) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define NEOHNSW_X86_DISPATCH
#include <immintrin.h>
#elif !defined(NEOHNSW_DISABLE_SIMD) && defined(__aarch64__)
#define NEOHNSW_NEON
#include <arm_neon.h>
#endif

namespace neohnsw {
namespace {

#if defined(NEOHNSW_X86_DISPATCH) || defined(NEOHNSW_NEON)
#if defined(NEOHNSW_X86_DISPATCH)
__attribute__((target("avx2,fma")))
#endif
auto l2_squared_native(const float* a, const float* b, std::size_t padded_dim) noexcept -> float
{
    static_assert(simdFloatAlign % 16 == 0);
    assert(padded_dim % simdFloatAlign == 0);
    if (padded_dim == 0)
        return 0.0f;

    assert(a != nullptr && reinterpret_cast<std::uintptr_t>(a) % cacheLineBytes == 0);
    assert(b != nullptr && reinterpret_cast<std::uintptr_t>(b) % cacheLineBytes == 0);
    a = std::assume_aligned<cacheLineBytes>(a);
    b = std::assume_aligned<cacheLineBytes>(b);

#if defined(NEOHNSW_X86_DISPATCH)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (std::size_t i = 0; i < padded_dim; i += 16) {
        const __m256 diff0 = _mm256_sub_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i));
        const __m256 diff1 = _mm256_sub_ps(_mm256_load_ps(a + i + 8), _mm256_load_ps(b + i + 8));
        acc0 = _mm256_fmadd_ps(diff0, diff0, acc0);
        acc1 = _mm256_fmadd_ps(diff1, diff1, acc1);
    }

    const __m256 total = _mm256_add_ps(acc0, acc1);
    const __m128 halves = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    const __m128 odd = _mm_movehdup_ps(halves);
    const __m128 pairs = _mm_add_ps(halves, odd);
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehl_ps(odd, pairs)));
#elif defined(NEOHNSW_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (std::size_t i = 0; i < padded_dim; i += 16) {
        const float32x4_t diff0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        const float32x4_t diff1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        const float32x4_t diff2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        const float32x4_t diff3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        acc0 = vfmaq_f32(acc0, diff0, diff0);
        acc1 = vfmaq_f32(acc1, diff1, diff1);
        acc2 = vfmaq_f32(acc2, diff2, diff2);
        acc3 = vfmaq_f32(acc3, diff3, diff3);
    }

    return vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#endif
}
#endif

} // namespace

auto L2Simd::kernel() noexcept -> decltype(&l2_squared_simd)
{
#if defined(NEOHNSW_X86_DISPATCH)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return l2_squared_native;
    return l2_squared_scalar;
#elif defined(NEOHNSW_NEON)
    return l2_squared_native;
#else
    return l2_squared_scalar;
#endif
}

auto l2_squared_simd(const float* a, const float* b, std::size_t padded_dim) noexcept -> float
{
    return L2Simd::kernel()(a, b, padded_dim);
}

} // namespace neohnsw
