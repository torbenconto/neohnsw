#pragma once

#include <cstdint>
#include <concepts>
#include <memory>

namespace neohnsw {

using ExternalId = std::uint64_t;
using InternalId = std::uint32_t;

enum class IndexError
{
    InvalidDimensionError,
    DimensionMismatchError,
    InvalidIdError,
    IdExhaustedError,
    InvalidStateError,
};

inline constexpr std::size_t cacheLineBytes = 64;
inline constexpr std::size_t simdFloatAlign = cacheLineBytes / sizeof(float);

constexpr std::size_t pad_dimension(std::size_t dim) noexcept
{
    return (dim + (simdFloatAlign - 1)) & ~(simdFloatAlign - 1);
}

struct Candidate {
    float distance;
    InternalId id;

    auto operator<(const Candidate& other) const noexcept -> bool {
        return distance == other.distance ? id < other.id : distance < other.distance;
    }
};

struct SearchResult {
    ExternalId id;
    float distance;
};


template <typename T>
concept Int32OrFloat32 = std::same_as<T, std::int32_t> || std::same_as<T, float>; // TODO: check float size

struct AlignedFloatDeleter 
{
    void operator()(float* ptr) const noexcept 
    {
        ::operator delete[](ptr, std::align_val_t{cacheLineBytes});
    }
};

using AlignedFloatPtr = std::unique_ptr<float[], AlignedFloatDeleter>;

inline AlignedFloatPtr make_aligned_floats(std::size_t count) 
{
    auto* raw = static_cast<float*>(
        ::operator new[](count * sizeof(float), std::align_val_t{cacheLineBytes}));
    return AlignedFloatPtr(raw);
}


} // namespace neohnsw
