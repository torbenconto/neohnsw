#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdfloat>

namespace neohnsw {

using ExternalId = std::uint64_t;
using InternalId = std::uint32_t;

enum class IndexError {
    InvalidDimensionError,
    DimensionMismatchError,
    InvalidIdError,
    IdExhaustedError,
    InvalidStateError,
    InvalidVectorError,
    InvalidOptionsError,
    DuplicateIdError,
};

inline constexpr std::size_t cacheLineBytes = 64;
inline constexpr std::size_t simdFloatAlign = cacheLineBytes / sizeof(std::float32_t);
inline constexpr std::size_t maxFloatCount = std::numeric_limits<std::size_t>::max() / sizeof(std::float32_t);

constexpr auto pad_dimension(std::size_t dim) -> std::size_t
{
    if (dim > std::numeric_limits<std::size_t>::max() - (simdFloatAlign - 1))
        throw std::bad_array_new_length{};

    return (dim + (simdFloatAlign - 1)) & ~(simdFloatAlign - 1);
}

struct Candidate {
    std::float32_t distance;
    InternalId id;

    auto operator<(const Candidate& other) const noexcept -> bool
    {
        return distance == other.distance ? id < other.id : distance < other.distance;
    }
};

struct SearchResult {
    ExternalId id;
    std::float32_t distance;
};

template <typename T>
concept Int32OrFloat32 = std::same_as<T, std::int32_t> || std::same_as<T, std::float32_t>;

struct AlignedFloatDeleter {
    void operator()(std::float32_t* ptr) const noexcept
    {
        ::operator delete[](ptr, std::align_val_t{cacheLineBytes});
    }
};

using AlignedFloatPtr = std::unique_ptr<std::float32_t[], AlignedFloatDeleter>;

inline auto make_aligned_floats(std::size_t count) -> AlignedFloatPtr
{
    if (count > maxFloatCount)
        throw std::bad_array_new_length{};

    auto* raw = static_cast<std::float32_t*>(
        ::operator new[](count * sizeof(std::float32_t), std::align_val_t{cacheLineBytes}));
    return AlignedFloatPtr{raw};
}

} // namespace neohnsw
