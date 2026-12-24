#pragma once

#include <neohnsw/types.hpp>

#include <cassert>
#include <cstddef>
#include <expected>
#include <memory>
#include <span>
#include <stdfloat>
#include <vector>

namespace neohnsw {

class MutableHnswIndex;

class VectorStore {
public:
    static constexpr std::size_t pageShift = 12;
    static constexpr std::size_t vectorsPerPage = std::size_t{1} << pageShift;
    static constexpr std::size_t pageMask = vectorsPerPage - 1;

    VectorStore(VectorStore&& other) noexcept;
    auto operator=(VectorStore&& other) noexcept -> VectorStore&;

    // Normalized stores reject zero and non-finite vectors and store unit-length rows.
    [[nodiscard]] static auto create(std::size_t dim, bool normalize = false)
        -> std::expected<VectorStore, IndexError>;

    [[nodiscard]] auto append(std::span<const std::float32_t> vec) -> std::expected<InternalId, IndexError>;
    [[nodiscard]] auto at(InternalId id) const noexcept -> std::expected<const std::float32_t*, IndexError>;

    // Requires id < size().
    [[nodiscard]] auto get(InternalId id) const noexcept -> const std::float32_t*
    {
        assert(id < count_);
        return std::assume_aligned<cacheLineBytes>(row(id));
    }

    [[nodiscard]] auto size() const noexcept -> std::size_t { return count_; }
    [[nodiscard]] auto dim() const noexcept -> std::size_t { return dim_; }
    [[nodiscard]] auto padded_dim() const noexcept -> std::size_t { return padded_dim_; }

private:
    friend class MutableHnswIndex;

    // The mutable index validates the slot and keeps rows unnormalized.
    void overwrite(InternalId id, std::span<const std::float32_t> vec) noexcept;

    auto row(std::size_t i) const noexcept -> std::float32_t*
    {
        return pages_[i / vectorsPerPage].get() + (i % vectorsPerPage) * padded_dim_;
    }

    explicit VectorStore(std::size_t dim, bool normalize) noexcept;

    std::size_t dim_;
    std::size_t padded_dim_;
    std::size_t count_;
    bool normalize_;
    std::vector<AlignedFloatPtr> pages_;
};

} // namespace neohnsw
