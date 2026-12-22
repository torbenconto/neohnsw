#pragma once

#include <cstddef>
#include <vector>
#include <neohnsw/types.hpp>
#include <expected>
#include <span>

namespace neohnsw {

enum class StoreError
{
    InvalidDimensionError,
    DimensionMismatchError,
    InvalidIdError,
    IdExhaustedError,
};

class VectorStore
{
public:
    static constexpr std::size_t pageShift = 12;
    static constexpr std::size_t vectorsPerPage = std::size_t{1} << pageShift;
    static constexpr std::size_t pageMask = vectorsPerPage - 1;

    VectorStore(VectorStore&& other) noexcept;
    auto operator=(VectorStore&& other) noexcept -> VectorStore&;

    [[nodiscard]] static auto create(std::size_t dim, bool normalize = false) -> std::expected<VectorStore, StoreError>;
    [[nodiscard]] auto append(std::span<const float> vec) -> std::expected<InternalId, StoreError>;
    [[nodiscard]] auto get(InternalId id) const noexcept -> std::expected<const float*, StoreError>;

    [[nodiscard]] auto size() const noexcept -> std::size_t { return count_; }
    [[nodiscard]] auto dim() const noexcept -> std::size_t { return dim_; }
    [[nodiscard]] auto padded_dim() const noexcept -> std::size_t { return padded_dim_; }

private:
    explicit VectorStore(std::size_t dim, bool normalize) noexcept;

    std::size_t dim_;
    std::size_t padded_dim_;
    std::size_t count_;
    bool normalize_;
    std::vector<AlignedFloatPtr> pages_;
};

} // namespace neohnsw
