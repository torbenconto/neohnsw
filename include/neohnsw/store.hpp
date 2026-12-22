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
};

class VectorStore
{
public:
    static constexpr std::size_t pageShift = 12;
    static constexpr std::size_t vectorsPerPage = std::size_t{1} << pageShift;
    static constexpr std::size_t pageMask = vectorsPerPage - 1;
    
    [[nodiscard]] static auto create(std::size_t dim, bool normalize = false) -> std::expected<VectorStore, StoreError>;
    [[nodiscard]] auto append(std::span<const float> vec) -> InternalId;

private:
    explicit VectorStore(std::size_t dim, bool normalize);

private:
    std::size_t dim_;
    std::size_t padded_dim_;
    std::size_t count_;
    bool normalize_;
    std::vector<AlignedFloatPtr> pages_;
};

} // namespace neohnsw