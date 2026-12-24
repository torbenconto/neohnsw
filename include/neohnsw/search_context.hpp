#pragma once

#include <neohnsw/types.hpp>

#include <cstddef>
#include <expected>
#include <span>
#include <stdfloat>
#include <vector>

namespace neohnsw {

class SearchContext {
public:
    [[nodiscard]] static auto create(std::size_t dim) -> std::expected<SearchContext, IndexError>;

    [[nodiscard]] auto prepare_query(std::span<const std::float32_t> query) noexcept
        -> std::expected<const std::float32_t*, IndexError>;

    [[nodiscard]] auto dim() const noexcept -> std::size_t { return dim_; }
    [[nodiscard]] auto padded_dim() const noexcept -> std::size_t { return padded_dim_; }

    std::vector<Candidate> top_k_heap;

private:
    SearchContext(std::size_t dim, std::size_t padded_dim, AlignedFloatPtr padded_query) noexcept;

    std::size_t dim_;
    std::size_t padded_dim_;
    AlignedFloatPtr padded_query_;
};

} // namespace neohnsw
