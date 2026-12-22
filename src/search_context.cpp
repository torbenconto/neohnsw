#include <neohnsw/search_context.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace neohnsw {

auto SearchContext::create(std::size_t dim) -> std::expected<SearchContext, IndexError>
{
    constexpr auto max_floats = std::numeric_limits<std::size_t>::max() / sizeof(float);
    constexpr auto max_dim = max_floats - max_floats % simdFloatAlign;

    if (dim == 0 || dim > max_dim)
        return std::unexpected(IndexError::InvalidDimensionError);

    const auto padded_dim = pad_dimension(dim);
    auto padded_query = make_aligned_floats(padded_dim);
    std::fill_n(padded_query.get(), padded_dim, 0.0f);
    return SearchContext{dim, padded_dim, std::move(padded_query)};
}

SearchContext::SearchContext(std::size_t dim, std::size_t padded_dim, AlignedFloatPtr padded_query) noexcept
    : dim_(dim), padded_dim_(padded_dim), padded_query_(std::move(padded_query))
{
}

auto SearchContext::prepare_query(std::span<const float> query) noexcept
    -> std::expected<const float*, IndexError>
{
    if (!padded_query_)
        return std::unexpected(IndexError::InvalidStateError);

    if (query.size() != dim_)
        return std::unexpected(IndexError::DimensionMismatchError);

    std::memmove(padded_query_.get(), query.data(), query.size_bytes());
    return padded_query_.get();
}

} // namespace neohnsw
