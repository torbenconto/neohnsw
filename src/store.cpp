#include <neohnsw/store.hpp>

#include <neohnsw/search_context.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdfloat>
#include <utility>

namespace neohnsw {

auto VectorStore::create(std::size_t dim, bool normalize) -> std::expected<VectorStore, IndexError>
{
    constexpr auto max_page_floats = maxFloatCount / vectorsPerPage;
    constexpr auto max_dim = max_page_floats - max_page_floats % simdFloatAlign;

    if (dim == 0 || dim > max_dim)
        return std::unexpected(IndexError::InvalidDimensionError);

    return VectorStore{dim, normalize};
}

auto VectorStore::append(std::span<const std::float32_t> vec) -> std::expected<InternalId, IndexError>
{
    if (vec.size() != dim_)
        return std::unexpected(IndexError::DimensionMismatchError);

    if (!std::in_range<InternalId>(count_) || count_ == std::numeric_limits<std::size_t>::max())
        return std::unexpected(IndexError::IdExhaustedError);

    double inverse_norm = 1.0;
    if (normalize_) {
        double squared_norm = 0.0;
        for (const double value : vec)
            squared_norm += value * value;

        if (squared_norm == 0.0 || !std::isfinite(squared_norm))
            return std::unexpected(IndexError::InvalidVectorError);

        inverse_norm = 1.0 / std::sqrt(squared_norm);
    }

    const auto id = static_cast<InternalId>(count_);

    if (count_ / vectorsPerPage == pages_.size())
        pages_.push_back(make_aligned_floats(vectorsPerPage * padded_dim_));

    auto* dest = row(id);

    if (normalize_) {
        std::transform(vec.begin(), vec.end(), dest, [inverse_norm](std::float32_t value) {
            return static_cast<std::float32_t>(value * inverse_norm);
        });
    } else {
        std::memcpy(dest, vec.data(), vec.size_bytes());
    }

    std::fill(dest + dim_, dest + padded_dim_, 0.0f32);

    ++count_;
    return id;
}

auto VectorStore::at(InternalId id) const noexcept -> std::expected<const std::float32_t*, IndexError>
{
    if (id >= count_)
        return std::unexpected(IndexError::InvalidIdError);

    return get(id);
}

void VectorStore::overwrite(InternalId id, std::span<const std::float32_t> vec) noexcept
{
    assert(!normalize_ && id < count_ && vec.size() == dim_);
    std::memcpy(row(id), vec.data(), vec.size_bytes());
}

VectorStore::VectorStore(std::size_t dim, bool normalize) noexcept
    : dim_(dim),
      padded_dim_(pad_dimension(dim)),
      count_(0),
      normalize_(normalize)
{
}

VectorStore::VectorStore(VectorStore&& other) noexcept
    : dim_(other.dim_),
      padded_dim_(other.padded_dim_),
      count_(std::exchange(other.count_, 0)),
      normalize_(other.normalize_),
      pages_(std::exchange(other.pages_, {}))
{
}

auto VectorStore::operator=(VectorStore&& other) noexcept -> VectorStore&
{
    if (this != &other) {
        dim_ = other.dim_;
        padded_dim_ = other.padded_dim_;
        count_ = std::exchange(other.count_, 0);
        normalize_ = other.normalize_;
        pages_ = std::exchange(other.pages_, {});
    }

    return *this;
}

auto SearchContext::create(std::size_t dim) -> std::expected<SearchContext, IndexError>
{
    constexpr auto max_dim = maxFloatCount - maxFloatCount % simdFloatAlign;

    if (dim == 0 || dim > max_dim)
        return std::unexpected(IndexError::InvalidDimensionError);

    const auto padded_dim = pad_dimension(dim);
    auto padded_query = make_aligned_floats(padded_dim);
    std::fill_n(padded_query.get(), padded_dim, 0.0f32);

    return SearchContext{dim, padded_dim, std::move(padded_query)};
}

SearchContext::SearchContext(std::size_t dim, std::size_t padded_dim, AlignedFloatPtr padded_query) noexcept
    : dim_(dim),
      padded_dim_(padded_dim),
      padded_query_(std::move(padded_query))
{
}

auto SearchContext::prepare_query(std::span<const std::float32_t> query) noexcept
    -> std::expected<const std::float32_t*, IndexError>
{
    if (!padded_query_)
        return std::unexpected(IndexError::InvalidStateError);
    if (query.size() != dim_)
        return std::unexpected(IndexError::DimensionMismatchError);

    std::memmove(padded_query_.get(), query.data(), query.size_bytes());
    return padded_query_.get();
}

} // namespace neohnsw
