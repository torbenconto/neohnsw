#include <neohnsw/store.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>

namespace neohnsw {

    auto VectorStore::create(std::size_t dim, bool normalize) -> std::expected<VectorStore, StoreError>
    {
        constexpr auto max_page_floats =
            std::numeric_limits<std::size_t>::max() / sizeof(float) / vectorsPerPage;
        constexpr auto max_dim = max_page_floats - max_page_floats % simdFloatAlign;

        if (dim == 0 || dim > max_dim)
            return std::unexpected(StoreError::InvalidDimensionError);

        return VectorStore{dim, normalize};
    }

    auto VectorStore::append(std::span<const float> vec) -> std::expected<InternalId, StoreError>
    {
        if (vec.size() != dim_)
            return std::unexpected(StoreError::DimensionMismatchError);

        if (!std::in_range<InternalId>(count_) || count_ == std::numeric_limits<std::size_t>::max())
            return std::unexpected(StoreError::IdExhaustedError);

        const std::size_t page_idx = count_ >> pageShift;
        const std::size_t slot = count_ & pageMask;
        const auto id = static_cast<InternalId>(count_);

        if (page_idx == pages_.size())
        {
            pages_.push_back(make_aligned_floats(vectorsPerPage * padded_dim_));
        }

        float* dest = pages_[page_idx].get() + slot * padded_dim_;

        std::memcpy(dest, vec.data(), dim_ * sizeof(float));

        std::fill(dest + dim_, dest + padded_dim_, 0.0f);

        ++count_;
        return id;
    }

    auto VectorStore::get(InternalId id) const noexcept -> std::expected<const float*, StoreError>
    {
        if (id >= count_)
            return std::unexpected(StoreError::InvalidIdError);

        const std::size_t page_idx = id >> pageShift;
        const std::size_t slot = id & pageMask;

        return std::assume_aligned<cacheLineBytes>(pages_[page_idx].get() + slot * padded_dim_);
    }

    VectorStore::VectorStore(std::size_t dim, bool normalize) noexcept
        : dim_(dim), padded_dim_(pad_dimension(dim)), count_(0), normalize_(normalize)
    {
    }

    VectorStore::VectorStore(VectorStore&& other) noexcept
        : dim_(other.dim_), padded_dim_(other.padded_dim_),
          count_(std::exchange(other.count_, 0)), normalize_(other.normalize_),
          pages_(std::exchange(other.pages_, {}))
    {
    }

    auto VectorStore::operator=(VectorStore&& other) noexcept -> VectorStore&
    {
        if (this != &other)
        {
            dim_ = other.dim_;
            padded_dim_ = other.padded_dim_;
            count_ = std::exchange(other.count_, 0);
            normalize_ = other.normalize_;
            pages_ = std::exchange(other.pages_, {});
        }
        return *this;
    }
} // namespace neohnsw
