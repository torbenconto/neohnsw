#include <neohnsw/store.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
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

    auto VectorStore::append(std::span<const float> vec) -> std::expected<InternalId, IndexError>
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

        const std::size_t page_idx = count_ >> pageShift;
        const std::size_t slot = count_ & pageMask;
        const auto id = static_cast<InternalId>(count_);

        if (page_idx == pages_.size())
        {
            pages_.push_back(make_aligned_floats(vectorsPerPage * padded_dim_));
        }

        float* dest = pages_[page_idx].get() + slot * padded_dim_;

        if (normalize_) {
            std::transform(vec.begin(), vec.end(), dest, [inverse_norm](float value) {
                return static_cast<float>(value * inverse_norm);
            });
        } else {
            std::memcpy(dest, vec.data(), dim_ * sizeof(float));
        }

        std::fill(dest + dim_, dest + padded_dim_, 0.0f);

        ++count_;
        return id;
    }

    auto VectorStore::at(InternalId id) const noexcept -> std::expected<const float*, IndexError>
    {
        if (id >= count_)
            return std::unexpected(IndexError::InvalidIdError);

        return get(id);
    }

    void VectorStore::overwrite(InternalId id, std::span<const float> vec) noexcept
    {
        assert(!normalize_ && id < count_ && vec.size() == dim_);
        float* dest = pages_[id >> pageShift].get() + (id & pageMask) * padded_dim_;
        std::memcpy(dest, vec.data(), vec.size_bytes());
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
