#include <neohnsw/store.hpp>

#include <algorithm>

namespace neohnsw {

    auto VectorStore::create(std::size_t dim, bool normalize) -> std::expected<VectorStore, StoreError>
    {
        constexpr auto max_dim =
            std::numeric_limits<std::size_t>::max() / sizeof(float) / vectorsPerPage;

        if (dim == 0 || dim > max_dim)
            return std::unexpected(StoreError::InvalidDimensionError);

        return VectorStore{dim, normalize};
    }

    auto VectorStore::append(std::span<const float> vec) -> InternalId
    {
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

    explicit VectorStore::VectorStore(std::size_t dim, bool normalize) :
    dim_(dim),
    padded_dim_(pad_dimension(dim)),
    normalize_(normalize),
    count_(0)
    {
    }
} // namespace neohnsw