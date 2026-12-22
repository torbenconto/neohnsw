#pragma once

#include <neohnsw/distance.hpp>
#include <neohnsw/search_context.hpp>
#include <neohnsw/types.hpp>
#include <neohnsw/store.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace neohnsw {

namespace detail {

// Widen the heap cutoff for rounding in the subtraction, square and up to dim additions.
// Keep subnormal terms and disable pruning if the relative error bound is uninformative.
inline auto l2_pruning_cutoff(float worst, std::size_t dim) noexcept -> float
{
    const float steps = static_cast<float>(dim) + 4.0f;
    const float error = steps * std::numeric_limits<float>::epsilon();
    if (error >= 1.0f)
        return std::numeric_limits<float>::infinity();
    return (worst + steps * std::numeric_limits<float>::min()) / (1.0f - error);
}

template <DistanceMetric Metric>
auto distance_kernel() noexcept
{
    if constexpr (std::same_as<Metric, L2Simd>)
        return L2Simd::kernel();
    else
        return [](const float* a, const float* b, std::size_t dim) { return Metric::compute(a, b, dim); };
}

} // namespace detail

template <DistanceMetric Metric>
class BruteForceIndex {
public:
    [[nodiscard]] static auto create(std::size_t dim)
        -> std::expected<BruteForceIndex, IndexError>
    {
        auto store = VectorStore::create(dim);
        if (!store)
            return std::unexpected(store.error());

        return BruteForceIndex{std::move(*store)};
    }

    [[nodiscard]] auto add(ExternalId ext_id, std::span<const float> vec)
        -> std::expected<void, IndexError>
    {
        if (vec.size() != store_.dim())
            return std::unexpected(IndexError::DimensionMismatchError);

        auto& ids = internal_to_external_;
        const auto size = ids.size();
        if (size == ids.capacity()) {
            const auto max_size = ids.max_size();
            if (size == max_size || !std::in_range<InternalId>(size))
                return std::unexpected(IndexError::IdExhaustedError);

            // Reserve before appending the row so either allocation can fail without committing a row.
            const auto growth = std::min(std::max(size, std::size_t{1}), max_size - size);
            ids.reserve(size + growth);
        }

        const auto id = store_.append(vec);
        if (!id)
            return std::unexpected(id.error());

        if (*id == size) {
            ids.push_back(ext_id);
        } else {
            assert(*id < size);
            ids[*id] = ext_id;
        }
        return {};
    }

    // Built-in L2 metrics rescore contenders in double before rounding to float.
    // Equal returned distances are ordered by increasing InternalId.
    [[nodiscard]] auto search(std::span<const float> query,
                              std::size_t k,
                              SearchContext& ctx) const
        -> std::expected<std::vector<SearchResult>, IndexError>
    {
        if (ctx.dim() != store_.dim())
            return std::unexpected(IndexError::DimensionMismatchError);

        const auto prepared = ctx.prepare_query(query);
        if (!prepared)
            return std::unexpected(prepared.error());

        auto& heap = ctx.top_k_heap;
        heap.clear();
        const auto count = store_.size();
        const auto limit = std::min(k, count);
        if (limit == 0)
            return std::vector<SearchResult>{};

        heap.reserve(limit);
        const float* q = *prepared;
        const std::size_t padded_dim = store_.padded_dim();
        const auto compute = detail::distance_kernel<Metric>();
        constexpr bool is_l2 = std::same_as<Metric, L2Scalar> || std::same_as<Metric, L2Simd>;
        float cutoff = std::numeric_limits<float>::infinity();
        std::size_t i = 0;
        while (i < count) {
            const auto end = i + std::min(VectorStore::vectorsPerPage, count - i);
            const float* row = store_.get(static_cast<InternalId>(i));
            for (; i < end; ++i, row += padded_dim) {
                float distance;
                if constexpr (is_l2) {
                    if (heap.size() == limit && compute(q, row, padded_dim) > cutoff)
                        continue;
                    distance = detail::l2_squared_precise(q, row, padded_dim);
                } else {
                    distance = compute(q, row, padded_dim);
                }

                const Candidate candidate{
                    std::isnan(distance) ? std::numeric_limits<float>::infinity() : distance,
                    static_cast<InternalId>(i),
                };
                if (heap.size() < limit) {
                    heap.push_back(candidate);
                } else {
                    if (!(candidate < heap.front()))
                        continue;
                    std::pop_heap(heap.begin(), heap.end());
                    heap.back() = candidate;
                }
                std::push_heap(heap.begin(), heap.end());
                if constexpr (is_l2)
                    cutoff = detail::l2_pruning_cutoff(heap.front().distance, padded_dim);
            }
        }

        std::sort_heap(heap.begin(), heap.end());
        std::vector<SearchResult> results;
        results.reserve(heap.size());
        for (const auto& candidate : heap)
            results.push_back({internal_to_external_[candidate.id], candidate.distance});
        return results;
    }

    [[nodiscard]] auto size() const noexcept -> std::size_t { return store_.size(); }
    [[nodiscard]] auto dim() const noexcept -> std::size_t { return store_.dim(); }

private:
    explicit BruteForceIndex(VectorStore&& store) noexcept : store_(std::move(store)) {}

    VectorStore store_;
    std::vector<ExternalId> internal_to_external_;
};

} // namespace neohnsw
