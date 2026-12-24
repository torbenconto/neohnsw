#pragma once

#include <neohnsw/hnsw.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <vector>

namespace neohnsw::detail {

template <typename T>
void reserve_extra(std::vector<T>& values, std::size_t extra)
{
    const auto available = values.max_size() - values.size();
    if (extra > available)
        throw std::length_error("HNSW capacity exhausted");

    const auto needed = values.size() + extra;
    if (needed > values.capacity()) {
        const auto growth = std::min(std::max(values.size(), std::size_t{1}), available);
        values.reserve(std::max(needed, values.size() + growth));
    }
}

inline auto valid_hnsw_options(HnswOptions options) noexcept -> bool
{
    return options.m >= 2 && options.m <= std::numeric_limits<std::size_t>::max() / 2 &&
           options.ef_construction >= options.m;
}

inline auto finite_vector(std::span<const std::float32_t> vector) noexcept -> bool
{
    return std::ranges::all_of(vector, [](std::float32_t value) { return std::isfinite(value); });
}

inline auto sample_level(std::mt19937& random, std::size_t m) -> std::size_t
{
    std::uniform_int_distribution<std::size_t> promote(0, m - 1);
    std::size_t level = 0;

    while (promote(random) == 0)
        ++level;

    return level;
}

struct HnswTraversal {
    static auto validate_search(std::size_t query_dim, std::size_t index_dim,
                                const HnswSearchContext& context, HnswSearchOptions options)
        -> std::expected<void, IndexError>
    {
        if (query_dim != index_dim || context.query_.dim() != index_dim)
            return std::unexpected(IndexError::DimensionMismatchError);
        if (options.ef_search == 0)
            return std::unexpected(IndexError::InvalidOptionsError);

        return {};
    }

    static auto descend(Candidate current, std::size_t top, std::size_t stop,
                        const auto& links, const auto& measure) -> Candidate
    {
        for (auto layer = top; layer > stop; --layer) {
            for (;;) {
                auto next = current;

                for (const auto id : links(current.id, layer)) {
                    const Candidate candidate{measure(id), id};
                    if (candidate < next)
                        next = candidate;
                }

                if (next.id == current.id)
                    break;
                current = next;
            }
        }

        return current;
    }

    static auto search_layer(Candidate entry, std::size_t layer, std::size_t ef, std::size_t slots,
                             HnswSearchContext& ctx, const auto& links, const auto& measure)
        -> std::vector<Candidate>&
    {
        constexpr auto nearer_first = [](const Candidate& a, const Candidate& b) { return b < a; };

        ctx.begin_layer(slots);
        auto& frontier = ctx.frontier_;
        auto& best = ctx.best_;

        ctx.mark_visited(entry.id);
        frontier.push_back(entry);
        best.push_back(entry);

        while (!frontier.empty()) {
            const auto current = frontier.front();
            if (best.size() == ef && current.distance > best.front().distance)
                break;

            std::pop_heap(frontier.begin(), frontier.end(), nearer_first);
            frontier.pop_back();

            for (const auto id : links(current.id, layer)) {
                if (!ctx.mark_visited(id))
                    continue;

                const Candidate candidate{measure(id), id};
                if (best.size() == ef && !(candidate < best.front()))
                    continue;

                frontier.push_back(candidate);
                std::push_heap(frontier.begin(), frontier.end(), nearer_first);

                if (best.size() == ef) {
                    std::pop_heap(best.begin(), best.end());
                    best.back() = candidate;
                } else {
                    best.push_back(candidate);
                }
                std::push_heap(best.begin(), best.end());
            }
        }

        return best;
    }

    static auto nearest_results(std::span<Candidate> candidates, std::size_t k,
                                const auto& external_id, const auto& less)
        -> std::vector<SearchResult>
    {
        const auto nearest = candidates.first(std::min(k, candidates.size()));
        std::partial_sort(candidates.begin(), nearest.end(), candidates.end(), less);

        std::vector<SearchResult> results;
        results.reserve(nearest.size());
        for (const auto& [distance, id] : nearest)
            results.push_back({external_id(id), distance});

        return results;
    }

    static void select_neighbors(std::span<const Candidate> candidates, std::size_t limit,
                                 std::vector<InternalId>& links, const auto& row, const auto& score)
    {
        links.clear();
        links.reserve(std::min(limit, candidates.size()));

        if (candidates.size() <= limit) {
            for (const auto& candidate : candidates)
                links.push_back(candidate.id);
            return;
        }

        // Retain links in different directions using the HNSW diversity heuristic.
        for (const auto& candidate : candidates) {
            const auto* vector = row(candidate.id);
            if (std::ranges::any_of(links, [&](InternalId neighbor) {
                    return score(vector, row(neighbor)) < candidate.distance;
                }))
                continue;
            links.push_back(candidate.id);
            if (links.size() == limit)
                break;
        }
    }

    static void add_backlink(InternalId owner, InternalId incoming, std::size_t limit,
                             std::vector<InternalId>& links, std::vector<Candidate>& candidates,
                             const auto& row, const auto& score)
    {
        if (links.size() < limit) {
            links.push_back(incoming);
            return;
        }

        const auto* source = row(owner);
        candidates.clear();
        for (const auto target : links)
            candidates.push_back({score(source, row(target)), target});
        candidates.push_back({score(source, row(incoming)), incoming});

        std::sort(candidates.begin(), candidates.end());
        select_neighbors(candidates, limit, links, row, score);
    }
};

} // namespace neohnsw::detail
