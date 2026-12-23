#include <neohnsw/hnsw.hpp>

#include "hnsw_traversal.hpp"

#include <algorithm>
#include <cassert>
#include <utility>

namespace neohnsw {

auto HnswSearchContext::create(std::size_t dim) -> std::expected<HnswSearchContext, IndexError>
{
    auto query = SearchContext::create(dim);
    if (!query)
        return std::unexpected(query.error());
    return HnswSearchContext{std::move(*query)};
}

HnswSearchContext::HnswSearchContext(SearchContext&& query) noexcept : query_(std::move(query)) {}

void HnswSearchContext::begin_layer(std::size_t count)
{
    if (visited_.size() < count)
        visited_.resize(count);
    if (++visit_epoch_ == 0) {
        std::ranges::fill(visited_, 0);
        ++visit_epoch_;
    }
    frontier_.clear();
    best_.clear();
}

auto HnswSearchContext::mark_visited(InternalId id) noexcept -> bool
{
    return std::exchange(visited_[id], visit_epoch_) != visit_epoch_;
}

auto HnswIndex::create(std::size_t dim, HnswOptions options)
    -> std::expected<HnswIndex, IndexError>
{
    if (!detail::valid_hnsw_options(options))
        return std::unexpected(IndexError::InvalidOptionsError);

    auto store = VectorStore::create(dim);
    if (!store)
        return std::unexpected(store.error());

    auto construction = HnswSearchContext::create(dim);
    if (!construction)
        return std::unexpected(construction.error());

    return HnswIndex{std::move(*store), std::move(*construction), options};
}

HnswIndex::HnswIndex(VectorStore&& store, HnswSearchContext&& construction, HnswOptions options) noexcept
    : store_(std::move(store)), construction_(std::move(construction)), options_(options),
      random_(options.seed), kernel_(L2Simd::kernel())
{
}

auto HnswIndex::score(const float* a, const float* b) const noexcept -> float
{
    return kernel_(a, b, store_.padded_dim());
}

auto HnswIndex::find_entry(const float* query, std::size_t stop_layer) const -> Candidate
{
    const auto links = [&](InternalId id, std::size_t layer) -> std::span<const InternalId> {
        return nodes_[id].layers[layer];
    };
    const auto measure = [&](InternalId id) { return score(query, store_.get(id)); };
    return detail::HnswTraversal::descend({measure(entry_), entry_}, nodes_[entry_].layers.size() - 1,
                                          stop_layer, links, measure);
}

void HnswIndex::search_layer(const float* query, Candidate entry, std::size_t layer, std::size_t ef,
                            HnswSearchContext& ctx) const
{
    const auto links = [&](InternalId id, std::size_t level) -> std::span<const InternalId> {
        return nodes_[id].layers[level];
    };
    const auto measure = [&](InternalId id) { return score(query, store_.get(id)); };
    detail::HnswTraversal::search_layer(entry, layer, ef, size(), ctx, links, measure);
}

void HnswIndex::select_neighbors(std::span<const Candidate> candidates, std::size_t limit,
                                std::vector<InternalId>& links) const
{
    detail::HnswTraversal::select_neighbors(candidates, limit, links,
        [&](InternalId id) { return store_.get(id); },
        [&](const float* a, const float* b) { return score(a, b); });
}

void HnswIndex::find_outgoing_links(Node& node, const float* row, std::size_t first_layer)
{
    const auto ef = std::min(options_.ef_construction, size());
    auto entry = find_entry(row, first_layer);
    auto& best = construction_.best_;
    for (auto layer = first_layer;; --layer) {
        search_layer(row, entry, layer, ef, construction_);
        std::sort_heap(best.begin(), best.end());
        entry = best.front();
        select_neighbors(best, options_.m, node.layers[layer]);
        if (layer == 0)
            break;
    }
}

auto HnswIndex::degree_limit(std::size_t layer) const noexcept -> std::size_t
{
    return layer == 0 ? 2 * options_.m : options_.m;
}

void HnswIndex::reserve_backlinks(const Node& node)
{
    for (std::size_t layer = 0; layer < node.layers.size(); ++layer) {
        const auto limit = degree_limit(layer);
        for (const auto neighbor : node.layers[layer]) {
            auto& links = nodes_[neighbor].layers[layer];
            if (links.size() == limit) {
                construction_.best_.reserve(limit + 1);
            } else if (links.size() == links.capacity()) {
                const auto growth = std::min(links.size() + 1, limit - links.size());
                links.reserve(links.size() + growth);
            }
        }
    }
}

void HnswIndex::add_backlinks(InternalId new_id)
{
    auto& candidates = construction_.best_;
    const auto& layers = nodes_[new_id].layers;
    const auto* row = store_.get(new_id);
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        const auto limit = degree_limit(layer);
        for (const auto neighbor : layers[layer]) {
            auto& links = nodes_[neighbor].layers[layer];
            if (links.size() < limit) {
                links.push_back(new_id);
                continue;
            }

            const auto* owner = store_.get(neighbor);
            candidates.clear();
            for (const auto target : links)
                candidates.push_back({score(owner, store_.get(target)), target});
            candidates.push_back({score(owner, row), new_id});
            std::sort(candidates.begin(), candidates.end());
            select_neighbors(candidates, limit, links);
        }
    }
}

auto HnswIndex::insert(ExternalId id, std::span<const float> vector)
    -> std::expected<void, IndexError>
{
    const auto prepared = construction_.query_.prepare_query(vector);
    if (!prepared)
        return std::unexpected(prepared.error());
    if (!detail::finite_vector(vector))
        return std::unexpected(IndexError::InvalidVectorError);
    if (ids_.contains(id))
        return std::unexpected(IndexError::DuplicateIdError);
    if (!std::in_range<InternalId>(size()) || size() == nodes_.max_size())
        return std::unexpected(IndexError::IdExhaustedError);

    const auto level = detail::sample_level(random_, options_.m);
    const auto new_id = static_cast<InternalId>(size());
    Node node{id, std::vector<std::vector<InternalId>>(level + 1)};
    const auto top = nodes_.empty() ? 0 : nodes_[entry_].layers.size() - 1;

    if (!nodes_.empty())
        find_outgoing_links(node, *prepared, std::min(top, level));

    // Reserve before appending the vector so backlink edits can commit without allocating.
    reserve_backlinks(node);
    if (nodes_.size() == nodes_.capacity()) {
        const auto growth = std::min(std::max(size(), std::size_t{1}), nodes_.max_size() - size());
        nodes_.reserve(size() + growth);
    }
    const auto id_entry = ids_.insert(id).first;
    try {
        const auto appended = store_.append(vector);
        if (!appended) {
            ids_.erase(id_entry);
            return std::unexpected(appended.error());
        }
        assert(*appended == new_id);
    } catch (...) {
        ids_.erase(id_entry);
        throw;
    }

    nodes_.push_back(std::move(node));
    add_backlinks(new_id);
    if (new_id == 0 || level > top)
        entry_ = new_id;
    return {};
}

auto HnswIndex::search(std::span<const float> query, std::size_t k, HnswSearchContext& ctx,
                       HnswSearchOptions options) const
    -> std::expected<std::vector<SearchResult>, IndexError>
{
    if (query.size() != dim() || ctx.query_.dim() != dim())
        return std::unexpected(IndexError::DimensionMismatchError);
    if (options.ef_search == 0)
        return std::unexpected(IndexError::InvalidOptionsError);
    const auto prepared = ctx.query_.prepare_query(query);
    if (!prepared)
        return std::unexpected(prepared.error());
    if (!detail::finite_vector(query))
        return std::unexpected(IndexError::InvalidVectorError);
    if (k == 0 || size() == 0)
        return std::vector<SearchResult>{};

    const auto entry = find_entry(*prepared, 0);
    search_layer(*prepared, entry, 0, std::min(std::max(k, options.ef_search), size()), ctx);
    const std::span candidates{ctx.best_};
    const auto nearest = candidates.first(std::min(k, candidates.size()));
    std::partial_sort(candidates.begin(), nearest.end(), candidates.end());

    std::vector<SearchResult> results;
    results.reserve(nearest.size());
    for (const auto& candidate : nearest)
        results.push_back({nodes_[candidate.id].external_id, candidate.distance});
    return results;
}

} // namespace neohnsw
