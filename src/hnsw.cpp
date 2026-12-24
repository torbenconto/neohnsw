#include <neohnsw/hnsw.hpp>

#include "hnsw_traversal.hpp"

#include <algorithm>
#include <cassert>
#include <functional>
#include <stdfloat>
#include <utility>

namespace neohnsw {

using detail::HnswTraversal;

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
    : store_(std::move(store)),
      construction_(std::move(construction)),
      options_(options),
      random_(options.seed),
      kernel_(L2Simd::kernel())
{
}

auto HnswIndex::score(const std::float32_t* a, const std::float32_t* b) const noexcept -> std::float32_t
{
    return kernel_(a, b, store_.padded_dim());
}

void HnswIndex::find_outgoing_links(Node& node, const std::float32_t* row, std::size_t first_layer)
{
    const auto ef = std::min(options_.ef_construction, size());

    const auto links = [&](InternalId id, std::size_t layer) { return std::span{nodes_[id].layers[layer]}; };
    const auto measure = [&](InternalId id) { return score(row, store_.get(id)); };
    const auto vector_at = [&](InternalId id) { return store_.get(id); };
    const auto metric = [&](const std::float32_t* a, const std::float32_t* b) { return score(a, b); };

    const auto top = nodes_[entry_].layers.size() - 1;
    auto entry = HnswTraversal::descend({measure(entry_), entry_}, top, first_layer, links, measure);
    for (auto layer = first_layer;; --layer) {
        auto& best = HnswTraversal::search_layer(entry, layer, ef, size(), construction_, links, measure);
        std::sort_heap(best.begin(), best.end());
        entry = best.front();

        HnswTraversal::select_neighbors(best, options_.m, node.layers[layer], vector_at, metric);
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
    const auto row = [&](InternalId id) { return store_.get(id); };
    const auto metric = [&](const std::float32_t* a, const std::float32_t* b) { return score(a, b); };

    const auto& layers = nodes_[new_id].layers;
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        const auto limit = degree_limit(layer);
        for (const auto neighbor : layers[layer]) {
            HnswTraversal::add_backlink(neighbor, new_id, limit, nodes_[neighbor].layers[layer],
                                        construction_.best_, row, metric);
        }
    }
}

auto HnswIndex::insert(ExternalId id, std::span<const std::float32_t> vector)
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
    detail::reserve_extra(nodes_, 1);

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

auto HnswIndex::search(std::span<const std::float32_t> query, std::size_t k, HnswSearchContext& ctx,
                       HnswSearchOptions options) const
    -> std::expected<std::vector<SearchResult>, IndexError>
{
    if (const auto valid = HnswTraversal::validate_search(query.size(), dim(), ctx, options); !valid)
        return std::unexpected(valid.error());

    const auto prepared = ctx.query_.prepare_query(query);
    if (!prepared)
        return std::unexpected(prepared.error());
    if (!detail::finite_vector(query))
        return std::unexpected(IndexError::InvalidVectorError);

    if (k == 0 || nodes_.empty())
        return std::vector<SearchResult>{};

    const auto links = [&](InternalId id, std::size_t layer) { return std::span{nodes_[id].layers[layer]}; };
    const auto measure = [&](InternalId id) { return score(*prepared, store_.get(id)); };
    const auto external_id = [&](InternalId id) { return nodes_[id].external_id; };

    const auto top = nodes_[entry_].layers.size() - 1;
    const auto start = HnswTraversal::descend({measure(entry_), entry_}, top, 0, links, measure);

    const auto ef = std::min(std::max(k, options.ef_search), size());
    auto& candidates = HnswTraversal::search_layer(start, 0, ef, size(), ctx, links, measure);

    return HnswTraversal::nearest_results(candidates, k, external_id, std::less{});
}

} // namespace neohnsw
