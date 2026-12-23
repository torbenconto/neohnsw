#pragma once

#include <neohnsw/distance.hpp>
#include <neohnsw/search_context.hpp>
#include <neohnsw/store.hpp>
#include <neohnsw/types.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <random>
#include <span>
#include <unordered_set>
#include <vector>

namespace neohnsw {

namespace detail { struct HnswTraversal; }
class MutableHnswIndex;

struct HnswOptions {
    std::size_t m = 16;
    std::size_t ef_construction = 200;
    std::uint32_t seed = 42;
};

struct HnswSearchOptions {
    std::size_t ef_search = 64;
};

class HnswSearchContext {
public:
    [[nodiscard]] static auto create(std::size_t dim) -> std::expected<HnswSearchContext, IndexError>;

private:
    friend class HnswIndex;
    friend class MutableHnswIndex;
    friend struct detail::HnswTraversal;

    explicit HnswSearchContext(SearchContext&& query) noexcept;
    void begin_layer(std::size_t count);
    auto mark_visited(InternalId id) noexcept -> bool;

    SearchContext query_;
    std::vector<std::uint32_t> visited_;
    std::uint32_t visit_epoch_ = 0;
    std::vector<Candidate> frontier_;
    std::vector<Candidate> best_;
};

class HnswIndex {
public:
    [[nodiscard]] static auto create(std::size_t dim, HnswOptions options = {})
        -> std::expected<HnswIndex, IndexError>;

    // Inserts a finite vector with a unique external ID. Writes require exclusive access.
    [[nodiscard]] auto insert(ExternalId id, std::span<const float> vector)
        -> std::expected<void, IndexError>;

    // Returns up to k neighbors in increasing squared L2 order. Equal scores
    // are ordered by insertion order. Concurrent searches need separate contexts.
    [[nodiscard]] auto search(std::span<const float> query, std::size_t k,
                              HnswSearchContext& ctx, HnswSearchOptions options = {}) const
        -> std::expected<std::vector<SearchResult>, IndexError>;

    [[nodiscard]] auto size() const noexcept -> std::size_t { return store_.size(); }
    [[nodiscard]] auto dim() const noexcept -> std::size_t { return store_.dim(); }

private:
    struct Node {
        ExternalId external_id;
        std::vector<std::vector<InternalId>> layers;
    };

    HnswIndex(VectorStore&& store, HnswSearchContext&& construction, HnswOptions options) noexcept;

    [[nodiscard]] auto score(const float* a, const float* b) const noexcept -> float;
    [[nodiscard]] auto find_entry(const float* query, std::size_t stop_layer) const -> Candidate;
    // Leaves the best ef discovered candidates in a max heap.
    void search_layer(const float* query, Candidate entry, std::size_t layer, std::size_t ef,
                      HnswSearchContext& ctx) const;

    void select_neighbors(std::span<const Candidate> candidates, std::size_t limit,
                          std::vector<InternalId>& links) const;
    void find_outgoing_links(Node& node, const float* row, std::size_t first_layer);
    void reserve_backlinks(const Node& node);
    void add_backlinks(InternalId new_id);
    [[nodiscard]] auto degree_limit(std::size_t layer) const noexcept -> std::size_t;

    VectorStore store_;
    HnswSearchContext construction_;
    HnswOptions options_;
    std::mt19937 random_;
    decltype(&l2_squared_simd) kernel_;
    std::vector<Node> nodes_;
    std::unordered_set<ExternalId> ids_;
    InternalId entry_ = 0;
};

} // namespace neohnsw
