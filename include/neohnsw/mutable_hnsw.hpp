#pragma once

#include <neohnsw/hnsw.hpp>

#include <memory>
#include <stdfloat>

namespace neohnsw {

struct MutableHnswOptions {
    HnswOptions graph;
    bool row_only_upserts = true;
    bool concurrent_planning = true;
    bool cache_row_intervals = false;
};

enum class UpsertResult {
    Inserted,
    Unchanged,
    RowOnly,
    Relinked,
};

class MutableHnswIndex {
public:
    [[nodiscard]] static auto create(std::size_t dim, MutableHnswOptions options = {})
        -> std::expected<MutableHnswIndex, IndexError>;

    MutableHnswIndex(MutableHnswIndex&&) noexcept;
    auto operator=(MutableHnswIndex&&) noexcept -> MutableHnswIndex&;
    ~MutableHnswIndex();

    [[nodiscard]] auto insert(ExternalId id, std::span<const std::float32_t> vector)
        -> std::expected<void, IndexError>;
    [[nodiscard]] auto get(ExternalId id) const -> std::expected<std::vector<std::float32_t>, IndexError>;
    [[nodiscard]] auto upsert(ExternalId id, std::span<const std::float32_t> vector)
        -> std::expected<UpsertResult, IndexError>;

    // Atomically retire an existing ID and insert its replacement using the same slot.
    [[nodiscard]] auto replace(ExternalId old_id, ExternalId new_id, std::span<const std::float32_t> vector)
        -> std::expected<void, IndexError>;

    [[nodiscard]] auto erase(ExternalId id) -> bool;

    // A search sees one committed state. Give each concurrent reader its own context.
    [[nodiscard]] auto search(std::span<const std::float32_t> query, std::size_t k,
                             HnswSearchContext& ctx, HnswSearchOptions options = {}) const
        -> std::expected<std::vector<SearchResult>, IndexError>;

    [[nodiscard]] auto size() const -> std::size_t;
    [[nodiscard]] auto slot_count() const -> std::size_t;
    [[nodiscard]] auto dim() const noexcept -> std::size_t;
    [[nodiscard]] auto cached_row_updates() const -> std::size_t;

    // Scans the graph for consistency of slots, entry point, and both edge directions.
    [[nodiscard]] auto check_invariants() const -> bool;

private:
    struct State;

    explicit MutableHnswIndex(std::unique_ptr<State> state) noexcept;

    std::unique_ptr<State> state_;
};

} // namespace neohnsw
