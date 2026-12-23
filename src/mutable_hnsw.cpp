#include <neohnsw/mutable_hnsw.hpp>

#include "hnsw_traversal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace neohnsw {
namespace {

auto squared_l2_double(std::span<const float> a, const float* b) noexcept -> double
{
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto difference = static_cast<double>(a[i]) - b[i];
        sum += difference * difference;
    }
    return sum;
}

template <typename T>
void reserve_one(std::vector<T>& values)
{
    if (values.size() == values.max_size())
        throw std::length_error("Mutable HNSW capacity exhausted");
    if (values.size() == values.capacity()) {
        const auto growth = std::min(std::max(values.size(), std::size_t{1}), values.max_size() - values.size());
        values.reserve(values.size() + growth);
    }
}

} // namespace

struct MutableHnswIndex::State {
    struct Writer {
        explicit Writer(State& index)
            : state(index), serialize(state.writer_mutex), publish_lock(state.mutex, std::defer_lock)
        {
            // Other writers cannot change the graph while this writer plans.
            // Readers and the planner both access the live graph read-only.
            if (!state.options.concurrent_planning)
                publish_lock.lock();
        }

        void commit()
        {
            if (publish_lock.owns_lock() || publish_lock.try_lock())
                return;

            // Stop admitting readers while the existing readers drain.
            state.publishing.store(true);
            announced = true;
            publish_lock.lock();
        }

        ~Writer()
        {
            if (announced) {
                if (publish_lock.owns_lock())
                    publish_lock.unlock();
                state.publishing.store(false);
                state.publishing.notify_all();
            }
        }

        State& state;
        std::unique_lock<std::mutex> serialize;
        std::unique_lock<std::shared_mutex> publish_lock;
        bool announced = false;
    };

    auto read_lock() const -> std::shared_lock<std::shared_mutex>
    {
        if (!options.concurrent_planning)
            return std::shared_lock(mutex);
        for (;;) {
            publishing.wait(true);
            std::shared_lock lock(mutex);
            if (!publishing.load())
                return lock;
        }
    }

    struct Layer {
        std::vector<InternalId> out;
        std::vector<InternalId> in;
    };

    struct Node {
        ExternalId external_id{};
        std::size_t bucket_position{};
        double motion{};
        double motion_limit{};
        std::uint64_t row_revision{};
        std::uint64_t link_revision{};
        std::size_t row_updates{};
        std::vector<Layer> layers;
    };

    struct RowCertificate {
        struct Probe {
            double lower;
            double upper;
            InternalId id;
        };
        std::optional<InternalId> owner;
        std::uint64_t link_revision{};
        std::vector<std::pair<InternalId, std::uint64_t>> dependencies;
        std::vector<Probe> probes;
    };

    struct Mutation {
        using Key = std::pair<InternalId, std::size_t>;
        struct Edge { InternalId from; InternalId to; std::size_t layer; };

        explicit Mutation(State& index) : state(index) {}

        auto backing(InternalId owner, std::size_t layer) -> Layer&
        {
            return fresh_id == owner ? fresh.layers[layer] : state.nodes[owner].layers[layer];
        }

        auto links(InternalId owner, std::size_t layer) -> std::span<const InternalId>
        {
            if (const auto it = outgoing.find({owner, layer}); it != outgoing.end())
                return it->second;
            return backing(owner, layer).out;
        }

        auto edit(InternalId owner, std::size_t layer) -> std::vector<InternalId>&
        {
            auto [it, created] = outgoing.try_emplace({owner, layer});
            if (created)
                it->second = backing(owner, layer).out;
            return it->second;
        }

        void prepare()
        {
            std::erase_if(outgoing, [&](const auto& entry) {
                const auto& [key, links] = entry;
                return backing(key.first, key.second).out == links;
            });
            for (const auto& [key, updated] : outgoing) {
                const auto [owner, layer] = key;
                const auto& original = backing(owner, layer).out;
                for (const auto peer : original) {
                    if (!std::ranges::contains(updated, peer))
                        removed.push_back({owner, peer, layer});
                }
                for (const auto peer : updated) {
                    if (!std::ranges::contains(original, peer)) {
                        added.push_back({owner, peer, layer});
                        ++required[{peer, layer}];
                    }
                }
            }
        }

        void reserve_reverse()
        {
            for (const auto& [key, count] : required) {
                auto& reverse = backing(key.first, key.second).in;
                if (count > reverse.max_size() - reverse.size())
                    throw std::length_error("Mutable HNSW incoming list capacity exhausted");
                const auto needed = reverse.size() + count;
                if (needed > reverse.capacity()) {
                    const auto extra = std::min(std::max(reverse.size(), std::size_t{1}),
                                                reverse.max_size() - reverse.size());
                    reverse.reserve(std::max(needed, reverse.size() + extra));
                }
            }
        }

        // The fresh node, if any, is in nodes by the time we publish the edits.
        void publish(std::uint64_t revision) noexcept
        {
            for (const auto [from, to, layer] : removed) {
                auto& reverse = state.nodes[to].layers[layer].in;
                const auto position = std::ranges::find(reverse, from);
                assert(position != reverse.end());
                *position = reverse.back();
                reverse.pop_back();
                state.nodes[to].link_revision = revision;
            }
            for (const auto [from, to, layer] : added) {
                state.nodes[to].layers[layer].in.push_back(from);
                state.nodes[to].link_revision = revision;
            }
            for (auto& [key, updated] : outgoing) {
                state.nodes[key.first].layers[key.second].out.swap(updated);
                state.nodes[key.first].link_revision = revision;
            }
        }

        State& state;
        std::optional<InternalId> fresh_id;
        Node fresh;
        std::map<Key, std::vector<InternalId>> outgoing;
        std::map<Key, std::size_t> required;
        std::vector<Edge> removed;
        std::vector<Edge> added;
    };

    State(VectorStore&& rows, HnswSearchContext&& scratch, MutableHnswOptions parameters)
        : store(std::move(rows)), construction(std::move(scratch)), options(parameters),
          random(options.graph.seed), kernel(L2Simd::kernel()) {}

    auto score(const float* a, const float* b) const noexcept -> float
    {
        return kernel(a, b, store.padded_dim());
    }

    auto cap(std::size_t layer) const noexcept -> std::size_t
    {
        return layer == 0 ? 2 * options.graph.m : options.graph.m;
    }

    auto highest(std::optional<InternalId> excluded = {}) const noexcept -> std::optional<InternalId>
    {
        for (const auto& bucket : level_buckets | std::views::reverse) {
            if (!bucket.empty() && bucket.back() != excluded)
                return bucket.back();
            if (bucket.size() > 1)
                return bucket[bucket.size() - 2];
        }
        return {};
    }

    void detach(Mutation& plan, InternalId victim)
    {
        const auto& layers = nodes[victim].layers;
        const auto by_external_id = [&](InternalId a, InternalId b) {
            return nodes[a].external_id < nodes[b].external_id;
        };
        for (std::size_t level = 0; level < layers.size(); ++level) {
            const auto& layer = layers[level];
            std::vector<InternalId> predecessors = layer.in;
            std::sort(predecessors.begin(), predecessors.end(), by_external_id);
            plan.edit(victim, level).clear();

            // Fill the vacated slot, prioritizing a former successor with no other incoming link.
            std::vector<InternalId> rescued;
            for (const auto owner : predecessors) {
                auto& links = plan.edit(owner, level);
                std::erase(links, victim);
                const auto* row = store.get(owner);
                std::optional<Candidate> nearest;
                bool nearest_needs_ingress = false;
                for (const auto target : layer.out) {
                    if (target == owner || std::ranges::contains(links, target))
                        continue;
                    const bool needs_ingress = nodes[target].layers[level].in.size() == 1 &&
                                               !std::ranges::contains(rescued, target);
                    const Candidate candidate{score(row, store.get(target)), target};
                    if (!nearest || needs_ingress > nearest_needs_ingress ||
                        (needs_ingress == nearest_needs_ingress && candidate < *nearest)) {
                        nearest = candidate;
                        nearest_needs_ingress = needs_ingress;
                    }
                }
                if (nearest) {
                    links.push_back(nearest->id);
                    if (nearest_needs_ingress)
                        rescued.push_back(nearest->id);
                }
            }
        }
    }

    void connect(Mutation& plan, InternalId id, std::size_t height, const float* row,
                 std::optional<InternalId> start, std::size_t count)
    {
        if (!start)
            return;

        const auto links = [&](InternalId owner, std::size_t layer) { return plan.links(owner, layer); };
        const auto measure = [&](InternalId other) { return score(row, store.get(other)); };
        const auto top = nodes[*start].layers.size() - 1;
        const auto first = std::min(top, height);
        auto current = detail::HnswTraversal::descend({measure(*start), *start}, top, first, links, measure);
        const auto vector_at = [&](InternalId peer) { return peer == id ? row : store.get(peer); };
        const auto metric = [&](const float* a, const float* b) { return score(a, b); };

        for (auto level = first;; --level) {
            auto& best = detail::HnswTraversal::search_layer(current, level,
                std::min(count, options.graph.ef_construction), nodes.size(), construction, links, measure);
            std::sort_heap(best.begin(), best.end());
            current = best.front();
            auto& selected = plan.edit(id, level);
            detail::HnswTraversal::select_neighbors(best, options.graph.m, selected, vector_at, metric);

            for (const auto neighbor : selected) {
                auto& back = plan.edit(neighbor, level);
                if (back.size() < cap(level)) {
                    back.push_back(id);
                    continue;
                }
                const auto* other = store.get(neighbor);
                best.clear();
                for (const auto peer : back)
                    best.push_back({score(other, store.get(peer)), peer});
                best.push_back({score(other, row), id});
                std::sort(best.begin(), best.end());
                detail::HnswTraversal::select_neighbors(best, cap(level), back, vector_at, metric);
            }

            // Keep an ingress even when every reciprocal list prunes the new node.
            if (std::ranges::none_of(selected, [&](InternalId neighbor) {
                    return std::ranges::contains(links(neighbor, level), id);
                })) {
                auto& back = plan.edit(selected.front(), level);
                if (back.size() == cap(level)) {
                    const auto* neighbor = store.get(selected.front());
                    const auto worst = std::ranges::max_element(back, {}, [&](InternalId peer) {
                        return score(neighbor, store.get(peer));
                    });
                    *worst = id;
                } else {
                    back.push_back(id);
                }
            }
            if (level == 0)
                break;
        }
    }

    auto prepare_vector(std::span<const float> vector) -> std::expected<const float*, IndexError>
    {
        if (vector.size() != store.dim())
            return std::unexpected(IndexError::DimensionMismatchError);
        if (!detail::finite_vector(vector))
            return std::unexpected(IndexError::InvalidVectorError);
        return construction.query_.prepare_query(vector);
    }

    auto insert(Writer& writer, ExternalId external_id, std::span<const float> vector, const float* row)
        -> std::expected<void, IndexError>
    {
        if (free_slots.empty() && (!std::in_range<InternalId>(nodes.size()) || nodes.size() == nodes.max_size()))
            return std::unexpected(IndexError::IdExhaustedError);

        const bool reuse = !free_slots.empty();
        const auto slot = reuse ? free_slots.back() : static_cast<InternalId>(nodes.size());
        auto next_random = random;
        const auto level = detail::sample_level(next_random, options.graph.m);
        Mutation plan{*this};
        plan.fresh_id = slot;
        plan.fresh.external_id = external_id;
        plan.fresh.layers.resize(level + 1);
        connect(plan, slot, level, row, entry, ids.size());
        plan.prepare();
        writer.commit();
        plan.reserve_reverse();
        if (!reuse)
            reserve_one(nodes);
        if (level_buckets.size() <= level)
            level_buckets.resize(level + 1);
        auto& bucket = level_buckets[level];
        reserve_one(bucket);

        const auto mapping = ids.emplace(external_id, slot).first;
        if (reuse) {
            store.overwrite(slot, vector);
            free_slots.pop_back();
            nodes[slot] = std::move(plan.fresh);
        } else {
            try {
                const auto appended = store.append(vector);
                if (!appended) {
                    ids.erase(mapping);
                    return std::unexpected(appended.error());
                }
                assert(*appended == slot);
            } catch (...) {
                ids.erase(mapping);
                throw;
            }
            nodes.push_back(std::move(plan.fresh));
        }

        const auto revision = next_revision();
        nodes[slot].row_revision = revision;
        nodes[slot].link_revision = revision;
        plan.publish(revision);
        last_row_edit.reset();
        nodes[slot].bucket_position = bucket.size();
        bucket.push_back(slot);
        if (!entry || nodes[*entry].layers.size() <= level)
            entry = slot;
        random = next_random;
        return {};
    }

    void relink(Writer& writer, InternalId slot, std::span<const float> vector, const float* row,
                ExternalId new_id)
    {
        auto& node = nodes[slot];
        Mutation plan{*this};
        detach(plan, slot);
        const auto start = entry == slot ? highest(slot) : entry;
        connect(plan, slot, node.layers.size() - 1, row, start, ids.size() - 1);
        plan.prepare();
        writer.commit();
        plan.reserve_reverse();

        if (node.external_id != new_id) {
            // Allocate the new map entry before any logical changes.
            ids.emplace(new_id, slot);
            ids.erase(node.external_id);
            node.external_id = new_id;
        }
        store.overwrite(slot, vector);
        node.row_revision = next_revision();
        node.link_revision = node.row_revision;
        plan.publish(node.row_revision);
        last_row_edit.reset();
        node.motion = 0.0;
        node.motion_limit = 0.0;
        node.row_updates = 0;
    }

    auto next_revision() noexcept -> std::uint64_t
    {
        if (revision == std::numeric_limits<std::uint64_t>::max()) {
            certificates.clear();
            return revision;
        }
        return ++revision;
    }

    auto interval_tolerance() const noexcept -> double
    {
        return 16.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(store.dim() + 1);
    }

    auto cached_limit(InternalId id, std::span<const float> vector, const float* padded, double motion) const -> double
    {
        const auto& node = nodes[id];
        if (certificates.empty() || id == entry || node.motion + motion > node.motion_limit)
            return 0.0;
        const auto& certificate = certificates[id % certificates.size()];
        if (certificate.owner != id || certificate.link_revision != node.link_revision ||
            std::ranges::any_of(certificate.dependencies, [&](const auto& dependency) {
                return nodes[dependency.first].row_revision != dependency.second;
            }))
            return 0.0;

        const auto tolerance = interval_tolerance();
        const auto steps = static_cast<double>(store.padded_dim()) + 4.0;
        const auto relative_error = steps * std::numeric_limits<float>::epsilon();
        const auto absolute_error = steps * std::numeric_limits<float>::min();
        for (const auto& probe : certificate.probes) {
            const auto* probe_row = store.get(probe.id);
            const auto estimate = static_cast<double>(score(padded, probe_row));
            if (relative_error < 1.0 && std::isfinite(estimate) &&
                ((estimate - absolute_error) / (1.0 + relative_error)) * (1.0 - tolerance) > probe.lower &&
                ((estimate + absolute_error) / (1.0 - relative_error)) * (1.0 + tolerance) < probe.upper)
                continue;
            const auto distance = squared_l2_double(vector, probe_row);
            if (!(distance * (1.0 - tolerance) > probe.lower &&
                  distance * (1.0 + tolerance) < probe.upper))
                return 0.0;
        }
        return node.motion_limit;
    }

    void remember_intervals(InternalId id, std::span<const float> vector)
    {
        const auto& node = nodes[id];
        if (!certificates.empty()) {
            auto& previous = certificates[id % certificates.size()];
            if (previous.owner == id)
                previous.owner.reset();
        }
        // Build lazily for hot rows. Exponential spacing bounds repeated misses
        // when edits to nearby documents continually invalidate the certificate.
        if (!options.cache_row_intervals || last_row_edit != id || node.row_updates < 2 ||
            !std::has_single_bit(node.row_updates) ||
            revision == std::numeric_limits<std::uint64_t>::max())
            return;

        constexpr std::size_t cache_slots = 512;
        const auto& layer = node.layers.front();
        RowCertificate certificate;
        certificate.owner = id;
        certificate.link_revision = node.link_revision;
        for (const auto peer : layer.in)
            certificate.dependencies.emplace_back(peer, nodes[peer].row_revision);
        for (const auto peer : layer.out)
            certificate.dependencies.emplace_back(peer, nodes[peer].row_revision);
        std::ranges::sort(certificate.dependencies);
        const auto duplicates = std::ranges::unique(certificate.dependencies);
        certificate.dependencies.erase(duplicates.begin(), duplicates.end());

        // Preserve the ordering against every incident endpoint, including the ones
        // that supplied no old progress route. Later accepted rows keep these same bands.
        const auto tolerance = interval_tolerance();
        for (const auto probe : layer.out) {
            const std::span query{store.get(probe), store.dim()};
            const auto score = squared_l2_double(query, vector.data());
            RowCertificate::Probe band{-1.0, std::numeric_limits<double>::infinity(), probe};
            for (const auto& [peer, stamp] : certificate.dependencies) {
                static_cast<void>(stamp);
                const auto peer_score = squared_l2_double(query, store.get(peer));
                const auto low = peer_score * (1.0 - tolerance);
                const auto high = peer_score * (1.0 + tolerance);
                if (high < score * (1.0 - tolerance))
                    band.lower = std::max(band.lower, high);
                else if (low > score * (1.0 + tolerance))
                    band.upper = std::min(band.upper, low);
                else
                    return;
            }
            certificate.probes.push_back(band);
        }
        if (certificates.empty())
            certificates.resize(cache_slots);
        certificates[id % certificates.size()] = std::move(certificate);
    }

    // Return a motion limit on acceptance. Zero means the graph must be relinked.
    auto row_only_limit(InternalId id, std::span<const float> vector, double motion) const -> double
    {
        constexpr std::size_t max_degree = 32;
        const auto& node = nodes[id];
        if (!options.row_only_upserts || node.layers.size() != 1 || id == entry)
            return 0.0;
        const auto& layer = node.layers.front();
        if (layer.in.empty() || layer.out.empty() ||
            layer.in.size() > max_degree || layer.out.size() > max_degree)
            return 0.0;

        const std::span old_row{store.get(id), store.dim()};
        const auto count = layer.out.size();
        std::array<double, max_degree> old_scores;
        std::array<const float*, max_degree> probes;
        for (std::size_t i = 0; i < count; ++i) {
            probes[i] = store.get(layer.out[i]);
            old_scores[i] = squared_l2_double(old_row, probes[i]);
        }
        const auto nearest = *std::ranges::min_element(std::span{old_scores}.first(count));
        if (nearest == 0.0)
            return 0.0;
        const auto limit = node.motion_limit == 0.0 ? 0.05 * std::sqrt(nearest) : node.motion_limit;
        if (node.motion + motion > limit)
            return 0.0;

        const auto tolerance = interval_tolerance();
        std::array<std::uint32_t, max_degree> cached{};
        std::array<std::array<double, max_degree>, max_degree> probe_scores;
        std::span<const float> first_supported;
        bool distinct_probes = false;
        for (std::size_t i = 0; i < count; ++i) {
            const auto old = old_scores[i];
            const std::span query{probes[i], store.dim()};
            const auto replacement = squared_l2_double(query, vector.data());
            const auto old_low = old * (1.0 - tolerance);
            const auto old_high = old * (1.0 + tolerance);
            const auto new_low = replacement * (1.0 - tolerance);
            const auto new_high = replacement * (1.0 + tolerance);
            const bool upper_safe = new_high < old_low;
            bool has_predecessor = false;
            bool crosses_upper = false;

            // A move toward a probe already satisfies the upper bound.
            // Find one old predecessor to establish that this probe has a route.
            for (const auto source : layer.in) {
                const auto distance = squared_l2_double(query, store.get(source));
                has_predecessor |= distance > old_high;
                if (upper_safe && has_predecessor)
                    break;
                crosses_upper |= distance >= old_low && distance <= new_high;
            }
            if (!has_predecessor)
                continue;
            if (crosses_upper || new_low == 0.0)
                return 0.0;

            // A move away from a probe already satisfies the lower bound.
            // Cache the symmetric exit distances only when that bound needs checking.
            if (new_low <= old_high) {
                for (std::size_t j = 0; j < count; ++j) {
                    if (i == j)
                        continue;
                    const auto bit = std::uint32_t{1} << j;
                    if ((cached[i] & bit) == 0) {
                        const auto distance = squared_l2_double(query, probes[j]);
                        probe_scores[i][j] = distance;
                        probe_scores[j][i] = distance;
                        cached[i] |= bit;
                        cached[j] |= std::uint32_t{1} << i;
                    }
                    const auto distance = probe_scores[i][j];
                    if (distance <= old_high && distance >= new_low)
                        return 0.0;
                }
            }
            if (first_supported.empty())
                first_supported = query;
            else if (!distinct_probes)
                distinct_probes = !std::ranges::equal(first_supported, query);
        }
        return distinct_probes ? limit : 0.0;
    }

    std::mutex writer_mutex;
    mutable std::shared_mutex mutex;
    std::atomic<bool> publishing{false};
    VectorStore store;
    HnswSearchContext construction;
    MutableHnswOptions options;
    std::mt19937 random;
    decltype(&l2_squared_simd) kernel;
    std::unordered_map<ExternalId, InternalId> ids;
    std::vector<Node> nodes;
    std::vector<InternalId> free_slots;
    std::vector<std::vector<InternalId>> level_buckets;
    std::optional<InternalId> entry;
    std::vector<RowCertificate> certificates;
    std::optional<InternalId> last_row_edit;
    std::uint64_t revision{};
    std::size_t cache_hits{};
};

MutableHnswIndex::MutableHnswIndex(std::unique_ptr<State> state) noexcept : state_(std::move(state)) {}
MutableHnswIndex::MutableHnswIndex(MutableHnswIndex&&) noexcept = default;
auto MutableHnswIndex::operator=(MutableHnswIndex&&) noexcept -> MutableHnswIndex& = default;
MutableHnswIndex::~MutableHnswIndex() = default;

auto MutableHnswIndex::create(std::size_t dim, MutableHnswOptions options)
    -> std::expected<MutableHnswIndex, IndexError>
{
    if (!detail::valid_hnsw_options(options.graph))
        return std::unexpected(IndexError::InvalidOptionsError);
    auto store = VectorStore::create(dim);
    if (!store)
        return std::unexpected(store.error());
    auto construction = HnswSearchContext::create(dim);
    if (!construction)
        return std::unexpected(construction.error());
    return MutableHnswIndex{std::make_unique<State>(std::move(*store), std::move(*construction), options)};
}

auto MutableHnswIndex::insert(ExternalId id, std::span<const float> vector) -> std::expected<void, IndexError>
{
    if (!state_)
        return std::unexpected(IndexError::InvalidStateError);
    auto& state = *state_;
    State::Writer writer(state);
    const auto row = state.prepare_vector(vector);
    if (!row)
        return std::unexpected(row.error());
    if (state.ids.contains(id))
        return std::unexpected(IndexError::DuplicateIdError);
    return state.insert(writer, id, vector, *row);
}

auto MutableHnswIndex::get(ExternalId id) const -> std::expected<std::vector<float>, IndexError>
{
    if (!state_)
        return std::unexpected(IndexError::InvalidStateError);
    const auto& state = *state_;
    const auto lock = state.read_lock();
    const auto mapping = state.ids.find(id);
    if (mapping == state.ids.end())
        return std::unexpected(IndexError::InvalidIdError);
    const auto* row = state.store.get(mapping->second);
    return std::vector<float>(row, row + dim());
}

auto MutableHnswIndex::upsert(ExternalId id, std::span<const float> vector)
    -> std::expected<UpsertResult, IndexError>
{
    if (!state_)
        return std::unexpected(IndexError::InvalidStateError);
    auto& state = *state_;
    State::Writer writer(state);
    const auto row = state.prepare_vector(vector);
    if (!row)
        return std::unexpected(row.error());
    const auto mapping = state.ids.find(id);
    if (mapping == state.ids.end()) {
        const auto inserted = state.insert(writer, id, vector, *row);
        if (!inserted)
            return std::unexpected(inserted.error());
        return UpsertResult::Inserted;
    }

    const auto slot = mapping->second;
    const auto* old = state.store.get(slot);
    if (std::memcmp(vector.data(), old, vector.size_bytes()) == 0)
        return UpsertResult::Unchanged;

    auto& node = state.nodes[slot];
    if (state.options.row_only_upserts) {
        const auto motion = std::sqrt(squared_l2_double(vector, old));
        const auto cached = state.cached_limit(slot, vector, *row, motion);
        const auto limit = cached > 0.0 ? cached : state.row_only_limit(slot, vector, motion);
        if (limit > 0.0) {
            if (cached == 0.0)
                state.remember_intervals(slot, vector);
            writer.commit();
            state.store.overwrite(slot, vector);
            node.motion += motion;
            node.motion_limit = limit;
            node.row_revision = state.next_revision();
            ++node.row_updates;
            state.last_row_edit = slot;
            state.cache_hits += cached > 0.0;
            return UpsertResult::RowOnly;
        }
    }

    state.relink(writer, slot, vector, *row, id);
    return UpsertResult::Relinked;
}

auto MutableHnswIndex::replace(ExternalId old_id, ExternalId new_id, std::span<const float> vector)
    -> std::expected<void, IndexError>
{
    if (!state_)
        return std::unexpected(IndexError::InvalidStateError);
    auto& state = *state_;
    State::Writer writer(state);
    const auto row = state.prepare_vector(vector);
    if (!row)
        return std::unexpected(row.error());
    const auto mapping = state.ids.find(old_id);
    if (mapping == state.ids.end())
        return std::unexpected(IndexError::InvalidIdError);
    if (old_id != new_id && state.ids.contains(new_id))
        return std::unexpected(IndexError::DuplicateIdError);
    state.relink(writer, mapping->second, vector, *row, new_id);
    return {};
}

auto MutableHnswIndex::erase(ExternalId id) -> bool
{
    if (!state_)
        return false;
    auto& state = *state_;
    State::Writer writer(state);
    const auto mapping = state.ids.find(id);
    if (mapping == state.ids.end())
        return false;
    const auto slot = mapping->second;
    auto& node = state.nodes[slot];
    auto& bucket = state.level_buckets[node.layers.size() - 1];

    State::Mutation plan{state};
    state.detach(plan, slot);
    plan.prepare();
    writer.commit();
    plan.reserve_reverse();
    reserve_one(state.free_slots);

    plan.publish(state.next_revision());
    state.ids.erase(mapping);
    state.nodes[bucket.back()].bucket_position = node.bucket_position;
    bucket[node.bucket_position] = bucket.back();
    bucket.pop_back();
    node = {};
    state.free_slots.push_back(slot);
    state.last_row_edit.reset();
    if (state.entry == slot)
        state.entry = state.highest();
    return true;
}

auto MutableHnswIndex::search(std::span<const float> query, std::size_t k, HnswSearchContext& ctx,
                            HnswSearchOptions options) const
    -> std::expected<std::vector<SearchResult>, IndexError>
{
    if (!state_)
        return std::unexpected(IndexError::InvalidStateError);
    if (query.size() != dim() || ctx.query_.dim() != dim())
        return std::unexpected(IndexError::DimensionMismatchError);
    if (options.ef_search == 0)
        return std::unexpected(IndexError::InvalidOptionsError);
    if (!detail::finite_vector(query))
        return std::unexpected(IndexError::InvalidVectorError);
    const auto prepared = ctx.query_.prepare_query(query);
    if (!prepared)
        return std::unexpected(prepared.error());

    const auto& state = *state_;
    const auto lock = state.read_lock();
    if (k == 0 || !state.entry)
        return std::vector<SearchResult>{};
    const auto links = [&](InternalId id, std::size_t level) -> std::span<const InternalId> {
        return state.nodes[id].layers[level].out;
    };
    const auto measure = [&](InternalId id) { return state.score(*prepared, state.store.get(id)); };
    const auto start = *state.entry;
    const auto entry = detail::HnswTraversal::descend({measure(start), start},
        state.nodes[start].layers.size() - 1, 0, links, measure);
    const auto ef = std::min(std::max(k, options.ef_search), state.ids.size());
    const std::span candidates{detail::HnswTraversal::search_layer(entry, 0, ef, state.nodes.size(),
                                                                 ctx, links, measure)};
    const auto nearest = candidates.first(std::min(k, candidates.size()));
    std::partial_sort(candidates.begin(), nearest.end(), candidates.end(),
                      [&](const Candidate& a, const Candidate& b) {
        if (a.distance != b.distance)
            return a.distance < b.distance;
        return state.nodes[a.id].external_id < state.nodes[b.id].external_id;
    });
    std::vector<SearchResult> results;
    results.reserve(nearest.size());
    for (const auto& candidate : nearest)
        results.push_back({state.nodes[candidate.id].external_id, candidate.distance});
    return results;
}

auto MutableHnswIndex::size() const -> std::size_t
{
    if (!state_)
        return 0;
    const auto lock = state_->read_lock();
    return state_->ids.size();
}

auto MutableHnswIndex::slot_count() const -> std::size_t
{
    if (!state_)
        return 0;
    const auto lock = state_->read_lock();
    return state_->nodes.size();
}

auto MutableHnswIndex::dim() const noexcept -> std::size_t
{
    return state_ ? state_->store.dim() : 0;
}

auto MutableHnswIndex::cached_row_updates() const -> std::size_t
{
    if (!state_)
        return 0;
    const auto lock = state_->read_lock();
    return state_->cache_hits;
}

auto MutableHnswIndex::check_invariants() const -> bool
{
    if (!state_)
        return true;
    const auto& state = *state_;
    const auto lock = state.read_lock();
    if (state.nodes.size() != state.store.size() ||
        state.nodes.size() != state.ids.size() + state.free_slots.size() ||
        state.entry.has_value() != !state.ids.empty())
        return false;

    std::vector<bool> accounted(state.nodes.size());
    for (const auto slot : state.free_slots) {
        if (slot >= state.nodes.size() || accounted[slot] || !state.nodes[slot].layers.empty())
            return false;
        accounted[slot] = true;
    }
    for (std::size_t level = 0; level < state.level_buckets.size(); ++level) {
        const auto& bucket = state.level_buckets[level];
        for (std::size_t i = 0; i < bucket.size(); ++i) {
            const auto slot = bucket[i];
            if (slot >= state.nodes.size() || accounted[slot])
                return false;
            const auto& node = state.nodes[slot];
            const auto mapping = state.ids.find(node.external_id);
            if (node.layers.size() != level + 1 || node.bucket_position != i ||
                mapping == state.ids.end() || mapping->second != slot)
                return false;
            accounted[slot] = true;
        }
    }
    if (std::ranges::find(accounted, false) != accounted.end())
        return false;
    if (state.entry && (*state.entry >= state.nodes.size() || state.nodes[*state.entry].layers.empty() ||
                        state.nodes[*state.entry].layers.size() != state.nodes[*state.highest()].layers.size()))
        return false;

    for (std::size_t slot = 0; slot < state.nodes.size(); ++slot) {
        const auto& layers = state.nodes[slot].layers;
        for (std::size_t level = 0; level < layers.size(); ++level) {
            const auto& layer = layers[level];
            if (layer.out.size() > state.cap(level))
                return false;
            const auto has_reverse = [&](InternalId other, bool outgoing) {
                if (other == slot || other >= state.nodes.size() || state.nodes[other].layers.size() <= level)
                    return false;
                const auto& peer = state.nodes[other].layers[level];
                return std::ranges::count(outgoing ? peer.in : peer.out, slot) == 1;
            };
            if (!std::ranges::all_of(layer.out, [&](InternalId peer) { return has_reverse(peer, true); }) ||
                !std::ranges::all_of(layer.in, [&](InternalId peer) { return has_reverse(peer, false); }))
                return false;
        }
    }
    return true;
}

} // namespace neohnsw
