#include <neohnsw/brute_force.hpp>
#include <neohnsw/io.hpp>
#include <neohnsw/mutable_hnsw.hpp>

#if defined(NEOHNSW_COMPARE_HNSWLIB)
#include <hnswlib/hnswlib.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Dataset = neohnsw::VectorDataset<float>;
using neohnsw::ExternalId;
constexpr std::size_t dim = 768;
constexpr std::size_t k = 10;
constexpr std::size_t hot_count = 128;

auto load_prefix(const std::filesystem::path& path, std::size_t exact_rows) -> Dataset
{
    const auto bytes = std::filesystem::file_size(path);
    constexpr auto header_bytes = 2 * sizeof(std::uint32_t);
    constexpr auto row_bytes = dim * sizeof(float);
    static_assert(std::endian::native == std::endian::little);

    if (bytes != header_bytes + exact_rows * row_bytes)
        throw std::runtime_error("Unexpected Wikipedia slice size");

    std::ifstream input(path, std::ios::binary);
    std::array<std::uint32_t, 2> header{};
    input.read(reinterpret_cast<char*>(header.data()), header_bytes);
    if (!input || header[0] < exact_rows || header[1] != dim)
        throw std::runtime_error("Invalid Big ANN header");

    Dataset data{.dim = dim, .count = exact_rows, .data = std::vector<float>(exact_rows * dim)};
    input.read(reinterpret_cast<char*>(data.data.data()), static_cast<std::streamsize>(exact_rows * row_bytes));
    if (!input)
        throw std::runtime_error("Truncated Wikipedia data");

    // The source benchmark uses inner product. Compare normalized vectors using squared L2.
    // Normalize directly to avoid duplicating all pages in the loader.
    for (std::size_t i = 0; i < exact_rows; ++i) {
        auto values = data.row(i);
        double sum = 0.0;
        for (const double value : values)
            sum += value * value;

        if (sum == 0.0 || !std::isfinite(sum))
            throw std::runtime_error("Invalid Wikipedia embedding");

        const auto inverse = 1.0 / std::sqrt(sum);
        for (auto& value : values)
            value = static_cast<float>(value * inverse);
    }

    return data;
}

struct Write {
    enum class Kind {
        Edit,
        Rewrite,
        Replace,
    };

    Kind kind;
    ExternalId id;
    ExternalId replacement;
    std::array<float, dim> values;
};

struct Trace {
    std::vector<Write> writes;
    std::vector<ExternalId> final_ids;
    Dataset final_rows;
};

auto make_trace(const Dataset& base, std::size_t live, std::size_t count, std::string_view workload) -> Trace
{
    if (live < 2 * hot_count || live >= base.count || count > base.count - live)
        throw std::runtime_error("Live size or operation count exceeds the slice");

    const auto initial_rows = std::span{base.data}.first(live * dim);
    Trace trace{
        .writes = {},
        .final_ids = std::vector<ExternalId>(live),
        .final_rows = {dim, live, {initial_rows.begin(), initial_rows.end()}},
    };
    trace.writes.reserve(count);
    std::iota(trace.final_ids.begin(), trace.final_ids.end(), 0);

    std::mt19937 random{42};
    std::uniform_int_distribution<std::size_t> hot{0, hot_count - 1};
    std::uniform_int_distribution<std::size_t> cold{hot_count, live - 1};
    const bool fifo = workload == "fifo";
    const bool burst = workload == "burst";
    const auto spare_rows = base.count - live;

    const auto choose_kind = [&](std::size_t i) {
        if (fifo || i % 10 >= 8)
            return Write::Kind::Replace;
        if (i % 10 < 7)
            return Write::Kind::Edit;
        return Write::Kind::Rewrite;
    };

    const auto choose_slot = [&](std::size_t i, Write::Kind kind) {
        if (fifo)
            return i % live;
        if (burst)
            return (i / 32) % hot_count;
        return kind == Write::Kind::Edit ? hot(random) : cold(random);
    };

    for (std::size_t i = 0; i < count; ++i) {
        const auto kind = workload == "local" || burst ? Write::Kind::Edit : choose_kind(i);
        const auto slot = choose_slot(i, kind);
        const bool editing = kind == Write::Kind::Edit;

        auto current = trace.final_rows.row(slot);
        const auto other = base.row(live + (editing ? slot % spare_rows : i));
        Write write{.kind = kind, .id = trace.final_ids[slot], .replacement = live + i, .values = {}};
        const auto step = burst ? 0.00015f : 0.0005f;

        for (std::size_t d = 0; d < dim; ++d)
            write.values[d] = editing ? std::lerp(current[d], other[d], step) : other[d];

        if (kind == Write::Kind::Replace)
            trace.final_ids[slot] = write.replacement;
        std::ranges::copy(write.values, current.begin());
        trace.writes.push_back(std::move(write));
    }

    return trace;
}

struct Neo {
    Neo(bool planning, bool cache, bool replace_in_one_write)
        : index(neohnsw::MutableHnswIndex::create(dim,
            {.graph = {}, .concurrent_planning = planning, .cache_row_intervals = cache}).value()),
          fused(replace_in_one_write) {}

    void add(ExternalId id, std::span<const float> vector) { index.insert(id, vector).value(); }

    auto write(const Write& update) -> bool
    {
        if (update.kind == Write::Kind::Replace) {
            if (fused) {
                index.replace(update.id, update.replacement, update.values).value();
                return false;
            }
            if (!index.erase(update.id))
                throw std::runtime_error("Expected live document");
            add(update.replacement, update.values);
            return false;
        }
        return index.upsert(update.id, update.values).value() == neohnsw::UpsertResult::RowOnly;
    }

    auto reader(std::size_t ef) const
    {
        return [this, ef, ctx = neohnsw::HnswSearchContext::create(dim).value()]
            (std::span<const float> q) mutable { return index.search(q, k, ctx, {.ef_search = ef}).value(); };
    }

    void validate(std::size_t live) const
    {
        if (index.size() != live || index.slot_count() != live || !index.check_invariants())
            throw std::runtime_error("NeoHNSW graph or slot invariant failed");
    }

    auto get(ExternalId id) const { return index.get(id).value(); }
    auto cached() const { return index.cached_row_updates(); }

    neohnsw::MutableHnswIndex index;
    bool fused;
};

#if defined(NEOHNSW_COMPARE_HNSWLIB)
struct Hnswlib {
    Hnswlib(std::size_t live, bool admit_writer)
        : space(dim), index(&space, live, 16, 200, 42, true), writer_admission(admit_writer) {}
    void add(ExternalId id, std::span<const float> vector) { index.addPoint(vector.data(), id, true); }
    auto write(const Write& update) -> bool
    {
        // Match NeoHNSW's writer admission during the exclusive portion.
        struct Admission {
            std::atomic<bool>* pending;
            explicit Admission(std::atomic<bool>* flag) : pending(flag)
            {
                if (pending)
                    pending->store(true);
            }
            ~Admission()
            {
                if (pending) {
                    pending->store(false);
                    pending->notify_all();
                }
            }
        } pending(writer_admission ? &publication_pending : nullptr);
        const std::unique_lock lock(mutex);
        if (update.kind == Write::Kind::Replace) {
            index.markDelete(update.id);
            add(update.replacement, update.values);
        } else {
            index.addPoint(update.values.data(), update.id, false);
        }
        return false;
    }
    auto reader(std::size_t ef)
    {
        index.setEf(ef);
        return [this](std::span<const float> q) {
            const auto lock = read_lock();
            auto found = index.searchKnn(q.data(), k);
            std::vector<neohnsw::SearchResult> result;
            result.reserve(found.size());
            while (!found.empty()) {
                const auto [distance, id] = found.top();
                found.pop();
                result.push_back({id, distance});
            }
            return result;
        };
    }
    void validate(std::size_t live)
    {
        if (index.getCurrentElementCount() != live || index.getDeletedCount() != 0)
            throw std::runtime_error("hnswlib replacement slot check failed");
    }
    auto get(ExternalId id) const { return index.getDataByLabel<float>(id); }
    auto cached() const { return std::size_t{0}; }

    auto read_lock() const -> std::shared_lock<std::shared_mutex>
    {
        if (!writer_admission)
            return std::shared_lock(mutex);
        for (;;) {
            publication_pending.wait(true);
            std::shared_lock lock(mutex);
            if (!publication_pending.load())
                return lock;
        }
    }

    hnswlib::L2Space space;
    hnswlib::HierarchicalNSW<float> index;
    bool writer_admission;
    mutable std::shared_mutex mutex;
    std::atomic<bool> publication_pending{false};
};
#endif

auto elapsed(Clock::time_point start, Clock::time_point end) -> double
{
    return std::chrono::duration<double, std::micro>(end - start).count();
}

void report(const char* label, std::vector<double>& values)
{
    if (values.empty())
        return;
    std::ranges::sort(values);
    const auto percentile = [&](std::size_t p) { return values[(values.size() * p - 1) / 100]; };

    std::printf("%s n=%zu p50=%.1f us p99=%.1f us\n", label, values.size(), percentile(50), percentile(99));
}

void replay(auto& index, const Dataset& base, const Dataset& queries, const Trace& trace,
            std::size_t live, std::size_t qps, std::size_t wps, std::size_t ef)
{
    constexpr std::size_t readers = 4;
    const auto start_build = Clock::now();
    for (std::size_t id = 0; id < live; ++id)
        index.add(id, base.row(id));
    std::printf("build_s=%.3f\n", elapsed(start_build, Clock::now()) / 1e6);

    const auto queries_count = trace.writes.size() * qps / wps;
    const auto interval = [](std::size_t i, std::size_t rate) {
        return std::chrono::nanoseconds(i * 1'000'000'000u / rate);
    };

    Clock::time_point epoch;
    std::barrier launch(readers + 1, [&]() noexcept { epoch = Clock::now(); });
    std::array<std::vector<double>, readers> read_times;
    std::array<std::jthread, readers> workers;

    for (std::size_t lane = 0; lane < readers; ++lane) {
        auto search = index.reader(ef);
        workers[lane] = std::jthread([&, lane, search = std::move(search)]() mutable {
            auto& samples = read_times[lane];
            samples.reserve(queries_count / readers + 1);
            launch.arrive_and_wait();

            for (auto i = lane; i < queries_count; i += readers) {
                const auto due = epoch + interval(i, qps);
                std::this_thread::sleep_until(due);

                auto results = search(queries.row(i % queries.count));
                if (results.size() != k)
                    std::terminate();
                samples.push_back(elapsed(due, Clock::now()));
            }
        });
    }

    std::array<std::vector<double>, 3> write_times;
    std::array<std::vector<double>, 3> write_service;
    for (auto& samples : write_times)
        samples.reserve(trace.writes.size());
    for (auto& samples : write_service)
        samples.reserve(trace.writes.size());

    std::size_t fast = 0;
    launch.arrive_and_wait();
    for (std::size_t i = 0; i < trace.writes.size(); ++i) {
        const auto due = epoch + interval(i, wps);
        std::this_thread::sleep_until(due);

        const auto& write = trace.writes[i];
        const auto began = Clock::now();
        fast += index.write(write);
        const auto ended = Clock::now();

        const auto kind = static_cast<std::size_t>(write.kind);
        write_times[kind].push_back(elapsed(due, ended));
        write_service[kind].push_back(elapsed(began, ended));
    }

    for (auto& worker : workers)
        worker.join();
    std::printf("mixed_s=%.3f row_only=%zu cached=%zu\n",
                elapsed(epoch, Clock::now()) / 1e6, fast, index.cached());

    std::vector<double> all_reads;
    for (const auto& samples : read_times)
        all_reads.insert(all_reads.end(), samples.begin(), samples.end());

    report("search", all_reads);
    report("edit", write_times[0]);
    report("rewrite", write_times[1]);
    report("delete+insert", write_times[2]);
    report("edit service", write_service[0]);
    report("rewrite service", write_service[1]);
    report("delete+insert service", write_service[2]);

    index.validate(live);

    auto exact = neohnsw::BruteForceIndex<neohnsw::L2Simd>::create(dim).value();
    auto exact_ctx = neohnsw::SearchContext::create(dim).value();

    for (std::size_t i = 0; i < live; ++i) {
        const auto id = trace.final_ids[i];
        const auto expected = trace.final_rows.row(i);
        if (!std::ranges::equal(index.get(id), expected))
            throw std::runtime_error("Stored vector differs from the replay oracle");
        exact.add(id, expected).value();
    }

    constexpr std::size_t evaluation_queries = 128;
    std::vector<std::vector<neohnsw::SearchResult>> truth;
    for (std::size_t i = 0; i < evaluation_queries; ++i)
        truth.push_back(exact.search(queries.row(i), k, exact_ctx).value());

    auto widths = std::vector<std::size_t>{32, 64, 96, 128, 192, ef};
    std::ranges::sort(widths);
    const auto duplicate_widths = std::ranges::unique(widths);
    widths.erase(duplicate_widths.begin(), duplicate_widths.end());

    for (const auto width : widths) {
        auto search = index.reader(width);
        std::size_t hits = 0;
        std::vector<double> times;

        for (std::size_t i = 0; i < evaluation_queries; ++i) {
            const auto start = Clock::now();
            const auto found = search(queries.row(i));
            times.push_back(elapsed(start, Clock::now()));
            for (const auto& expected : truth[i])
                hits += std::ranges::find(found, expected.id, &neohnsw::SearchResult::id) != found.end();
        }

        std::printf("ef=%zu recall@10=%.4f ", width, static_cast<double>(hits) / (k * evaluation_queries));
        report("checkpoint", times);
    }
}

auto number(std::string_view text) -> std::size_t
{
    std::size_t value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value == 0 || value > 100'000)
        throw std::runtime_error("Expected a positive integer up to 100000");
    return value;
}

} // namespace

int main(int argc, char** argv) try
{
    if (argc != 8 && argc != 9) {
        std::fprintf(stderr,
                     "Usage: bench_wikipedia_churn DATA_DIR old|publish|cached|neo|hnswlib|hnswlib-shared "
                     "LIVE WRITES QPS WPS EF [hot|fifo|local|burst]\n");
        return 1;
    }

    const std::filesystem::path directory{argv[1]};
    const std::string_view mode{argv[2]};
    const auto live = number(argv[3]);
    const auto writes = number(argv[4]);
    const auto qps = number(argv[5]);
    const auto wps = number(argv[6]);
    const auto ef = number(argv[7]);
    const std::string_view workload = argc == 9 ? argv[8] : "hot";

    if (workload != "hot" && workload != "fifo" && workload != "local" && workload != "burst")
        throw std::runtime_error("Expected workload hot, fifo, local, or burst");
    if (writes < 10 || writes * qps / wps < 4 || writes * qps / wps > 2'000'000)
        throw std::runtime_error("Use at least 10 writes and between 4 and 2000000 queries");

    const auto base = load_prefix(directory / "base.bin", 100'000);
    const auto queries = load_prefix(directory / "queries.bin", 512);
    const auto trace = make_trace(base, live, writes, workload);

    std::printf("mode=%s workload=%.*s live=%zu writes=%zu offered_qps=%zu offered_wps=%zu ef=%zu\n",
                argv[2], static_cast<int>(workload.size()), workload.data(), live, writes, qps, wps, ef);

    if (mode == "old" || mode == "publish" || mode == "cached" || mode == "neo") {
        Neo index(mode != "old", mode == "cached", mode == "neo");
        replay(index, base, queries, trace, live, qps, wps, ef);
#if defined(NEOHNSW_COMPARE_HNSWLIB)
    } else if (mode == "hnswlib" || mode == "hnswlib-shared") {
        Hnswlib index(live, mode == "hnswlib");
        replay(index, base, queries, trace, live, qps, wps, ef);
#endif
    } else {
        throw std::runtime_error("Unknown mode or optional hnswlib headers are unavailable");
    }

    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
