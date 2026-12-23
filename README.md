<p align="center">
  <img src="assets/logo-card.svg" />
</p>


NeoHNSW is a C++23 library for nearest-neighbor search over collections that change while people search them. It is designed for workloads like a document index where articles are added, edited, and removed throughout the day. It stores float32 vectors in memory and ranks them by squared L2 distance.

## How updates work

The project includes a small [reference HNSW](include/neohnsw/hnsw.hpp) and a [mutable index](include/neohnsw/mutable_hnsw.hpp) with lookup, insertion, upsert, deletion, and replacement by a new ID.

- A delete removes the vector from the graph, repairs nearby links, and frees its slot for reuse.
- A small edit can keep its existing links if they still lead searches in the right direction. Larger moves rebuild the links for that vector.
- A writer plans changes while queries continue on the committed graph. Each write becomes visible in one commit. A query that overlaps the commit sees one complete state. Replacement can retire one document ID and publish another in the same slot.

## What we measured

On 16,000 Wikipedia-Cohere vectors with 2,000 searches and 750 synthetic writes per second, search p99 was **0.60 ms**, versus **1.36 ms** for the previous implementation and **2.76 ms** for hnswlib 0.9.0 with a shared lock. Recall@10 was **98.67%**, **98.67%**, and **98.83%**, respectively. A separate run ended at **98.36% recall@10** after 32,000 replacements while retaining 16,000 slots. These results describe a mixed workload. Search latency with no writes can favor hnswlib.

## Run the replay

```sh
cmake -S . -B build/wiki -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/wiki --target fetch_wikipedia_slice bench_wikipedia_churn
build/wiki/bench_wikipedia_churn build/wiki/datasets/wikipedia100k neo 16000 4500 2000 750 96 hot
```

Dataset fetching is explicit and checksum-verified. Configure with `-DNEOHNSW_HNSWLIB_DIR=/path/to/hnswlib-0.9.0 -DNEOHNSW_BENCH_NATIVE=ON` to run the `hnswlib-shared` baseline.
