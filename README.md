<p align="center">
  <img src="assets/logo-card.svg" />
</p>


NeoHNSW is a C++23 library for nearest-neighbor search over collections that change while people search them. It is designed for workloads like a document index where articles are added, edited, and removed throughout the day. It stores float32 vectors in memory and ranks them by squared L2 distance.

## How updates work

The project includes a small [reference HNSW](include/neohnsw/hnsw.hpp) and a [mutable index](include/neohnsw/mutable_hnsw.hpp) with lookup, insertion, upsert, deletion, and replacement by a new ID.

- A delete removes the vector from the graph, repairs nearby links, and frees its slot for reuse.
- A small edit can keep its existing links if they still lead searches in the right direction. Larger moves rebuild the links for that vector.
- A writer plans changes while queries continue on the committed graph. Each write becomes visible in one commit. A query that overlaps the commit sees one complete state. Replacement can retire one document ID and publish another in the same slot.
