<p align="center">
  <img src="assets/logo-card.svg" />
</p>


NeoHNSW is a C++23 library for nearest-neighbor search over collections that change while people search them. It is designed for workloads like a document index where articles are added, edited, and removed throughout the day. It stores float32 vectors in memory and ranks them by squared L2 distance.

## How updates work

The project includes a small [reference HNSW](include/neohnsw/hnsw.hpp) and a [mutable index](include/neohnsw/mutable_hnsw.hpp) with lookup, insertion, upsert, deletion, and replacement by a new ID.

- A delete removes the vector from the graph, repairs nearby links, and frees its slot for reuse.
- A small edit can keep its existing links if they still lead searches in the right direction. Larger moves rebuild the links for that vector.
- A writer plans changes while queries continue on the committed graph. Each write becomes visible in one commit. A query that overlaps the commit sees one complete state. Replacement can retire one document ID and publish another in the same slot.

## Use NeoHNSW

You'll need CMake 3.20 or later and a C++23 toolchain that provides `std::float32_t` from `<stdfloat>`. From the NeoHNSW checkout, build and install the library into a local prefix.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build
cmake --install build --prefix "$HOME/.local"
```

In your application, link against the exported CMake target.

```cmake
cmake_minimum_required(VERSION 3.20)
project(example LANGUAGES CXX)

find_package(neohnsw CONFIG REQUIRED)
add_executable(example main.cpp)
target_link_libraries(example PRIVATE neohnsw::neohnsw)
```

Configure your application with `-DCMAKE_PREFIX_PATH="$HOME/.local"` so CMake can find the package. If you keep a copy of NeoHNSW in your source tree, use `add_subdirectory(path/to/neohnsw)` in place of `find_package` and link the same target.

```cpp
#include <neohnsw/mutable_hnsw.hpp>

#include <array>
#include <iostream>
#include <stdfloat>

int main()
{
    using Vector2 = std::array<std::float32_t, 2>;

    auto index = neohnsw::MutableHnswIndex::create(2).value();
    index.insert(101, Vector2{1, 0}).value();
    index.insert(202, Vector2{0, 1}).value();

    auto context = neohnsw::HnswSearchContext::create(index.dim()).value();
    const auto matches = index.search(Vector2{1, 0}, 1, context).value();

    for (const auto& match : matches)
        std::cout << match.id << ' ' << match.distance << '\n';
}
```

This prints `101 0` for the matching ID and its squared L2 distance. The fallible calls return `std::expected`, so applications can handle errors explicitly. Create one search context per concurrent reader and reuse it across queries.
