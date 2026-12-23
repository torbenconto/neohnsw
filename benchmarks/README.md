# Search benchmarks

Run these commands from the repository root. Use a separate Release build so
debug checks and test dependencies stay out of benchmark runs.

```sh
cmake -S . -B build/bench -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/bench --target benchmark
```

The synthetic benchmark uses 32,768 rows, 32 queries, dimensions 37, 128 and
768, and a fixed seed of 42. It needs no network access or dataset files.

## SIFTsmall

Only the explicit fetch target can download a dataset. Run it once, then run
the benchmark as often as needed.

```sh
cmake --build build/bench --target fetch_siftsmall
cmake --build build/bench --target benchmark_siftsmall
```

SIFTsmall uses 10,000 rows and 100 queries in 128 dimensions.
[The CMake script](../cmake/SiftSmall.cmake) pins the SHA-256 of the
[SIFTsmall archive](https://huggingface.co/datasets/vecdata/siftsmall/blob/main/siftsmall.tar.gz)
and each required file. It caches the archive in the build directory under
`datasets/` and installs only the base, query and ground truth files into
`data/siftsmall/` in the repository. That directory is ignored by Git.

For offline use, pass `-DSIFTSMALL_DIR=/path/to/siftsmall` at configure time
to reuse an extracted copy. The benchmark checks file hashes before running.
If a file differs, both targets stop without replacing it. Point CMake at a
clean directory and run the fetch target to get a fresh copy.

## Reading the results

Each run searches for the ten closest neighbors. The reported time is the
median of five passes after one warmup, divided by queries times rows.
It includes search and result processing. Data loading, index construction
and file verification happen outside the timer. A `fallback` label means
the SIMD path selected the scalar kernel.

Compare runs on the same machine with the same compiler, standard library
and build options. The checksum sums returned IDs across all six passes.
It is a quick consistency check. To verify recall against ground truth, use
a test-enabled build with the same `SIFTSMALL_DIR` after fetching the data.

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --target test_siftsmall
ctest --test-dir build -L integration --output-on-failure
```
