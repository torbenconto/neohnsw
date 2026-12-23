cmake_minimum_required(VERSION 3.20)
project(neohnsw LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)

add_library(neohnsw
    src/io.cpp
    src/hnsw.cpp
    src/mutable_hnsw.cpp
    src/store.cpp
    include/neohnsw/store.hpp
    include/neohnsw/search_context.hpp
    src/search_context.cpp
    src/distance_scalar.cpp
    src/distance_dispatch.cpp
    include/neohnsw/brute_force.hpp
    include/neohnsw/distance.hpp
)

target_include_directories(neohnsw PUBLIC include)
target_link_libraries(neohnsw PRIVATE Threads::Threads)
target_compile_options(neohnsw PRIVATE -Wall -Wextra -Wpedantic -Wconversion)

option(NEOHNSW_ENABLE_SIMD "Use hardware SIMD kernels when available" ON)
if(NEOHNSW_ENABLE_SIMD)
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles([=[
        #include <experimental/simd>
        int main() {
            namespace simd = std::experimental;
            simd::fixed_size_simd<float, 16> x{0.0f};
            return simd::reduce(simd::fma(x, x, x)) != 0;
        }
    ]=] NEOHNSW_HAS_SIMD)
endif()
if(NEOHNSW_ENABLE_SIMD AND NEOHNSW_HAS_SIMD AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
   AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|aarch64|arm64)$")
    set(NEOHNSW_SIMD_AVAILABLE ON)
    target_sources(neohnsw PRIVATE src/distance_simd.cpp)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        set_source_files_properties(src/distance_simd.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    endif()
else()
    target_compile_definitions(neohnsw PRIVATE NEOHNSW_DISABLE_SIMD)
endif()

add_executable(bench_search EXCLUDE_FROM_ALL benchmarks/bench_search.cpp)
target_link_libraries(bench_search PRIVATE neohnsw)

add_executable(bench_mutable EXCLUDE_FROM_ALL benchmarks/bench_mutable.cpp)
target_link_libraries(bench_mutable PRIVATE neohnsw)

add_executable(bench_wikipedia_churn EXCLUDE_FROM_ALL benchmarks/bench_wikipedia_churn.cpp)
target_link_libraries(bench_wikipedia_churn PRIVATE neohnsw Threads::Threads)
set(NEOHNSW_HNSWLIB_DIR "" CACHE PATH "Optional hnswlib source directory for the Wikipedia benchmark")
if(NEOHNSW_HNSWLIB_DIR)
    target_include_directories(bench_wikipedia_churn SYSTEM PRIVATE "${NEOHNSW_HNSWLIB_DIR}")
    target_compile_definitions(bench_wikipedia_churn PRIVATE NEOHNSW_COMPARE_HNSWLIB)
endif()
option(NEOHNSW_BENCH_NATIVE "Compile the Wikipedia benchmark and external header baseline for this CPU" OFF)
if(NEOHNSW_BENCH_NATIVE)
    target_compile_options(bench_wikipedia_churn PRIVATE -march=native)
endif()

set(WIKIPEDIA_DIR "${PROJECT_BINARY_DIR}/datasets/wikipedia100k" CACHE PATH "Pinned Wikipedia-Cohere slices")
add_custom_target(fetch_wikipedia_slice
    COMMAND "${CMAKE_COMMAND}" "-DWIKIPEDIA_DIR=${WIKIPEDIA_DIR}" -DFETCH=ON
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/WikipediaSlice.cmake"
    USES_TERMINAL VERBATIM)

set(SIFTSMALL_DIR "${PROJECT_SOURCE_DIR}/data/siftsmall" CACHE PATH "Directory containing the extracted SIFTsmall dataset")
set(siftsmall_script "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SiftSmall.cmake")
add_custom_target(fetch_siftsmall
    COMMAND "${CMAKE_COMMAND}" "-DSIFTSMALL_DIR=${SIFTSMALL_DIR}" -DFETCH=ON -P "${siftsmall_script}"
    USES_TERMINAL VERBATIM)
add_custom_target(benchmark
    COMMAND bench_search
    USES_TERMINAL VERBATIM)
add_custom_target(benchmark_siftsmall
    COMMAND "${CMAKE_COMMAND}" "-DSIFTSMALL_DIR=${SIFTSMALL_DIR}" -P "${siftsmall_script}"
    COMMAND bench_search "${SIFTSMALL_DIR}"
    USES_TERMINAL VERBATIM)
add_custom_target(benchmark_mutable_siftsmall
    COMMAND "${CMAKE_COMMAND}" "-DSIFTSMALL_DIR=${SIFTSMALL_DIR}" -P "${siftsmall_script}"
    COMMAND bench_mutable "${SIFTSMALL_DIR}"
    USES_TERMINAL VERBATIM)

option(BUILD_TESTING "Build the neohnsw test suite" ON)
if(NOT BUILD_TESTING)
    return()
endif()

include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.18.0
    GIT_SHALLOW    TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(test_io tests/test_io.cpp)
target_include_directories(test_io PRIVATE src)
target_link_libraries(test_io PRIVATE neohnsw GTest::gtest_main)
target_compile_options(test_io PRIVATE -Wall -Wextra -Wpedantic -Wconversion)

include(GoogleTest)
gtest_discover_tests(test_io)

add_executable(test_store tests/test_store.cpp)
target_link_libraries(test_store PRIVATE neohnsw GTest::gtest_main)
target_compile_options(test_store PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
gtest_discover_tests(test_store)

add_executable(test_search_context tests/test_search_context.cpp)
target_link_libraries(test_search_context PRIVATE neohnsw GTest::gtest_main)
target_compile_options(test_search_context PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
gtest_discover_tests(test_search_context)

add_executable(test_brute_force tests/test_brute_force.cpp)
target_link_libraries(test_brute_force PRIVATE neohnsw GTest::gtest_main)
target_compile_options(test_brute_force PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
gtest_discover_tests(test_brute_force)

add_executable(test_hnsw tests/test_hnsw.cpp)
target_link_libraries(test_hnsw PRIVATE neohnsw GTest::gtest_main)
target_compile_options(test_hnsw PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
gtest_discover_tests(test_hnsw)

add_executable(test_mutable_hnsw tests/test_mutable_hnsw.cpp)
target_link_libraries(test_mutable_hnsw PRIVATE neohnsw GTest::gtest_main Threads::Threads)
target_compile_options(test_mutable_hnsw PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
gtest_discover_tests(test_mutable_hnsw)

add_executable(test_distance tests/test_distance.cpp)
target_link_libraries(test_distance PRIVATE neohnsw GTest::gtest_main)
if(NOT NEOHNSW_SIMD_AVAILABLE)
    target_compile_definitions(test_distance PRIVATE NEOHNSW_DISABLE_SIMD)
endif()
target_compile_options(test_distance PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
gtest_discover_tests(test_distance)

add_executable(test_siftsmall tests/test_siftsmall.cpp)
target_link_libraries(test_siftsmall PRIVATE neohnsw GTest::gtest_main)
target_compile_options(test_siftsmall PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
target_compile_definitions(test_siftsmall PRIVATE "NEOHNSW_SIFTSMALL_DIR=\"${SIFTSMALL_DIR}\"")
gtest_discover_tests(test_siftsmall PROPERTIES LABELS integration)
