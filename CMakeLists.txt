cmake_minimum_required(VERSION 3.20)
project(neohnsw LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)

set(neohnsw_warnings -Wall -Wextra -Wpedantic -Wconversion -Wshadow)

add_library(neohnsw
    src/distance.cpp
    src/hnsw.cpp
    src/io.cpp
    src/mutable_hnsw.cpp
    src/store.cpp
)
add_library(neohnsw::neohnsw ALIAS neohnsw)

target_compile_features(neohnsw PUBLIC cxx_std_23)
target_include_directories(neohnsw PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_link_libraries(neohnsw PRIVATE Threads::Threads)
target_compile_options(neohnsw PRIVATE ${neohnsw_warnings})

option(NEOHNSW_ENABLE_SIMD "Use hardware SIMD kernels when available" ON)
if(NEOHNSW_ENABLE_SIMD)
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles([=[
        #include <experimental/simd>
        #include <stdfloat>
        int main() {
            namespace simd = std::experimental;
            simd::fixed_size_simd<std::float32_t, 16> x{0.0f32};
            return simd::reduce(simd::fma(x, x, x)) != 0;
        }
    ]=] NEOHNSW_HAS_FLOAT32_SIMD)
endif()
if(NEOHNSW_ENABLE_SIMD AND NEOHNSW_HAS_FLOAT32_SIMD AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
   AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|aarch64|arm64)$")
    set(NEOHNSW_SIMD_AVAILABLE ON)
    target_sources(neohnsw PRIVATE src/distance_simd.cpp)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        set_source_files_properties(src/distance_simd.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    endif()
else()
    target_compile_definitions(neohnsw PRIVATE NEOHNSW_DISABLE_SIMD)
endif()

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    return()
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

target_include_directories(neohnsw PUBLIC "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
set(neohnsw_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/neohnsw")

install(TARGETS neohnsw EXPORT neohnswTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY include/neohnsw DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT neohnswTargets NAMESPACE neohnsw:: DESTINATION "${neohnsw_package_dir}")

configure_package_config_file(cmake/neohnswConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/neohnswConfig.cmake"
    INSTALL_DESTINATION "${neohnsw_package_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/neohnswConfig.cmake"
    DESTINATION "${neohnsw_package_dir}")

set(SIFTSMALL_DIR "${PROJECT_SOURCE_DIR}/data/siftsmall" CACHE PATH "Directory containing the extracted SIFTsmall dataset")
add_custom_target(fetch_siftsmall
    COMMAND "${CMAKE_COMMAND}" "-DSIFTSMALL_DIR=${SIFTSMALL_DIR}" -DFETCH=ON
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SiftSmall.cmake"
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

include(GoogleTest)

add_executable(neohnsw_tests tests/test_vectors.cpp tests/test_hnsw.cpp)
add_executable(test_siftsmall tests/test_siftsmall.cpp)
foreach(test IN ITEMS neohnsw_tests test_siftsmall)
    target_link_libraries(${test} PRIVATE neohnsw GTest::gtest_main Threads::Threads)
    target_compile_options(${test} PRIVATE ${neohnsw_warnings})
endforeach()
if(NOT NEOHNSW_SIMD_AVAILABLE)
    target_compile_definitions(neohnsw_tests PRIVATE NEOHNSW_DISABLE_SIMD)
endif()
target_compile_definitions(test_siftsmall PRIVATE "NEOHNSW_SIFTSMALL_DIR=\"${SIFTSMALL_DIR}\"")
gtest_discover_tests(neohnsw_tests DISCOVERY_MODE PRE_TEST)
gtest_discover_tests(test_siftsmall DISCOVERY_MODE PRE_TEST PROPERTIES LABELS integration)
