cmake_minimum_required(VERSION 3.20)
project(neohnsw LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(neohnsw
    src/io.cpp
)

target_include_directories(neohnsw PUBLIC include)
target_compile_options(neohnsw PRIVATE -Wall -Wextra -Wpedantic -Wconversion)

# add_executable(test_io tests/test_io.cpp)
# target_link_libraries(test_io PRIVATE neohnsw)
