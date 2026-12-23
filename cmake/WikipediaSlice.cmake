cmake_minimum_required(VERSION 3.20)

# Pinned prefixes of the public Big ANN Wikipedia-Cohere files.
set(base.bin_end 307200007)
set(base.bin_hash 5948f2e9ba8b703730b9e1761b4c5c043e6aeaf3a1653ddfca13db740366c008)
set(queries.bin_end 1572871)
set(queries.bin_hash 54461f71a3c6720e707979566d554f8db53429518e763dcd09e92c7f07b27591)
set(base.bin_source wikipedia_base.bin)
set(queries.bin_source wikipedia_query.bin)
set(source "https://comp21storage.z5.web.core.windows.net/wiki-cohere-35M")

if(FETCH)
    file(MAKE_DIRECTORY "${WIKIPEDIA_DIR}")
    file(LOCK "${WIKIPEDIA_DIR}/fetch.lock" GUARD PROCESS TIMEOUT 180)
endif()

foreach(name IN ITEMS base.bin queries.bin)
    set(path "${WIKIPEDIA_DIR}/${name}")
    set(expected "${${name}_hash}")
    if(NOT EXISTS "${path}")
        if(NOT FETCH)
            message(FATAL_ERROR "Missing ${path}. Build fetch_wikipedia_slice or set WIKIPEDIA_DIR.")
        endif()
        # curl enforces a byte limit even if the server ignores the requested range.
        find_program(CURL_EXECUTABLE curl REQUIRED)
        math(EXPR length "${${name}_end} + 1")
        execute_process(COMMAND "${CURL_EXECUTABLE}" --fail --silent --show-error
            --max-time 180 --range "0-${${name}_end}" --max-filesize "${length}"
            "${source}/${${name}_source}" --output "${path}.partial"
            COMMAND_ERROR_IS_FATAL ANY)
        file(SHA256 "${path}.partial" actual)
        if(NOT actual STREQUAL expected)
            message(FATAL_ERROR "Unexpected Wikipedia SHA-256 for ${path}.partial.")
        endif()
        file(RENAME "${path}.partial" "${path}")
    else()
        file(SHA256 "${path}" actual)
        if(NOT actual STREQUAL expected)
            message(FATAL_ERROR "Unexpected Wikipedia SHA-256 for ${path}. Existing files will be retained.")
        endif()
    endif()
endforeach()
message(STATUS "Verified Wikipedia-Cohere slice in ${WIKIPEDIA_DIR}")
