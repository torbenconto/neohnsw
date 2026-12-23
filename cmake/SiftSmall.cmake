cmake_minimum_required(VERSION 3.20)

# Verify extracted files too, including datasets supplied through SIFTSMALL_DIR.
set(siftsmall_base.fvecs 1e90414a3254361aba48a0d58e461f7661fb135dabb3da985290e94de8f60fe0)
set(siftsmall_query.fvecs 095af38bda2741be721447ba97e9286fa918ece946be92a9ae133276eddc1a10)
set(siftsmall_groundtruth.ivecs b0717bf276111a166f14dcc2653fd04465b2afd6d34c72be641b622cf99f95ae)

foreach(name IN ITEMS siftsmall_base.fvecs siftsmall_query.fvecs siftsmall_groundtruth.ivecs)
    set(path "${SIFTSMALL_DIR}/${name}")
    if(EXISTS "${path}")
        file(SHA256 "${path}" actual)
        if(NOT actual STREQUAL "${${name}}")
            message(FATAL_ERROR "Unexpected SIFTsmall checksum for ${path}. Check SIFTSMALL_DIR. Existing files will not be replaced.")
        endif()
    else()
        list(APPEND missing "${name}")
    endif()
endforeach()

if(missing)
    if(NOT FETCH)
        message(FATAL_ERROR "Missing SIFTsmall data in ${SIFTSMALL_DIR}. Build the fetch_siftsmall target or set SIFTSMALL_DIR.")
    endif()

    set(cache "${CMAKE_CURRENT_BINARY_DIR}/datasets")
    file(MAKE_DIRECTORY "${cache}")
    file(DOWNLOAD
        "https://huggingface.co/datasets/vecdata/siftsmall/resolve/main/siftsmall.tar.gz"
        "${cache}/siftsmall.tar.gz"
        EXPECTED_HASH SHA256=987b526d24e749082ba27ee8068003836eb17a61b34f09b4db865750f8a43487
        TLS_VERIFY ON TIMEOUT 120 SHOW_PROGRESS)
    list(TRANSFORM missing PREPEND "siftsmall/" OUTPUT_VARIABLE entries)
    file(ARCHIVE_EXTRACT INPUT "${cache}/siftsmall.tar.gz" DESTINATION "${cache}/stage"
        PATTERNS ${entries})
    foreach(name IN LISTS missing)
        configure_file("${cache}/stage/siftsmall/${name}" "${SIFTSMALL_DIR}/${name}" COPYONLY NO_SOURCE_PERMISSIONS)
    endforeach()
endif()
message(STATUS "SIFTsmall ready in ${SIFTSMALL_DIR}")
