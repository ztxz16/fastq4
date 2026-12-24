# Prefer a locally supplied runtime. Standalone clones fetch a fixed revision.
if(TARGET fastllm::host)
    return()
endif()

set(FASTLLM_RUNTIME_DIR "" CACHE PATH "Path to a fastllm-runtime source checkout")
option(FASTLLM_RUNTIME_FETCH "Fetch the pinned runtime if no local source or SDK is available" ON)
set(_flrt_revision "dd402f5ed402c22c9911c68a87e7310b12a4cc9a")

if(NOT FASTLLM_RUNTIME_DIR)
    foreach(dir IN ITEMS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/fastllm-runtime" "${CMAKE_CURRENT_SOURCE_DIR}/../fastllm-runtime")
        if(EXISTS "${dir}/include/fastllm_runtime/host.h")
            set(FASTLLM_RUNTIME_DIR "${dir}")
            break()
        endif()
    endforeach()
endif()

if(FASTLLM_RUNTIME_DIR)
    message(STATUS "FastLLM Runtime source: ${FASTLLM_RUNTIME_DIR}")
    add_subdirectory("${FASTLLM_RUNTIME_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/flrt" EXCLUDE_FROM_ALL)
else()
    find_package(fastllm_runtime 0.1.0 EXACT QUIET CONFIG)
    if(TARGET fastllm::host)
        message(STATUS "FastLLM Runtime SDK: ${fastllm_runtime_DIR}")
        return()
    endif()
    if(NOT FASTLLM_RUNTIME_FETCH)
        message(FATAL_ERROR "FastLLM Runtime 0.1.0 missing. Set FASTLLM_RUNTIME_DIR to a checkout or CMAKE_PREFIX_PATH to an installed SDK.")
    endif()
    include(FetchContent)
    message(STATUS "FastLLM Runtime: ${_flrt_revision} (private GitHub repository, requires Git access)")
    FetchContent_Declare(fastllm_runtime
        GIT_REPOSITORY https://github.com/ztxz16/fastllm-runtime.git
        GIT_TAG "${_flrt_revision}"
        GIT_SUBMODULES ""
    )
    FetchContent_MakeAvailable(fastllm_runtime)
endif()

get_property(flrt_version GLOBAL PROPERTY FASTLLM_RUNTIME_VERSION)
if(NOT TARGET fastllm::host OR NOT flrt_version VERSION_EQUAL "0.1.0")
    message(FATAL_ERROR "Expected fastllm-runtime 0.1.0. Check FASTLLM_RUNTIME_DIR or the FetchContent cache.")
endif()
