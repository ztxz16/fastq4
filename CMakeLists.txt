cmake_minimum_required(VERSION 3.24)
# The CLI and strict allocator currently require Linux. On Windows build
# the portable expert computation and verify it with the local CUDA runtime.
if(WIN32)
    project(fastq4 LANGUAGES CXX)
    find_package(CUDAToolkit REQUIRED)
    add_library(fastq4_host STATIC src/devices/cpu/threadpool.cpp
        src/devices/numas/host_memory.cpp src/devices/numas/numas.cpp
        src/utils/host_nvfp4_packed.cpp)
    target_compile_features(fastq4_host PUBLIC cxx_std_17)
    target_compile_definitions(fastq4_host PUBLIC NOMINMAX)
    target_include_directories(fastq4_host PUBLIC include PRIVATE include/devices/numas)
    add_executable(test_host_placement tests/host-placement.cpp)
    target_link_libraries(test_host_placement PRIVATE fastq4_host CUDA::cudart)
    if(MSVC)
        target_compile_options(fastq4_host PRIVATE /utf-8 /arch:AVX2)
        target_compile_options(test_host_placement PRIVATE /utf-8)
    endif()
    enable_testing()
    add_test(NAME host-placement COMMAND test_host_placement)
    return()
endif()
project(fastq4 LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_ARCHITECTURES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_INSTALL_RPATH "$ORIGIN")
option(FASTQ4_FAST_EDIT "Compile only selected work-in-progress units with reduced optimization" OFF)
set(FASTQ4_EDIT_FILES "src/models/qwen4_exp.cpp;src/devices/cuda/models/qwen4-io.cu" CACHE STRING "Relative paths for FASTQ4_FAST_EDIT")
if(FASTQ4_FAST_EDIT)
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        # The accepted levels differ across CUDA releases, even with -Ofc present.
        execute_process(COMMAND "${CMAKE_CUDA_COMPILER}" -Ofc=max --version
            RESULT_VARIABLE fast_compile_result OUTPUT_QUIET ERROR_QUIET)
    endif()
    foreach(unit IN LISTS FASTQ4_EDIT_FILES)
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${unit}")
            message(FATAL_ERROR "Unknown FASTQ4_EDIT_FILES entry: ${unit}")
        endif()
        if(unit MATCHES "qwen4-qsa-batch[.]cu$")
            # Reduced optimization exceeds the QSA shared memory limit.
            continue()
        endif()
        set_property(SOURCE ${unit} APPEND PROPERTY COMPILE_OPTIONS -O0)
        if(unit MATCHES "[.]cu$" AND fast_compile_result STREQUAL "0")
            set_property(SOURCE ${unit} APPEND PROPERTY COMPILE_OPTIONS -Ofc=max)
        endif()
    endforeach()
endif()
set(FASTQ4_SM 120 CACHE STRING "Build one GPU architecture, e.g. 89 or 120")
set(arch ${FASTQ4_SM})
if(arch STREQUAL "120")
    set(arch 120f)
endif()
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
file(GLOB_RECURSE kernels CONFIGURE_DEPENDS src/devices/*.cu third_party/turbomind/*.cu)
file(GLOB_RECURSE engine CONFIGURE_DEPENDS src/*.cpp third_party/turbomind/*.cc app/engine.cpp app/memory.cpp third_party/gguf/*.cpp third_party/json11/*.cpp)
if(NOT FASTQ4_SM EQUAL 120)
    list(FILTER kernels EXCLUDE REGEX "sm120|fp8-mxfp8")
    if(NOT FASTQ4_SM EQUAL 89)
        list(FILTER kernels EXCLUDE REGEX "qwen4-resident-gdn")
    endif()
endif()

add_library(fastq4core SHARED ${engine} ${kernels})
target_include_directories(fastq4core PUBLIC include include/utils include/models include/blocks include/devices/cpu
    include/devices/disk include/devices/cuda include/devices/multicuda include/devices/numas
    third_party/json11 third_party/gguf
    PRIVATE third_party third_party/cutlass/include third_party/cutlass/tools/util/include
    third_party/turbomind third_party/flashinfer src/devices/cuda/linear/marlin_dense_fp8)
target_compile_definitions(fastq4core PUBLIC USE_CUDA PRIVATE NDEBUG)
target_compile_options(fastq4core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-pthread;-ffunction-sections;-fdata-sections>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--generate-code=arch=compute_${arch},code=sm_${arch};--default-stream=per-thread;--expt-relaxed-constexpr;--expt-extended-lambda;-Xfatbin=-compress-all>)
target_link_libraries(fastq4core PUBLIC CUDA::cudart Threads::Threads PRIVATE CUDA::cublasLt CUDA::cublas CUDA::cuda_driver nccl dl)
target_link_options(fastq4core PRIVATE -Wl,--no-undefined,--gc-sections,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/app/exports.map)
set_property(TARGET fastq4core APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/app/exports.map")
function(feature name)
    foreach(file IN LISTS ARGN)
        set_property(SOURCE ${file} APPEND PROPERTY COMPILE_DEFINITIONS FASTQ4_${name})
    endforeach()
endfunction()
set(cuda src/devices/cuda)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    execute_process(COMMAND "${CMAKE_CUDA_COMPILER}" --help OUTPUT_VARIABLE nvcc_help)
    if(nvcc_help MATCHES "--split-compile ")
        set_property(SOURCE ${cuda}/models/qwen4-qsa-batch.cu
            ${cuda}/models/qwen4-fusion-kernels.cu ${cuda}/moe/moe-gguf-cache.cu
            APPEND PROPERTY COMPILE_OPTIONS --split-compile=8)
    endif()
    unset(nvcc_help)
endif()
set(linear ${cuda}/linear)
set(fusion ${cuda}/models/qwen4-fusion-backend.cpp)
if(FASTQ4_SM EQUAL 120)
    target_compile_definitions(fastq4core PRIVATE FASTQ4_ENABLE_CUTLASS_FP8 FASTQ4_CUTLASS_FP8_ENABLE_SM120)
    feature(ENABLE_BASALT_I8_SM120 ${fusion} src/model.cpp src/runtime.cpp third_party/gguf/basalt.cpp
        ${cuda}/ggml-cuda.cu ${linear}/linear-fp16.cu)
    feature(HAS_GGUF_W8A8_SM120 ${cuda}/gguf_mmq/gguf-mmq.cu ${cuda}/gguf_mmq/gguf-moe-grouped.cu)
    feature(ENABLE_QWEN4_HC_SM120 ${fusion} ${cuda}/models/qwen4-hc-q8.cu)
    feature(ENABLE_QWEN4_W8A16_SM120 ${fusion} ${linear}/linear-fp16.cu)
    feature(ENABLE_QWEN4_GDN_SM120 ${fusion} ${cuda}/models/qwen4-resident-gdn.cu)
    feature(ENABLE_FP8_SMALL_SM120 ${fusion} ${cuda}/cudadevice.cpp ${linear}/linear-fp8.cu)
    feature(HAS_GROUPED_BLOCK_FP8_SM120 ${cuda}/cudadevice.cpp)
    feature(HAS_BF16_MMA_SM120 ${linear}/linear-bf16.cu)
    feature(HAS_FP8_SCALED_HALF_SM120 ${linear}/native-lowbit-prefill.cu)
    feature(NATIVE_PREFILL_SM120 ${linear}/native-lowbit-prefill.cu)
    feature(ENABLE_NVFP4_TMA_MOE_SM120 ${fusion} ${cuda}/moe/moe-fp8.cu ${cuda}/moe/moe-vllm-marlin.cu)
elseif(FASTQ4_SM EQUAL 89)
    feature(ENABLE_QWEN4_GDN_SM89 ${fusion} ${cuda}/models/qwen4-resident-gdn.cu)
endif()
set_source_files_properties(src/devices/cpu/amx.cpp PROPERTIES COMPILE_OPTIONS "-mavx512bf16;-mavx512f;-mavx512bw;-mavx512vl;-mamx-tile;-mamx-bf16")
set_source_files_properties(src/devices/cpu/avx512bf16.cpp PROPERTIES COMPILE_OPTIONS "-mavx512bf16;-mavx512f;-mavx512bw;-mavx512vl")
set_source_files_properties(src/devices/cpu/avx512f.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl")
set_source_files_properties(src/devices/cpu/avx512vnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx512vnni;-mavx512f")

# TurboMind headers require NVCC.
file(GLOB_RECURSE tm_cuda third_party/turbomind/*.cc)
set_source_files_properties(${tm_cuda} PROPERTIES LANGUAGE CUDA)

function(fastq4_guard target)
    foreach(symbol malloc calloc realloc aligned_alloc posix_memalign memalign valloc pvalloc reallocarray mmap mmap64
            cudaMalloc cudaMallocManaged cudaMallocHost cudaHostAlloc cudaHostRegister
            cudaMallocPitch cudaMalloc3D cudaMallocArray cudaMalloc3DArray cudaMallocMipmappedArray cudaMemPoolCreate
            cuMemAlloc_v2 cuMemAllocPitch_v2 cuMemAllocHost_v2 cuMemHostAlloc cuMemHostRegister_v2 cuMemAllocManaged
            cuMemCreate cuMemAddressReserve cuMemPoolCreate cuMemAllocAsync cuMemAllocAsync_ptsz
            cuMemAllocFromPoolAsync cuMemAllocFromPoolAsync_ptsz
            cudaMallocAsync cudaMallocAsync_ptsz cudaMallocFromPoolAsync cudaMallocFromPoolAsync_ptsz)
        target_link_options(${target} PRIVATE -Wl,--wrap=${symbol})
    endforeach()
endfunction()
fastq4_guard(fastq4core)
find_library(UNISTRING NAMES unistring libunistring.so.5 libunistring.so.2 REQUIRED)
find_library(PCRE2_8 NAMES pcre2-8 libpcre2-8.so.0 REQUIRED)
add_executable(fastq4 app/video.cpp app/indirect.cpp app/protocol.cpp app/compat.cpp app/main.cpp app/image.cpp app/tokenizer.cpp app/server.cpp third_party/json11/json11.cpp)
target_compile_options(fastq4 PRIVATE -O2 -Wall -Wextra)
target_link_libraries(fastq4 PRIVATE fastq4core ${PCRE2_8} ${UNISTRING})
fastq4_guard(fastq4)
# Decoding container files is optional. The frame-list API always works.
find_path(FASTQ4_AV_INCLUDE libavformat/avformat.h)
find_path(FASTQ4_CODEC_INCLUDE libavcodec/avcodec.h)
find_path(FASTQ4_UTIL_INCLUDE libavutil/avutil.h)
find_path(FASTQ4_SCALE_INCLUDE libswscale/swscale.h)
find_library(FASTQ4_AV_FORMAT NAMES avformat libavformat.so.60)
find_library(FASTQ4_AV_CODEC avcodec)
find_library(FASTQ4_AV_UTIL avutil)
find_library(FASTQ4_SWSCALE swscale)
if(FASTQ4_AV_INCLUDE AND FASTQ4_CODEC_INCLUDE AND FASTQ4_UTIL_INCLUDE AND FASTQ4_SCALE_INCLUDE
    AND FASTQ4_AV_FORMAT AND FASTQ4_AV_CODEC AND FASTQ4_AV_UTIL AND FASTQ4_SWSCALE)
    set_source_files_properties(app/video.cpp PROPERTIES COMPILE_DEFINITIONS FASTQ4_VIDEO
        INCLUDE_DIRECTORIES "${FASTQ4_AV_INCLUDE};${FASTQ4_CODEC_INCLUDE};${FASTQ4_UTIL_INCLUDE};${FASTQ4_SCALE_INCLUDE}")
    set(video_libs ${FASTQ4_AV_FORMAT} ${FASTQ4_AV_CODEC} ${FASTQ4_AV_UTIL} ${FASTQ4_SWSCALE})
    target_link_libraries(fastq4 PRIVATE ${video_libs})
    message(STATUS "Local video input enabled")
else()
    message(STATUS "No FFmpeg development libraries, video limited to HTTP frame lists")
endif()
set_source_files_properties(app/indirect.cpp PROPERTIES COMPILE_OPTIONS "-fno-builtin")
target_link_options(fastq4 PRIVATE -Wl,-z,now)
target_link_libraries(fastq4 PRIVATE dl)

option(FASTQ4_TESTS "Build regression tests" OFF)
if(FASTQ4_TESTS)
    enable_testing()
    add_test(NAME strict-conflict COMMAND fastq4 . --prompt hi --strict-memory --pooled-memory)
    add_test(NAME strict-no-fallback COMMAND fastq4 . --prompt hi --dflash . --block 16)
    set_tests_properties(strict-conflict PROPERTIES PASS_REGULAR_EXPRESSION "conflicting memory modes")
    set_tests_properties(strict-no-fallback PROPERTIES PASS_REGULAR_EXPRESSION "strict DFlash2 supports blocks up to 8")
    add_test(NAME cli-help COMMAND fastq4 --help)
    set_tests_properties(cli-help PROPERTIES PASS_REGULAR_EXPRESSION "fastq4 MODEL")
    add_test(NAME cli-conflict COMMAND fastq4 . --prompt hi --mtp 2 --dflash .)
    set_tests_properties(cli-conflict PROPERTIES PASS_REGULAR_EXPRESSION "choose MTP or DFlash2")
    add_test(NAME cli-draft-conflict COMMAND fastq4 . --prompt hi --dflash . --dspine2 .)
    set_tests_properties(cli-draft-conflict PROPERTIES PASS_REGULAR_EXPRESSION "choose one external draft")
    set(FASTQ4_TEST_MODEL "" CACHE PATH "Optional Qwen4 checkpoint for tokenizer and GPU smoke tests")
    if(FASTQ4_TEST_MODEL)
        # A short nonuniform prompt routes to many more disk experts than
        # the full single-token-pattern warmup and can pick a different HC kernel.
        string(REPEAT " red green blue zero one 2" 12 disk_prompt)
        add_test(NAME disk-experts COMMAND fastq4 "${FASTQ4_TEST_MODEL}" --pooled-memory
            --moe disk --layers 2 --ngram disk --threads 16 --context 4096 --chunk 128
            --temperature 0 --top-k 1 --raw --prompt "${disk_prompt}" --bench 16 --runs 2)
        set_tests_properties(disk-experts PROPERTIES PASS_REGULAR_EXPRESSION "sealed=1 .*denied=0 strict=0" TIMEOUT 300 RUN_SERIAL TRUE)
        add_test(NAME tokenize COMMAND fastq4 "${FASTQ4_TEST_MODEL}" --effort off --prompt "你好" --encode-only)
        set_tests_properties(tokenize PROPERTIES PASS_REGULAR_EXPRESSION "[0-9]+ [0-9]+ [0-9]+")
        foreach(test IN ITEMS prefix replay slots)
            add_executable(test_${test} app/indirect.cpp tests/${test}.cpp)
            target_include_directories(test_${test} PRIVATE app)
            target_compile_options(test_${test} PRIVATE -UNDEBUG -fno-builtin)
            target_link_libraries(test_${test} PRIVATE fastq4core dl)
            fastq4_guard(test_${test})
            add_test(NAME ${test} COMMAND test_${test} "${FASTQ4_TEST_MODEL}")
            set_tests_properties(${test} PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
        endforeach()
        target_sources(test_prefix PRIVATE third_party/json11/json11.cpp)
        target_include_directories(test_prefix PRIVATE third_party/json11)
        add_test(NAME shared-prefix COMMAND test_prefix "${FASTQ4_TEST_MODEL}" shared)
        add_test(NAME tiered-prefix COMMAND test_prefix "${FASTQ4_TEST_MODEL}" tiered)
        add_test(NAME prefix-pressure COMMAND test_prefix "${FASTQ4_TEST_MODEL}" pressure)
        add_test(NAME aligned-prefix COMMAND test_prefix "${FASTQ4_TEST_MODEL}" aligned)
        add_test(NAME turn-prefix COMMAND test_prefix "${FASTQ4_TEST_MODEL}" turns)
        set_tests_properties(shared-prefix tiered-prefix prefix-pressure aligned-prefix turn-prefix PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
        option(FASTQ4_TEST_MTP "Checkpoint includes native MTP weights" OFF)
        set(FASTQ4_TEST_DRAFT "" CACHE PATH "Optional DFlash2 checkpoint for strict slot tests")
        if(FASTQ4_TEST_MTP)
            add_test(NAME strict-mtp COMMAND test_slots "${FASTQ4_TEST_MODEL}" mtp)
            set_tests_properties(strict-mtp PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
        endif()
        set(FASTQ4_TEST_DSPINE2 "" CACHE PATH "Optional Qwen4 DSpine2 b8 checkpoint for TP2 tests")
        if(FASTQ4_TEST_DSPINE2)
            string(REPEAT "word " 4095 spine_prompt)
            add_test(NAME tp2-dspine2 COMMAND fastq4 "${FASTQ4_TEST_MODEL}" --tp 2
                --dspine2 "${FASTQ4_TEST_DSPINE2}" --draft-min-p auto --kv fp8
                --chunk 512 --context 8192 --gpu-ratio 0.98 --prefix --kernel-tune off
                --temperature 1 --top-k 20 --top-p 0.95 --raw --prompt "${spine_prompt}" --bench 48 --runs 2)
            set_tests_properties(tp2-dspine2 PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE
                PASS_REGULAR_EXPRESSION "run=2 .*cached=[1-9][0-9]* output=48" FAIL_REGULAR_EXPRESSION "denied=[1-9]")
        endif()
        if(FASTQ4_TEST_DRAFT)
            add_test(NAME strict-dflash COMMAND test_slots "${FASTQ4_TEST_MODEL}" "${FASTQ4_TEST_DRAFT}")
            set_tests_properties(strict-dflash PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
            # The solo sampler and all draft KV layers must fit after sealing.
            string(REPEAT "word " 8191 draft_prompt)
            add_test(NAME pooled-dflash COMMAND fastq4 "${FASTQ4_TEST_MODEL}" --dflash "${FASTQ4_TEST_DRAFT}"
                --block 8 --draft-min-p auto --pooled-memory --context 9216 --chunk 8192
                --temperature 0.7 --top-k 20 --top-p 0.95 --raw --prompt "${draft_prompt}" --bench 32 --runs 2)
            set_tests_properties(pooled-dflash PROPERTIES PASS_REGULAR_EXPRESSION "sealed=1 .*denied=0 strict=0" TIMEOUT 300 RUN_SERIAL TRUE)
            # Warmup sees a full block. Short proposals and the final partial
            # block must not allocate per-layer mapped mailboxes after sealing.
            add_test(NAME hybrid-dflash COMMAND fastq4 "${FASTQ4_TEST_MODEL}" --dflash "${FASTQ4_TEST_DRAFT}"
                --moe cpu --expert-mib 2048 --ngram cpu --threads 8
                --block 8 --draft-min-p auto --pooled-memory --context 9216 --chunk 4096
                --temperature 0.7 --top-k 20 --top-p 0.95 --raw --prompt "${draft_prompt}" --bench 48 --runs 2)
            set_tests_properties(hybrid-dflash PROPERTIES PASS_REGULAR_EXPRESSION "sealed=1 .*denied=0 strict=0" TIMEOUT 300 RUN_SERIAL TRUE)
        endif()
        add_test(NAME strict-inference COMMAND fastq4 "${FASTQ4_TEST_MODEL}" --effort off --prompt "你好" --bench 8 --runs 2)
        set_tests_properties(strict-inference PROPERTIES PASS_REGULAR_EXPRESSION "sealed=1 arena_peak=0 arena_cursor=0 pool_requests=0 external=0 denied=0 strict=1" TIMEOUT 300 RUN_SERIAL TRUE)
        # A single short warmup cannot exercise split-KV scratch growth.
        string(REPEAT "word " 2050 small_chunk_prompt)
        add_test(NAME pooled-small-chunk COMMAND fastq4 "${FASTQ4_TEST_MODEL}" --effort off --prompt "${small_chunk_prompt}"
            --chunk 128 --bench 4 --runs 2 --pooled-memory)
        set_tests_properties(pooled-small-chunk PROPERTIES PASS_REGULAR_EXPRESSION "sealed=1 .*denied=0 strict=0" TIMEOUT 300 RUN_SERIAL TRUE)
        add_test(NAME tiered-concurrent COMMAND fastq4 "${FASTQ4_TEST_MODEL}" --pooled-memory
            --resident 8192 --context 32768 --parallel 2 --prefix --chunk 2048
            --effort off --prompt "${small_chunk_prompt}" --bench 8 --runs 2)
        set_tests_properties(tiered-concurrent PROPERTIES PASS_REGULAR_EXPRESSION "sealed=1 .*denied=0 strict=0" TIMEOUT 300 RUN_SERIAL TRUE)
        option(FASTQ4_TEST_TP2 "Run two-GPU tests with the target checkpoint" OFF)
        if(FASTQ4_TEST_MTP AND FASTQ4_TEST_TP2)
            # The four-token worker warmup can finish in the first verified
            # block. A last, unused MTP proposal would exceed request-owned KV.
            add_test(NAME tp2-tiered-mtp-no-prefix COMMAND fastq4 "${FASTQ4_TEST_MODEL}" --pooled-memory
                --tp 2 --parallel 2 --context 65536 --resident 8192 --kv fp8 --chunk 512 --gpu-ratio 0.99
                --mtp 7 --draft-min-p auto --temperature 1 --top-k 20 --top-p 0.95 --kernel-tune off
                --raw --prompt "${small_chunk_prompt}" --bench 32)
            set_tests_properties(tp2-tiered-mtp-no-prefix PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE
                PASS_REGULAR_EXPRESSION "batch=2 .*output=64" FAIL_REGULAR_EXPRESSION "denied=[1-9]")
        endif()
        add_test(NAME inference COMMAND fastq4 "${FASTQ4_TEST_MODEL}" --effort off --prompt "你好" --bench 8 --runs 2 --prefix --pooled-memory)
        set_tests_properties(inference PROPERTIES PASS_REGULAR_EXPRESSION "sealed=1 .*denied=0" TIMEOUT 300)
    endif()
    # Independent CPU replay. No CUDA translation units or model files required.
    add_executable(test_iq32 tests/iq32.cpp
        third_party/gguf/ggml-iqk.cpp third_party/gguf/ggml-quant.cpp
        third_party/gguf/ggml-dequantize.cpp third_party/gguf/gguf.cpp)
    target_include_directories(test_iq32 PRIVATE $<TARGET_PROPERTY:fastq4core,INCLUDE_DIRECTORIES>)
    target_compile_options(test_iq32 PRIVATE -O3 -march=native -ffunction-sections -fdata-sections)
    target_link_options(test_iq32 PRIVATE -Wl,--gc-sections)
    target_link_libraries(test_iq32 PRIVATE CUDA::cudart)
    add_test(NAME iq32 COMMAND test_iq32)
    set_tests_properties(iq32 PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(test_host tests/host.cpp $<TARGET_OBJECTS:fastq4core>)
    add_executable(test_host_placement tests/host-placement.cpp $<TARGET_OBJECTS:fastq4core>)
    add_executable(test_mtp tests/mtp.cpp $<TARGET_OBJECTS:fastq4core>)
    add_executable(test_q8 tests/q8.cpp $<TARGET_OBJECTS:fastq4core>)
    add_executable(test_sparse_prefill tests/sparse-prefill.cpp $<TARGET_OBJECTS:fastq4core>)
    foreach(target test_host test_host_placement test_mtp test_q8 test_sparse_prefill)
        target_compile_options(${target} PRIVATE -UNDEBUG -fno-builtin)
        target_compile_definitions(${target} PRIVATE USE_CUDA)
        target_include_directories(${target} PRIVATE $<TARGET_PROPERTY:fastq4core,INCLUDE_DIRECTORIES>)
        target_link_libraries(${target} PRIVATE CUDA::cudart CUDA::cublasLt CUDA::cublas
            CUDA::cuda_driver Threads::Threads nccl dl)
        target_link_options(${target} PRIVATE -Wl,--gc-sections)
        fastq4_guard(${target})
    endforeach()
    add_test(NAME host-placement COMMAND test_host_placement)
    add_test(NAME host COMMAND test_host)
    add_test(NAME mtp COMMAND test_mtp)
    add_test(NAME q8 COMMAND test_q8)
    add_test(NAME sparse-prefill COMMAND test_sparse_prefill)
    set_tests_properties(host PROPERTIES ENVIRONMENT "FT_PINNED_WEIGHT=0")

    add_library(test_abi SHARED tests/abi.cpp)
    target_link_libraries(test_abi PRIVATE CUDA::cudart CUDA::cuda_driver)
    target_compile_options(test_abi PRIVATE -fno-builtin)
    add_executable(test_indirect app/indirect.cpp tests/indirect.cpp)
    target_compile_options(test_indirect PRIVATE -UNDEBUG -fno-builtin)
    target_include_directories(test_indirect BEFORE PRIVATE app)
    target_link_libraries(test_indirect PRIVATE fastq4core test_abi dl)
    target_link_options(test_indirect PRIVATE -Wl,-z,now)
    add_test(NAME indirect COMMAND test_indirect)
    add_executable(test_protocol app/protocol.cpp app/compat.cpp tests/protocol.cpp third_party/json11/json11.cpp)
    target_compile_options(test_protocol PRIVATE -UNDEBUG)
    target_include_directories(test_protocol PRIVATE app third_party/json11)
    target_link_libraries(test_protocol PRIVATE ${UNISTRING})
    add_test(NAME protocol COMMAND test_protocol)
    add_executable(test_video app/video.cpp tests/video.cpp)
    target_include_directories(test_video PRIVATE app)
    target_compile_options(test_video PRIVATE -UNDEBUG -Wall -Wextra)
    target_link_libraries(test_video PRIVATE ${video_libs})
    add_test(NAME video COMMAND test_video)
    foreach(test IN ITEMS memory packing reader verify)
        add_executable(test_${test} tests/${test}.cpp)
        target_compile_options(test_${test} PRIVATE -UNDEBUG -fno-builtin)
        target_include_directories(test_${test} BEFORE PRIVATE app src)
        target_link_libraries(test_${test} PRIVATE fastq4core)
        fastq4_guard(test_${test})
        add_test(NAME ${test} COMMAND test_${test})
    endforeach()
    target_compile_options(test_packing PRIVATE -O2 -march=native)
    target_link_libraries(test_memory PRIVATE CUDA::cuda_driver)
    add_executable(test_mapped_experts tests/mapped-experts.cu)
    # Link against the same host C++ runtime as the inference library.
    set_target_properties(test_mapped_experts PROPERTIES LINKER_LANGUAGE CXX)
    target_compile_options(test_mapped_experts PRIVATE -O2 --default-stream=per-thread
        --generate-code=arch=compute_${arch},code=sm_${arch})
    target_link_libraries(test_mapped_experts PRIVATE fastq4core)
    add_test(NAME mapped-experts COMMAND test_mapped_experts)
    set_tests_properties(mapped-experts PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
    set_tests_properties(packing verify mtp q8 sparse-prefill PROPERTIES SKIP_RETURN_CODE 77)
endif()

install(TARGETS fastq4 fastq4core RUNTIME DESTINATION bin LIBRARY DESTINATION bin)

# Developer targets are isolated from the inference library and its allocator.
if(FASTQ4_SM EQUAL 120)
    add_library(gate_kernel MODULE EXCLUDE_FROM_ALL bench/gate.cu)
    target_include_directories(gate_kernel PRIVATE include ${cuda}/models)
    target_compile_options(gate_kernel PRIVATE -O3 --default-stream=per-thread
        --generate-code=arch=compute_${arch},code=sm_${arch})
    add_executable(gate_bench EXCLUDE_FROM_ALL bench/gate.cpp)
    target_include_directories(gate_bench PRIVATE ${cuda}/models)
    target_link_libraries(gate_bench PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
    target_compile_options(gate_bench PRIVATE -O2 -Wall -Wextra)
    # Reuse the engine objects and replace just the fusion unit with a
    # recorder build. No extra copies or hooks in fastq4core.
    add_executable(gate_record EXCLUDE_FROM_ALL bench/record.cpp
        ${cuda}/models/qwen4-fusion-kernels.cu
        "$<FILTER:$<TARGET_OBJECTS:fastq4core>,EXCLUDE,qwen4-fusion-kernels[.]cu[.]o$>")
    target_compile_definitions(gate_record PRIVATE FASTQ4_RECORD_GATE
        $<TARGET_PROPERTY:fastq4core,COMPILE_DEFINITIONS>)
    target_include_directories(gate_record PRIVATE app bench ${cuda}/models
        $<TARGET_PROPERTY:fastq4core,INCLUDE_DIRECTORIES>)
    target_compile_options(gate_record PRIVATE $<TARGET_PROPERTY:fastq4core,COMPILE_OPTIONS>)
    target_link_libraries(gate_record PRIVATE CUDA::cudart CUDA::cublasLt CUDA::cublas
        CUDA::cuda_driver Threads::Threads nccl dl)
    target_link_options(gate_record PRIVATE -Wl,--gc-sections)
    fastq4_guard(gate_record)
endif()
