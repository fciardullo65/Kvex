#
# Kvex Module B: host-resident KV streaming (CUDA only)
#

if (NOT CMAKE_CUDA_ARCHITECTURES)
    # no explicit list: build for the local GPU, like ggml-cuda does
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

#
# LZ4 + nvCOMP: compressed KV cache in VRAM (Kvex Module B, comp path)
# The CPU compresses the complete chunks with the vendored LZ4; the GPU
# decompresses them with nvCOMP. The nvCOMP binaries come from the NVIDIA
# package layout (the pip nvidia-libnvcomp-cuXX wheel works too).
# KVEX_NVCOMP_DIR points to an install with include/, lib/, bin/
#
set(_kvex_lz4_dir "${CMAKE_SOURCE_DIR}/vendor/lz4")
set(_kvex_lz4_src "${_kvex_lz4_dir}/lz4.c")
license_add_file("lz4" "${_kvex_lz4_dir}/LICENSE")
if (CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    set_source_files_properties(${_kvex_lz4_src} PROPERTIES COMPILE_OPTIONS "/w")
else()
    set_source_files_properties(${_kvex_lz4_src} PROPERTIES COMPILE_OPTIONS "-w")
endif()

if (NOT KVEX_NVCOMP_DIR)
    find_program(KVEX_PYTHON_EXECUTABLE NAMES python python3)
    if (KVEX_PYTHON_EXECUTABLE)
        execute_process(
            COMMAND ${KVEX_PYTHON_EXECUTABLE} -c "import os, nvidia.libnvcomp as m; print(os.path.dirname(m.__file__))"
            OUTPUT_VARIABLE _kvex_nvcomp_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            RESULT_VARIABLE _kvex_nvcomp_rc)
        if (_kvex_nvcomp_rc EQUAL 0 AND EXISTS "${_kvex_nvcomp_dir}/include/nvcomp/lz4.h")
            set(KVEX_NVCOMP_DIR "${_kvex_nvcomp_dir}")
        endif()
    endif()
endif()
if (NOT KVEX_NVCOMP_DIR OR NOT EXISTS "${KVEX_NVCOMP_DIR}/include/nvcomp/lz4.h")
    message(FATAL_ERROR
        "KVEX_NVCOMP_DIR not found - set it to an nvCOMP install (include/, lib/, bin/) "
        "or install the pip wheel: pip install nvidia-libnvcomp-cu13")
endif()
message(STATUS "Kvex: using nvCOMP from ${KVEX_NVCOMP_DIR}")

add_library(llama-kvex
    kvex-api.h
    kvex-api.cpp
    kv_stream_manager.h
    kv_stream_manager.cu
    kvex_fa_kernel.cuh
    kvex_fa_kernel.cu
    kvex-handler.cpp
    ${_kvex_lz4_src}
)

target_link_libraries(llama-kvex PRIVATE ggml "${KVEX_NVCOMP_DIR}/lib/nvcomp.lib")

# expose kvex-api.h to consumers that link llama-kvex (the llama library)
target_include_directories(llama-kvex PUBLIC .)
target_include_directories(llama-kvex PRIVATE ${_kvex_lz4_dir} "${KVEX_NVCOMP_DIR}/include")

# copy the nvCOMP runtime DLLs next to the built targets so the exes find them
file(GLOB _kvex_nvcomp_dlls "${KVEX_NVCOMP_DIR}/bin/nvcomp*.dll")
add_custom_command(TARGET llama-kvex POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_kvex_nvcomp_dlls} $<TARGET_FILE_DIR:llama-kvex>
    COMMENT "Copying the nvCOMP runtime DLLs")

target_compile_features(llama-kvex PRIVATE cxx_std_17)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-kvex PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-kvex PRIVATE KVEX_BUILD)
    target_compile_definitions(llama-kvex PUBLIC  KVEX_SHARED)
endif()

# smoke test: force GGML_OP_KV_HOST_ATTN through the CUDA backend. links
# llama-kvex so the handler is registered at load time and the op computes for real.
option(KVEX_BUILD_SMOKE "Build the Kvex host-attention smoke test" OFF)
if (KVEX_BUILD_SMOKE AND NOT GGML_BACKEND_DL)
    find_package(CUDAToolkit REQUIRED)
    add_executable(kvex-host-attn-smoke kvex-host-attn-smoke.cpp)
    target_link_libraries(kvex-host-attn-smoke PRIVATE ggml ggml-cuda llama-kvex CUDA::cudart_static)
endif()

# functional test: manager streaming attention vs a CPU reference.
# host-only executable (no kernels) using the CUDA runtime API, so it is a
# plain CXX target that links the static CUDA runtime. this avoids the
# MSBuild CUDA-executable target bug (MSB4023) on Windows.
option(KVEX_BUILD_TEST "Build the Kvex host-attention functional test" OFF)
if (KVEX_BUILD_TEST)
    # the CUDA::cudart_static imported target is created in the ggml-cuda
    # subdirectory scope; re-find the toolkit here so it is visible to this dir
    find_package(CUDAToolkit REQUIRED)
    add_executable(kvex-host-attn-test kvex-host-attn-test.cpp)
    target_link_libraries(kvex-host-attn-test PRIVATE llama-kvex CUDA::cudart_static)
endif()

# tier gate test: Inc 3 Passo B gate: the dense pool + pinned RAM arena split
# of the manager write path (small pool -> spill, arena growth, grow-over
# migration). same pattern as kvex-host-attn-test (plain CXX + cudart_static).
option(KVEX_BUILD_TIER_TEST "Build the Kvex gather tier test" OFF)
if (KVEX_BUILD_TIER_TEST)
    find_package(CUDAToolkit REQUIRED)
    add_executable(kvex-gather-tier-test kvex-gather-tier-test.cpp)
    target_link_libraries(kvex-gather-tier-test PRIVATE llama-kvex CUDA::cudart_static)
endif()

# state save/restore gate test: export/import of the logical K/V rows over the
# ring store (docs/KVEX_CROSS_SLOT_ISOLATION.md). same pattern as the tests
# above (plain CXX + cudart_static).
option(KVEX_BUILD_STATE_TEST "Build the Kvex state save/restore test" OFF)
if (KVEX_BUILD_STATE_TEST)
    find_package(CUDAToolkit REQUIRED)
    add_executable(kvex-state-test kvex-state-test.cpp)
    target_link_libraries(kvex-state-test PRIVATE llama-kvex CUDA::cudart_static)
endif()

# LSE gate test: Inc 2 (T3) gate: ggml_flash_attn_ext LSE output (src[5]) on
# the CUDA backend vs a host reference, plus a two-branch Part 5 merge dry run.
# plain ggml ops only, no llama-kvex needed.
option(KVEX_BUILD_LSE_TEST "Build the Kvex LSE gate test" OFF)
if (KVEX_BUILD_LSE_TEST AND NOT GGML_BACKEND_DL)
    find_package(CUDAToolkit REQUIRED)
    add_executable(kvex-lse-test kvex-lse-test.cpp)
    target_link_libraries(kvex-lse-test PRIVATE ggml ggml-cuda CUDA::cudart_static)
endif()

# LSE gate test (CPU): Inc 3 Passo A gate: ggml_flash_attn_ext LSE output
# (src[5]) on the CPU backend vs a host reference, over the two CPU decode
# paths (one_chunk and reduce_partials). plain ggml ops only, no CUDA.
option(KVEX_BUILD_LSE_CPU_TEST "Build the Kvex CPU LSE gate test" ON)
if (KVEX_BUILD_LSE_CPU_TEST)
    add_executable(kvex-lse-cpu-test kvex-lse-cpu-test.cpp)
    target_link_libraries(kvex-lse-cpu-test PRIVATE ggml ggml-cpu)
endif()
