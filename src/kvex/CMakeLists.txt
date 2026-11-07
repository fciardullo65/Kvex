#
# Kvex Module B: host-resident KV streaming (CUDA only)
#

if (NOT CMAKE_CUDA_ARCHITECTURES)
    # no explicit list: build for the local GPU, like ggml-cuda does
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

add_library(llama-kvex
    kvex-api.h
    kvex-api.cpp
    kv_stream_manager.h
    kv_stream_manager.cu
    kvex_fa_kernel.cuh
    kvex_fa_kernel.cu
    kvex-handler.cpp
)

target_link_libraries(llama-kvex PRIVATE ggml)

# expose kvex-api.h to consumers that link llama-kvex (the llama library)
target_include_directories(llama-kvex PUBLIC .)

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
