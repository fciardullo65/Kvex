#
# CPU-only differential test: the off standard MoE subgraph (grouped
# mul_mat_id) vs the engine per-expert loop (cpu_moe_standard). Same bytes,
# same x, same ids; the outputs must be bit-identical. No GPU, no model.
#
cmake_minimum_required(VERSION 3.16)
project(moetest CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LC_DIR "D:/AI/llama.cpp" CACHE PATH "llama.cpp source dir")
set(LC_BUILD_DIR "${LC_DIR}/build" CACHE PATH "pre-built shared llama.cpp build dir (Release)")

add_executable(moetest moetest.cpp)

target_include_directories(moetest PRIVATE
    ${LC_DIR}/ggml/include
)

target_link_libraries(moetest
    ${LC_BUILD_DIR}/ggml/src/Release/ggml.lib
    ${LC_BUILD_DIR}/ggml/src/Release/ggml-base.lib
    ${LC_BUILD_DIR}/ggml/src/Release/ggml-cpu.lib
)
