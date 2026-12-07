#
# Synthetic tests for the dynamic per-layer VRAM region (design sections 2,
# 11). The region module is pure logic (no ggml, no GPU): the buffer
# relocation goes through the backend hooks, which the test wires to a host
# fake of the CUDA driver allocator.
#

cmake_minimum_required(VERSION 3.16)
project(vram_tests CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LC_DIR "D:/AI/llama.cpp" CACHE PATH "llama.cpp source dir")

add_executable(test_vram
    ${LC_DIR}/src/llama-moe-vram.cpp
    test_vram.cpp
)
target_include_directories(test_vram PRIVATE ${LC_DIR}/src)
