#
# Synthetic tests for the SSD -> RAM loader (the new tiered-streaming design,
# plan section 2). The loader is pure logic (no ggml, no GPU): a fake SSD is
# read through a fake range reader into the real llama_moe_ram pool.
#

cmake_minimum_required(VERSION 3.16)
project(loader_tests CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LC_DIR "D:/AI/llama.cpp" CACHE PATH "llama.cpp source dir")

add_executable(test_loader
    ${LC_DIR}/src/llama-moe-loader.cpp
    ${LC_DIR}/src/llama-moe-ram.cpp
    test_loader.cpp
)
target_include_directories(test_loader PRIVATE ${LC_DIR}/src)
