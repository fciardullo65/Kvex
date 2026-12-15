#
# Synthetic tests for the tier manager (the new tiered-streaming design, plan
# steps 4-7; no GPU). The tier manager is driven with a host mock of the
# device transport (the alloc / free / h2d / d2h calls, fired synchronously)
# and a fake per-layer compute gate. Links the score, RAM, loader and region
# modules.
#

cmake_minimum_required(VERSION 3.16)
project(tier_tests CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LC_DIR "D:/AI/llama.cpp" CACHE PATH "llama.cpp source dir")

add_executable(test_tier
    ${LC_DIR}/src/llama-moe-tier.cpp
    ${LC_DIR}/src/llama-moe-score.cpp
    ${LC_DIR}/src/llama-moe-strata.cpp
    ${LC_DIR}/src/llama-moe-ram.cpp
    ${LC_DIR}/src/llama-moe-loader.cpp
    ${LC_DIR}/src/llama-moe-vram.cpp
    test_tier.cpp
)
target_include_directories(test_tier PRIVATE ${LC_DIR}/src)

# TEMP (expert-stream debug): the tier .cpp reads the per-process memory
# (GetProcessMemoryInfo); the tier test compiles it directly, so it needs
# psapi too. Removed before the final acceptance.
if (WIN32)
    target_link_libraries(test_tier PRIVATE psapi)
endif()
