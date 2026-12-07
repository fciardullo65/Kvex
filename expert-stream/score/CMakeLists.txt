#
# Synthetic tests for the per-(layer, expert) usage score (plan section 1.2).
# The score module is pure logic (no ggml, no GPU): the main thread records the
# atomic hits and the manager thread folds them into the scores with the decay.
#

cmake_minimum_required(VERSION 3.16)
project(score_tests CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LC_DIR "D:/AI/llama.cpp" CACHE PATH "llama.cpp source dir")

add_executable(test_score
    ${LC_DIR}/src/llama-moe-score.cpp
    test_score.cpp
)
target_include_directories(test_score PRIVATE ${LC_DIR}/src)
