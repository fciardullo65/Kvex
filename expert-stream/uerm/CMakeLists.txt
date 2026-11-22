#
# UERM core unit tests (design section 20.3, implementation step 2, no GPU)
#
# Builds the core source directly from the llama.cpp tree; no pre-built
# library is needed (the core has no llama.cpp dependency).
#

cmake_minimum_required(VERSION 3.16)
project(test_uerm CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()

set(LC_DIR "D:/AI/llama.cpp" CACHE PATH "llama.cpp source dir")

add_executable(test_uerm
    test_uerm.cpp
    ${LC_DIR}/src/llama-uerm.cpp
)

target_include_directories(test_uerm PRIVATE ${LC_DIR}/src)
