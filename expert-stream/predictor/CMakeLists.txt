#
# Predictor harness: test_predictor (the llama_moe_predictor equivalence
# against the step 1 PyTorch reference rows). Links against the pre-built
# shared ggml libs in ${LC_BUILD_DIR}, like the step 1 harness.
#

cmake_minimum_required(VERSION 3.16)
project(test_predictor CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LC_DIR "D:/AI/llama.cpp" CACHE PATH "llama.cpp source dir")
set(LC_BUILD_DIR "${LC_DIR}/build-step0" CACHE PATH "pre-built shared llama.cpp build dir (Release)")

add_executable(test_predictor
    ${LC_DIR}/src/llama-moe-predictor.cpp
    test_predictor.cpp
)

target_include_directories(test_predictor PRIVATE
    ${LC_DIR}/src
    ${LC_DIR}/ggml/include
)

target_link_libraries(test_predictor
    ${LC_BUILD_DIR}/ggml/src/Release/ggml.lib
    ${LC_BUILD_DIR}/ggml/src/Release/ggml-base.lib
    ${LC_BUILD_DIR}/ggml/src/Release/ggml-cpu.lib
)

add_custom_command(TARGET test_predictor POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${LC_BUILD_DIR}/bin/Release
        $<TARGET_FILE_DIR:test_predictor>
    COMMENT "copying ggml runtime DLLs next to test_predictor"
)