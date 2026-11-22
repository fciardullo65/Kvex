#
# Step 2 harness: capture_dump
#
# Links against the pre-built shared llama.cpp in ${LC_BUILD_DIR}.
# No production CMake file is modified; the binary is built into the
# harness build dir with the runtime DLLs copied next to it.
#

cmake_minimum_required(VERSION 3.16)
project(capture_dump CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LC_DIR "D:/AI/llama.cpp" CACHE PATH "llama.cpp source dir")
set(LC_BUILD_DIR "${LC_DIR}/build-step0" CACHE PATH "pre-built shared llama.cpp build dir (Release)")

add_executable(capture_dump capture_dump.cpp)

target_include_directories(capture_dump PRIVATE
    ${LC_DIR}/include
    ${LC_DIR}/common
    ${LC_DIR}/src
    ${LC_DIR}/ggml/include
)

# import libraries of the pre-built shared libs
target_link_libraries(capture_dump
    ${LC_BUILD_DIR}/src/Release/llama.lib
    ${LC_BUILD_DIR}/common/Release/llama-common.lib
    ${LC_BUILD_DIR}/ggml/src/Release/ggml.lib
    ${LC_BUILD_DIR}/ggml/src/Release/ggml-base.lib
    ${LC_BUILD_DIR}/ggml/src/Release/ggml-cpu.lib
    ${LC_BUILD_DIR}/ggml/src/ggml-cuda/Release/ggml-cuda.lib
    ${LC_BUILD_DIR}/src/kvex/Release/llama-kvex.lib
)

# copy the runtime DLLs next to the binary so it runs standalone
add_custom_command(TARGET capture_dump POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${LC_BUILD_DIR}/bin/Release
        $<TARGET_FILE_DIR:capture_dump>
    COMMENT "copying llama.cpp runtime DLLs next to capture_dump"
)
