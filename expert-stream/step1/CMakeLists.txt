#
# Step 1 harness: head184_replay
#
# Links against the pre-built shared ggml libs in ${LC_BUILD_DIR}.
# No production CMake file is modified; the binary is built into the
# harness build dir with the runtime DLLs copied next to it.
#

cmake_minimum_required(VERSION 3.16)
project(head184_replay CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LC_DIR "D:/AI/llama.cpp" CACHE PATH "llama.cpp source dir")
set(LC_BUILD_DIR "${LC_DIR}/build-step0" CACHE PATH "pre-built shared llama.cpp build dir (Release)")

add_executable(head184_replay head184_replay.cpp)

target_include_directories(head184_replay PRIVATE
    ${LC_DIR}/ggml/include
)

# import libraries of the pre-built shared libs
target_link_libraries(head184_replay
    ${LC_BUILD_DIR}/ggml/src/Release/ggml.lib
    ${LC_BUILD_DIR}/ggml/src/Release/ggml-base.lib
    ${LC_BUILD_DIR}/ggml/src/Release/ggml-cpu.lib
    ${LC_BUILD_DIR}/ggml/src/ggml-cuda/Release/ggml-cuda.lib
)

# copy the runtime DLLs next to the binary so it runs standalone
add_custom_command(TARGET head184_replay POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${LC_BUILD_DIR}/bin/Release
        $<TARGET_FILE_DIR:head184_replay>
    COMMENT "copying ggml runtime DLLs next to head184_replay"
)
