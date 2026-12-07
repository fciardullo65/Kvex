#
# Step 4 harness: step4_dump
#
# Section 20.6 numerical-correctness harness: loads the model, runs a fixed
# teacher-forced prompt (greedy decode), and dumps the FULL logits of every
# forwarded token plus the token chain. The same binary runs the baseline
# (flag off) and the streaming (--moe-stream) configurations, so the two
# runs are directly comparable.
#
# Links against the pre-built shared llama.cpp in ${LC_BUILD_DIR} (the ENGINE
# build, the main build dir). No production CMake file is modified; the
# binary is built into the harness build dir with the runtime DLLs copied
# next to it.
#

cmake_minimum_required(VERSION 3.16)
project(step4_dump CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LC_DIR "D:/AI/llama.cpp" CACHE PATH "llama.cpp source dir")
set(LC_BUILD_DIR "${LC_DIR}/build" CACHE PATH "pre-built shared llama.cpp build dir (Release, the engine build)")

add_executable(step4_dump step4_dump.cpp)

target_include_directories(step4_dump PRIVATE
    ${LC_DIR}/include
    ${LC_DIR}/common
    ${LC_DIR}/src
    ${LC_DIR}/ggml/include
)

# import libraries of the pre-built shared libs
target_link_libraries(step4_dump
    ${LC_BUILD_DIR}/src/Release/llama.lib
    ${LC_BUILD_DIR}/common/Release/llama-common.lib
    ${LC_BUILD_DIR}/ggml/src/Release/ggml.lib
    ${LC_BUILD_DIR}/ggml/src/Release/ggml-base.lib
    ${LC_BUILD_DIR}/ggml/src/Release/ggml-cpu.lib
    ${LC_BUILD_DIR}/ggml/src/ggml-cuda/Release/ggml-cuda.lib
    ${LC_BUILD_DIR}/src/kvex/Release/llama-kvex.lib
)

# the crash handler writes minidumps (dbghelp)
if (WIN32)
    target_link_libraries(step4_dump dbghelp)
endif()

# copy the runtime DLLs next to the binary so it runs standalone
add_custom_command(TARGET step4_dump POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${LC_BUILD_DIR}/bin/Release
        $<TARGET_FILE_DIR:step4_dump>
    COMMENT "copying llama.cpp runtime DLLs next to step4_dump"
)
