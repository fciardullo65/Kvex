#
# Step 3 tests (design sections 20.4, 20.5): the loader + expert location
# index + RAM substrate + FLOW 2 (SSD -> RAM) and FLOW 1 (RAM -> VRAM,
# mock transport). No GPU.
#
# Builds the module sources directly from the llama.cpp tree and links the
# pre-built ggml DLLs (the loader needs the gguf reader and the backend
# registry; the device enumeration symbols live in ggml.dll).
#

cmake_minimum_required(VERSION 3.16)
project(step3_tests CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LC_DIR "D:/AI/llama.cpp" CACHE PATH "llama.cpp source dir")
set(GGML_LIB_DIR "D:/AI/llama.cpp/build/ggml/src/Release" CACHE PATH "pre-built ggml lib dir")
set(BIN_DIR "D:/AI/llama.cpp/build/bin/Release" CACHE PATH "pre-built ggml dll dir")

set(MOE_CORE_SOURCES
    ${LC_DIR}/src/llama-uerm.cpp
    ${LC_DIR}/src/llama-moe-index.cpp
    ${LC_DIR}/src/llama-moe-ram.cpp
    ${LC_DIR}/src/llama-moe-flow2.cpp
    ${LC_DIR}/src/llama-moe-flow1.cpp
    ${LC_DIR}/src/llama-model-loader.cpp
    ${LC_DIR}/src/llama-mmap.cpp
    ${LC_DIR}/src/llama-arch.cpp
    ${LC_DIR}/src/llama-hparams.cpp
    ${LC_DIR}/src/llama-impl.cpp
)

function(add_step3_test name)
    add_executable(${name} ${name}.cpp ${MOE_CORE_SOURCES})
    target_include_directories(${name} PRIVATE ${LC_DIR}/src ${LC_DIR}/include ${LC_DIR}/ggml/include)
    target_compile_definitions(${name} PRIVATE GGML_SHARED)
    target_link_libraries(${name} PRIVATE ${GGML_LIB_DIR}/ggml-base.lib ${GGML_LIB_DIR}/ggml.lib)
    set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${BIN_DIR})
    set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE ${BIN_DIR})
endfunction()

add_step3_test(test_20_4)
add_step3_test(test_20_5)
