#
# The minidump reader for the llama-server crash hunt (no GPU, no model: it
# only parses the WER dumps). dbghelp resolves the symbols from the PDBs next
# to the images.
#

cmake_minimum_required(VERSION 3.16)
project(dumpinfo CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(dumpinfo dumpinfo.cpp)
target_link_libraries(dumpinfo PRIVATE dbghelp)
