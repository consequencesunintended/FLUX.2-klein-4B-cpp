cmake_minimum_required(VERSION 3.14)
project(flux2.cpp C CXX)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# build everything into self-contained binaries unless asked otherwise
option(BUILD_SHARED_LIBS "build shared libraries" OFF)

# tinyBLAS kernels: a large speedup for matrix multiplication on CPU
option(GGML_LLAMAFILE "ggml: use LLAMAFILE" ON)

if (NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt)
    message(FATAL_ERROR "ggml is missing, run: git submodule update --init")
endif()
add_subdirectory(ggml)

find_package(Threads REQUIRED)

add_library(flux2 src/flux2.cpp src/tokenizer.cpp src/image.cpp)
target_include_directories(flux2 PUBLIC include PRIVATE src)
target_link_libraries(flux2 PUBLIC ggml)
set_target_properties(flux2 PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(flux2-cli examples/cli/main.cpp)
target_include_directories(flux2-cli PRIVATE third_party)
target_link_libraries(flux2-cli PRIVATE flux2)

add_executable(flux2-convert tools/convert.cpp)
target_include_directories(flux2-convert PRIVATE third_party)
target_link_libraries(flux2-convert PRIVATE ggml Threads::Threads)

enable_testing()
add_executable(test-units tests/test-units.cpp)
target_include_directories(test-units PRIVATE src)
target_link_libraries(test-units PRIVATE flux2)
add_test(NAME test-units COMMAND test-units)
