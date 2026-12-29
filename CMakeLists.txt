cmake_minimum_required(VERSION 3.15)
if (APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET 13.0 CACHE STRING "Oldest macOS version to support")
endif()
project(flux2.cpp C CXX)
if (APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 17)
endif()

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

add_library(flux2-converter STATIC src/convert.cpp)
target_include_directories(flux2-converter PUBLIC src PRIVATE third_party)
target_link_libraries(flux2-converter PUBLIC ggml Threads::Threads)

add_executable(flux2-convert tools/convert.cpp)
target_link_libraries(flux2-convert PRIVATE flux2-converter)

if (WIN32)
    # the manifest makes all file names and arguments UTF-8
    if (MSVC)
        add_compile_options(/utf-8)
        target_sources(flux2-cli PRIVATE examples/windows/utf8.manifest)
        target_sources(flux2-convert PRIVATE examples/windows/utf8.manifest)
    endif()

    add_executable(flux2-app WIN32 examples/windows/app.cpp examples/windows/app.rc)
    target_include_directories(flux2-app PRIVATE src)
    target_compile_definitions(flux2-app PRIVATE UNICODE _UNICODE NOMINMAX _WIN32_WINNT=0x0A00)
    target_link_libraries(flux2-app PRIVATE flux2 flux2-converter gdiplus comctl32 comdlg32 shell32 ole32)
    if (GGML_VULKAN OR GGML_CUDA)
        target_compile_definitions(flux2-app PRIVATE FLUX2_APP_GPU)
    endif()
    if (MSVC)
        # app.rc has the manifest already
        target_link_options(flux2-app PRIVATE /MANIFEST:NO)
    elseif (MINGW)
        target_link_options(flux2-app PRIVATE -municode)
    endif()
endif()

if (APPLE)
    add_executable(flux2-app MACOSX_BUNDLE examples/mac/app.mm)
    target_include_directories(flux2-app PRIVATE src)
    target_compile_options(flux2-app PRIVATE -fobjc-arc)
    target_link_libraries(flux2-app PRIVATE flux2 flux2-converter "-framework Cocoa" "-framework ImageIO")
    set_target_properties(flux2-app PROPERTIES
        OUTPUT_NAME "FLUX.2 klein"
        MACOSX_BUNDLE_INFO_PLIST ${CMAKE_CURRENT_SOURCE_DIR}/examples/mac/Info.plist.in)
endif()

enable_testing()
add_executable(test-units tests/test-units.cpp)
target_include_directories(test-units PRIVATE src)
target_link_libraries(test-units PRIVATE flux2)
add_test(NAME test-units COMMAND test-units)
