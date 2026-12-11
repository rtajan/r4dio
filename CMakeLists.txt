cmake_minimum_required(VERSION 3.18)
project(r4dio LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_THREAD_PREFER_PTHREAD ON)
set(THREADS_PREFER_PTHREAD_FLAG ON)
set(PYBIND11_NEWPYTHON ON)

# StreamPU and pybind11 are found in the folders given by the installed `streampu` package
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -c "import streampu; print(streampu.get_cmake_dirs())"
                OUTPUT_VARIABLE SPU_CMAKE_DIRS OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE SPU_CMAKE_DIRS_RESULT)
if(NOT SPU_CMAKE_DIRS_RESULT EQUAL 0)
    message(FATAL_ERROR "The Python package `streampu` is required to build r4dio.")
endif()
if(NOT WIN32)
    string(REPLACE ":" ";" SPU_CMAKE_DIRS "${SPU_CMAKE_DIRS}")
endif()
list(APPEND CMAKE_PREFIX_PATH ${SPU_CMAKE_DIRS})

find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(cpptrace REQUIRED)
find_package(Julia 1.10.9 QUIET) # only when pyStreamPU was built with Julia
find_package(streampu REQUIRED)
message(STATUS "r4dio: StreamPU ${streampu_VERSION}")

file(GLOB_RECURSE R4DIO_WRAPPER_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/*.cpp")
pybind11_add_module(_cpp MODULE ${R4DIO_WRAPPER_SOURCES})
target_include_directories(_cpp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_include_directories(_cpp SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/lib/pocketfft)
target_compile_definitions(_cpp PRIVATE POCKETFFT_NO_MULTITHREADING)
target_link_libraries(_cpp PRIVATE spu::spu-static-lib)

if(Julia_FOUND AND JULIA_LIBRARY)
    get_filename_component(JULIA_LIBRARY_DIR "${JULIA_LIBRARY}" DIRECTORY)
    set_property(TARGET _cpp APPEND PROPERTY BUILD_RPATH "${JULIA_LIBRARY_DIR}")
    set_property(TARGET _cpp APPEND PROPERTY INSTALL_RPATH "${JULIA_LIBRARY_DIR}")
endif()

install(TARGETS _cpp LIBRARY DESTINATION r4dio)
