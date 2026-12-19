cmake_minimum_required(VERSION 3.24)

project(
  parallel_linear_system
  VERSION 0.1.0
  DESCRIPTION "Sequential, OpenMP, MPI, and CUDA dense linear-system solvers"
  LANGUAGES CXX
)

option(PLS_ENABLE_OPENMP "Build the OpenMP CPU backend" ON)
option(PLS_ENABLE_MPI "Build the MPI CPU backend" OFF)
option(PLS_ENABLE_CUDA "Build the CUDA backend" OFF)
option(PLS_ENABLE_WARNINGS "Enable strict compiler warnings" ON)
option(PLS_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(PLS_ENABLE_NATIVE_OPTIMIZATIONS
       "Optimize CPU code for the machine performing the build" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(PLS_ENABLE_NATIVE_OPTIMIZATIONS)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native>)
  else()
    message(FATAL_ERROR
            "PLS_ENABLE_NATIVE_OPTIMIZATIONS currently supports GNU and Clang")
  endif()
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules")
include(CompilerWarnings)
include(Sanitizers)

pls_configure_sanitizers()

if(PLS_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING
        "CUDA architectures to compile for" FORCE)
  endif()
  string(APPEND CMAKE_CUDA_FLAGS_DEBUG " -G")
  string(APPEND CMAKE_CUDA_FLAGS_RELEASE " -lineinfo")
endif()

if(PLS_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

if(PLS_ENABLE_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
endif()

include(CTest)

add_subdirectory(src)
add_subdirectory(apps)

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
