cmake_minimum_required(VERSION 3.24)

project(
  parallel_linear_system
  VERSION 0.1.0
  DESCRIPTION "Sequential, OpenMP, and CUDA dense linear-system solvers"
  LANGUAGES CXX
)

option(PLS_ENABLE_OPENMP "Build the OpenMP CPU backend" ON)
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
  message(FATAL_ERROR "The CUDA backend is not implemented yet; configure with PLS_ENABLE_CUDA=OFF")
endif()

if(PLS_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

include(CTest)

add_subdirectory(src)
add_subdirectory(apps)

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
