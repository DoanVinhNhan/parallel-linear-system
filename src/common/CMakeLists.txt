add_library(
  pls_common
  STATIC
    io/binary_io.cpp
    metrics/metrics.cpp
    validation/problem_validation.cpp
)
add_library(pls::common ALIAS pls_common)

target_include_directories(
  pls_common
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)

target_link_libraries(pls_common PUBLIC pls::core)
target_compile_features(pls_common PUBLIC cxx_std_17)
pls_enable_warnings(pls_common)

if(PLS_ENABLE_OPENMP)
  add_library(
    pls_common_openmp
    STATIC
      backends/openmp/operations.cpp
  )
  add_library(pls::common_openmp ALIAS pls_common_openmp)

  target_include_directories(
    pls_common_openmp
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )

  target_link_libraries(
    pls_common_openmp
    PUBLIC
      pls::common
      OpenMP::OpenMP_CXX
  )
  target_compile_features(pls_common_openmp PUBLIC cxx_std_17)
  pls_enable_warnings(pls_common_openmp)
endif()

if(PLS_ENABLE_MPI)
  add_library(
    pls_common_mpi
    STATIC
      backends/mpi/mpi_support.cpp
  )
  add_library(pls::common_mpi ALIAS pls_common_mpi)

  target_include_directories(
    pls_common_mpi
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_common_mpi PUBLIC pls::common MPI::MPI_CXX)
  target_compile_features(pls_common_mpi PUBLIC cxx_std_17)
  target_compile_definitions(pls_common_mpi PUBLIC PLS_HAS_MPI=1)
  pls_enable_warnings(pls_common_mpi)
endif()

if(PLS_ENABLE_CUDA)
  add_library(
    pls_common_cuda
    STATIC
      backends/cuda/cuda_common.cu
  )
  add_library(pls::common_cuda ALIAS pls_common_cuda)

  target_include_directories(
    pls_common_cuda
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/backends/cuda
  )
  target_link_libraries(pls_common_cuda PUBLIC pls::common CUDA::cudart)
  target_compile_features(pls_common_cuda PUBLIC cxx_std_17 cuda_std_17)
  target_compile_definitions(pls_common_cuda PUBLIC PLS_HAS_CUDA=1)
  set_target_properties(
    pls_common_cuda
    PROPERTIES
      CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
      POSITION_INDEPENDENT_CODE ON
  )
  pls_enable_warnings(pls_common_cuda)
endif()
