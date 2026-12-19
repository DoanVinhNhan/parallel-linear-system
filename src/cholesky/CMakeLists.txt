add_library(pls_cholesky_cpu STATIC cpu/cholesky.cpp)
add_library(pls::cholesky_cpu ALIAS pls_cholesky_cpu)

target_include_directories(
  pls_cholesky_cpu
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)
target_link_libraries(pls_cholesky_cpu PUBLIC pls::common)
target_compile_features(pls_cholesky_cpu PUBLIC cxx_std_17)
pls_enable_warnings(pls_cholesky_cpu)

if(PLS_ENABLE_OPENMP)
  add_library(pls_cholesky_openmp STATIC openmp/cholesky.cpp)
  add_library(pls::cholesky_openmp ALIAS pls_cholesky_openmp)

  target_include_directories(
    pls_cholesky_openmp
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_cholesky_openmp PUBLIC pls::common_openmp)
  target_compile_features(pls_cholesky_openmp PUBLIC cxx_std_17)
  target_compile_definitions(pls_cholesky_openmp PUBLIC PLS_HAS_OPENMP=1)
  pls_enable_warnings(pls_cholesky_openmp)
endif()

if(PLS_ENABLE_MPI)
  add_library(pls_cholesky_mpi STATIC mpi/cholesky.cpp)
  add_library(pls::cholesky_mpi ALIAS pls_cholesky_mpi)

  target_include_directories(
    pls_cholesky_mpi
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_cholesky_mpi PUBLIC pls::common_mpi)
  target_compile_features(pls_cholesky_mpi PUBLIC cxx_std_17)
  target_compile_definitions(pls_cholesky_mpi PUBLIC PLS_HAS_MPI=1)
  pls_enable_warnings(pls_cholesky_mpi)
endif()

if(PLS_ENABLE_CUDA)
  add_library(pls_cholesky_cuda STATIC cuda/cholesky.cu)
  add_library(pls::cholesky_cuda ALIAS pls_cholesky_cuda)

  target_include_directories(
    pls_cholesky_cuda
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_cholesky_cuda PUBLIC pls::common_cuda)
  target_compile_features(pls_cholesky_cuda PUBLIC cxx_std_17 cuda_std_17)
  target_compile_definitions(pls_cholesky_cuda PUBLIC PLS_HAS_CUDA=1)
  set_target_properties(
    pls_cholesky_cuda
    PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
  )
  pls_enable_warnings(pls_cholesky_cuda)
endif()
