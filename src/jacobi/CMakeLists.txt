add_library(pls_jacobi_cpu STATIC cpu/jacobi.cpp)
add_library(pls::jacobi_cpu ALIAS pls_jacobi_cpu)

target_include_directories(
  pls_jacobi_cpu
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)
target_link_libraries(pls_jacobi_cpu PUBLIC pls::common)
target_compile_features(pls_jacobi_cpu PUBLIC cxx_std_17)
pls_enable_warnings(pls_jacobi_cpu)

if(PLS_ENABLE_OPENMP)
  add_library(pls_jacobi_openmp STATIC openmp/jacobi.cpp)
  add_library(pls::jacobi_openmp ALIAS pls_jacobi_openmp)

  target_include_directories(
    pls_jacobi_openmp
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_jacobi_openmp PUBLIC pls::common_openmp)
  target_compile_features(pls_jacobi_openmp PUBLIC cxx_std_17)
  target_compile_definitions(pls_jacobi_openmp PUBLIC PLS_HAS_OPENMP=1)
  pls_enable_warnings(pls_jacobi_openmp)
endif()

if(PLS_ENABLE_MPI)
  add_library(pls_jacobi_mpi STATIC mpi/jacobi.cpp)
  add_library(pls::jacobi_mpi ALIAS pls_jacobi_mpi)

  target_include_directories(
    pls_jacobi_mpi
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_jacobi_mpi PUBLIC pls::common_mpi)
  target_compile_features(pls_jacobi_mpi PUBLIC cxx_std_17)
  target_compile_definitions(pls_jacobi_mpi PUBLIC PLS_HAS_MPI=1)
  pls_enable_warnings(pls_jacobi_mpi)
endif()

if(PLS_ENABLE_CUDA)
  add_library(pls_jacobi_cuda STATIC cuda/jacobi.cu)
  add_library(pls::jacobi_cuda ALIAS pls_jacobi_cuda)

  target_include_directories(
    pls_jacobi_cuda
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_jacobi_cuda PUBLIC pls::common_cuda)
  target_compile_features(pls_jacobi_cuda PUBLIC cxx_std_17 cuda_std_17)
  target_compile_definitions(pls_jacobi_cuda PUBLIC PLS_HAS_CUDA=1)
  set_target_properties(
    pls_jacobi_cuda
    PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
  )
  pls_enable_warnings(pls_jacobi_cuda)
endif()
