add_library(pls_cg_cpu STATIC cpu/cg.cpp)
add_library(pls::cg_cpu ALIAS pls_cg_cpu)

target_include_directories(
  pls_cg_cpu
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)
target_link_libraries(pls_cg_cpu PUBLIC pls::common)
target_compile_features(pls_cg_cpu PUBLIC cxx_std_17)
pls_enable_warnings(pls_cg_cpu)

if(PLS_ENABLE_OPENMP)
  add_library(pls_cg_openmp STATIC openmp/cg.cpp)
  add_library(pls::cg_openmp ALIAS pls_cg_openmp)

  target_include_directories(
    pls_cg_openmp
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_cg_openmp PUBLIC pls::common_openmp)
  target_compile_features(pls_cg_openmp PUBLIC cxx_std_17)
  target_compile_definitions(pls_cg_openmp PUBLIC PLS_HAS_OPENMP=1)
  pls_enable_warnings(pls_cg_openmp)
endif()

if(PLS_ENABLE_MPI)
  add_library(pls_cg_mpi STATIC mpi/cg.cpp)
  add_library(pls::cg_mpi ALIAS pls_cg_mpi)

  target_include_directories(
    pls_cg_mpi
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_cg_mpi PUBLIC pls::common_mpi)
  target_compile_features(pls_cg_mpi PUBLIC cxx_std_17)
  target_compile_definitions(pls_cg_mpi PUBLIC PLS_HAS_MPI=1)
  pls_enable_warnings(pls_cg_mpi)
endif()

if(PLS_ENABLE_CUDA)
  add_library(pls_cg_cuda STATIC cuda/cg.cu)
  add_library(pls::cg_cuda ALIAS pls_cg_cuda)

  target_include_directories(
    pls_cg_cuda
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_cg_cuda PUBLIC pls::common_cuda)
  target_compile_features(pls_cg_cuda PUBLIC cxx_std_17 cuda_std_17)
  target_compile_definitions(pls_cg_cuda PUBLIC PLS_HAS_CUDA=1)
  set_target_properties(
    pls_cg_cuda
    PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
  )
  pls_enable_warnings(pls_cg_cuda)
endif()
