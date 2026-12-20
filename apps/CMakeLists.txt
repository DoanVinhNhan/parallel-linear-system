add_executable(pls_solve solve/main.cpp)
add_executable(pls_dot_product dot_product/main.cpp)

target_link_libraries(
  pls_solve
  PRIVATE
    pls::common
    pls::jacobi_cpu
    pls::cg_cpu
    pls::cholesky_cpu
)

target_link_libraries(
  pls_dot_product
  PRIVATE
    pls::common
    pls::dot_product_cpu
)

if(PLS_ENABLE_OPENMP)
  target_link_libraries(
    pls_solve
    PRIVATE
      pls::common_openmp
      pls::jacobi_openmp
      pls::cg_openmp
      pls::cholesky_openmp
  )
  target_compile_definitions(pls_solve PRIVATE PLS_HAS_OPENMP=1)

  target_link_libraries(pls_dot_product PRIVATE pls::dot_product_openmp)
  target_compile_definitions(pls_dot_product PRIVATE PLS_HAS_OPENMP=1)
endif()

if(PLS_ENABLE_MPI)
  target_link_libraries(
    pls_solve
    PRIVATE
      pls::common_mpi
      pls::jacobi_mpi
      pls::cg_mpi
      pls::cholesky_mpi
  )
  target_compile_definitions(pls_solve PRIVATE PLS_HAS_MPI=1)

  target_link_libraries(
    pls_dot_product
    PRIVATE
      pls::common_mpi
      pls::dot_product_mpi
  )
  target_compile_definitions(pls_dot_product PRIVATE PLS_HAS_MPI=1)
endif()

if(PLS_ENABLE_CUDA)
  target_link_libraries(
    pls_solve
    PRIVATE
      pls::common_cuda
      pls::jacobi_cuda
      pls::cg_cuda
      pls::cholesky_cuda
  )
  target_compile_definitions(pls_solve PRIVATE PLS_HAS_CUDA=1)

  target_link_libraries(pls_dot_product PRIVATE pls::dot_product_cuda)
  target_compile_definitions(pls_dot_product PRIVATE PLS_HAS_CUDA=1)
endif()

target_compile_features(pls_solve PRIVATE cxx_std_17)
pls_enable_warnings(pls_solve)

target_compile_features(pls_dot_product PRIVATE cxx_std_17)
pls_enable_warnings(pls_dot_product)
