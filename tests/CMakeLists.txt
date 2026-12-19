add_executable(pls_cpu_tests cpu_algorithms_test.cpp)

target_link_libraries(
  pls_cpu_tests
  PRIVATE
    pls::common
    pls::dot_product_cpu
    pls::jacobi_cpu
    pls::cg_cpu
    pls::cholesky_cpu
)

if(PLS_ENABLE_OPENMP)
  target_link_libraries(
    pls_cpu_tests
    PRIVATE
      pls::common_openmp
      pls::dot_product_openmp
      pls::jacobi_openmp
      pls::cg_openmp
      pls::cholesky_openmp
  )
  target_compile_definitions(pls_cpu_tests PRIVATE PLS_HAS_OPENMP=1)
endif()

target_compile_features(pls_cpu_tests PRIVATE cxx_std_17)
pls_enable_warnings(pls_cpu_tests)

add_test(NAME cpu_algorithms COMMAND pls_cpu_tests)

if(PLS_ENABLE_MPI)
  add_executable(pls_mpi_tests mpi_algorithms_test.cpp)
  target_link_libraries(
    pls_mpi_tests
    PRIVATE
      pls::common_mpi
      pls::dot_product_mpi
      pls::jacobi_mpi
      pls::cg_mpi
      pls::cholesky_mpi
  )
  target_compile_features(pls_mpi_tests PRIVATE cxx_std_17)
  target_compile_definitions(pls_mpi_tests PRIVATE PLS_HAS_MPI=1)
  pls_enable_warnings(pls_mpi_tests)

  foreach(process_count IN ITEMS 1 2 4 8)
    add_test(
      NAME mpi_algorithms_${process_count}
      COMMAND
        ${MPIEXEC_EXECUTABLE}
        ${MPIEXEC_NUMPROC_FLAG} ${process_count}
        ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:pls_mpi_tests>
        ${MPIEXEC_POSTFLAGS}
    )
    set_tests_properties(
      mpi_algorithms_${process_count}
      PROPERTIES
        PROCESSORS ${process_count}
        ENVIRONMENT "OMPI_MCA_rmaps_base_oversubscribe=1"
    )
  endforeach()
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(
  NAME benchmark_runner
  COMMAND
    ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_runner_test.py
    ${PROJECT_SOURCE_DIR}
)

if(PLS_ENABLE_CUDA)
  add_executable(pls_cuda_tests cuda_algorithms_test.cpp)
  target_link_libraries(
    pls_cuda_tests
    PRIVATE
      pls::common
      pls::common_cuda
      pls::dot_product_cuda
      pls::jacobi_cuda
      pls::cg_cuda
      pls::cholesky_cuda
  )
  target_compile_features(pls_cuda_tests PRIVATE cxx_std_17)
  target_compile_definitions(pls_cuda_tests PRIVATE PLS_HAS_CUDA=1)
  pls_enable_warnings(pls_cuda_tests)
  add_test(NAME cuda_algorithms COMMAND pls_cuda_tests)
endif()
