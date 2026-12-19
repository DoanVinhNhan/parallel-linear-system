add_library(pls_dot_product_cpu STATIC cpu/dot_product.cpp)
add_library(pls::dot_product_cpu ALIAS pls_dot_product_cpu)

target_include_directories(
  pls_dot_product_cpu
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)
target_link_libraries(pls_dot_product_cpu PUBLIC pls::common)
target_compile_features(pls_dot_product_cpu PUBLIC cxx_std_17)
pls_enable_warnings(pls_dot_product_cpu)

if(PLS_ENABLE_OPENMP)
  add_library(pls_dot_product_openmp STATIC openmp/dot_product.cpp)
  add_library(pls::dot_product_openmp ALIAS pls_dot_product_openmp)

  target_include_directories(
    pls_dot_product_openmp
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_dot_product_openmp PUBLIC pls::common_openmp)
  target_compile_features(pls_dot_product_openmp PUBLIC cxx_std_17)
  target_compile_definitions(pls_dot_product_openmp PUBLIC PLS_HAS_OPENMP=1)
  pls_enable_warnings(pls_dot_product_openmp)
endif()

if(PLS_ENABLE_CUDA)
  add_library(pls_dot_product_cuda STATIC cuda/dot_product.cu)
  add_library(pls::dot_product_cuda ALIAS pls_dot_product_cuda)

  target_include_directories(
    pls_dot_product_cuda
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_dot_product_cuda PUBLIC pls::common_cuda)
  target_compile_features(pls_dot_product_cuda PUBLIC cxx_std_17 cuda_std_17)
  target_compile_definitions(pls_dot_product_cuda PUBLIC PLS_HAS_CUDA=1)
  set_target_properties(
    pls_dot_product_cuda
    PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
  )
  pls_enable_warnings(pls_dot_product_cuda)
endif()
