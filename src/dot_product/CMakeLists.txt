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
