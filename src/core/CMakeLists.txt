add_library(pls_core STATIC status.cpp)
add_library(pls::core ALIAS pls_core)

target_include_directories(
  pls_core
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)

target_compile_features(pls_core PUBLIC cxx_std_17)
pls_enable_warnings(pls_core)
