cmake_minimum_required(VERSION 3.16)
project(llm_fp8_mx_quant LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(fp8mx STATIC src/fp8mx.c)
target_include_directories(fp8mx PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(fp8mx PRIVATE -Wall -Wextra -Wpedantic)

add_executable(demo_fp8mx src/demo.c)
target_link_libraries(demo_fp8mx PRIVATE fp8mx m)

enable_testing()

add_executable(test_fp8mx tests/test_fp8mx.c)
target_link_libraries(test_fp8mx PRIVATE fp8mx m)
add_test(NAME test_fp8mx COMMAND test_fp8mx)
