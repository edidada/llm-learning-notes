cmake_minimum_required(VERSION 3.16)
project(llm_int8_quant LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(quant STATIC src/quant.c)
target_include_directories(quant PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(quant PRIVATE -Wall -Wextra -Wpedantic)

add_executable(demo_quant src/demo.c)
target_link_libraries(demo_quant PRIVATE quant m)

enable_testing()

add_executable(test_quant tests/test_quant.c)
target_link_libraries(test_quant PRIVATE quant m)
add_test(NAME test_quant COMMAND test_quant)
