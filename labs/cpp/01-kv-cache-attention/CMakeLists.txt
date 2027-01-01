cmake_minimum_required(VERSION 3.16)
project(llm_attention LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(attention STATIC src/attention.cpp)
target_include_directories(attention PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(attention PRIVATE -Wall -Wextra -Wpedantic)

add_executable(demo_attention src/demo.cpp)
target_link_libraries(demo_attention PRIVATE attention)

include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_executable(test_attention tests/test_attention.cpp)
target_link_libraries(test_attention PRIVATE attention GTest::gtest_main)
add_test(NAME test_attention COMMAND test_attention)
