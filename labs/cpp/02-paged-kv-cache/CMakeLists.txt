cmake_minimum_required(VERSION 3.16)
project(llm_paged_kv_cache LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(paged_kv STATIC src/paged_kv.cpp)
target_include_directories(paged_kv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(paged_kv PRIVATE -Wall -Wextra -Wpedantic)

add_executable(demo_paged_kv src/demo.cpp)
target_link_libraries(demo_paged_kv PRIVATE paged_kv)

include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_executable(test_paged_kv tests/test_paged_kv.cpp)
target_link_libraries(test_paged_kv PRIVATE paged_kv GTest::gtest_main)
add_test(NAME test_paged_kv COMMAND test_paged_kv)
