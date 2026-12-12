cmake_minimum_required(VERSION 3.25)
project(cogitar_installed_consumer LANGUAGES CXX)

set(COGITAR_TEST_VERSION 1.0 CACHE STRING "Minimum package version requested by the consumer")
find_package(cogitar ${COGITAR_TEST_VERSION} CONFIG REQUIRED)
add_executable(cogitar_consumer consumer.cpp)
target_link_libraries(cogitar_consumer PRIVATE cogitar::cogitar)

enable_testing()
add_test(NAME cogitar_consumer COMMAND cogitar_consumer)
