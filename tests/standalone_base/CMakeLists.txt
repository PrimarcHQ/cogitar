cmake_minimum_required(VERSION 3.25)
project(cogitar_base_consumer LANGUAGES CXX)

find_package(cogitar CONFIG REQUIRED COMPONENTS base)
add_executable(base_consumer consumer.cpp)
target_link_libraries(base_consumer PRIVATE cogitar::base)
enable_testing()
add_test(NAME base_consumer COMMAND base_consumer)
