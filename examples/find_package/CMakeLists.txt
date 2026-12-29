# A program that uses an installed slop_encoder, as a project of its own:
#
#   cmake --install <slop_encoder build> --config Release --prefix <prefix>
#   cmake -S examples/find_package -B <build> -DCMAKE_PREFIX_PATH=<prefix>
#   cmake --build <build> --config Release

cmake_minimum_required(VERSION 3.25)
project(slop_encoder_consumer LANGUAGES CXX)

find_package(slop_encoder 0.8 REQUIRED)

add_executable(consumer "main.cpp")
target_link_libraries(consumer PRIVATE slop::encoder)
