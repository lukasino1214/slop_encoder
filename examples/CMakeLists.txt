# The examples (SLOP_BUILD_EXAMPLES=ON):
#   slop_encode_image   an image file (PNG, JPEG, TGA, ...) to a BC7 .dds, on every core
#   slop_gpu_encode     an image encoded on the GPU and the CPU, with the bytes compared (with SLOP_CUDA)
# examples/find_package is a project of its own: a program that finds an installed slop_encoder.

include(${PROJECT_SOURCE_DIR}/cmake/CPM.cmake)
CPMAddPackage(
    NAME stb
    GIT_REPOSITORY https://github.com/nothings/stb
    GIT_TAG        21866938dc8288aec83f31bb02e655a0d3847cd7
    GIT_PROGRESS   TRUE
    DOWNLOAD_ONLY YES
)

add_executable(slop_encode_image "encode_image.cpp")
target_link_libraries(slop_encode_image PRIVATE slop::encoder)
target_compile_features(slop_encode_image PRIVATE cxx_std_20)
target_include_directories(slop_encode_image SYSTEM PRIVATE "${stb_SOURCE_DIR}")
if(WIN32)
    target_compile_definitions(slop_encode_image PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

if(SLOP_CUDA)
    add_executable(slop_gpu_encode "gpu_encode.cpp")
    target_link_libraries(slop_gpu_encode PRIVATE slop::encoder_cuda CUDA::cudart_static)
    target_compile_features(slop_gpu_encode PRIVATE cxx_std_20)
endif()
