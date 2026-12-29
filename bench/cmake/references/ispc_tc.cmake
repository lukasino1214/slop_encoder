# Intel ISPC Texture Compressor (BC1, BC3-5, BC6H, BC7; ETC1/ASTC not built): the SIMD sweet spot for BC1-5 and the
# only fast BC6H. The ISPC kernels use no tasks; the thread pool in Intel's samples is host code that is not compiled.
option(SLOP_WITH_ISPC_TC "Benchmark against the Intel ISPC Texture Compressor (needs ISPC)" ON)
if(SLOP_WITH_ISPC_TC)
    enable_language(ISPC)
    set(SLOP_ISPC_TC_COMMIT 79ddbc90334fc31edd438e68ccb0fe99b4e15aab)
    CPMAddPackage(NAME ISPCTextureCompressor GIT_REPOSITORY https://github.com/GameTechDev/ISPCTextureCompressor GIT_TAG ${SLOP_ISPC_TC_COMMIT} DOWNLOAD_ONLY YES)
    set(_dir "${ISPCTextureCompressor_SOURCE_DIR}/ispc_texcomp")
    add_library(slop_ref_ispc_tc STATIC "${_dir}/kernel.ispc" "${_dir}/ispc_texcomp.cpp")
    set_target_properties(slop_ref_ispc_tc PROPERTIES
        ISPC_INSTRUCTION_SETS "${SLOP_ISPC_TARGETS}"
        ISPC_HEADER_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/ispc/ispc_tc")
    target_compile_options(slop_ref_ispc_tc PRIVATE $<$<COMPILE_LANGUAGE:ISPC>:--opt=fast-math -O2>)
    target_include_directories(slop_ref_ispc_tc PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/ispc/ispc_tc")
    target_include_directories(slop_ref_ispc_tc SYSTEM PUBLIC "${_dir}")
    slop_third_party(slop_ref_ispc_tc)
    string(SUBSTRING "${SLOP_ISPC_TC_COMMIT}" 0 7 _short)
    string(REPLACE ";" "," _targets "${SLOP_ISPC_TARGETS}")
    slop_add_reference(NAME ispc_tc VERSION "${_short}, ISPC ${CMAKE_ISPC_COMPILER_VERSION} ${_targets}" LIBRARIES slop_ref_ispc_tc)
endif()
