# Basis Universal's bc7f, the real-time analytical BC7 encoder in the single-file transcoder: the fastest BC7.
# KTX2 and Zstd are compiled out; nothing is multi-threaded.
option(SLOP_WITH_BASISU_BC7F "Benchmark against Basis Universal's bc7f" ON)
if(SLOP_WITH_BASISU_BC7F)
    CPMAddPackage(NAME basis_universal GIT_REPOSITORY https://github.com/BinomialLLC/basis_universal GIT_TAG v2_50 GIT_SHALLOW ON DOWNLOAD_ONLY YES)
    add_library(slop_ref_basisu STATIC "${basis_universal_SOURCE_DIR}/transcoder/basisu_transcoder.cpp")
    target_include_directories(slop_ref_basisu SYSTEM PUBLIC "${basis_universal_SOURCE_DIR}/transcoder")
    target_compile_definitions(slop_ref_basisu PUBLIC BASISD_SUPPORT_KTX2=0 BASISD_SUPPORT_KTX2_ZSTD=0)
    target_compile_features(slop_ref_basisu PRIVATE cxx_std_17)
    slop_third_party(slop_ref_basisu)
    slop_add_reference(NAME basisu_bc7f VERSION "2.50" LIBRARIES slop_ref_basisu)
endif()
