# zap (WatchDogStudios): single-header C11 BC1/3/4/5 encoder (zap_tex.h, header-only), run without RDO: the best
# moderate-speed BC1-5 quality.
option(SLOP_WITH_ZAP "Benchmark against zap" ON)
if(SLOP_WITH_ZAP)
    CPMAddPackage(NAME zap GIT_REPOSITORY https://github.com/WatchDogStudios/zap GIT_TAG v1.3.0 GIT_SHALLOW ON DOWNLOAD_ONLY YES)
    slop_add_reference(NAME zap VERSION "1.3.0" INCLUDES "${zap_SOURCE_DIR}")
endif()
