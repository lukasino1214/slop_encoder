# etcpak (Bartosz Taudul): the speed ceiling for BC1/3/4/5 (SIMD). Only the codec sources are built; its TaskDispatch
# thread pool belongs to the command-line tool and is not compiled. ProcessDxtc.cpp references the dither and the
# bundled bc7enc, so those are compiled too, with their symbols renamed by etcpak_rename.h.
option(SLOP_WITH_ETCPAK "Benchmark against etcpak" ON)
if(SLOP_WITH_ETCPAK)
    CPMAddPackage(NAME etcpak GIT_REPOSITORY https://github.com/wolfpld/etcpak GIT_TAG 2.1 GIT_SHALLOW ON DOWNLOAD_ONLY YES)
    set(_etcpak_rename "${PROJECT_SOURCE_DIR}/bench/third_party/etcpak_rename.h")
    add_library(slop_ref_etcpak STATIC
        "${etcpak_SOURCE_DIR}/ProcessDxtc.cpp"
        "${etcpak_SOURCE_DIR}/Dither.cpp"
        "${etcpak_SOURCE_DIR}/bc7enc.cpp"
    )
    if(MSVC)
        target_compile_options(slop_ref_etcpak PRIVATE "/FI${_etcpak_rename}")
    else()
        target_compile_options(slop_ref_etcpak PRIVATE -include "${_etcpak_rename}")
    endif()
    target_compile_features(slop_ref_etcpak PRIVATE cxx_std_20)
    slop_third_party(slop_ref_etcpak)
    # etcpak's headers are reached through a forwarding header, so its bc7enc.h never shadows another library's.
    set(_etcpak_forward "${CMAKE_CURRENT_BINARY_DIR}/forward/etcpak")
    file(WRITE "${_etcpak_forward}/etcpak_dxtc.hpp" "#pragma once\n#include \"${_etcpak_rename}\"\n#include \"${etcpak_SOURCE_DIR}/bc7enc.h\"\n#include \"${etcpak_SOURCE_DIR}/ProcessDxtc.hpp\"\n")
    slop_add_reference(NAME etcpak VERSION "2.1" LIBRARIES slop_ref_etcpak INCLUDES "${_etcpak_forward}")
endif()
