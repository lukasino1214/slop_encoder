# rgbcx 1.13 (BC1, BC3, BC4, BC5) from bc7enc_rdo: the scalar quality ladder.
option(SLOP_WITH_RGBCX "Benchmark against rgbcx" ON)
if(SLOP_WITH_RGBCX)
    include(${CMAKE_CURRENT_LIST_DIR}/bc7enc_rdo_package.cmake)
    add_library(slop_ref_rgbcx STATIC "${bc7enc_rdo_SOURCE_DIR}/rgbcx.cpp")
    target_include_directories(slop_ref_rgbcx SYSTEM PUBLIC "${bc7enc_rdo_SOURCE_DIR}")
    slop_third_party(slop_ref_rgbcx)
    slop_add_reference(NAME rgbcx VERSION "1.13 (bc7enc_rdo ${SLOP_BC7ENC_RDO_SHORT})" LIBRARIES slop_ref_rgbcx)
endif()
