# bc7e (Binomial's ISPC BC7 encoder), the copy maintained in bc7enc_rdo: the BC7 quality ladder. Compiled with ISPC
# for SLOP_ISPC_TARGETS; the kernel uses no ISPC tasks, so it runs on the calling thread.
option(SLOP_WITH_BC7E "Benchmark against bc7e (needs ISPC)" ON)
if(SLOP_WITH_BC7E)
    enable_language(ISPC)
    include(${CMAKE_CURRENT_LIST_DIR}/bc7enc_rdo_package.cmake)
    add_library(slop_ref_bc7e STATIC "${bc7enc_rdo_SOURCE_DIR}/bc7e.ispc")
    set_target_properties(slop_ref_bc7e PROPERTIES
        ISPC_INSTRUCTION_SETS "${SLOP_ISPC_TARGETS}"
        ISPC_HEADER_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/ispc/bc7e")
    target_compile_options(slop_ref_bc7e PRIVATE --opt=fast-math --opt=disable-assertions -O2)
    slop_third_party(slop_ref_bc7e)
    string(REPLACE ";" "," _targets "${SLOP_ISPC_TARGETS}")
    slop_add_reference(NAME bc7e VERSION "bc7enc_rdo ${SLOP_BC7ENC_RDO_SHORT}, ISPC ${CMAKE_ISPC_COMPILER_VERSION} ${_targets}"
        LIBRARIES slop_ref_bc7e INCLUDES "${CMAKE_CURRENT_BINARY_DIR}/ispc/bc7e")
endif()
