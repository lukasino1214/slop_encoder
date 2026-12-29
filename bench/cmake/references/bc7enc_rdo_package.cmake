# richgel999/bc7enc_rdo: home of rgbcx and of the maintained bc7e.ispc. Only those two sources are built, so neither
# the RDO front end nor its bundled miniz is compiled.
include_guard(GLOBAL)
set(SLOP_BC7ENC_RDO_COMMIT b9438627eef73a1157e84201b6fa6eb2ffd6d9f0)
CPMAddPackage(NAME bc7enc_rdo GIT_REPOSITORY https://github.com/richgel999/bc7enc_rdo GIT_TAG ${SLOP_BC7ENC_RDO_COMMIT} DOWNLOAD_ONLY YES)
string(SUBSTRING "${SLOP_BC7ENC_RDO_COMMIT}" 0 7 SLOP_BC7ENC_RDO_SHORT)
