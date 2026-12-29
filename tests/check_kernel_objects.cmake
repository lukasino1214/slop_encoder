# Checks that the kernel objects (BC1-BC3 colour, BC4/BC5 channel, BC6H, BC7, downsample()'s filters, the decoder) share no code compiled for a newer CPU than
# the x86-64 baseline (SSE2).
#
# Each kernel (src/bc1_kernel_<isa>.cpp, src/bc4_kernel_<isa>.cpp, src/bc6h_kernel_<isa>.cpp, src/bc7_kernel_<isa>.cpp) is
# compiled with its own instruction-set flags, and the library runs it only on a CPU that has them. That is safe only for code that belongs to
# the kernel. An inline function with external linkage (from a standard header, say) is emitted in every object that
# uses it, and the linker keeps one copy for the whole program, whichever it likes. If it keeps the AVX-512 copy, every caller of that function
# crashes on a CPU without AVX-512, wherever the call is. So every external function an ISA object defines, other than
# its entry points (encode_color_blocks_<isa>, encode_channel_blocks_<isa>, encode_channel_pair_blocks_<isa>,
# encode_bc2_alpha_blocks_<isa>, encode_bc6h_blocks_<isa>, encode_bc7_blocks_<isa>, mip_vertical_<isa>, mip_horizontal2_<isa>, and search_chunk_avx2, which the
# AVX-512 channel kernels call), must use only baseline instructions.
#
#   cmake -DNM=<llvm-nm> -DOBJDUMP=<llvm-objdump> "-DOBJECTS=<object>|<object>|..." -P check_kernel_objects.cmake
#
# OBJECTS may list every object of the library; only the bc1_kernel_*, bc4_kernel_*, bc6h_kernel_* and bc7_kernel_* objects
# are checked.

foreach(var NM OBJDUMP OBJECTS)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "check_kernel_objects: ${var} is not set")
    endif()
endforeach()

# Instructions above SSE2, as llvm-objdump writes them (AT&T syntax, so some carry a size suffix): every VEX or EVEX
# instruction (v...) and AVX-512 mask instruction (k...), SSE3, SSSE3, SSE4.1, SSE4.2, and the bit-manipulation sets.
set(above_baseline "^(v|k)")
string(APPEND above_baseline "|^(addsubp[sd]|hadd(ps|pd)|hsub(ps|pd)|lddqu|movddup|movs[hl]dup|fisttp[a-z]*|monitor|mwait)$")
string(APPEND above_baseline "|^(pabs[bwd]|palignr|ph(add|sub)(w|d|sw)|pmaddubsw|pmulhrsw|pshufb|psign[bwd])$")
string(APPEND above_baseline "|^(blendv?p[sd]|dpp[sd]|extractps|insertps|movntdqa|mpsadbw|packusdw|pblendvb|pblendw|pcmpeqq)$")
string(APPEND above_baseline "|^(pextr[bdq]|phminposuw|pinsr[bdq]|pmaxs[bd]|pmaxu[dw]|pmins[bd]|pminu[dw]|pmov[sz]x[a-z]*)$")
string(APPEND above_baseline "|^(pmuldq|pmulld|ptest|round[ps][sd]|crc32[a-z]*|pcmp[ei]str[im]|pcmpgtq)$")
string(APPEND above_baseline "|^(popcnt|lzcnt|tzcnt|movbe|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|adcx|adox)[wlq]?$")

string(REPLACE "|" ";" objects "${OBJECTS}")
set(kernels 0)
set(failures "")
foreach(object IN LISTS objects)
    get_filename_component(name "${object}" NAME)
    if(NOT name MATCHES "^(bc(1|4|6h|7)|mip|decode)_kernel_")
        continue()
    endif()
    math(EXPR kernels "${kernels} + 1")
    if(name MATCHES "^(bc(1|4|6h|7)|mip|decode)_kernel_default\\.")
        continue()  # compiled with the library's own flags
    endif()

    execute_process(COMMAND "${NM}" --defined-only --extern-only "${object}"
        OUTPUT_VARIABLE symbols RESULT_VARIABLE result ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "check_kernel_objects: ${NM} failed on ${object}: ${error}")
    endif()
    # Code symbols: T (text) or W (weak, ELF). The entry points are the kernel itself.
    set(shared "")
    string(REPLACE "\n" ";" lines "${symbols}")
    foreach(line IN LISTS lines)
        if(line MATCHES "^[0-9a-fA-F ]* [TW] (.+)$")
            set(symbol "${CMAKE_MATCH_1}")
            if(NOT symbol MATCHES "encode_(color|channel|channel_pair|bc2_alpha|bc6h|bc7)_blocks_|search_chunk_avx2|mip_(vertical|horizontal2)_|decode_blocks_")
                list(APPEND shared "${symbol}")
            endif()
        endif()
    endforeach()
    list(LENGTH shared count)
    if(count EQUAL 0)
        message(STATUS "${name}: no shared functions")
        continue()
    endif()

    string(JOIN "," wanted ${shared})
    execute_process(COMMAND "${OBJDUMP}" -d --no-show-raw-insn "--disassemble-symbols=${wanted}" "${object}"
        OUTPUT_VARIABLE listing RESULT_VARIABLE result ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "check_kernel_objects: ${OBJDUMP} failed on ${object}: ${error}")
    endif()
    string(REPLACE "\n" ";" lines "${listing}")
    set(function "")
    set(reported "")
    set(instructions 0)
    foreach(line IN LISTS lines)
        if(line MATCHES "^[0-9a-f]+ <(.+)>:$")
            set(function "${CMAKE_MATCH_1}")
        elseif(line MATCHES "^ *[0-9a-f]+:[ \t]+([a-z][a-z0-9]*)")
            math(EXPR instructions "${instructions} + 1")
            set(mnemonic "${CMAKE_MATCH_1}")
            if(mnemonic MATCHES "${above_baseline}" AND NOT function IN_LIST reported)
                list(APPEND reported "${function}")
                string(STRIP "${line}" line)
                list(APPEND failures "${name}: ${function} (first: ${line})")
            endif()
        endif()
    endforeach()
    message(STATUS "${name}: ${count} shared functions, ${instructions} instructions, all baseline unless listed below")
endforeach()

if(kernels EQUAL 0)
    message(FATAL_ERROR "check_kernel_objects: no kernel objects among ${OBJECTS}")
endif()
if(failures)
    list(JOIN failures "\n  " text)
    message(FATAL_ERROR "Kernel objects define shared functions with instructions above x86-64 SSE2. The linker may "
        "keep these copies for the whole program, which then crashes on older CPUs:\n  ${text}")
endif()
