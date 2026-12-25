#pragma once

#include "common.hpp"

namespace slop::detail {
    // The instruction sets with SIMD kernels: the BC1-BC3 colour kernel (src/bc1_kernel.hpp) and the BC4/BC5 channel
    // kernel (src/bc4_kernel.hpp, also BC3's alpha) are each compiled once for every one of them. Default is the only
    // one off x86-64: the compiler's own instruction set (NEON on arm64). SSE4.2 is the lowest on x86-64: SSE2 lacks the
    // 32-bit multiplies, blends, integer min/max and floor the kernels use everywhere, and emulates each with several
    // instructions. AvxVnni (AVX2 with the VEX-encoded VNNI of Intel's cores from Alder Lake on, without AVX-512) has a
    // kernel of its own only for BC4/BC5 and BC6H; BC1-BC3 colour and BC7 run their AVX2 kernel there.
    enum class Isa : u8 { Sse42, Avx2, AvxVnni, Avx512, Avx512Vnni, Default };

    inline constexpr std::array<Isa, 6> all_isas = {Isa::Sse42, Isa::Avx2, Isa::AvxVnni, Isa::Avx512, Isa::Avx512Vnni, Isa::Default};

    [[nodiscard]] auto isa_name(Isa isa) -> const char*;
    // Whether this build has kernels for isa and the CPU (and OS) can run them.
    [[nodiscard]] auto isa_available(Isa isa) -> bool;
    // The kernels the encoders use: the widest available ones. On an x86-64 CPU without SSE4.2 there are none, and this
    // returns Default, which isa_available() rejects there.
    [[nodiscard]] auto best_isa() -> Isa;
    // Whether the CPU can run the kernels of this build at all: on x86-64 it needs SSE4.2. BC1-BC5 need them.
    [[nodiscard]] inline auto kernels_available() -> bool { return isa_available(best_isa()); }
}
