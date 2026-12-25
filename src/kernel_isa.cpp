#include "kernel_isa.hpp"

// Picks the kernels for the CPU: the widest instruction set it and the OS support. The kernels of every instruction set
// give the same bytes, so the choice changes only the speed. An x86-64 CPU without SSE4.2 has none (encode() then
// returns Status::UnsupportedCpu for BC1-BC5).

#include <xsimd/xsimd.hpp>

namespace slop::detail {
    auto isa_name(Isa isa) -> const char* {
        switch(isa) {
        case Isa::Sse42: return "sse4.2";
        case Isa::Avx2: return "avx2";
        case Isa::AvxVnni: return "avxvnni";
        case Isa::Avx512: return "avx512";
        case Isa::Avx512Vnni: return "avx512vnni";
        case Isa::Default: return "default";
        }
        return "";
    }

    auto isa_available(Isa isa) -> bool {
        // The kernels this build has, in Isa order (CMakeLists.txt: cl.exe builds only those its /arch covers).
        constexpr bool built[] = {SLOP_KERNEL_SSE42 != 0, SLOP_KERNEL_AVX2 != 0, SLOP_KERNEL_AVXVNNI != 0, SLOP_KERNEL_AVX512 != 0, SLOP_KERNEL_AVX512VNNI != 0, SLOP_KERNEL_DEFAULT != 0};
        static_assert(std::size(built) == all_isas.size());
        if(!built[static_cast<u8>(isa)]) { return false; }
#if SLOP_KERNELS_X86
        const auto cpu = xsimd::available_architectures();
        const bool avx512 = (cpu.avx512f & cpu.avx512cd & cpu.avx512bw & cpu.avx512dq & cpu.avx512vl) != 0;
        switch(isa) {
        case Isa::Sse42: return cpu.sse4_2 != 0;
        case Isa::Avx2: return cpu.avx2 != 0;
        case Isa::AvxVnni: return cpu.avx2 != 0 && cpu.avxvnni != 0;
        case Isa::Avx512: return avx512;
        case Isa::Avx512Vnni: return avx512 && cpu.avx512vnni_bw != 0;
        case Isa::Default: return false;
        }
        return false;
#else
        return isa == Isa::Default;
#endif
    }

    auto best_isa() -> Isa {
        static const Isa best = [] {
            for(const Isa isa : {Isa::Avx512Vnni, Isa::Avx512, Isa::AvxVnni, Isa::Avx2, Isa::Sse42, Isa::Default}) {
                if(isa_available(isa)) { return isa; }
            }
            return Isa::Default;
        }();
        return best;
    }
}
