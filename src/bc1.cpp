#include "bc1.hpp"

// Picks the colour kernel (src/bc1_kernel.hpp) for the CPU: the widest instruction set it and the OS support. The
// kernels give the same bytes, so the choice changes only the speed.

#include <xsimd/xsimd.hpp>

#include <cmath>

namespace slop::detail {
    namespace bc1 {
        auto isa_name(Isa isa) -> const char* {
            switch(isa) {
            case Isa::Sse2: return "sse2";
            case Isa::Avx2: return "avx2";
            case Isa::Avx512: return "avx512";
            case Isa::Default: return "default";
            }
            return "";
        }

        auto isa_available(Isa isa) -> bool {
#if SLOP_KERNELS_X86
            const auto cpu = xsimd::available_architectures();
            switch(isa) {
            case Isa::Sse2: return cpu.sse2 != 0;
            case Isa::Avx2: return cpu.avx2 != 0;
            case Isa::Avx512: return (cpu.avx512f & cpu.avx512cd & cpu.avx512bw & cpu.avx512dq & cpu.avx512vl) != 0;
            case Isa::Default: return false;
            }
            return false;
#else
            return isa == Isa::Default;
#endif
        }

        auto best_isa() -> Isa {
            static const Isa best = [] {
                for(const Isa isa : {Isa::Avx512, Isa::Avx2, Isa::Sse2, Isa::Default}) {
                    if(isa_available(isa)) { return isa; }
                }
                return Isa::Default;
            }();
            return best;
        }

        auto make_params(const Settings& settings, bool four_color_only) -> KernelParams {
            KernelParams p;
            for(u32 c = 0; c < 3; ++c) {
                p.w[c] = settings.weights.w[c];
                p.scale[c] = std::sqrt(p.w[c]);
            }
            p.tier = settings.tier;
            p.four_color_only = four_color_only;
            p.allow_three_color = settings.bc1_allow_three_color;
            p.alpha_threshold = settings.bc1_alpha_threshold;
            return p;
        }

        void encode_color_blocks_with(Isa isa, const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride) {
            switch(isa) {
#if SLOP_KERNELS_X86
            case Isa::Sse2: encode_color_blocks_sse2(pixels, count, params, out, stride); break;
            case Isa::Avx2: encode_color_blocks_avx2(pixels, count, params, out, stride); break;
            case Isa::Avx512: encode_color_blocks_avx512(pixels, count, params, out, stride); break;
            case Isa::Default: break;
#else
            case Isa::Default: encode_color_blocks_default(pixels, count, params, out, stride); break;
            default: break;
#endif
            }
        }
    }

    void encode_color_blocks(const u32* pixels, u32 count, const Settings& settings, bool four_color_only, u8* out, std::size_t stride) {
        bc1::encode_color_blocks_with(bc1::best_isa(), pixels, count, bc1::make_params(settings, four_color_only), out, stride);
    }
}
