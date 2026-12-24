#include "bc1.hpp"

// Picks the colour kernel (src/bc1_kernel.hpp) for the CPU: the widest instruction set it and the OS support. The
// kernels give the same bytes, so the choice changes only the speed. An x86-64 CPU without SSE4.2 has none
// (encode() then returns Status::UnsupportedCpu for BC1-BC3).

#include <xsimd/xsimd.hpp>

#include <cmath>

namespace slop::detail {
    namespace bc1 {
        auto isa_name(Isa isa) -> const char* {
            switch(isa) {
            case Isa::Sse42: return "sse4.2";
            case Isa::Avx2: return "avx2";
            case Isa::Avx512: return "avx512";
            case Isa::Avx512Vnni: return "avx512vnni";
            case Isa::Default: return "default";
            }
            return "";
        }

        auto isa_available(Isa isa) -> bool {
            // The kernels this build has, in Isa order (CMakeLists.txt: cl.exe builds only those its /arch covers).
            constexpr bool built[] = {SLOP_KERNEL_SSE42 != 0, SLOP_KERNEL_AVX2 != 0, SLOP_KERNEL_AVX512 != 0, SLOP_KERNEL_AVX512VNNI != 0, SLOP_KERNEL_DEFAULT != 0};
            if(!built[static_cast<u8>(isa)]) { return false; }
#if SLOP_KERNELS_X86
            const auto cpu = xsimd::available_architectures();
            const bool avx512 = (cpu.avx512f & cpu.avx512cd & cpu.avx512bw & cpu.avx512dq & cpu.avx512vl) != 0;
            switch(isa) {
            case Isa::Sse42: return cpu.sse4_2 != 0;
            case Isa::Avx2: return cpu.avx2 != 0;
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
                for(const Isa isa : {Isa::Avx512Vnni, Isa::Avx512, Isa::Avx2, Isa::Sse42, Isa::Default}) {
                    if(isa_available(isa)) { return isa; }
                }
                return Isa::Default;
            }();
            return best;
        }

        auto make_params(const Settings& settings, bool four_color_only) -> KernelParams {
            KernelParams p;
            f32 sum = 0.0f;
            p.integer_weights = true;
            for(u32 c = 0; c < 3; ++c) {
                p.w[c] = settings.weights.w[c];
                p.scale[c] = std::sqrt(p.w[c]);
                sum += p.w[c];
                p.integer_weights = p.integer_weights && p.w[c] >= 0.0f && p.w[c] <= 16.0f && p.w[c] == std::floor(p.w[c]);
                p.iw[c] = p.integer_weights ? static_cast<i32>(p.w[c]) : 0;
            }
            p.integer_weights = p.integer_weights && sum <= 16.0f;
            p.tier = settings.tier;
            p.four_color_only = four_color_only;
            p.allow_three_color = settings.bc1_allow_three_color;
            p.alpha_threshold = settings.bc1_alpha_threshold;
            return p;
        }

#if defined(SLOP_KERNEL_PROFILE)
        u64 profile_cycles[stage_count] = {};

        auto stage_name(u32 stage) -> const char* {
            constexpr const char* names[stage_count] = {"load", "realtime", "fast", "balanced front", "points", "cluster 4", "cluster 3", "high 4", "high 3",
                "production 4", "production 3 single", "production 3 rounds", "hill climb", "save/restore", "store", "(in) evaluate", "(in) fit endpoints", "(in) build points", "(in) sort points", "(in) prefix", "(in) score"};
            return stage < stage_count ? names[stage] : "";
        }
#endif

        void encode_color_blocks_with(Isa isa, const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride) {
#if SLOP_KERNEL_SSE42
            if(isa == Isa::Sse42) { encode_color_blocks_sse42(pixels, count, params, out, stride); }
#endif
#if SLOP_KERNEL_AVX2
            if(isa == Isa::Avx2) { encode_color_blocks_avx2(pixels, count, params, out, stride); }
#endif
#if SLOP_KERNEL_AVX512
            if(isa == Isa::Avx512) { encode_color_blocks_avx512(pixels, count, params, out, stride); }
#endif
#if SLOP_KERNEL_AVX512VNNI
            if(isa == Isa::Avx512Vnni) { encode_color_blocks_avx512vnni(pixels, count, params, out, stride); }
#endif
#if SLOP_KERNEL_DEFAULT
            if(isa == Isa::Default) { encode_color_blocks_default(pixels, count, params, out, stride); }
#endif
        }
    }

    auto color_kernel_available() -> bool { return bc1::isa_available(bc1::best_isa()); }

    void encode_color_blocks(const u32* pixels, u32 count, const Settings& settings, bool four_color_only, u8* out, std::size_t stride) {
        bc1::encode_color_blocks_with(bc1::best_isa(), pixels, count, bc1::make_params(settings, four_color_only), out, stride);
    }
}
