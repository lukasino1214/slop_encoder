// The BC4/BC5 channel kernel off x86-64: one kernel, for the compiler's default instruction set (NEON on arm64).
#include "bc4_kernel.hpp"

namespace slop::detail::bc4 {
    void encode_channel_blocks_default(const u32* pixels, u32 count, u32 channel, const ChannelParams& params, u8* out, std::size_t stride) {
        encode_channel_blocks_on<xsimd::default_arch>(pixels, count, channel, params, out, stride);
    }
}
