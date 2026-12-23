#include <bc/decode.hpp>

// Must match bench/third_party/bcdec.c: the precise mode changes the BC4/BC5 signatures.
#define BCDEC_BC4BC5_PRECISE
#include <bcdec.h>

namespace slopbench {
    auto decode_ldr(BcFormat format, std::span<const u8> blocks, u32 width, u32 height) -> ImageRgba8 {
        DEBUG_ASSERT(width % 4 == 0 && height % 4 == 0);
        DEBUG_ASSERT(blocks.size() >= compressed_size(format, width, height));
        ImageRgba8 out{width, height};
        const u32 block_bytes = format_info(format).block_bytes;
        const int pitch = s_cast<int>(out.row_pitch_bytes());
        const u8* block = blocks.data();

        std::array<u8, 16 * 2> narrow = {};
        for(u32 by = 0; by < height; by += 4) {
            for(u32 bx = 0; bx < width; bx += 4, block += block_bytes) {
                u8* dst = out.at(bx, by);
                switch(format) {
                case BcFormat::BC1: bcdec_bc1(block, dst, pitch); break;
                case BcFormat::BC2: bcdec_bc2(block, dst, pitch); break;
                case BcFormat::BC3: bcdec_bc3(block, dst, pitch); break;
                case BcFormat::BC7: bcdec_bc7(block, dst, pitch); break;
                case BcFormat::BC4:
                    bcdec_bc4(block, narrow.data(), 4, 0);
                    for(u32 y = 0; y < 4; ++y) {
                        for(u32 x = 0; x < 4; ++x) {
                            u8* p = out.at(bx + x, by + y);
                            p[0] = narrow[y * 4 + x];
                            p[1] = 0;
                            p[2] = 0;
                            p[3] = 255;
                        }
                    }
                    break;
                case BcFormat::BC5:
                    bcdec_bc5(block, narrow.data(), 8, 0);
                    for(u32 y = 0; y < 4; ++y) {
                        for(u32 x = 0; x < 4; ++x) {
                            u8* p = out.at(bx + x, by + y);
                            p[0] = narrow[(y * 4 + x) * 2];
                            p[1] = narrow[(y * 4 + x) * 2 + 1];
                            p[2] = 0;
                            p[3] = 255;
                        }
                    }
                    break;
                case BcFormat::BC6H: PANIC("decode_ldr called for BC6H; use decode_bc6h");
                }
            }
        }
        if(format == BcFormat::BC1) {
            // Opaque BC1: the encoder never asks for punch-through alpha, but a 3-colour block still decodes index 3
            // as transparent black. Metrics compare RGB only, so force A to 255 for the previews.
            for(usize i = 3; i < out.data.size(); i += 4) { out.data[i] = 255; }
        }
        return out;
    }

    auto decode_bc6h(std::span<const u8> blocks, u32 width, u32 height) -> ImageRgbaF32 {
        DEBUG_ASSERT(width % 4 == 0 && height % 4 == 0);
        DEBUG_ASSERT(blocks.size() >= compressed_size(BcFormat::BC6H, width, height));
        ImageRgbaF32 out{width, height};
        std::array<f32, 16 * 3> rgb = {};
        const u8* block = blocks.data();
        for(u32 by = 0; by < height; by += 4) {
            for(u32 bx = 0; bx < width; bx += 4, block += 16) {
                // Pitch is counted in floats for the float variant.
                bcdec_bc6h_float(block, rgb.data(), 4 * 3, 0);
                for(u32 y = 0; y < 4; ++y) {
                    for(u32 x = 0; x < 4; ++x) {
                        f32* p = out.at(bx + x, by + y);
                        const f32* s = &rgb[(y * 4 + x) * 3];
                        p[0] = s[0];
                        p[1] = s[1];
                        p[2] = s[2];
                        p[3] = 1.0f;
                    }
                }
            }
        }
        return out;
    }
}
