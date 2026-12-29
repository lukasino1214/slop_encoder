#include <bc/bcdec_reference.hpp>

// Must match cmake/bcdec.cmake: the precise mode changes the BC4/BC5 signatures.
#define BCDEC_BC4BC5_PRECISE
#include <bcdec.h>

namespace slopbench {
    void bcdec_decode_ldr(BcFormat format, std::span<const u8> blocks, u32 width, u32 height, u8* rgba, bool precise_bc3_alpha) {
        DEBUG_ASSERT(width % 4 == 0 && height % 4 == 0);
        DEBUG_ASSERT(format != BcFormat::BC6H);
        DEBUG_ASSERT(blocks.size() >= compressed_size(format, width, height));
        const u32 block_bytes = format_info(format).block_bytes;
        const usize pitch = s_cast<usize>(width) * 4;
        const u8* block = blocks.data();
        std::array<u8, 16 * 2> narrow = {};
        for(u32 by = 0; by < height; by += 4) {
            for(u32 bx = 0; bx < width; bx += 4, block += block_bytes) {
                u8* dst = rgba + (by * pitch) + (s_cast<usize>(bx) * 4);
                switch(format) {
                case BcFormat::BC1: bcdec_bc1(block, dst, s_cast<int>(pitch)); break;
                case BcFormat::BC2: bcdec_bc2(block, dst, s_cast<int>(pitch)); break;
                case BcFormat::BC3:
                    bcdec_bc3(block, dst, s_cast<int>(pitch));
                    if(precise_bc3_alpha) {
                        bcdec_bc4(block, narrow.data(), 4, 0);
                        for(u32 i = 0; i < 16; ++i) { dst[((i / 4) * pitch) + ((i % 4) * 4) + 3] = narrow[i]; }
                    }
                    break;
                case BcFormat::BC7: bcdec_bc7(block, dst, s_cast<int>(pitch)); break;
                case BcFormat::BC4:
                case BcFormat::BC5: {
                    const bool two = format == BcFormat::BC5;
                    if(two) {
                        bcdec_bc5(block, narrow.data(), 8, 0);
                    } else {
                        bcdec_bc4(block, narrow.data(), 4, 0);
                    }
                    for(u32 y = 0; y < 4; ++y) {
                        for(u32 x = 0; x < 4; ++x) {
                            u8* p = dst + (y * pitch) + (x * 4);
                            const u32 i = (y * 4) + x;
                            p[0] = two ? narrow[i * 2] : narrow[i];
                            p[1] = two ? narrow[(i * 2) + 1] : 0;
                            p[2] = 0;
                            p[3] = 255;
                        }
                    }
                    break;
                }
                case BcFormat::BC6H: break;
                }
            }
        }
    }

    void bcdec_decode_bc6h(std::span<const u8> blocks, u32 width, u32 height, f32* rgba) {
        DEBUG_ASSERT(width % 4 == 0 && height % 4 == 0);
        DEBUG_ASSERT(blocks.size() >= compressed_size(BcFormat::BC6H, width, height));
        std::array<f32, 16 * 3> rgb = {};
        const u8* block = blocks.data();
        for(u32 by = 0; by < height; by += 4) {
            for(u32 bx = 0; bx < width; bx += 4, block += 16) {
                bcdec_bc6h_float(block, rgb.data(), 4 * 3, 0);  // pitch in floats
                for(u32 y = 0; y < 4; ++y) {
                    f32* p = rgba + ((s_cast<usize>(by + y) * width) + bx) * 4;
                    for(u32 x = 0; x < 4; ++x, p += 4) {
                        const f32* s = &rgb[((y * 4) + x) * 3];
                        p[0] = s[0];
                        p[1] = s[1];
                        p[2] = s[2];
                        p[3] = 1.0f;
                    }
                }
            }
        }
    }
}
