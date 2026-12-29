#include <bc/decode.hpp>

namespace slopbench {
    auto slop_format_of(BcFormat format) -> slop::Format {
        switch(format) {
        case BcFormat::BC1: return slop::Format::BC1;
        case BcFormat::BC2: return slop::Format::BC2;
        case BcFormat::BC3: return slop::Format::BC3;
        case BcFormat::BC4: return slop::Format::BC4_UNORM;
        case BcFormat::BC5: return slop::Format::BC5_UNORM;
        case BcFormat::BC6H: return slop::Format::BC6H_UF16;
        case BcFormat::BC7: return slop::Format::BC7;
        }
        return slop::Format::BC1;
    }

    auto decode_ldr(BcFormat format, std::span<const u8> blocks, u32 width, u32 height) -> ImageRgba8 {
        DEBUG_ASSERT(width % 4 == 0 && height % 4 == 0);
        DEBUG_ASSERT(blocks.size() >= compressed_size(format, width, height));
        if(format == BcFormat::BC6H) { PANIC("decode_ldr called for BC6H; use decode_bc6h"); }
        ImageRgba8 out{width, height};
        const slop::Status status = slop::decode(slop_format_of(format), blocks, {.pixels = out.data.data(), .width = width, .height = height});
        if(status != slop::Status::Ok) { PANIC("slop::decode failed", slop::to_string(status)); }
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
        const slop::Status status =
            slop::decode(slop::Format::BC6H_UF16, blocks, {.pixels = out.data.data(), .width = width, .height = height, .type = slop::PixelType::RGBA32_FLOAT});
        if(status != slop::Status::Ok) { PANIC("slop::decode failed", slop::to_string(status)); }
        return out;
    }
}
