// Intel ISPC Texture Compressor: SIMD (ISPC) BC1/BC3/BC4/BC5/BC6H/BC7 encoders, the usual baseline for BC6H and BC7.
#include <encoders/common.hpp>

#include <ispc_texcomp.h>

namespace slopbench {
    namespace {
        constexpr std::array<std::string_view, 1> default_preset = {"default"};
        // veryslow (0.6 Mpix/s) is left out.
        constexpr std::array<std::string_view, 2> bc6h_presets = {"veryfast", "basic"};
        // BC7 uses the matching "alpha" profile when the texture has alpha (the opaque ones encode 3 channels).
        // ultrafast is beaten by basisu_bc7f, slow (0.5 Mpix/s) is left out.
        constexpr std::array<std::string_view, 1> bc7_presets = {"fast"};

        struct IspcTcEncoder final : Encoder {
            std::vector<u8> channels;  // BC4 takes R8 and BC5 RG8 input; extracting the channels is timed

            [[nodiscard]] auto name() const -> std::string_view override { return "ispc_tc"; }
            [[nodiscard]] auto version() const -> std::string_view override { return SLOP_ISPC_TC_VERSION; }
            [[nodiscard]] auto supports(BcFormat format) const -> bool override { return format != BcFormat::BC2; }
            [[nodiscard]] auto presets(BcFormat format) const -> std::span<const std::string_view> override {
                if(format == BcFormat::BC6H) { return bc6h_presets; }
                if(format == BcFormat::BC7) { return bc7_presets; }
                return default_preset;
            }

            auto encode(const EncodeInput& input, std::string_view preset, std::span<u8> out) -> std::expected<void, std::string> override {
                if(auto valid = validate_input(input, out, name()); !valid) { return valid; }
                if(!supports(input.format)) { return unsupported_format(name(), input.format); }
                const auto index = preset_index(presets(input.format), preset);
                if(!index) { return unknown_preset(name(), preset); }

                rgba_surface surface{};
                if(input.format == BcFormat::BC6H) {
                    const auto& s = std::get<SurfaceRgbaF16>(input.surface);
                    surface = {.ptr = r_cast<u8*>(const_cast<u16*>(s.pixels)), .width = s_cast<i32>(s.width), .height = s_cast<i32>(s.height), .stride = s_cast<i32>(s.row_pitch)};
                } else if(input.format == BcFormat::BC4 || input.format == BcFormat::BC5) {
                    const auto& s = std::get<SurfaceRgba8>(input.surface);
                    const u32 n = input.format == BcFormat::BC4 ? 1 : 2;
                    channels.resize(s_cast<usize>(s.width) * s.height * n);
                    for(u32 y = 0; y < s.height; ++y) {
                        const u8* src = s.pixels + (y * s.row_pitch);
                        u8* dst = channels.data() + (s_cast<usize>(y) * s.width * n);
                        for(u32 x = 0; x < s.width; ++x) {
                            for(u32 c = 0; c < n; ++c) { dst[(x * n) + c] = src[(x * 4) + c]; }
                        }
                    }
                    surface = {.ptr = channels.data(), .width = s_cast<i32>(s.width), .height = s_cast<i32>(s.height), .stride = s_cast<i32>(s.width * n)};
                } else {
                    const auto& s = std::get<SurfaceRgba8>(input.surface);
                    surface = {.ptr = const_cast<u8*>(s.pixels), .width = s_cast<i32>(s.width), .height = s_cast<i32>(s.height), .stride = s_cast<i32>(s.row_pitch)};
                }

                switch(input.format) {
                case BcFormat::BC1: CompressBlocksBC1(&surface, out.data()); break;
                case BcFormat::BC3: CompressBlocksBC3(&surface, out.data()); break;
                case BcFormat::BC4: CompressBlocksBC4(&surface, out.data()); break;
                case BcFormat::BC5: CompressBlocksBC5(&surface, out.data()); break;
                case BcFormat::BC6H: {
                    bc6h_enc_settings settings{};
                    if(*index == 0) {
                        GetProfile_bc6h_veryfast(&settings);
                    } else {
                        GetProfile_bc6h_basic(&settings);
                    }
                    CompressBlocksBC6H(&surface, out.data(), &settings);
                    break;
                }
                case BcFormat::BC7: {
                    bc7_enc_settings settings{};
                    const bool alpha = input.has_alpha;
                    if(alpha) {
                        GetProfile_alpha_fast(&settings);
                    } else {
                        GetProfile_fast(&settings);
                    }
                    CompressBlocksBC7(&surface, out.data(), &settings);
                    break;
                }
                case BcFormat::BC2: break;  // not supported (checked above)
                }
                return {};
            }
        };
    }

    auto make_ispc_tc_encoder() -> std::unique_ptr<Encoder> { return std::make_unique<IspcTcEncoder>(); }
}
