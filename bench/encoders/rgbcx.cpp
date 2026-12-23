// rgbcx (Rich Geldreich): high-quality BC1/BC4 encoders with many speed levels; BC3 = BC4 alpha + BC1 colour,
// BC5 = two BC4 channels.
#include <encoders/common.hpp>

#include <rgbcx.h>

namespace slopbench {
    namespace {
        // BC1/BC3: rgbcx's BC1 quality level (0..18), fast BC4 encoder for the BC3 alpha. l10 / l18 and the BC4/BC5
        // "hq" encoders are left out: zap:rdo0 is faster and better than them.
        constexpr std::array<std::string_view, 2> colour_presets = {"l0", "l5"};
        constexpr std::array<u32, 2> colour_levels = {0, 5};
        constexpr std::array<std::string_view, 1> channel_presets = {"fast"};

        struct RgbcxEncoder final : Encoder {
            [[nodiscard]] auto name() const -> std::string_view override { return "rgbcx"; }
            [[nodiscard]] auto version() const -> std::string_view override { return SLOP_RGBCX_VERSION; }

            [[nodiscard]] auto supports(BcFormat format) const -> bool override {
                return format == BcFormat::BC1 || format == BcFormat::BC3 || format == BcFormat::BC4 || format == BcFormat::BC5;
            }

            [[nodiscard]] auto presets(BcFormat format) const -> std::span<const std::string_view> override {
                if(format == BcFormat::BC1 || format == BcFormat::BC3) { return colour_presets; }
                if(supports(format)) { return channel_presets; }
                return {};
            }

            void prepare(BcFormat /*format*/, std::string_view /*preset*/) override {
                // Global tables, with the ideal (D3D) BC1 interpolation.
                static const bool initialised = [] {
                    rgbcx::init(rgbcx::bc1_approx_mode::cBC1Ideal);
                    return true;
                }();
                static_cast<void>(initialised);
            }

            auto encode(const EncodeInput& input, std::string_view preset, std::span<u8> out) -> std::expected<void, std::string> override {
                if(!supports(input.format)) { return unsupported_format(name(), input.format); }
                if(auto valid = validate_input(input, out, name()); !valid) { return valid; }
                const auto index = preset_index(presets(input.format), preset);
                if(!index) { return unknown_preset(name(), preset); }
                prepare(input.format, preset);

                const auto& surface = std::get<SurfaceRgba8>(input.surface);
                std::array<u8, 64> px = {};
                const u32 level = input.format == BcFormat::BC1 || input.format == BcFormat::BC3 ? colour_levels[*index] : 0;
                for_each_block(surface.width, surface.height, input.format, out.data(), [&](u32 x, u32 y, u8* dst) {
                    load_block_rgba8(surface, x, y, px.data());
                    switch(input.format) {
                    // 3-colour blocks are allowed, but not the transparent index for black texels (BC1 stays opaque).
                    case BcFormat::BC1: rgbcx::encode_bc1(level, dst, px.data(), true, false); break;
                    case BcFormat::BC3: rgbcx::encode_bc3(level, dst, px.data()); break;
                    case BcFormat::BC4: rgbcx::encode_bc4(dst, px.data(), 4); break;
                    case BcFormat::BC5: rgbcx::encode_bc5(dst, px.data(), 0, 1, 4); break;
                    default: break;
                    }
                });
                return {};
            }
        };
    }

    auto make_rgbcx_encoder() -> std::unique_ptr<Encoder> { return std::make_unique<RgbcxEncoder>(); }
}
