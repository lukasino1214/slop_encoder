// slop_encoder: the encoder under development (include/slop/slop.hpp). Always built.
#include <encoders/common.hpp>

#include <slop/slop.hpp>

namespace slopbench {
    namespace {
        // Presets are the library's qualities, by slop::to_string() ("realtime" -> EncodeOptions::quality = Quality::Realtime).
        constexpr std::array<std::string_view, 5> tiers_all = {"realtime", "fast", "balanced", "high", "production"};

        auto slop_format(BcFormat format) -> slop::Format {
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

        auto parse_tier(std::string_view preset) -> std::optional<slop::Quality> {
            for(const slop::Quality tier : slop::all_qualities) {
                if(preset == slop::to_string(tier)) { return tier; }
            }
            return std::nullopt;
        }

        struct SlopEncoder final : Encoder {
            [[nodiscard]] auto name() const -> std::string_view override { return "slop"; }
            [[nodiscard]] auto version() const -> std::string_view override { return slop::version(); }
            [[nodiscard]] auto supports(BcFormat /*format*/) const -> bool override { return true; }
            [[nodiscard]] auto presets(BcFormat /*format*/) const -> std::span<const std::string_view> override { return tiers_all; }
            // ErrorMetric::Perceptual for the colour formats.
            [[nodiscard]] auto supports_perceptual(BcFormat format) const -> bool override {
                return format == BcFormat::BC1 || format == BcFormat::BC2 || format == BcFormat::BC3 || format == BcFormat::BC7;
            }

            auto encode(const EncodeInput& input, std::string_view preset, std::span<u8> out) -> std::expected<void, std::string> override {
                if(auto valid = validate_input(input, out, name()); !valid) { return valid; }
                if(!preset_index(presets(input.format), preset)) { return unknown_preset(name(), preset); }
                const auto tier = parse_tier(preset);
                if(!tier) { return unknown_preset(name(), preset); }

                slop::EncodeOptions options;
                options.quality = *tier;
                options.metric = input.perceptual ? slop::ErrorMetric::Perceptual : slop::ErrorMetric::Uniform;
                // BC1 is benchmarked opaque (AlphaMode::Blend, the default, encodes BC1 opaque).
                // A source without alpha: its alpha is not measured, so BC7 (whose alpha shares the colour's bits) is told it
                // is read as 255 (AlphaMode::Opaque), as ispc_tc gets its opaque profile.
                if(input.format == BcFormat::BC7 && !input.has_alpha) { options.alpha = slop::AlphaMode::Opaque; }

                slop::ImageView surface;
                if(const auto* hdr = std::get_if<SurfaceRgbaF16>(&input.surface)) {
                    surface = {.pixels = hdr->pixels, .width = hdr->width, .height = hdr->height, .row_pitch = hdr->row_pitch, .type = slop::PixelType::RGBA16_FLOAT};
                } else {
                    const auto& ldr = std::get<SurfaceRgba8>(input.surface);
                    surface = {.pixels = ldr.pixels, .width = ldr.width, .height = ldr.height, .row_pitch = ldr.row_pitch, .type = slop::PixelType::RGBA8_UNORM};
                }
                const slop::Status status = slop::encode(slop_format(input.format), surface, out, options);
                if(status != slop::Status::Ok) { return std::unexpected{fmt::format("slop: {}", slop::to_string(status))}; }
                return {};
            }
        };
    }

    auto make_slop_encoder() -> std::unique_ptr<Encoder> { return std::make_unique<SlopEncoder>(); }
}
