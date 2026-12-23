// slop_coder: the encoder under development (include/slop/bc.hpp). Always built.
#include <encoders/common.hpp>

#include <slop/bc.hpp>

#include <charconv>

namespace slopbench {
    namespace {
        // Presets are library levels ("l<N>" -> EncodeOptions::level = N). Only levels whose output differs are
        // listed; extend these tables as the encoder grows.
        constexpr std::array<std::string_view, 2> levels_l0_l1 = {"l0", "l1"};
        constexpr std::array<std::string_view, 1> levels_l0 = {"l0"};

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

        auto parse_level(std::string_view preset) -> std::optional<int> {
            if(preset.size() < 2 || preset[0] != 'l') { return std::nullopt; }
            int level = 0;
            const auto [end, error] = std::from_chars(preset.data() + 1, preset.data() + preset.size(), level);
            if(error != std::errc{} || end != preset.data() + preset.size()) { return std::nullopt; }
            return level;
        }

        struct SlopEncoder final : Encoder {
            [[nodiscard]] auto name() const -> std::string_view override { return "slop"; }
            [[nodiscard]] auto version() const -> std::string_view override { return slop::version(); }
            [[nodiscard]] auto supports(BcFormat /*format*/) const -> bool override { return true; }
            [[nodiscard]] auto presets(BcFormat format) const -> std::span<const std::string_view> override {
                if(format == BcFormat::BC6H || format == BcFormat::BC7) { return levels_l0; }
                return levels_l0_l1;
            }
            // ErrorMetric::Perceptual for the colour formats.
            [[nodiscard]] auto supports_perceptual(BcFormat format) const -> bool override {
                return format == BcFormat::BC1 || format == BcFormat::BC2 || format == BcFormat::BC3 || format == BcFormat::BC7;
            }

            auto encode(const EncodeInput& input, std::string_view preset, std::span<u8> out) -> std::expected<void, std::string> override {
                if(auto valid = validate_input(input, out, name()); !valid) { return valid; }
                if(!preset_index(presets(input.format), preset)) { return unknown_preset(name(), preset); }
                const auto level = parse_level(preset);
                if(!level) { return unknown_preset(name(), preset); }

                slop::EncodeOptions options;
                options.level = *level;
                options.metric = input.perceptual ? slop::ErrorMetric::Perceptual : slop::ErrorMetric::Uniform;
                options.bc1_alpha_threshold = 0;  // BC1 is benchmarked opaque

                slop::Surface surface;
                if(const auto* hdr = std::get_if<SurfaceRgbaF16>(&input.surface)) {
                    surface = {.pixels = hdr->pixels, .width = hdr->width, .height = hdr->height, .row_pitch = hdr->row_pitch, .type = slop::PixelType::RGBA16_FLOAT};
                } else {
                    const auto& ldr = std::get<SurfaceRgba8>(input.surface);
                    surface = {.pixels = ldr.pixels, .width = ldr.width, .height = ldr.height, .row_pitch = ldr.row_pitch, .type = slop::PixelType::RGBA8_UNORM};
                }
                const slop::Status status = slop::encode(slop_format(input.format), surface, out, options);
                if(status != slop::Status::Ok) { return std::unexpected{fmt::format("slop: {}", slop::status_text(status))}; }
                return {};
            }
        };
    }

    auto make_slop_encoder() -> std::unique_ptr<Encoder> { return std::make_unique<SlopEncoder>(); }
}
