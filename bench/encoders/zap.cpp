// zap (WD Studios): single-header texture encoder. Only its BC1/BC3/BC4/BC5 encoders without RDO are compared: they
// are the best quality at moderate speed among the references. Its BC7 (modes 6, 5, 1) and BC6H (mode 11) are beaten
// by bc7e and ispc_tc, and its RDO presets trade quality for deflate size, which this comparison does not target.
#include <encoders/common.hpp>

#include <zap_tex.h>

namespace slopbench {
    namespace {
        constexpr std::array<std::string_view, 1> presets_rdo0 = {"rdo0"};

        auto zap_format(BcFormat format) -> zap_bc_format {
            switch(format) {
            case BcFormat::BC3: return ZAP_BC3;
            case BcFormat::BC4: return ZAP_BC4;
            case BcFormat::BC5: return ZAP_BC5;
            default: return ZAP_BC1;
            }
        }

        struct ZapEncoder final : Encoder {
            [[nodiscard]] auto name() const -> std::string_view override { return "zap"; }
            [[nodiscard]] auto version() const -> std::string_view override { return SLOP_ZAP_VERSION; }
            [[nodiscard]] auto supports(BcFormat format) const -> bool override {
                return format == BcFormat::BC1 || format == BcFormat::BC3 || format == BcFormat::BC4 || format == BcFormat::BC5;
            }
            [[nodiscard]] auto presets(BcFormat format) const -> std::span<const std::string_view> override {
                if(supports(format)) { return presets_rdo0; }
                return {};
            }

            auto encode(const EncodeInput& input, std::string_view preset, std::span<u8> out) -> std::expected<void, std::string> override {
                if(!supports(input.format)) { return unsupported_format(name(), input.format); }
                if(auto valid = validate_input(input, out, name()); !valid) { return valid; }
                if(!preset_index(presets(input.format), preset)) { return unknown_preset(name(), preset); }
                const auto& surface = std::get<SurfaceRgba8>(input.surface);
                zap_bc_encode(surface.pixels, s_cast<int>(surface.width), s_cast<int>(surface.height), surface.row_pitch, zap_format(input.format), 0.0f, out.data());
                return {};
            }
        };
    }

    auto make_zap_encoder() -> std::unique_ptr<Encoder> { return std::make_unique<ZapEncoder>(); }
}
