// etcpak (Bartosz Taudul): very fast BC1/BC3/BC4/BC5 encoders (AVX2 paths when compiled for them): the speed
// ceiling of the comparison. Its BC1 "dither" mode and its BC7 (a bundled bc7enc) are left out: both are slower and
// lower quality than other references.
#include <encoders/common.hpp>

#include <etcpak_dxtc.hpp>

namespace slopbench {
    namespace {
        constexpr std::array<std::string_view, 1> default_preset = {"default"};

        struct EtcpakEncoder final : Encoder {

            [[nodiscard]] auto name() const -> std::string_view override { return "etcpak"; }
            [[nodiscard]] auto version() const -> std::string_view override { return SLOP_ETCPAK_VERSION; }
            [[nodiscard]] auto supports(BcFormat format) const -> bool override {
                return format == BcFormat::BC1 || format == BcFormat::BC3 || format == BcFormat::BC4 || format == BcFormat::BC5;
            }
            [[nodiscard]] auto presets(BcFormat format) const -> std::span<const std::string_view> override {
                if(supports(format)) { return default_preset; }
                return {};
            }

            auto encode(const EncodeInput& input, std::string_view preset, std::span<u8> out) -> std::expected<void, std::string> override {
                if(!supports(input.format)) { return unsupported_format(name(), input.format); }
                if(auto valid = validate_input(input, out, name()); !valid) { return valid; }
                const auto index = preset_index(presets(input.format), preset);
                if(!index) { return unknown_preset(name(), preset); }
                const auto& surface = std::get<SurfaceRgba8>(input.surface);
                // etcpak walks the image itself and needs tightly packed rows.
                if(surface.row_pitch != s_cast<usize>(surface.width) * 4) { return std::unexpected{std::string{"etcpak: rows must be tightly packed"}}; }

                const auto* src = r_cast<const u32*>(surface.pixels);
                auto* dst = r_cast<u64*>(out.data());
                const u32 blocks = (surface.width / 4) * (surface.height / 4);
                switch(input.format) {
                case BcFormat::BC1: CompressBc1(src, dst, blocks, surface.width); break;
                case BcFormat::BC3: CompressBc3(src, dst, blocks, surface.width); break;
                case BcFormat::BC4: CompressBc4(src, dst, blocks, surface.width); break;
                case BcFormat::BC5: CompressBc5(src, dst, blocks, surface.width); break;
                default: break;
                }
                return {};
            }
        };
    }

    auto make_etcpak_encoder() -> std::unique_ptr<Encoder> { return std::make_unique<EtcpakEncoder>(); }
}
