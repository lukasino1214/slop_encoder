// Basis Universal (Binomial): bc7f, the real-time analytical BC7 encoder (all modes) inside its transcoder.
#include <encoders/common.hpp>

#include <basisu_transcoder.h>

namespace slopbench {
    namespace {
        // bc7f flag sets: fast (modes 6, 1/3/7, dual plane for alpha), default (all modes), partial (default plus the
        // partially analytical mode, which measures real errors on complex blocks to choose the mode).
        constexpr std::array<std::string_view, 3> bc7_presets = {"fast", "default", "partial"};
        constexpr std::array<u32, 3> bc7_flags = {
            basist::bc7f::cPackBC7FlagDefaultFast,
            basist::bc7f::cPackBC7FlagDefault,
            basist::bc7f::cPackBC7FlagDefaultPartiallyAnalytical,
        };

        struct BasisuBc7fEncoder final : Encoder {
            [[nodiscard]] auto name() const -> std::string_view override { return "basisu_bc7f"; }
            [[nodiscard]] auto version() const -> std::string_view override { return SLOP_BASISU_BC7F_VERSION; }
            [[nodiscard]] auto supports(BcFormat format) const -> bool override { return format == BcFormat::BC7; }
            [[nodiscard]] auto presets(BcFormat format) const -> std::span<const std::string_view> override {
                return supports(format) ? std::span<const std::string_view>{bc7_presets} : std::span<const std::string_view>{};
            }

            void prepare(BcFormat /*format*/, std::string_view /*preset*/) override {
                static const bool initialised = [] {
                    basist::basisu_transcoder_init();  // also initialises bc7f
                    return true;
                }();
                static_cast<void>(initialised);
            }

            auto encode(const EncodeInput& input, std::string_view preset, std::span<u8> out) -> std::expected<void, std::string> override {
                if(!supports(input.format)) { return unsupported_format(name(), input.format); }
                if(auto valid = validate_input(input, out, name()); !valid) { return valid; }
                const auto index = preset_index(bc7_presets, preset);
                if(!index) { return unknown_preset(name(), preset); }
                prepare(input.format, preset);

                const auto& surface = std::get<SurfaceRgba8>(input.surface);
                std::array<u8, 64> px = {};
                const u32 flags = bc7_flags[*index];
                for_each_block(surface.width, surface.height, input.format, out.data(), [&](u32 x, u32 y, u8* dst) {
                    load_block_rgba8(surface, x, y, px.data());
                    basist::bc7f::fast_pack_bc7_auto_rgba(dst, r_cast<const basist::color_rgba*>(px.data()), flags);
                });
                return {};
            }
        };
    }

    auto make_basisu_bc7f_encoder() -> std::unique_ptr<Encoder> { return std::make_unique<BasisuBc7fEncoder>(); }
}
