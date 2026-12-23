// bc7e (Binomial / Rich Geldreich): BC7 encoder written in ISPC, from the bc7enc_rdo repository.
#include <encoders/common.hpp>

#include <bc7e_ispc.h>

namespace slopbench {
    namespace {
        // "fast" is beaten by "veryfast" (slower and no better); "slow" sits just below "basic".
        constexpr std::array<std::string_view, 3> bc7_presets = {"ultrafast", "veryfast", "basic"};

        void init_params(usize index, ispc::bc7e_compress_block_params* params, bool perceptual) {
            switch(index) {
            case 0: ispc::bc7e_compress_block_params_init_ultrafast(params, perceptual); break;
            case 1: ispc::bc7e_compress_block_params_init_veryfast(params, perceptual); break;
            default: ispc::bc7e_compress_block_params_init_basic(params, perceptual); break;
            }
        }

        struct Bc7eEncoder final : Encoder {
            std::vector<u32> row_pixels;  // one row of blocks, 16 pixels per block, as bc7e wants them

            [[nodiscard]] auto name() const -> std::string_view override { return "bc7e"; }
            [[nodiscard]] auto version() const -> std::string_view override { return SLOP_BC7E_VERSION; }
            [[nodiscard]] auto supports(BcFormat format) const -> bool override { return format == BcFormat::BC7; }
            [[nodiscard]] auto presets(BcFormat format) const -> std::span<const std::string_view> override {
                return supports(format) ? std::span<const std::string_view>{bc7_presets} : std::span<const std::string_view>{};
            }
            // Perceptual: bc7e's own mode (YCbCr error with perceptual weights).
            [[nodiscard]] auto supports_perceptual(BcFormat format) const -> bool override { return supports(format); }

            void prepare(BcFormat /*format*/, std::string_view /*preset*/) override {
                static const bool initialised = [] {
                    ispc::bc7e_compress_block_init();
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

                ispc::bc7e_compress_block_params params{};
                init_params(*index, &params, input.perceptual);

                const auto& surface = std::get<SurfaceRgba8>(input.surface);
                const u32 blocks_x = surface.width / 4;
                row_pixels.resize(s_cast<usize>(blocks_x) * 16);
                for(u32 y = 0; y < surface.height; y += 4) {
                    for(u32 bx = 0; bx < blocks_x; ++bx) { load_block_rgba8(surface, bx * 4, y, r_cast<u8*>(row_pixels.data() + (s_cast<usize>(bx) * 16))); }
                    auto* dst = r_cast<u64*>(out.data() + (s_cast<usize>(y / 4) * blocks_x * 16));
                    ispc::bc7e_compress_blocks(blocks_x, dst, row_pixels.data(), &params);
                }
                return {};
            }
        };
    }

    auto make_bc7e_encoder() -> std::unique_ptr<Encoder> { return std::make_unique<Bc7eEncoder>(); }
}
