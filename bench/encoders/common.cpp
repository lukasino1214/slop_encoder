#include <encoders/common.hpp>

namespace slopbench {
    auto validate_input(const EncodeInput& input, std::span<const u8> out, std::string_view encoder) -> std::expected<void, std::string> {
        const bool hdr = format_info(input.format).hdr;
        if(hdr != std::holds_alternative<SurfaceRgbaF16>(input.surface)) {
            return std::unexpected{fmt::format("{}: {} needs an {} surface", encoder, format_info(input.format).name, hdr ? "RGBA half" : "RGBA8")};
        }
        const u32 w = input.width();
        const u32 h = input.height();
        if(w == 0 || h == 0 || w % 4 != 0 || h % 4 != 0) { return std::unexpected{fmt::format("{}: surface {}x{} is not a multiple of 4", encoder, w, h)}; }
        if(out.size() < compressed_size(input.format, w, h)) { return std::unexpected{fmt::format("{}: output buffer too small", encoder)}; }
        return {};
    }

    auto unknown_preset(std::string_view encoder, std::string_view preset) -> std::unexpected<std::string> {
        return std::unexpected{fmt::format("{}: unknown preset '{}'", encoder, preset)};
    }

    auto unsupported_format(std::string_view encoder, BcFormat format) -> std::unexpected<std::string> {
        return std::unexpected{fmt::format("{} does not encode {}", encoder, format_info(format).name)};
    }

    auto preset_index(std::span<const std::string_view> presets, std::string_view preset) -> std::optional<usize> {
        for(usize i = 0; i < presets.size(); ++i) {
            if(presets[i] == preset) { return i; }
        }
        return std::nullopt;
    }
}
