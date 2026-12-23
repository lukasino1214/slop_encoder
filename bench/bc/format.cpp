#include <bc/format.hpp>

namespace slopbench {
    namespace {
        constexpr std::array<FormatInfo, all_formats.size()> infos = {{
            {.format = BcFormat::BC1, .name = "BC1", .id = "bc1", .block_bytes = 8, .channels = Channels::RGB, .hdr = false},
            {.format = BcFormat::BC2, .name = "BC2", .id = "bc2", .block_bytes = 16, .channels = Channels::RGBA, .hdr = false},
            {.format = BcFormat::BC3, .name = "BC3", .id = "bc3", .block_bytes = 16, .channels = Channels::RGBA, .hdr = false},
            {.format = BcFormat::BC4, .name = "BC4", .id = "bc4", .block_bytes = 8, .channels = Channels::R, .hdr = false},
            {.format = BcFormat::BC5, .name = "BC5", .id = "bc5", .block_bytes = 16, .channels = Channels::RG, .hdr = false},
            {.format = BcFormat::BC6H, .name = "BC6H", .id = "bc6h", .block_bytes = 16, .channels = Channels::RGB, .hdr = true},
            {.format = BcFormat::BC7, .name = "BC7", .id = "bc7", .block_bytes = 16, .channels = Channels::RGBA, .hdr = false},
        }};
    }

    auto format_info(BcFormat format) -> const FormatInfo& {
        return infos[s_cast<usize>(format)];
    }

    auto parse_format(std::string_view text) -> std::optional<BcFormat> {
        for(const auto& info : infos) {
            if(text.size() != info.id.size()) { continue; }
            bool equal = true;
            for(usize i = 0; i < text.size(); ++i) {
                const char c = text[i] >= 'A' && text[i] <= 'Z' ? s_cast<char>(text[i] - 'A' + 'a') : text[i];
                if(c != info.id[i]) {
                    equal = false;
                    break;
                }
            }
            if(equal) { return info.format; }
        }
        return std::nullopt;
    }
}
