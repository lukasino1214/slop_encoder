#pragma once

#include <bc/format.hpp>

namespace slopbench {
    // Writes one mip level of block data as a DDS file with a DX10 header (opens in RenderDoc, texconv, Tacentview).
    auto write_dds(const std::filesystem::path& path, BcFormat format, bool srgb, u32 width, u32 height, std::span<const u8> blocks)
        -> std::expected<void, std::string>;
}
