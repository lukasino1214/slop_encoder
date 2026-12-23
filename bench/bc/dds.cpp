#include <bc/dds.hpp>

#include <fstream>

namespace slopbench {
    namespace {
        // DXGI_FORMAT values.
        auto dxgi_format(BcFormat format, bool srgb) -> u32 {
            switch(format) {
            case BcFormat::BC1: return srgb ? 72u : 71u;  // BC1_UNORM_SRGB / BC1_UNORM
            case BcFormat::BC2: return srgb ? 75u : 74u;  // BC2_UNORM_SRGB / BC2_UNORM
            case BcFormat::BC3: return srgb ? 78u : 77u;
            case BcFormat::BC4: return 80u;               // BC4_UNORM
            case BcFormat::BC5: return 83u;               // BC5_UNORM
            case BcFormat::BC6H: return 95u;              // BC6H_UF16
            case BcFormat::BC7: return srgb ? 99u : 98u;
            }
            return 0;
        }

        void put_u32(std::vector<u8>& out, u32 value) {
            for(u32 i = 0; i < 4; ++i) { out.push_back(s_cast<u8>(value >> (i * 8))); }
        }
    }

    auto write_dds(const std::filesystem::path& path, BcFormat format, bool srgb, u32 width, u32 height, std::span<const u8> blocks)
        -> std::expected<void, std::string> {
        constexpr u32 DDSD_CAPS = 0x1;
        constexpr u32 DDSD_HEIGHT = 0x2;
        constexpr u32 DDSD_WIDTH = 0x4;
        constexpr u32 DDSD_PIXELFORMAT = 0x1000;
        constexpr u32 DDSD_LINEARSIZE = 0x80000;
        constexpr u32 DDPF_FOURCC = 0x4;
        constexpr u32 DDSCAPS_TEXTURE = 0x1000;
        constexpr u32 DX10_FOURCC = 0x30315844;  // "DX10"
        constexpr u32 D3D10_RESOURCE_DIMENSION_TEXTURE2D = 3;

        const usize data_size = compressed_size(format, width, height);
        if(blocks.size() < data_size) { return std::unexpected{std::string{"not enough block data for a DDS file"}}; }

        std::vector<u8> out;
        out.reserve(4 + 124 + 20 + data_size);
        put_u32(out, 0x20534444);  // "DDS "
        // DDS_HEADER
        put_u32(out, 124);
        put_u32(out, DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_LINEARSIZE);
        put_u32(out, height);
        put_u32(out, width);
        put_u32(out, s_cast<u32>(data_size));  // pitch or linear size
        put_u32(out, 0);                       // depth
        put_u32(out, 1);                       // mip count
        for(u32 i = 0; i < 11; ++i) { put_u32(out, 0); }
        // DDS_PIXELFORMAT
        put_u32(out, 32);
        put_u32(out, DDPF_FOURCC);
        put_u32(out, DX10_FOURCC);
        for(u32 i = 0; i < 5; ++i) { put_u32(out, 0); }
        put_u32(out, DDSCAPS_TEXTURE);
        for(u32 i = 0; i < 4; ++i) { put_u32(out, 0); }
        // DDS_HEADER_DXT10
        put_u32(out, dxgi_format(format, srgb));
        put_u32(out, D3D10_RESOURCE_DIMENSION_TEXTURE2D);
        put_u32(out, 0);  // misc flags
        put_u32(out, 1);  // array size
        put_u32(out, 0);  // misc flags 2 (alpha mode unknown)
        out.insert(out.end(), blocks.begin(), blocks.begin() + s_cast<isize>(data_size));

        std::ofstream file{path, std::ios::binary | std::ios::trunc};
        file.write(r_cast<const char*>(out.data()), s_cast<std::streamsize>(out.size()));
        if(!file) { return std::unexpected{fmt::format("cannot write {}", path_to_utf8(path))}; }
        return {};
    }
}
