#include <run/corpus.hpp>

#include <image/image.hpp>

namespace slopbench {
    namespace {
        constexpr std::array colour_formats = {BcFormat::BC1, BcFormat::BC7};
        constexpr std::array alpha_formats = {BcFormat::BC2, BcFormat::BC3, BcFormat::BC7};
        constexpr std::array synthetic_formats = {BcFormat::BC1, BcFormat::BC2, BcFormat::BC3, BcFormat::BC4, BcFormat::BC5, BcFormat::BC7};
        constexpr std::array normal_formats = {BcFormat::BC5, BcFormat::BC7, BcFormat::BC1};
        constexpr std::array mask_formats = {BcFormat::BC4};
        constexpr std::array hdr_formats = {BcFormat::BC6H};

        constexpr std::array<CategoryInfo, 9> categories = {{
            {.category = Category::Photo, .id = "photo", .formats = colour_formats, .srgb = true, .normal = false, .hdr = false,
             .description = "photographs (Kodak suite)"},
            {.category = Category::Albedo, .id = "albedo", .formats = colour_formats, .srgb = true, .normal = false, .hdr = false,
             .description = "opaque base colour textures"},
            {.category = Category::AlbedoAlpha, .id = "albedo_alpha", .formats = alpha_formats, .srgb = true, .normal = false, .hdr = false,
             .description = "base colour with alpha (foliage cut-outs, decals)"},
            {.category = Category::Normal, .id = "normal", .formats = normal_formats, .srgb = false, .normal = true, .hdr = false,
             .description = "tangent-space normal maps"},
            {.category = Category::Mask, .id = "mask", .formats = mask_formats, .srgb = false, .normal = false, .hdr = false,
             .description = "single-channel data (roughness, AO, height)"},
            {.category = Category::Orm, .id = "orm", .formats = colour_formats, .srgb = false, .normal = false, .hdr = false,
             .description = "packed occlusion / roughness / metallic"},
            {.category = Category::Hdr, .id = "hdr", .formats = hdr_formats, .srgb = false, .normal = false, .hdr = true,
             .description = "HDR images (.exr, .hdr)"},
            {.category = Category::Synthetic, .id = "synthetic", .formats = synthetic_formats, .srgb = false, .normal = false, .hdr = false,
             .description = "generated edge cases (tools/make_synthetic.py)"},
            {.category = Category::SyntheticHdr, .id = "synthetic_hdr", .formats = hdr_formats, .srgb = false, .normal = false, .hdr = true,
             .description = "generated HDR edge cases (tools/make_synthetic.py)"},
        }};

        auto channel_suffix(const std::filesystem::path& path) -> u32 {
            const std::string stem = path_to_utf8(path.stem());
            if(stem.size() < 2 || stem[stem.size() - 2] != '@') { return 0; }
            switch(stem.back()) {
            case 'g': return 1;
            case 'b': return 2;
            case 'a': return 3;
            default: return 0;
            }
        }
    }

    auto all_categories() -> std::span<const CategoryInfo> { return categories; }

    auto find_category(std::string_view id) -> const CategoryInfo* {
        for(const auto& info : categories) {
            if(info.id == id) { return &info; }
        }
        return nullptr;
    }

    auto scan_corpus(const std::filesystem::path& assets) -> std::expected<std::vector<CorpusImage>, std::string> {
        std::error_code error;
        if(!std::filesystem::is_directory(assets, error)) {
            return std::unexpected{fmt::format("{} is not a directory (run tools/fetch_assets.py first)", path_to_utf8(assets))};
        }
        std::vector<CorpusImage> images;
        for(const auto& info : categories) {
            const auto folder = assets / info.id;
            if(!std::filesystem::is_directory(folder, error)) { continue; }
            for(const auto& entry : std::filesystem::recursive_directory_iterator{folder, error}) {
                if(!entry.is_regular_file()) { continue; }
                const auto& path = entry.path();
                if(info.hdr ? !is_hdr_file(path) : !is_ldr_file(path)) { continue; }
                const auto relative = std::filesystem::relative(path, assets, error);
                std::string name = path_to_utf8(error || relative.empty() ? path.filename() : relative);
                std::ranges::replace(name, '\\', '/');
                images.push_back({
                    .path = path,
                    .name = std::move(name),
                    .category = &info,
                    .source_channel = channel_suffix(path),
                    .file_size = entry.file_size(),
                });
            }
        }
        std::ranges::sort(images, {}, &CorpusImage::name);
        return images;
    }
}
