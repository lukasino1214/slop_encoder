#pragma once

#include <bc/format.hpp>

namespace slopbench {
    // The test images live in assets/<category>/. The category says which formats an image is compressed to and
    // how it is judged.
    enum class Category : u8 { Photo, Albedo, AlbedoAlpha, Normal, Mask, Orm, Hdr, Synthetic, SyntheticHdr };

    struct CategoryInfo {
        Category category = {};
        std::string_view id;  // folder name
        std::span<const BcFormat> formats;
        bool srgb = false;    // holds sRGB-encoded colour
        bool normal = false;  // tangent-space normals: angular error is measured
        bool hdr = false;     // float source (.exr / .hdr), BC6H
        std::string_view description;
    };

    auto all_categories() -> std::span<const CategoryInfo>;
    auto find_category(std::string_view id) -> const CategoryInfo*;

    struct CorpusImage {
        std::filesystem::path path;
        std::string name;  // "<category>/<file name>"
        const CategoryInfo* category = nullptr;
        // A file name ending in "@g" (before the extension), such as "boombox_orm@g.png", selects one channel of a
        // packed texture: the harness moves that channel into R (and G, B) before encoding. 0 = R (default), 1 = G,
        // 2 = B, 3 = A. Used to get single-channel BC4 sources out of ORM maps.
        u32 source_channel = 0;
        u64 file_size = 0;
    };

    // Every image under assets/<category>/ (recursively) whose type fits the category. Unknown folders are ignored.
    auto scan_corpus(const std::filesystem::path& assets) -> std::expected<std::vector<CorpusImage>, std::string>;
}
