#pragma once

#include <run/runner.hpp>

#include <encoders/encoder.hpp>
#include <image/image.hpp>

namespace slopbench {
    // What the CPU runner (run/runner.cpp) and the GPU runner (run/gpu_runner.cpp) share: the prepared sources, and
    // everything done with the blocks after the timed encodes. Both score the same way.

    // The source of one image, prepared once and shared by all formats and encoders.
    struct Source {
        u32 width = 0;   // original size; metrics look at this region only
        u32 height = 0;
        bool has_alpha = false;
        ImageRgba8 ldr;  // padded to a multiple of 4
        ImageRgbaF32 hdr;
        ImageRgbaF16 hdr_half;
    };

    auto load_source(const CorpusImage& image) -> std::expected<Source, std::string>;
    auto make_input(const Source& source, BcFormat format, bool srgb) -> EncodeInput;

    struct SourceCache::Impl {
        static constexpr usize capacity = 2;
        std::vector<std::pair<usize, std::shared_ptr<const Source>>> recent;  // most recently used first
        std::vector<usize> skipped;

        // Null when the image cannot be used; note says why, once.
        auto get(std::span<const CorpusImage> images, usize index, const RunOptions& options, const std::function<void(std::string_view)>& note) -> std::shared_ptr<const Source>;
    };

    // Fills in the quality metrics and the deflated size of result, whose image, sizes, format, encoder and weighting
    // are set, from the encoded blocks of the padded source; writes the --dump-dir files.
    void score(const Source& source, BcFormat format, std::span<const u8> blocks, const RunOptions& options, const std::function<void(std::string_view)>& note, Result& result);
}
