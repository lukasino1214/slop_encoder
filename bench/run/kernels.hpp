#pragma once

#include <run/corpus.hpp>

#include <regex>

namespace slopbench {
    // `slopbench kernels`: the BC1-BC3 colour kernels, the BC4/BC5 channel kernels, and the BC6H and BC7 kernels of the
    // library, one instruction set at a time, on the blocks of the corpus (BC6H and BC7 also their scalar encoders, the
    // fallback without kernels). For each block set, weighting (colour and BC6H) and tier: the speed of every kernel, and one hash of the
    // output, which every kernel must give (a different one is an error). Built with SLOP_KERNEL_PROFILE, also the
    // cycles per block of each stage.
    struct KernelBenchOptions {
        std::filesystem::path assets;
        std::vector<std::string> categories;  // empty: all
        std::optional<std::regex> filter;     // matched against CorpusImage::name
        u64 max_pixels = 0;                   // per image; 0: no limit
        std::vector<std::string> isas;        // empty: every available one (and scalar, BC6H's and BC7's scalar encoders)
        std::vector<std::string> tiers;       // empty: all
        // Block sets: bc1 (opaque BC1, the images of BC1 categories), bc3 (the colour of BC2/BC3, the images of alpha
        // categories), bc1a (BC1 with transparent pixels below alpha 128, the same images as bc3), and for the channel
        // kernel bc4 (R of the BC4 images: masks and packed-texture channels), bc5 (R and G of the BC5 images: normal
        // maps) and bc3a (BC3's alpha, the images of alpha categories); bc6h and bc6hs (BC6H UF16 and SF16, the HDR
        // images); bc7 (the images of BC7 categories without alpha, alpha weight 0) and bc7a (those with alpha).
        std::vector<std::string> modes = {"bc1", "bc3"};
        bool uniform = true;
        bool perceptual = false;
        u32 min_runs = 3;
        f64 min_time = 0.5;  // seconds per kernel and configuration, at least
        u32 core = 2;
    };

    auto command_kernels(const KernelBenchOptions& options) -> i32;
}
