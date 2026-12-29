#pragma once

#include <run/corpus.hpp>

#include <regex>

namespace slopbench {
    // `slopbench decode`: the library's decoder against bcdec, the reference decoder, on the corpus. Every image is
    // encoded once per format of its category (slop, Realtime); then every decoder decodes all the blocks of a format
    // into the same packed RGBA buffer (RGBA8, BC6H to RGBA32 float), and each is timed: slop's scalar decoder, its
    // kernel of each instruction set the CPU has (SSE4.2, AVX2, AVX-512), and bcdec. Prints Mpix/s per format and
    // decoder, the ratio of slop::decode's own path to bcdec, and checks that they all give the same pixels (BC3's alpha
    // against bcdec's precise BC4 path, the D3D rounding slop uses; the timed bcdec run decodes BC3 with bcdec_bc3 as it
    // comes).
    struct DecodeBenchOptions {
        std::filesystem::path assets;
        std::vector<std::string> categories;  // empty: all
        std::optional<std::regex> filter;     // matched against CorpusImage::name
        u64 max_pixels = 0;                   // per image; 0: no limit
        std::vector<BcFormat> formats;        // empty: all
        std::vector<std::string> isas;        // the slop decoders: scalar, sse4.2, avx2, avx512 (empty: all)
        u32 min_runs = 5;
        f64 min_time = 1.0;  // seconds per decoder and format, at least
        u32 core = 2;
    };

    auto command_decode(const DecodeBenchOptions& options) -> i32;
}
