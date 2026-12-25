#include "bc1.hpp"
#include "bc4.hpp"
#include "bc6h.hpp"
#include "bc7.hpp"
#include "block_io.hpp"

namespace slop {
    namespace detail {
        // Rec. 709 luma weights, scaled so the three sum to 3 like the uniform weights.
        constexpr std::array<f32, 3> perceptual_rgb = {0.2126f * 3.0f, 0.7152f * 3.0f, 0.0722f * 3.0f};

        auto make_settings(const EncodeOptions& options) -> Settings {
            Settings s;
            s.tier = static_cast<u8>(options.tier) > static_cast<u8>(Tier::Production) ? Tier::Production : options.tier;
            for(u32 c = 0; c < 4; ++c) {
                const f32 w = options.channel_weights[c];
                s.weights.w[c] = (std::isfinite(w) && w > 0.0f) ? w : 0.0f;
                if(options.metric == ErrorMetric::Perceptual && c < 3) { s.weights.w[c] *= perceptual_rgb[c]; }
            }
            s.bc1_allow_three_color = options.bc1_allow_three_color;
            s.bc1_alpha_threshold = options.bc1_alpha_threshold;
            s.bc7_mode_mask = options.bc7_mode_mask;
            return s;
        }
    }

    namespace {
        using namespace detail;

        constexpr u32 format_count = 10;

        [[nodiscard]] auto valid(Format format) -> bool { return static_cast<u32>(format) < format_count; }

        constexpr std::array<FormatInfo, format_count> format_table = {{
            {.name = "BC1", .block_bytes = 8, .channels = 4, .is_signed = false, .hdr = false},
            {.name = "BC2", .block_bytes = 16, .channels = 4, .is_signed = false, .hdr = false},
            {.name = "BC3", .block_bytes = 16, .channels = 4, .is_signed = false, .hdr = false},
            {.name = "BC4_UNORM", .block_bytes = 8, .channels = 1, .is_signed = false, .hdr = false},
            {.name = "BC4_SNORM", .block_bytes = 8, .channels = 1, .is_signed = true, .hdr = false},
            {.name = "BC5_UNORM", .block_bytes = 16, .channels = 2, .is_signed = false, .hdr = false},
            {.name = "BC5_SNORM", .block_bytes = 16, .channels = 2, .is_signed = true, .hdr = false},
            {.name = "BC6H_UF16", .block_bytes = 16, .channels = 3, .is_signed = false, .hdr = true},
            {.name = "BC6H_SF16", .block_bytes = 16, .channels = 3, .is_signed = true, .hdr = true},
            {.name = "BC7", .block_bytes = 16, .channels = 4, .is_signed = false, .hdr = false},
        }};

        constexpr std::array<const char*, all_tiers.size()> tier_names = {"realtime", "fast", "balanced", "high", "production"};

        // Bytes from one row of pixels to the next, or 0 when the surface is unusable.
        [[nodiscard]] auto effective_pitch(const Surface& surface) -> std::size_t {
            const std::size_t row = static_cast<std::size_t>(surface.width) * pixel_bytes(surface.type);
            if(surface.row_pitch == 0) { return row; }
            return surface.row_pitch >= row ? surface.row_pitch : 0;
        }

        // a * b * c, or SIZE_MAX on overflow.
        [[nodiscard]] auto checked_product(std::size_t a, std::size_t b, std::size_t c) -> std::size_t {
            constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
            if(a != 0 && b > max / a) { return max; }
            const std::size_t ab = a * b;
            if(ab != 0 && c > max / ab) { return max; }
            return ab * c;
        }

        // BC1, BC2 and BC3: the blocks of rows first_row .. first_row + rows - 1 in raster order, in runs of up to
        // color_run blocks, so the colour kernel fills its vectors (one block per lane) and can pack the blocks that
        // need its slower stages together. The alpha (BC2's explicit, BC3's by the channel kernel) is encoded once per
        // run from the same pixels.
        constexpr u32 color_run = 256;

        void encode_color_rows(Format format, const Surface& surface, std::size_t pitch, u32 first_row, u32 rows, u32 columns, const Settings& settings, u8* out) {
            const bool alpha = format != Format::BC1;
            const std::size_t block_bytes = alpha ? 16 : 8;
            const std::size_t total = static_cast<std::size_t>(rows) * columns;
            const ChannelParams alpha_params = make_channel_params(settings.tier, false);
            std::array<u32, color_run * 16> pixels;  // 16 KB
            u32 bx = 0;
            u32 by = first_row;
            BlockRowWords source(surface, pitch, by);
            for(std::size_t start = 0; start < total; start += color_run) {
                const auto count = static_cast<u32>(total - start < color_run ? total - start : color_run);
                u8* dst = out + start * block_bytes;
                for(u32 b = 0; b < count; ++b) {
                    source.load(bx, &pixels[b * 16]);
                    if(++bx == columns) {
                        bx = 0;
                        source = BlockRowWords(surface, pitch, ++by);
                    }
                }
                if(format == Format::BC2) { encode_bc2_alpha_blocks(pixels.data(), count, dst, block_bytes); }
                if(format == Format::BC3) { encode_channel_blocks(pixels.data(), count, 3, alpha_params, dst, block_bytes); }
                encode_color_blocks(pixels.data(), count, settings, alpha, alpha ? dst + 8 : dst, block_bytes);
            }
        }

        // BC4 and BC5: the same raster order and runs, one call of the channel kernel per run (BC5: both channels in
        // one pass, R's block first in each 16 bytes, then G's).
        constexpr u32 channel_run = 256;

        void encode_channel_rows(Format format, const Surface& surface, std::size_t pitch, u32 first_row, u32 rows, u32 columns, const Settings& settings, u8* out) {
            const bool snorm = format == Format::BC4_SNORM || format == Format::BC5_SNORM;
            const bool two = format == Format::BC5_UNORM || format == Format::BC5_SNORM;
            const std::size_t block_bytes = two ? 16 : 8;
            const std::size_t total = static_cast<std::size_t>(rows) * columns;
            const ChannelParams params = make_channel_params(settings.tier, snorm);
            std::array<u32, channel_run * 16> pixels;  // 16 KB
            u32 bx = 0;
            u32 by = first_row;
            BlockRowWords source(surface, pitch, by);
            for(std::size_t start = 0; start < total; start += channel_run) {
                const auto count = static_cast<u32>(total - start < channel_run ? total - start : channel_run);
                u8* dst = out + start * block_bytes;
                for(u32 b = 0; b < count; ++b) {
                    source.load(bx, &pixels[b * 16]);
                    if(++bx == columns) {
                        bx = 0;
                        source = BlockRowWords(surface, pitch, ++by);
                    }
                }
                if(two) {
                    encode_channel_pair_blocks(pixels.data(), count, params, dst, block_bytes);
                } else {
                    encode_channel_blocks(pixels.data(), count, 0, params, dst, block_bytes);
                }
            }
        }

        // BC6H: the same raster order and runs, the blocks' halves staged for one call of the encoder per run.
        constexpr u32 hdr_run = 256;

        void encode_hdr_rows(Format format, const Surface& surface, std::size_t pitch, u32 first_row, u32 rows, u32 columns, const Settings& settings, u8* out) {
            const bool is_signed = format == Format::BC6H_SF16;
            const std::size_t total = static_cast<std::size_t>(rows) * columns;
            const Bc6hParams params{.is_signed = is_signed, .tier = settings.tier, .weights = {settings.weights.w[0], settings.weights.w[1], settings.weights.w[2]}};
            std::array<u16, hdr_run * 48> halves;  // 24 KB
            u32 bx = 0;
            u32 by = first_row;
            for(std::size_t start = 0; start < total; start += hdr_run) {
                const auto count = static_cast<u32>(total - start < hdr_run ? total - start : hdr_run);
                for(u32 b = 0; b < count; ++b) {
                    BlockHalf block{};
                    load_block_half(surface, pitch, bx, by, is_signed, block);
                    std::memcpy(&halves[static_cast<std::size_t>(b) * 48], block.data(), sizeof(block));
                    if(++bx == columns) {
                        bx = 0;
                        ++by;
                    }
                }
                encode_bc6h_blocks(halves.data(), count, params, out + (start * 16));
            }
        }

        // BC7: the same raster order and runs, one call of the encoder per run.
        constexpr u32 bc7_run = 256;

        void encode_bc7_rows(const Surface& surface, std::size_t pitch, u32 first_row, u32 rows, u32 columns, const Settings& settings, u8* out) {
            const std::size_t total = static_cast<std::size_t>(rows) * columns;
            const Bc7Params params{.tier = settings.tier,
                .weights = {settings.weights.w[0], settings.weights.w[1], settings.weights.w[2], settings.weights.w[3]},
                .mode_mask = settings.bc7_mode_mask};
            std::array<u32, bc7_run * 16> pixels;  // 16 KB
            u32 bx = 0;
            u32 by = first_row;
            BlockRowWords source(surface, pitch, by);
            for(std::size_t start = 0; start < total; start += bc7_run) {
                const auto count = static_cast<u32>(total - start < bc7_run ? total - start : bc7_run);
                for(u32 b = 0; b < count; ++b) {
                    source.load(bx, &pixels[b * 16]);
                    if(++bx == columns) {
                        bx = 0;
                        source = BlockRowWords(surface, pitch, ++by);
                    }
                }
                encode_bc7_blocks(pixels.data(), count, params, out + (start * 16));
            }
        }
    }

    auto status_text(Status status) noexcept -> const char* {
        switch(status) {
        case Status::Ok: return "ok";
        case Status::InvalidFormat: return "invalid format";
        case Status::InvalidSurface: return "invalid surface (null pixels, zero size or row pitch below one row)";
        case Status::UnsupportedPixelType: return "the format does not accept this pixel type";
        case Status::OutputTooSmall: return "output too small";
        case Status::InvalidRange: return "block rows outside the surface";
        case Status::UnsupportedCpu: return "BC1-BC5 need a CPU with SSE4.2";
        case Status::GpuError: return "no usable CUDA device, or a CUDA call failed";
        }
        return "unknown status";
    }

    auto tier_name(Tier tier) noexcept -> const char* {
        const auto index = static_cast<std::size_t>(tier);
        return index < tier_names.size() ? tier_names[index] : "";
    }

    auto format_info(Format format) noexcept -> FormatInfo { return valid(format) ? format_table[static_cast<u32>(format)] : FormatInfo{}; }

    auto accepts(Format format, PixelType type) noexcept -> bool {
        switch(format) {
        case Format::BC1:
        case Format::BC2:
        case Format::BC3:
        case Format::BC4_UNORM:
        case Format::BC5_UNORM:
        case Format::BC7: return type == PixelType::RGBA8_UNORM;
        case Format::BC4_SNORM:
        case Format::BC5_SNORM: return type == PixelType::RGBA8_SNORM;
        case Format::BC6H_UF16:
        case Format::BC6H_SF16: return type == PixelType::RGBA16_FLOAT || type == PixelType::RGBA32_FLOAT;
        }
        return false;
    }

    auto compressed_size(Format format, std::uint32_t width, std::uint32_t height) noexcept -> std::size_t {
        if(!valid(format)) { return 0; }
        return checked_product(blocks_for(width), blocks_for(height), format_table[static_cast<u32>(format)].block_bytes);
    }

    auto encode(Format format, const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options) noexcept -> Status {
        return encode_rows(format, surface, 0, blocks_for(surface.height), out, options);
    }

    auto encode_rows(Format format, const Surface& surface, std::uint32_t first_block_row, std::uint32_t block_row_count, std::span<std::uint8_t> out,
        const EncodeOptions& options) noexcept -> Status {
        if(!valid(format)) { return Status::InvalidFormat; }
        if(static_cast<u32>(surface.type) > static_cast<u32>(PixelType::RGBA32_FLOAT)) { return Status::UnsupportedPixelType; }
        const std::size_t pitch = effective_pitch(surface);
        if(surface.pixels == nullptr || surface.width == 0 || surface.height == 0 || pitch == 0) { return Status::InvalidSurface; }
        if(!accepts(format, surface.type)) { return Status::UnsupportedPixelType; }
        const u32 rows = blocks_for(surface.height);
        if(first_block_row > rows || block_row_count > rows - first_block_row) { return Status::InvalidRange; }
        if(block_row_count == 0) { return Status::Ok; }
        const u32 block_bytes = format_table[static_cast<u32>(format)].block_bytes;
        const u32 columns = blocks_for(surface.width);
        if(out.size() < checked_product(columns, block_row_count, block_bytes)) { return Status::OutputTooSmall; }

        const Settings settings = make_settings(options);
        u8* dst = out.data();
        if(format == Format::BC1 || format == Format::BC2 || format == Format::BC3) {
            if(!kernels_available()) { return Status::UnsupportedCpu; }
            encode_color_rows(format, surface, pitch, first_block_row, block_row_count, columns, settings, dst);
            return Status::Ok;
        }
        if(format == Format::BC4_UNORM || format == Format::BC4_SNORM || format == Format::BC5_UNORM || format == Format::BC5_SNORM) {
            if(!kernels_available()) { return Status::UnsupportedCpu; }
            encode_channel_rows(format, surface, pitch, first_block_row, block_row_count, columns, settings, dst);
            return Status::Ok;
        }
        if(format == Format::BC6H_UF16 || format == Format::BC6H_SF16) {
            encode_hdr_rows(format, surface, pitch, first_block_row, block_row_count, columns, settings, dst);
            return Status::Ok;
        }
        encode_bc7_rows(surface, pitch, first_block_row, block_row_count, columns, settings, dst);
        return Status::Ok;
    }

    auto version() noexcept -> const char* { return "0.7.0"; }
}
