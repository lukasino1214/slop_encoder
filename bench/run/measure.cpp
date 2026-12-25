#include <run/measure.hpp>

#include <bc/dds.hpp>
#include <bc/decode.hpp>
#include <metrics/blocks.hpp>
#include <metrics/deltae.hpp>
#include <metrics/flip.hpp>
#include <metrics/hdr.hpp>
#include <metrics/normal.hpp>
#include <metrics/ssim.hpp>

#include <miniz.h>

namespace slopbench {
    namespace {
        auto safe_file_name(std::string_view text) -> std::string {
            std::string out;
            for(const char c : text) {
                const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '@';
                out += ok ? c : '_';
            }
            return out;
        }

        auto dump_base(const Result& result) -> std::string {
            return safe_file_name(fmt::format("{}.{}.{}-{}{}", result.image, format_info(result.format).id, result.encoder, result.preset, result.perceptual ? "+p" : ""));
        }

        void dump(const std::filesystem::path& dir, const Result& result, bool srgb, std::span<const u8> blocks, const ImageRgba8* ldr, const ImageRgbaF32* hdr,
            const ImageRgba8* flip_map, const std::function<void(std::string_view)>& note) {
            std::error_code error;
            std::filesystem::create_directories(dir, error);
            const std::string base = dump_base(result);
            const u32 padded_w = (result.width + 3) & ~3u;
            const u32 padded_h = (result.height + 3) & ~3u;
            if(auto written = write_dds(dir / (base + ".dds"), result.format, srgb, padded_w, padded_h, blocks); !written) {
                note(written.error());
            }
            // The preview PNG is cropped back to the original size.
            ImageRgba8 preview{result.width, result.height};
            const ImageRgba8 tonemapped = hdr != nullptr ? tonemap(*hdr) : ImageRgba8{};
            const ImageRgba8& full = hdr != nullptr ? tonemapped : *ldr;
            for(u32 y = 0; y < result.height; ++y) { std::memcpy(preview.at(0, y), full.at(0, y), s_cast<usize>(result.width) * 4); }
            if(result.format == BcFormat::BC4) {
                // Single channel: show it as grey instead of red.
                for(usize i = 0; i < preview.data.size(); i += 4) {
                    preview.data[i + 1] = preview.data[i];
                    preview.data[i + 2] = preview.data[i];
                }
            }
            if(auto written = write_png(dir / (base + ".png"), preview); !written) { note(written.error()); }
            if(flip_map != nullptr && !flip_map->data.empty()) {
                if(auto written = write_png(dir / (base + ".flip.png"), *flip_map); !written) { note(written.error()); }
            }
        }

        // Deflated size of the blocks (outside the timer).
        auto deflate_size(std::span<const u8> blocks) -> u64 {
            mz_ulong size = mz_compressBound(s_cast<mz_ulong>(blocks.size()));
            std::vector<u8> packed(size);
            if(mz_compress2(packed.data(), &size, blocks.data(), s_cast<mz_ulong>(blocks.size()), MZ_BEST_COMPRESSION) != MZ_OK) { return 0; }
            return size;
        }
    }

    auto load_source(const CorpusImage& image) -> std::expected<Source, std::string> {
        Source source;
        if(image.category->hdr) {
            auto loaded = load_hdr(image.path);
            if(!loaded) { return std::unexpected{loaded.error()}; }
            sanitize_for_bc6h(*loaded);
            source.width = loaded->width;
            source.height = loaded->height;
            source.hdr = pad_to_4(*loaded);
            source.hdr_half = to_half(source.hdr);
            // The encoder sees half floats, so the reference is the image after that conversion too.
            for(usize i = 0; i < source.hdr.data.size(); ++i) { source.hdr.data[i] = half_to_float(source.hdr_half.data[i]); }
            return source;
        }
        auto loaded = load_ldr(image.path);
        if(!loaded) { return std::unexpected{loaded.error()}; }
        if(image.source_channel != 0) {
            // Packed texture: broadcast the selected channel to RGB, opaque alpha.
            for(usize i = 0; i < loaded->data.size(); i += 4) {
                const u8 v = loaded->data[i + image.source_channel];
                loaded->data[i] = v;
                loaded->data[i + 1] = v;
                loaded->data[i + 2] = v;
                loaded->data[i + 3] = 255;
            }
        }
        source.width = loaded->width;
        source.height = loaded->height;
        source.has_alpha = has_alpha(*loaded);
        source.ldr = pad_to_4(*loaded);
        return source;
    }

    auto make_input(const Source& source, BcFormat format, bool srgb) -> EncodeInput {
        EncodeInput input{.format = format, .surface = SurfaceRgba8{}, .srgb = srgb, .has_alpha = source.has_alpha};
        if(format == BcFormat::BC6H) {
            input.surface = SurfaceRgbaF16{
                .pixels = source.hdr_half.data.data(),
                .width = source.hdr_half.width,
                .height = source.hdr_half.height,
                .row_pitch = source.hdr_half.row_pitch_bytes(),
            };
        } else {
            input.surface = SurfaceRgba8{
                .pixels = source.ldr.data.data(),
                .width = source.ldr.width,
                .height = source.ldr.height,
                .row_pitch = source.ldr.row_pitch_bytes(),
            };
        }
        return input;
    }

    auto SourceCache::Impl::get(std::span<const CorpusImage> images, usize index, const RunOptions& options, const std::function<void(std::string_view)>& note) -> std::shared_ptr<const Source> {
        if(std::ranges::contains(skipped, index)) { return nullptr; }
        for(usize i = 0; i < recent.size(); ++i) {
            if(recent[i].first == index) {
                std::rotate(recent.begin(), recent.begin() + s_cast<isize>(i), recent.begin() + s_cast<isize>(i) + 1);
                return recent.front().second;
            }
        }
        const CorpusImage& image = images[index];
        // Drop the oldest source before loading the next, so at most `capacity` large images are held at once.
        if(recent.size() >= capacity) { recent.pop_back(); }
        auto source = load_source(image);
        if(!source) {
            note(fmt::format("skipping {}: {}", image.name, source.error()));
            skipped.push_back(index);
            return nullptr;
        }
        const u64 pixels = s_cast<u64>(source->width) * source->height;
        if(options.max_pixels != 0 && pixels > options.max_pixels) {
            note(fmt::format("skipping {}: {}x{} is above --max-pixels", image.name, source->width, source->height));
            skipped.push_back(index);
            return nullptr;
        }
        recent.insert(recent.begin(), {index, std::make_shared<const Source>(std::move(*source))});
        return recent.front().second;
    }

    void score(const Source& source, BcFormat format, std::span<const u8> blocks, const RunOptions& options, const std::function<void(std::string_view)>& note, Result& result) {
        const FormatInfo& info = format_info(format);
        const CategoryInfo& category = *find_category(result.category);
        const u32 padded_width = (source.width + 3) & ~3u;
        const u32 padded_height = (source.height + 3) & ~3u;
        result.deflate_bytes = deflate_size(blocks);
        result.deflate_bpp = s_cast<f64>(result.deflate_bytes) * 8.0 / (s_cast<f64>(padded_width) * padded_height);

        const MetricSet& metrics = options.metrics;
        ImageRgba8 flip_map;
        ImageRgba8* flip_map_out = options.dump_dir ? &flip_map : nullptr;
        if(info.hdr) {
            const ImageRgbaF32 decoded = decode_bc6h(blocks, padded_width, padded_height);
            const HdrError error = compare_hdr(source.hdr, decoded, source.width, source.height);
            result.mpsnr = error.mpsnr;
            result.log_rmse = error.log_rmse;
            result.hdr_rmse = error.rmse;
            if(metrics.blocks) {
                const BlockError worst = block_error_hdr(source.hdr, decoded, source.width, source.height, options.bad_block_db);
                result.block_psnr_p1 = worst.psnr_p1;
                result.block_psnr_min = worst.psnr_min;
                result.bad_block_share = worst.bad_share;
            }
            if(metrics.flip) {
                const FlipError flip = flip_hdr(source.hdr, decoded, source.width, source.height, options.flip_ppd, flip_map_out);
                result.flip_mean = flip.mean;
                result.flip_p99 = flip.p99;
            }
            if(options.dump_dir) { dump(*options.dump_dir, result, false, blocks, nullptr, &decoded, flip_map_out, note); }
        } else {
            const ImageRgba8 decoded = decode_ldr(format, blocks, padded_width, padded_height);
            result.ldr = compare_ldr(source.ldr, decoded, source.width, source.height, info.channels, source.has_alpha);
            if(metrics.msssim) {
                const MultiScaleSsim multi = ssim_multiscale(source.ldr, decoded, source.width, source.height, info.channels);
                result.msssim = multi.msssim;
                if(metrics.ssim) { result.ssim = multi.ssim; }
            } else if(metrics.ssim) {
                result.ssim = ssim(source.ldr, decoded, source.width, source.height, info.channels);
            }
            if(metrics.blocks) {
                const BlockError worst = block_error_ldr(source.ldr, decoded, source.width, source.height, info.channels, options.bad_block_db);
                result.block_psnr_p1 = worst.psnr_p1;
                result.block_psnr_min = worst.psnr_min;
                result.bad_block_share = worst.bad_share;
            }
            // Perceptual colour metrics only mean something for colour the eye sees: sRGB colour textures in RGB formats.
            const bool colour = category.srgb && (info.channels == Channels::RGB || info.channels == Channels::RGBA);
            if(colour && metrics.flip) {
                const FlipError flip = flip_ldr(source.ldr, decoded, source.width, source.height, options.flip_ppd, flip_map_out);
                result.flip_mean = flip.mean;
                result.flip_p99 = flip.p99;
            }
            if(colour && metrics.deltae) {
                const DeltaE de = delta_e_2000(source.ldr, decoded, source.width, source.height);
                result.de00_mean = de.mean;
                result.de00_p99 = de.p99;
            }
            if(category.normal) {
                const AngularError angle = angular_error(source.ldr, decoded, source.width, source.height, format);
                result.ang_mean = angle.mean;
                result.ang_rms = angle.rms;
                result.ang_p99 = angle.p99;
                result.ang_max = angle.max;
            }
            if(options.dump_dir) { dump(*options.dump_dir, result, category.srgb, blocks, &decoded, nullptr, flip_map_out, note); }
        }
    }
}
