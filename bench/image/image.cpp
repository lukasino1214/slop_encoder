#include <image/image.hpp>

#include <bit>
#include <fstream>

#include <wuffs-unsupported-snapshot.c>

#include <stb_image.h>
#include <stb_image_write.h>
#include <tinyexr.h>

namespace slopbench {
    namespace {
        auto read_file(const std::filesystem::path& path) -> std::expected<std::vector<u8>, std::string> {
            std::ifstream file{path, std::ios::binary};
            if(!file) { return std::unexpected{fmt::format("cannot open {}", path_to_utf8(path))}; }
            file.seekg(0, std::ios::end);
            const auto size = file.tellg();
            file.seekg(0, std::ios::beg);
            std::vector<u8> bytes(s_cast<usize>(size));
            file.read(r_cast<char*>(bytes.data()), size);
            if(!file) { return std::unexpected{fmt::format("cannot read {}", path_to_utf8(path))}; }
            return bytes;
        }

        auto lower_extension(const std::filesystem::path& path) -> std::string {
            std::string ext = path_to_utf8(path.extension());
            for(char& c : ext) {
                if(c >= 'A' && c <= 'Z') { c = s_cast<char>(c - 'A' + 'a'); }
            }
            return ext;
        }

        auto srgb_encode(f32 linear) -> f32 {
            if(!(linear > 0.0f)) { return 0.0f; }
            if(linear >= 1.0f) { return 1.0f; }
            return linear <= 0.0031308f ? linear * 12.92f : 1.055f * std::pow(linear, 1.0f / 2.4f) - 0.055f;
        }
    }

    auto is_hdr_file(const std::filesystem::path& path) -> bool {
        const auto ext = lower_extension(path);
        return ext == ".exr" || ext == ".hdr";
    }

    auto is_ldr_file(const std::filesystem::path& path) -> bool {
        const auto ext = lower_extension(path);
        return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".tga" || ext == ".bmp" || ext == ".webp" || ext == ".qoi";
    }

    auto load_ldr(const std::filesystem::path& path) -> std::expected<ImageRgba8, std::string> {
        auto encoded = read_file(path);
        if(!encoded) { return std::unexpected{encoded.error()}; }

        struct RgbaDecodeCallbacks : wuffs_aux::DecodeImageCallbacks {
            ImageRgba8 image;

            auto SelectPixfmt(const wuffs_base__image_config& /*config*/) -> wuffs_base__pixel_format override {
                return wuffs_base__make_pixel_format(WUFFS_BASE__PIXEL_FORMAT__RGBA_NONPREMUL);
            }

            auto AllocPixbuf(const wuffs_base__image_config& config, bool /*allow_uninitialized_memory*/) -> AllocPixbufResult override {
                const u32 width = config.pixcfg.width();
                const u32 height = config.pixcfg.height();
                if(width == 0 || height == 0) { return AllocPixbufResult("image has zero dimensions"); }
                if(s_cast<u64>(width) * s_cast<u64>(height) > (u64{1} << 28)) { return AllocPixbufResult("image is too large"); }

                image = ImageRgba8{width, height};
                wuffs_base__pixel_buffer pixbuf = {};
                const wuffs_base__status status = pixbuf.set_from_slice(&config.pixcfg, wuffs_base__make_slice_u8(image.data.data(), image.data.size()));
                if(!status.is_ok()) { return AllocPixbufResult(status.message()); }
                return AllocPixbufResult(wuffs_aux::MemOwner(nullptr, &free), pixbuf);
            }
        };

        RgbaDecodeCallbacks callbacks;
        wuffs_aux::sync_io::MemoryInput input{encoded->data(), encoded->size()};
        const wuffs_aux::DecodeImageResult result = wuffs_aux::DecodeImage(callbacks, input);
        if(!result.error_message.empty()) { return std::unexpected{fmt::format("cannot decode {}: {}", path_to_utf8(path), result.error_message)}; }
        return std::move(callbacks.image);
    }

    auto load_hdr(const std::filesystem::path& path) -> std::expected<ImageRgbaF32, std::string> {
        const auto ext = lower_extension(path);
        if(ext == ".exr") {
            auto encoded = read_file(path);
            if(!encoded) { return std::unexpected{encoded.error()}; }
            float* rgba = nullptr;
            int width = 0;
            int height = 0;
            const char* error = nullptr;
            const int status = LoadEXRFromMemory(&rgba, &width, &height, encoded->data(), encoded->size(), &error);
            if(status != TINYEXR_SUCCESS) {
                std::string message = error != nullptr ? error : "unknown error";
                if(error != nullptr) { FreeEXRErrorMessage(error); }
                return std::unexpected{fmt::format("cannot decode {}: {}", path_to_utf8(path), message)};
            }
            ImageRgbaF32 image{s_cast<u32>(width), s_cast<u32>(height)};
            std::memcpy(image.data.data(), rgba, image.data.size() * sizeof(f32));
            free(rgba);
            return image;
        }
        if(ext == ".hdr") {
            auto encoded = read_file(path);
            if(!encoded) { return std::unexpected{encoded.error()}; }
            int width = 0;
            int height = 0;
            int channels = 0;
            float* rgba = stbi_loadf_from_memory(encoded->data(), s_cast<int>(encoded->size()), &width, &height, &channels, 4);
            if(rgba == nullptr) { return std::unexpected{fmt::format("cannot decode {}: {}", path_to_utf8(path), stbi_failure_reason())}; }
            ImageRgbaF32 image{s_cast<u32>(width), s_cast<u32>(height)};
            std::memcpy(image.data.data(), rgba, image.data.size() * sizeof(f32));
            stbi_image_free(rgba);
            return image;
        }
        return std::unexpected{fmt::format("{}: not an HDR format (.exr, .hdr)", path_to_utf8(path))};
    }

    auto has_alpha(const ImageRgba8& image) -> bool {
        for(usize i = 3; i < image.data.size(); i += 4) {
            if(image.data[i] != 255) { return true; }
        }
        return false;
    }

    auto half_to_float(u16 h) -> f32 {
        const u32 sign = (u32{h} & 0x8000u) << 16;
        const u32 exponent = (u32{h} >> 10) & 0x1fu;
        const u32 mantissa = u32{h} & 0x3ffu;
        u32 bits = 0;
        if(exponent == 0) {
            if(mantissa == 0) {
                bits = sign;
            } else {
                // Subnormal half: normalise.
                u32 m = mantissa;
                i32 e = -1;
                do {
                    ++e;
                    m <<= 1;
                } while((m & 0x400u) == 0);
                bits = sign | (s_cast<u32>(127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
            }
        } else if(exponent == 31) {
            bits = sign | 0x7f800000u | (mantissa << 13);
        } else {
            bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }
        return std::bit_cast<f32>(bits);
    }

    auto float_to_half(f32 f) -> u16 {
        const u32 bits = std::bit_cast<u32>(f);
        const u32 sign = (bits >> 16) & 0x8000u;
        const u32 abs = bits & 0x7fffffffu;
        if(abs >= 0x7f800000u) { return s_cast<u16>(sign | 0x7c00u | (abs > 0x7f800000u ? 0x200u : 0u)); }
        if(abs >= 0x477ff000u) { return s_cast<u16>(sign | 0x7c00u); }  // rounds to above 65504
        if(abs < 0x38800000u) {
            // Result is subnormal (or zero): shift the full mantissa into place, round to nearest even.
            if(abs < 0x33000000u) { return s_cast<u16>(sign); }
            const u32 e = abs >> 23;
            const u32 m = (abs & 0x7fffffu) | 0x800000u;
            const u32 shift = 126 - e;  // 14 + (113 - e)
            const u32 half_m = m >> shift;
            const u32 rest = m & ((1u << shift) - 1);
            const u32 halfway = 1u << (shift - 1);
            const u32 rounded = half_m + ((rest > halfway || (rest == halfway && (half_m & 1u) != 0)) ? 1u : 0u);
            return s_cast<u16>(sign | rounded);
        }
        const u32 rebased = abs - 0x38000000u;  // exponent 127 -> 15
        const u32 half_bits = rebased >> 13;
        const u32 rest = rebased & 0x1fffu;
        const u32 rounded = half_bits + ((rest > 0x1000u || (rest == 0x1000u && (half_bits & 1u) != 0)) ? 1u : 0u);
        return s_cast<u16>(sign | rounded);
    }

    auto to_half(const ImageRgbaF32& image) -> ImageRgbaF16 {
        ImageRgbaF16 out{image.width, image.height};
        for(usize i = 0; i < image.data.size(); ++i) { out.data[i] = float_to_half(image.data[i]); }
        return out;
    }

    auto tonemap(const ImageRgbaF32& image, f32 exposure) -> ImageRgba8 {
        ImageRgba8 out{image.width, image.height};
        const f32 scale = std::exp2(exposure);
        for(usize i = 0; i < image.data.size(); i += 4) {
            for(usize c = 0; c < 3; ++c) { out.data[i + c] = s_cast<u8>(std::lround(srgb_encode(image.data[i + c] * scale) * 255.0f)); }
            out.data[i + 3] = 255;
        }
        return out;
    }

    auto write_png(const std::filesystem::path& path, const ImageRgba8& image) -> std::expected<void, std::string> {
        // stb_image_write takes a narrow path; go through memory so non-ASCII paths work on Windows too.
        struct Sink {
            std::vector<u8> bytes;
        } sink;
        const auto append = [](void* context, void* data, int size) {
            auto* s = s_cast<Sink*>(context);
            const auto* begin = s_cast<const u8*>(data);
            s->bytes.insert(s->bytes.end(), begin, begin + size);
        };
        if(stbi_write_png_to_func(append, &sink, s_cast<int>(image.width), s_cast<int>(image.height), 4, image.data.data(), s_cast<int>(image.row_pitch_bytes())) == 0) {
            return std::unexpected{fmt::format("cannot encode PNG {}", path_to_utf8(path))};
        }
        std::ofstream file{path, std::ios::binary | std::ios::trunc};
        file.write(r_cast<const char*>(sink.bytes.data()), s_cast<std::streamsize>(sink.bytes.size()));
        if(!file) { return std::unexpected{fmt::format("cannot write {}", path_to_utf8(path))}; }
        return {};
    }
}
