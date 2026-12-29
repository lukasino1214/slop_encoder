// downsample(): the next mip level, by one separable resampler for the three filters.
//
// The image is done in tiles of output columns. For each output row, the rows of the input that the vertical filter
// reaches are summed into one row of floats over the tile's input columns (decoded: sRGB to linear, alpha-weighted, or a
// normal as a vector), and the horizontal filter makes the tile's output pixels from that row. Nothing is allocated.
//
// The same bytes on every CPU: the filters' weights come from basic arithmetic and square roots only (a sine and Bessel's
// I0 by their series, in double), the sRGB tables are computed at compile time, and the sums run in a fixed order
// without fused multiply-adds (the library is compiled with -ffp-contract=off).

#include "common.hpp"
#include "half.hpp"
#include "mip.hpp"

#include <slop/mip.hpp>

namespace slop {
    namespace {
        using namespace detail;

        // ---- Filters ---------------------------------------------------------------------------------------------

        constexpr f64 pi = 3.14159265358979323846;

        // sin(pi x) for |x| up to a few: x = n + f with |f| <= 1/2, sin(pi x) = (-1)^n sin(pi f), by its Taylor series.
        // Exactly 0 at the integers.
        auto sin_pi(f64 x) -> f64 {
            const f64 n = std::floor(x + 0.5);
            const f64 y = (x - n) * pi;
            const f64 y2 = y * y;
            f64 term = y;
            f64 sum = y;
            for(int k = 1; k <= 12; ++k) {
                term *= -y2 / static_cast<f64>((2 * k) * (2 * k + 1));
                sum += term;
            }
            return std::fmod(n, 2.0) == 0.0 ? sum : -sum;
        }

        // The modified Bessel function I0, by its series: sum of ((x/2)^k / k!)^2. x is at most 4 here.
        auto bessel_i0(f64 x) -> f64 {
            const f64 half = x * 0.5;
            f64 term = 1.0;
            f64 sum = 1.0;
            for(int k = 1; k <= 30; ++k) {
                term *= half / static_cast<f64>(k);
                sum += term * term;
            }
            return sum;
        }

        constexpr f64 kaiser_width = 3.0;
        constexpr f64 kaiser_alpha = 4.0;

        auto kaiser(f64 d) -> f64 {
            const f64 a = std::fabs(d);
            if(a >= kaiser_width) { return 0.0; }
            const f64 sinc = a == 0.0 ? 1.0 : sin_pi(a) / (pi * a);
            const f64 r = a / kaiser_width;
            return sinc * bessel_i0(kaiser_alpha * std::sqrt(1.0 - (r * r))) / bessel_i0(kaiser_alpha);
        }

        // Mitchell-Netravali with B = C = 1/3.
        auto mitchell(f64 d) -> f64 {
            constexpr f64 b = 1.0 / 3.0;
            constexpr f64 c = 1.0 / 3.0;
            const f64 x = std::fabs(d);
            if(x < 1.0) { return ((((12.0 - (9.0 * b) - (6.0 * c)) * x * x * x) + ((-18.0 + (12.0 * b) + (6.0 * c)) * x * x) + (6.0 - (2.0 * b))) / 6.0); }
            if(x < 2.0) {
                return ((((-b - (6.0 * c)) * x * x * x) + (((6.0 * b) + (30.0 * c)) * x * x) + (((-12.0 * b) - (48.0 * c)) * x) + ((8.0 * b) + (24.0 * c))) / 6.0);
            }
            return 0.0;
        }

        // A level halves each side (mip_extent), so an output pixel is at most 3 input pixels wide (3 to 1): Kaiser reaches
        // 3 output pixels each way, 9 input pixels, so at most 19 taps.
        constexpr u32 max_taps = 20;

        // The input pixels one output pixel reads: first (may be outside the image; the edge mode maps it) and weights.
        struct Taps {
            i32 first = 0;
            u32 count = 0;
            std::array<f32, max_taps> w = {};
        };

        auto make_taps(MipFilter filter, u32 in, u32 out, u32 o) -> Taps {
            const f64 scale = static_cast<f64>(in) / static_cast<f64>(out);
            std::array<f64, max_taps> w = {};
            Taps taps;
            if(filter == MipFilter::Box) {
                // The share of the output pixel's footprint [o, o + 1) * scale each input pixel covers.
                const f64 lo = static_cast<f64>(o) * scale;
                const f64 hi = static_cast<f64>(o + 1) * scale;
                taps.first = static_cast<i32>(std::floor(lo));
                const auto last = static_cast<i32>(std::ceil(hi)) - 1;
                taps.count = static_cast<u32>(std::min<i32>(last - taps.first + 1, static_cast<i32>(max_taps)));
                for(u32 k = 0; k < taps.count; ++k) {
                    const f64 i = static_cast<f64>(taps.first + static_cast<i32>(k));
                    w[k] = std::max(0.0, std::min(i + 1.0, hi) - std::max(i, lo));
                }
            } else {
                // Each input pixel centre's distance from the output pixel's centre, in output pixels.
                const f64 radius = filter == MipFilter::Mitchell ? 2.0 : kaiser_width;
                const f64 centre = (static_cast<f64>(o) + 0.5) * scale;
                taps.first = static_cast<i32>(std::ceil(centre - (radius * scale) - 0.5));
                const auto last = static_cast<i32>(std::floor(centre + (radius * scale) - 0.5));
                taps.count = static_cast<u32>(std::min<i32>(last - taps.first + 1, static_cast<i32>(max_taps)));
                for(u32 k = 0; k < taps.count; ++k) {
                    const f64 d = (static_cast<f64>(taps.first + static_cast<i32>(k)) + 0.5 - centre) / scale;
                    w[k] = filter == MipFilter::Mitchell ? mitchell(d) : kaiser(d);
                }
            }
            f64 sum = 0.0;
            for(u32 k = 0; k < taps.count; ++k) { sum += w[k]; }
            for(u32 k = 0; k < taps.count; ++k) { taps.w[k] = static_cast<f32>(w[k] / sum); }
            return taps;
        }

        [[nodiscard]] auto edge_map(i64 i, u32 size, MipEdge edge) -> u32 {
            const auto n = static_cast<i64>(size);
            if(edge == MipEdge::Wrap) { return static_cast<u32>(((i % n) + n) % n); }
            return static_cast<u32>(i < 0 ? 0 : (i >= n ? n - 1 : i));
        }

        // ---- sRGB, at compile time -------------------------------------------------------------------------------

        // ln and exp by their series, for the tables only.
        constexpr auto ct_ln(f64 x) -> f64 {
            int e = 0;
            while(x >= 2.0) {
                x *= 0.5;
                ++e;
            }
            while(x < 1.0) {
                x *= 2.0;
                --e;
            }
            const f64 z = (x - 1.0) / (x + 1.0);  // ln x = 2 atanh z, z in [0, 1/3)
            const f64 z2 = z * z;
            f64 term = z;
            f64 sum = 0.0;
            for(int k = 1; k < 48; k += 2) {
                sum += term / k;
                term *= z2;
            }
            return (2.0 * sum) + (e * 0.69314718055994530942);
        }

        constexpr auto ct_exp(f64 x) -> f64 {
            constexpr f64 ln2 = 0.69314718055994530942;
            const int n = static_cast<int>(x / ln2);
            const f64 r = x - (n * ln2);
            f64 term = 1.0;
            f64 sum = 1.0;
            for(int k = 1; k < 30; ++k) {
                term *= r / k;
                sum += term;
            }
            for(int i = 0; i < n; ++i) { sum *= 2.0; }
            for(int i = 0; i > n; --i) { sum *= 0.5; }
            return sum;
        }

        constexpr auto srgb_to_linear(f64 c) -> f64 { return c <= 0.04045 ? c / 12.92 : ct_exp(2.4 * ct_ln((c + 0.055) / 1.055)); }

        constexpr usize srgb_buckets = 4096;

        struct ByteTables {
            std::array<f32, 256> unorm;        // v / 255
            std::array<f32, 256> snorm;        // the byte as int8, max(v, -127) / 127
            std::array<f32, 256> srgb;         // sRGB code to linear
            std::array<f32, 255> srgb_cutoff;  // the linear value of the sRGB code k + 1/2: above it, code k + 1
            // The sRGB code of the linear value b / 4096. sRGB rises at most 12.92 * 255 codes per unit (near 0), so 0.8
            // per 1/4096: a value in [b, b + 1) / 4096 is this code or the next one.
            std::array<u8, srgb_buckets> srgb_bucket;
        };

        constexpr auto make_byte_tables() -> ByteTables {
            ByteTables t{};
            for(usize v = 0; v < 256; ++v) {
                const auto value = static_cast<f64>(v);
                t.unorm[v] = static_cast<f32>(value / 255.0);
                const f64 s = v < 128 ? value : value - 256.0;
                t.snorm[v] = static_cast<f32>((s < -127.0 ? -127.0 : s) / 127.0);
                t.srgb[v] = static_cast<f32>(srgb_to_linear(value / 255.0));
            }
            for(usize k = 0; k < 255; ++k) { t.srgb_cutoff[k] = static_cast<f32>(srgb_to_linear((static_cast<f64>(k) + 0.5) / 255.0)); }
            usize code = 0;
            for(usize b = 0; b < srgb_buckets; ++b) {
                const auto start = static_cast<f32>(static_cast<f64>(b) / static_cast<f64>(srgb_buckets));
                while(code < 255 && t.srgb_cutoff[code] <= start) { ++code; }
                t.srgb_bucket[b] = static_cast<u8>(code);
            }
            return t;
        }

        constexpr ByteTables tables = make_byte_tables();

        // v clamped to [lo, 1]; NaN becomes 0.
        [[nodiscard]] auto clamp_unit(f32 v, f32 lo) -> f32 {
            if(v > 1.0f) { return 1.0f; }
            if(v < lo) { return lo; }
            return std::isnan(v) ? 0.0f : v;
        }

        // The nearest sRGB code to a linear value (ties up): the number of srgb_cutoff entries at most v.
        [[nodiscard]] auto linear_to_srgb8(f32 v) -> u8 {
            v = clamp_unit(v, 0.0f);
            const f32 x = v * static_cast<f32>(srgb_buckets);  // exact: a power of two
            const usize b = std::min(static_cast<usize>(x), srgb_buckets - 1);
            const u8 code = tables.srgb_bucket[b];
            return code < 255 && tables.srgb_cutoff[code] <= v ? static_cast<u8>(code + 1) : code;
        }

        // ---- Pixels ----------------------------------------------------------------------------------------------

        struct Config {
            MipFilter filter = MipFilter::Kaiser;
            MipEdge edge = MipEdge::Clamp;
            bool srgb = false;  // only set for RGBA8_UNORM without normal_map
            bool premultiply = false;
            bool normal = false;
        };

        [[nodiscard]] auto pitch_of(u32 width, usize row_pitch, PixelType type) -> usize {
            const usize row = static_cast<usize>(width) * pixel_bytes(type);
            if(row_pitch == 0) { return row; }
            return row_pitch >= row ? row_pitch : 0;
        }

        // Which NaN an addition of two NaNs keeps (their signs, payloads) depends on the order of its operands, which the
        // compiler may swap: every NaN is written as the one quiet NaN, so that the bytes do not depend on the build.
        [[nodiscard]] auto canonical(f32 v) -> f32 { return std::isnan(v) ? std::bit_cast<f32>(0x7FC00000u) : v; }
        [[nodiscard]] auto half_of(f32 v) -> u16 { return std::isnan(v) ? u16{0x7E00} : float_to_half(v); }

        [[nodiscard]] auto store_unorm8(f32 v) -> u8 { return static_cast<u8>(std::floor((clamp_unit(v, 0.0f) * 255.0f) + 0.5f)); }
        [[nodiscard]] auto store_snorm8(f32 v) -> u8 { return static_cast<u8>(static_cast<i8>(std::floor((clamp_unit(v, -1.0f) * 127.0f) + 0.5f))); }

        // The pixel as the filter sums it: linear colour, weighted by alpha, or a normal as a vector.
        template<PixelType T>
        SLOP_INLINE void load(const u8* p, const Config& cfg, f32* v) {
            if constexpr(T == PixelType::RGBA8_UNORM) {
                for(u32 c = 0; c < 3; ++c) { v[c] = cfg.srgb ? tables.srgb[p[c]] : tables.unorm[p[c]]; }
                v[3] = tables.unorm[p[3]];
                if(cfg.normal) {
                    for(u32 c = 0; c < 3; ++c) { v[c] = (v[c] * 2.0f) - 1.0f; }
                }
            } else if constexpr(T == PixelType::RGBA8_SNORM) {
                for(u32 c = 0; c < 4; ++c) { v[c] = tables.snorm[p[c]]; }
            } else if constexpr(T == PixelType::RGBA16_FLOAT) {
                for(u32 c = 0; c < 4; ++c) {
                    u16 h = 0;
                    std::memcpy(&h, p + (c * 2), 2);
                    v[c] = half_to_float(h);
                }
            } else {
                std::memcpy(v, p, 16);
            }
            if(cfg.premultiply) {
                for(u32 c = 0; c < 3; ++c) { v[c] *= v[3]; }
            }
        }

        template<PixelType T>
        SLOP_INLINE void store(u8* p, const Config& cfg, f32* v) {
            if(cfg.premultiply) {
                const f32 a = v[3];
                for(u32 c = 0; c < 3; ++c) { v[c] = a > 0.0f ? v[c] / a : 0.0f; }
            }
            if(cfg.normal) {
                const f32 length = std::sqrt((v[0] * v[0]) + (v[1] * v[1]) + (v[2] * v[2]));
                if(length > 0.0f) {
                    for(u32 c = 0; c < 3; ++c) { v[c] /= length; }
                } else {
                    v[0] = 0.0f;
                    v[1] = 0.0f;
                    v[2] = 1.0f;
                }
                if constexpr(T == PixelType::RGBA8_UNORM) {
                    for(u32 c = 0; c < 3; ++c) { v[c] = (v[c] + 1.0f) * 0.5f; }
                }
            }
            if constexpr(T == PixelType::RGBA8_UNORM) {
                for(u32 c = 0; c < 3; ++c) { p[c] = cfg.srgb ? linear_to_srgb8(v[c]) : store_unorm8(v[c]); }
                p[3] = store_unorm8(v[3]);
            } else if constexpr(T == PixelType::RGBA8_SNORM) {
                for(u32 c = 0; c < 4; ++c) { p[c] = store_snorm8(v[c]); }
            } else if constexpr(T == PixelType::RGBA16_FLOAT) {
                for(u32 c = 0; c < 4; ++c) {
                    const u16 h = half_of(v[c]);
                    std::memcpy(p + (c * 2), &h, 2);
                }
            } else {
                for(u32 c = 0; c < 4; ++c) { v[c] = canonical(v[c]); }
                std::memcpy(p, v, 16);
            }
        }

        // ---- The resampler ---------------------------------------------------------------------------------------
        //
        // The image goes in tiles of output columns. Each input row a tile needs is decoded once into a ring of rows
        // (load: linear light, alpha-weighted, a normal as a vector), in the half-planes of src/mip.hpp: per channel, the
        // even input columns and the odd ones. For each output row the vertical pass sums its taps' rows (a kernel), and
        // the horizontal pass makes the tile's output pixels: a kernel when the input is exactly twice the output wide
        // (every output pixel then has the same weights), otherwise per pixel here. Each value is 0, then + weight *
        // value for each tap in order, wherever it is computed.

        constexpr u32 tile = 128;                                 // output columns per tile
        constexpr u32 span_capacity = (tile * 3) + max_taps + 8;  // the input columns a tile reads, at a ratio of up to 3
        constexpr u32 half_capacity = span_capacity / 2;          // the stride of the half-planes
        constexpr u32 ring_rows = max_taps;                       // a vertical window has at most max_taps rows

        // The planes of one row (or of the sums): mip::planes half-planes of half_capacity floats.
        using RowPlanes = std::array<f32, mip::planes * half_capacity>;

        [[nodiscard]] SLOP_INLINE auto plane_at(f32* planes, u32 j, u32 c) -> f32& { return planes[(((c * 2) + (j & 1u)) * half_capacity) + (j >> 1)]; }

        // The two passes on the kernels of the CPU's widest instruction set, or the scalar functions without SSE4.2.
        struct Passes {
            bool simd = kernels_available();
            Isa isa = best_isa();

            void vertical(const f32* const* rows, const f32* weights, u32 count, f32* out, u32 n_even, u32 n_odd) const {
                if(simd) {
                    mip::vertical_with(isa, rows, weights, count, out, half_capacity, n_even, n_odd);
                } else {
                    mip::vertical_scalar(rows, weights, count, out, half_capacity, n_even, n_odd);
                }
            }

            void horizontal2(const f32* in, const f32* weights, u32 count, f32* out, u32 width) const {
                if(simd) {
                    mip::horizontal2_with(isa, in, half_capacity, weights, count, out, tile, width);
                } else {
                    mip::horizontal2_scalar(in, half_capacity, weights, count, out, tile, width);
                }
            }
        };

        template<PixelType T>
        void resample(const u8* src, usize src_pitch, u32 iw, u32 ih, u8* dst, usize dst_pitch, u32 ow, u32 oh, const Config& cfg) {
            constexpr u32 bpp = pixel_bytes(T);
            const Passes passes;
            const bool uniform = iw == 2 * ow;  // every output column has the same taps
            std::array<Taps, tile> columns;             // the horizontal taps of the tile's output columns
            std::array<u32, span_capacity> source_x;    // each input column the tile reads, after the edge mode
            std::array<RowPlanes, ring_rows> ring;      // decoded rows: input row v in slot v mod ring_rows
            std::array<i64, ring_rows> ring_row;        // which row each slot holds
            RowPlanes summed;                           // the vertical pass's sums
            std::array<f32, 4 * tile> filtered;         // the horizontal kernel's output, per channel
            std::array<const f32*, max_taps> rows_of;   // the slots of an output row's taps
            for(u32 x0 = 0; x0 < ow; x0 += tile) {
                const u32 width = std::min(tile, ow - x0);
                i32 end = 0;
                for(u32 t = 0; t < width; ++t) {
                    columns[t] = make_taps(cfg.filter, iw, ow, x0 + t);
                    end = std::max(end, columns[t].first + static_cast<i32>(columns[t].count));
                }
                const i32 base = columns[0].first;
                const u32 span = std::min(static_cast<u32>(end - base), span_capacity);
                for(u32 j = 0; j < span; ++j) { source_x[j] = edge_map(static_cast<i64>(base) + j, iw, cfg.edge); }
                ring_row.fill(std::numeric_limits<i64>::min());

                for(u32 oy = 0; oy < oh; ++oy) {
                    const Taps rows = make_taps(cfg.filter, ih, oh, oy);
                    for(u32 k = 0; k < rows.count; ++k) {
                        const i64 v = static_cast<i64>(rows.first) + k;
                        const auto slot = static_cast<u32>(((v % ring_rows) + ring_rows) % ring_rows);
                        if(ring_row[slot] != v) {
                            const u8* row = src + (edge_map(v, ih, cfg.edge) * src_pitch);
                            f32* planes = ring[slot].data();
                            for(u32 j = 0; j < span; ++j) {
                                std::array<f32, 4> px;
                                load<T>(row + (static_cast<usize>(source_x[j]) * bpp), cfg, px.data());
                                for(u32 c = 0; c < 4; ++c) { plane_at(planes, j, c) = px[c]; }
                            }
                            ring_row[slot] = v;
                        }
                        rows_of[k] = ring[slot].data();
                    }
                    passes.vertical(rows_of.data(), rows.w.data(), rows.count, summed.data(), (span + 1) / 2, span / 2);

                    u8* out_row = dst + (oy * dst_pitch);
                    if(uniform) {
                        // Every column's taps start at 2 t (base is column 0's first), with column 0's weights.
                        passes.horizontal2(summed.data(), columns[0].w.data(), columns[0].count, filtered.data(), width);
                        for(u32 t = 0; t < width; ++t) {
                            std::array<f32, 4> v = {filtered[t], filtered[tile + t], filtered[(2 * tile) + t], filtered[(3 * tile) + t]};
                            store<T>(out_row + (static_cast<usize>(x0 + t) * bpp), cfg, v.data());
                        }
                        continue;
                    }
                    for(u32 t = 0; t < width; ++t) {
                        const Taps& taps = columns[t];
                        const u32 offset = static_cast<u32>(taps.first - base);
                        std::array<f32, 4> v = {0.0f, 0.0f, 0.0f, 0.0f};
                        for(u32 k = 0; k < taps.count && offset + k < span; ++k) {
                            for(u32 c = 0; c < 4; ++c) { v[c] = v[c] + (taps.w[k] * plane_at(summed.data(), offset + k, c)); }
                        }
                        store<T>(out_row + (static_cast<usize>(x0 + t) * bpp), cfg, v.data());
                    }
                }
            }
        }

        // ---- Alpha coverage --------------------------------------------------------------------------------------

        template<PixelType T>
        [[nodiscard]] auto alpha_of(const u8* p) -> f32 {
            if constexpr(T == PixelType::RGBA8_UNORM) {
                return tables.unorm[p[3]];
            } else if constexpr(T == PixelType::RGBA8_SNORM) {
                return tables.snorm[p[3]];
            } else if constexpr(T == PixelType::RGBA16_FLOAT) {
                u16 h = 0;
                std::memcpy(&h, p + 6, 2);
                return half_to_float(h);
            } else {
                f32 a = 0.0f;
                std::memcpy(&a, p + 12, 4);
                return a;
            }
        }

        template<PixelType T>
        void set_alpha(u8* p, f32 a) {
            if constexpr(T == PixelType::RGBA8_UNORM) {
                p[3] = store_unorm8(a);
            } else if constexpr(T == PixelType::RGBA8_SNORM) {
                p[3] = store_snorm8(a);
            } else if constexpr(T == PixelType::RGBA16_FLOAT) {
                const u16 h = half_of(a);
                std::memcpy(p + 6, &h, 2);
            } else {
                const f32 v = canonical(a);
                std::memcpy(p + 12, &v, 4);
            }
        }

        // The pixels whose alpha is at least threshold.
        template<PixelType T>
        [[nodiscard]] auto count_at_least(const u8* pixels, usize pitch, u32 width, u32 height, f32 threshold) -> u64 {
            u64 count = 0;
            for(u32 y = 0; y < height; ++y) {
                const u8* row = pixels + (y * pitch);
                for(u32 x = 0; x < width; ++x) { count += alpha_of<T>(row + (static_cast<usize>(x) * pixel_bytes(T))) >= threshold ? 1u : 0u; }
            }
            return count;
        }

        // The least alpha the type stores that is at least cutoff, and the greatest below that one.
        template<PixelType T>
        void cutoff_neighbours(f32 cutoff, f32& at, f32& below) {
            if constexpr(T == PixelType::RGBA8_UNORM || T == PixelType::RGBA8_SNORM) {
                const auto& table = T == PixelType::RGBA8_UNORM ? tables.unorm : tables.snorm;
                at = 2.0f;
                below = -2.0f;
                for(const f32 v : table) {
                    if(v >= cutoff) {
                        at = std::min(at, v);
                    } else {
                        below = std::max(below, v);
                    }
                }
            } else if constexpr(T == PixelType::RGBA16_FLOAT) {
                u16 h = float_to_half(cutoff);  // cutoff is in (0, 1]: h is positive and finite
                if(half_to_float(h) < cutoff) { ++h; }
                at = half_to_float(h);
                below = half_to_float(static_cast<u16>(h - 1));
            } else {
                at = cutoff;
                below = std::nextafter(cutoff, -2.0f);
            }
        }

        // Scales the alpha of out so that round(coverage * pixels) of them reach cutoff, or as near as ties allow (Castaño,
        // "Computing alpha mipmaps"): the k-th largest alpha t is found by bisection, and alpha becomes alpha * cutoff / t.
        // A pixel keeps its side of the cutoff after rounding to the type.
        template<PixelType T>
        void keep_coverage(u8* pixels, usize pitch, u32 width, u32 height, f32 cutoff, f32 coverage) {
            const u64 total = static_cast<u64>(width) * height;
            const auto wanted = static_cast<u64>(std::floor((static_cast<f64>(clamp_to(coverage, 0.0f, 1.0f)) * static_cast<f64>(total)) + 0.5));
            f32 at = 0.0f;
            f32 below = 0.0f;
            cutoff_neighbours<T>(cutoff, at, below);
            if(wanted == 0 || count_at_least<T>(pixels, pitch, width, height, at) == wanted) { return; }

            f32 hi = 0.0f;
            for(u32 y = 0; y < height; ++y) {
                for(u32 x = 0; x < width; ++x) { hi = std::max(hi, alpha_of<T>(pixels + (y * pitch) + (static_cast<usize>(x) * pixel_bytes(T)))); }
            }
            f32 lo = 0.0f;
            if(count_at_least<T>(pixels, pitch, width, height, hi) >= wanted) {
                lo = hi;
            } else {
                for(int i = 0; i < 24; ++i) {
                    const f32 mid = (lo + hi) * 0.5f;
                    if(count_at_least<T>(pixels, pitch, width, height, mid) >= wanted) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                // Pixels of the same alpha pass or fail together: of the counts just above and below wanted, the nearer.
                const u64 above = count_at_least<T>(pixels, pitch, width, height, lo);
                const u64 below_count = count_at_least<T>(pixels, pitch, width, height, hi);
                if(wanted - below_count < above - wanted) { lo = hi; }
            }
            if(!(lo > 0.0f)) { return; }  // fewer pixels than wanted have any alpha
            const f32 scale = at / lo;
            for(u32 y = 0; y < height; ++y) {
                u8* row = pixels + (y * pitch);
                for(u32 x = 0; x < width; ++x) {
                    u8* p = row + (static_cast<usize>(x) * pixel_bytes(T));
                    const f32 a = alpha_of<T>(p);
                    const f32 scaled = std::min(a * scale, 1.0f);
                    set_alpha<T>(p, a >= lo ? std::max(scaled, at) : std::min(scaled, below));
                }
            }
        }

        template<PixelType T>
        [[nodiscard]] auto coverage_of(const ImageView& image, usize pitch, f32 cutoff) -> f32 {
            const u64 count = count_at_least<T>(static_cast<const u8*>(image.pixels), pitch, image.width, image.height, cutoff);
            return static_cast<f32>(static_cast<f64>(count) / (static_cast<f64>(image.width) * image.height));
        }

        template<PixelType T>
        void downsample_typed(const ImageView& image, usize in_pitch, const MutableImageView& out, usize out_pitch, const MipOptions& options) {
            Config cfg;
            cfg.filter = static_cast<u8>(options.filter) > static_cast<u8>(MipFilter::Mitchell) ? MipFilter::Kaiser : options.filter;
            cfg.edge = options.edge == MipEdge::Wrap ? MipEdge::Wrap : MipEdge::Clamp;
            cfg.normal = options.normal_map;
            cfg.srgb = T == PixelType::RGBA8_UNORM && options.srgb && !options.normal_map;
            cfg.premultiply = options.premultiply_alpha;

            const f32 cutoff = options.alpha_cutoff;
            const bool cover = cutoff > 0.0f && cutoff <= 1.0f;
            const f32 coverage = !cover ? 0.0f : (options.coverage >= 0.0f ? options.coverage : coverage_of<T>(image, in_pitch, cutoff));

            auto* dst = static_cast<u8*>(out.pixels);
            resample<T>(static_cast<const u8*>(image.pixels), in_pitch, image.width, image.height, dst, out_pitch, out.width, out.height, cfg);
            if(cover) { keep_coverage<T>(dst, out_pitch, out.width, out.height, cutoff, coverage); }
        }

        [[nodiscard]] auto valid_type(PixelType type) -> bool { return static_cast<u32>(type) <= static_cast<u32>(PixelType::RGBA32_FLOAT); }
    }

    auto alpha_coverage(const ImageView& image, f32 cutoff) noexcept -> f32 {
        if(!valid_type(image.type)) { return 0.0f; }
        const usize pitch = pitch_of(image.width, image.row_pitch, image.type);
        if(image.pixels == nullptr || image.width == 0 || image.height == 0 || pitch == 0) { return 0.0f; }
        switch(image.type) {
        case PixelType::RGBA8_UNORM: return coverage_of<PixelType::RGBA8_UNORM>(image, pitch, cutoff);
        case PixelType::RGBA8_SNORM: return coverage_of<PixelType::RGBA8_SNORM>(image, pitch, cutoff);
        case PixelType::RGBA16_FLOAT: return coverage_of<PixelType::RGBA16_FLOAT>(image, pitch, cutoff);
        case PixelType::RGBA32_FLOAT: return coverage_of<PixelType::RGBA32_FLOAT>(image, pitch, cutoff);
        }
        return 0.0f;
    }

    auto downsample(const ImageView& image, const MutableImageView& out, const MipOptions& options) noexcept -> Status {
        if(!valid_type(image.type)) { return Status::UnsupportedPixelType; }
        const usize in_pitch = pitch_of(image.width, image.row_pitch, image.type);
        if(image.pixels == nullptr || image.width == 0 || image.height == 0 || in_pitch == 0) { return Status::InvalidImage; }
        if(out.type != image.type || out.pixels == nullptr || out.width != mip_extent(image.width, 1) || out.height != mip_extent(image.height, 1)) {
            return Status::InvalidImage;
        }
        const usize out_pitch = pitch_of(out.width, out.row_pitch, out.type);
        if(out_pitch == 0) { return Status::InvalidImage; }
        if(options.srgb && image.type != PixelType::RGBA8_UNORM) { return Status::UnsupportedPixelType; }

        switch(image.type) {
        case PixelType::RGBA8_UNORM: downsample_typed<PixelType::RGBA8_UNORM>(image, in_pitch, out, out_pitch, options); break;
        case PixelType::RGBA8_SNORM: downsample_typed<PixelType::RGBA8_SNORM>(image, in_pitch, out, out_pitch, options); break;
        case PixelType::RGBA16_FLOAT: downsample_typed<PixelType::RGBA16_FLOAT>(image, in_pitch, out, out_pitch, options); break;
        case PixelType::RGBA32_FLOAT: downsample_typed<PixelType::RGBA32_FLOAT>(image, in_pitch, out, out_pitch, options); break;
        }
        return Status::Ok;
    }
}

namespace slop::detail::mip {
    void vertical_scalar(const f32* const* rows, const f32* weights, u32 count, f32* out, u32 stride, u32 n_even, u32 n_odd) {
        for(u32 p = 0; p < planes; ++p) {
            const u32 n = (p & 1u) != 0 ? n_odd : n_even;
            const u32 offset = p * stride;
            for(u32 i = 0; i < n; ++i) {
                f32 a = 0.0f;
                for(u32 k = 0; k < count; ++k) { a = a + (weights[k] * rows[k][offset + i]); }
                out[offset + i] = a;
            }
        }
    }

    void horizontal2_scalar(const f32* in, u32 stride, const f32* weights, u32 count, f32* out, u32 out_stride, u32 width) {
        for(u32 c = 0; c < 4; ++c) {
            const f32* even = in + (2 * c * stride);
            const f32* odd = even + stride;
            for(u32 t = 0; t < width; ++t) {
                f32 a = 0.0f;
                for(u32 k = 0; k < count; ++k) { a = a + (weights[k] * ((k & 1u) != 0 ? odd : even)[(k >> 1) + t]); }
                out[(c * out_stride) + t] = a;
            }
        }
    }

    // The kernel for isa: those this build has (CMakeLists.txt), AvxVnni on AVX2's and Avx512Vnni on AVX-512's.
#if SLOP_KERNEL_SSE42
    #define SLOP_MIP_SSE42(name, ...) \
        if(isa == Isa::Sse42) { return mip_##name##_sse42(__VA_ARGS__); }
#else
    #define SLOP_MIP_SSE42(name, ...)
#endif
#if SLOP_KERNEL_AVX2
    #define SLOP_MIP_AVX2(name, ...) \
        if(isa == Isa::Avx2 || isa == Isa::AvxVnni) { return mip_##name##_avx2(__VA_ARGS__); }
#else
    #define SLOP_MIP_AVX2(name, ...)
#endif
#if SLOP_KERNEL_AVX512
    #define SLOP_MIP_AVX512(name, ...) \
        if(isa == Isa::Avx512 || isa == Isa::Avx512Vnni) { return mip_##name##_avx512(__VA_ARGS__); }
#else
    #define SLOP_MIP_AVX512(name, ...)
#endif
#if SLOP_KERNEL_DEFAULT
    #define SLOP_MIP_DEFAULT(name, ...) \
        if(isa == Isa::Default) { return mip_##name##_default(__VA_ARGS__); }
#else
    #define SLOP_MIP_DEFAULT(name, ...)
#endif
#define SLOP_MIP_DISPATCH(name, ...)    \
    SLOP_MIP_SSE42(name, __VA_ARGS__)   \
    SLOP_MIP_AVX2(name, __VA_ARGS__)    \
    SLOP_MIP_AVX512(name, __VA_ARGS__)  \
    SLOP_MIP_DEFAULT(name, __VA_ARGS__) \
    static_cast<void>(isa);             \
    name##_scalar(__VA_ARGS__);

    void vertical_with(Isa isa, const f32* const* rows, const f32* weights, u32 count, f32* out, u32 stride, u32 n_even, u32 n_odd) {
        SLOP_MIP_DISPATCH(vertical, rows, weights, count, out, stride, n_even, n_odd)
    }

    void horizontal2_with(Isa isa, const f32* in, u32 stride, const f32* weights, u32 count, f32* out, u32 out_stride, u32 width) {
        SLOP_MIP_DISPATCH(horizontal2, in, stride, weights, count, out, out_stride, width)
    }
}
