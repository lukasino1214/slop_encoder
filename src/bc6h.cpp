#include "bc6h.hpp"
#include "bc6h_tables.hpp"
#include "bc6h_tuning.hpp"

#include <utility>

// The BC6H encoder (see bc6h.hpp for the tiers): the scalar encoder, a block at a time, and the dispatch to the SIMD
// kernels (src/bc6h_kernel.hpp), which give the same bytes.
//
// A candidate is a mode, a shape (two-region modes) and the endpoint fields at the mode's precision, absolute (the
// writer turns them into deltas in the transformed modes). evaluate() is the single judge: it builds the palette of each
// region exactly as the decoder does, puts every pixel on its nearest entry (ties to the lower index), sums the squared
// differences weighted per channel, and fixes the anchors (an anchor index with its top bit set swaps the region's
// endpoints and complements its indices: the weights are symmetric, so the decoded values stay the same). A candidate
// replaces the best only when its error is strictly lower, and each tier runs the stages of every tier below it first,
// so a block's error never rises from one tier to the next.
//
// The decoded values and their differences are exact integers; the weighted squares are summed in f32 in a fixed order
// with no fused multiply-add (the library is built with -ffp-contract=off), so the bytes do not depend on the compiler's
// vectoriser or the instruction set. The fitting (principal axes, least squares, shape ranking) is f32 as well.

#if defined(__clang__)
    #define SLOP_UNROLL _Pragma("clang loop unroll(full)")
#else
    #define SLOP_UNROLL
#endif

namespace slop::detail {
    namespace {
        using bc6h::Fields;
        using bc6h::Mode;
        using bc6h::modes;

        // The tuning (shared with the kernels).
        using namespace bc6h::tuning;

        constexpr f32 no_error = std::numeric_limits<f32>::infinity();
        constexpr i32 max_half = 0x7BFF;  // the largest finite half, as bits (and as a magnitude)

        using Lanes = std::array<f32, 16>;  // a value per pixel (or per field)

        // ---- Decoder model (bcdec / D3D) ---------------------------------------------------------------------------

        // Endpoint field -> 16-bit intermediate.
        [[nodiscard]] constexpr auto unquantize(i32 q, u32 bits, bool is_signed) -> i32 {
            if(!is_signed) {
                if(bits >= 15) { return q; }
                if(q == 0) { return 0; }
                if(q == (1 << bits) - 1) { return 0xFFFF; }
                return ((q << 16) + 0x8000) >> bits;
            }
            if(bits >= 16) { return q; }
            const i32 m = q < 0 ? -q : q;
            i32 u = 0;
            if(m == 0) {
                u = 0;
            } else if(m >= (1 << (bits - 1)) - 1) {
                u = 0x7FFF;
            } else {
                u = ((m << 15) + 0x4000) >> (bits - 1);
            }
            return q < 0 ? -u : u;
        }

        // Interpolated intermediate -> half bits as the encoder's integer (negative for negative SF16 values).
        [[nodiscard]] constexpr auto finish(i32 v, bool is_signed) -> i32 {
            if(!is_signed) { return (v * 31) >> 6; }
            return v < 0 ? -(((-v) * 31) >> 5) : (v * 31) >> 5;
        }

        [[nodiscard]] constexpr auto interpolate(i32 a, i32 b, i32 weight) -> i32 { return (a * (64 - weight) + b * weight + 32) >> 6; }

        [[nodiscard]] constexpr auto decoded_endpoint(i32 q, u32 bits, bool is_signed) -> i32 { return finish(unquantize(q, bits, is_signed), is_signed); }

        struct FieldRange {
            i32 lo = 0;
            i32 hi = 0;
        };

        // The fields an endpoint may take: SF16 leaves out -2^(bits-1), which decodes like its neighbour (and to -inf
        // with 16 bits).
        [[nodiscard]] constexpr auto field_range(u32 bits, bool is_signed) -> FieldRange {
            if(is_signed) { return {.lo = -((1 << (bits - 1)) - 1), .hi = (1 << (bits - 1)) - 1}; }
            return {.lo = 0, .hi = (1 << bits) - 1};
        }

        // The field whose decoded endpoint is nearest to the target (a value in the encoder's domain); ties go to the
        // smaller magnitude. Decoded endpoints sit about (q + 1/2) or q steps from 0, so the search starts there.
        [[nodiscard]] auto nearest_field(f32 target, u32 bits, bool is_signed) -> i32 {
            const bool negative = is_signed && target < 0.0f;
            const f32 m = std::min(negative ? -target : std::max(target, 0.0f), static_cast<f32>(max_half));
            const i32 top = field_range(bits, is_signed).hi;
            const f32 step = static_cast<f32>(1 << (16 - bits)) * (is_signed ? 31.0f / 32.0f : 31.0f / 64.0f);
            const auto estimate = static_cast<i32>(m / step);
            i32 best = 0;
            f32 best_error = no_error;
            for(i32 q = std::max(0, estimate - 1); q <= std::min(top, estimate + 2); ++q) {
                const f32 error = std::abs(static_cast<f32>(decoded_endpoint(q, bits, is_signed)) - m);
                if(error < best_error) {
                    best_error = error;
                    best = q;
                }
            }
            return negative ? -best : best;
        }

        // nearest_field for 16 targets at once, branch-free (the same candidates, the same ties).
        using FieldLanes = std::array<i32, 16>;
        SLOP_INLINE void nearest_fields(const Lanes& target, u32 bits, bool is_signed, FieldLanes& out) {
            const i32 top = field_range(bits, is_signed).hi;
            const f32 step = static_cast<f32>(1 << (16 - bits)) * (is_signed ? 31.0f / 32.0f : 31.0f / 64.0f);
            // The decoder's unquantize + finish of a non-negative field q in [1, top - 1] is ((q << s) + h) >> r, then
            // times 31 >> f; q = 0 gives 0 and q = top the format's largest value.
            const bool raw = is_signed ? bits >= 16 : bits >= 15;
            const u32 shift = raw ? 0 : (is_signed ? 15 : 16);
            const i32 half = raw ? 0 : (is_signed ? 0x4000 : 0x8000);
            const u32 down = raw ? 0 : (is_signed ? bits - 1 : bits);
            const i32 high = raw ? top : (is_signed ? 0x7FFF : 0xFFFF);
            const u32 finish_shift = is_signed ? 5 : 6;
            const f32 most = static_cast<f32>(max_half);
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) {
                const bool negative = is_signed && target[i] < 0.0f;
                const f32 m = std::min(negative ? -target[i] : std::max(target[i], 0.0f), most);
                const auto estimate = static_cast<i32>(m / step);
                i32 best = 0;
                f32 best_error = no_error;
                SLOP_UNROLL
                for(i32 d = -1; d <= 2; ++d) {
                    const i32 q = std::min(std::max(estimate + d, 0), top);
                    const i32 u = q == 0 ? 0 : (q == top ? high : ((q << shift) + half) >> down);
                    const f32 error = std::abs(static_cast<f32>((u * 31) >> finish_shift) - m);
                    const bool better = error < best_error;
                    best_error = better ? error : best_error;
                    best = better ? q : best;
                }
                out[i] = negative ? -best : best;
            }
        }

        // Whether the other endpoints of a transformed mode lie within the deltas' reach of the base endpoint w.
        [[nodiscard]] auto fits(const Mode& m, const Fields& q) -> bool {
            if(!m.transformed) { return true; }
            const u32 ends = 2u * m.regions;
            for(u32 e = 1; e < ends; ++e) {
                for(u32 c = 0; c < 3; ++c) {
                    const i32 limit = 1 << (m.delta_bits[c] - 1);
                    const i32 d = q[e][c] - q[0][c];
                    if(d < -limit || d >= limit) { return false; }
                }
            }
            return true;
        }

        [[nodiscard]] constexpr auto region_mask(u32 regions, u32 shape) -> u32 { return regions == 2 ? bc6h::shapes[shape] : 0u; }

        // ---- Blocks and candidates ---------------------------------------------------------------------------------

        struct Block {
            alignas(64) std::array<Lanes, 3> x = {};  // channel-major values: half bits, signed for SF16
            std::array<f32, 3> w = {1, 1, 1};        // error weight per channel
            std::array<f32, 3> root_w = {1, 1, 1};   // their square roots, for the principal axes
            bool is_signed = false;
            bool weighted = false;  // some channel weight is not 1
            [[nodiscard]] auto lowest() const -> f32 { return is_signed ? -static_cast<f32>(max_half) : 0.0f; }
        };

        struct Candidate {
            u8 mode = 0;   // index into bc6h::modes (mode number - 1)
            u8 shape = 0;  // two-region modes
            Fields q = {};
        };

        struct Scored {
            Candidate c;
            f32 error = no_error;
            std::array<u8, 16> index = {};
        };

        // Half bits -> the encoder's integer: the bits for UF16, the sign-magnitude value as a signed integer for SF16.
        [[nodiscard]] auto to_int(u16 h, bool is_signed) -> i32 {
            if(is_signed && (h & 0x8000u) != 0) { return -static_cast<i32>(h & 0x7FFFu); }
            return static_cast<i32>(h);
        }

        [[nodiscard]] auto load(const u16* halves48, const Bc6hParams& params) -> Block {
            Block b;
            b.is_signed = params.is_signed;
            b.weighted = params.weights[0] != 1.0f || params.weights[1] != 1.0f || params.weights[2] != 1.0f;
            for(u32 c = 0; c < 3; ++c) {
                b.w[c] = params.weights[c];
                b.root_w[c] = std::sqrt(params.weights[c]);
                for(u32 i = 0; i < 16; ++i) { b.x[c][i] = static_cast<f32>(to_int(halves48[i * 3 + c], params.is_signed)); }
            }
            return b;
        }

        // Sums of 16 lanes in a fixed pairwise order (which the compiler keeps as vector operations).
        [[nodiscard]] SLOP_INLINE auto sum16(const Lanes& v) -> f32 {
            alignas(32) std::array<f32, 8> a;
            SLOP_VECTOR
            for(u32 i = 0; i < 8; ++i) { a[i] = v[i] + v[i + 8]; }
            alignas(16) std::array<f32, 4> h;
            for(u32 i = 0; i < 4; ++i) { h[i] = a[i] + a[i + 4]; }
            return (h[0] + h[2]) + (h[1] + h[3]);
        }

        [[nodiscard]] SLOP_INLINE auto min16(const Lanes& v) -> f32 {
            alignas(32) std::array<f32, 8> a;
            for(u32 i = 0; i < 8; ++i) { a[i] = std::min(v[i], v[i + 8]); }
            alignas(16) std::array<f32, 4> h;
            for(u32 i = 0; i < 4; ++i) { h[i] = std::min(a[i], a[i + 4]); }
            return std::min(std::min(h[0], h[2]), std::min(h[1], h[3]));
        }

        [[nodiscard]] SLOP_INLINE auto max16(const Lanes& v) -> f32 {
            alignas(32) std::array<f32, 8> a;
            for(u32 i = 0; i < 8; ++i) { a[i] = std::max(v[i], v[i + 8]); }
            alignas(16) std::array<f32, 4> h;
            for(u32 i = 0; i < 4; ++i) { h[i] = std::max(a[i], a[i + 4]); }
            return std::max(std::max(h[0], h[2]), std::max(h[1], h[3]));
        }

        // A region's pixels as 1/0 lanes.
        [[nodiscard]] SLOP_INLINE auto lanes_of(u32 members) -> Lanes {
            alignas(64) Lanes m;
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) { m[i] = ((members >> i) & 1u) != 0 ? 1.0f : 0.0f; }
            return m;
        }

        // The decoded palettes of a candidate, per channel (exact integers as f32): one region's entry k in lane k; with
        // two regions, region r's entry k in lane 8r + k.
        using Palettes = std::array<Lanes, 3>;

        // The weight of each palette lane: weights4, or weights3 twice.
        constexpr std::array<std::array<i32, 16>, 2> lane_weights = [] {
            std::array<std::array<i32, 16>, 2> w{};
            for(u32 k = 0; k < 16; ++k) {
                w[0][k] = weights4[k];
                w[1][k] = weights3[k & 7u];
            }
            return w;
        }();

        [[nodiscard]] auto palettes_of(const Candidate& c, bool is_signed) -> Palettes {
            const Mode& m = modes[c.mode];
            const bool two = m.regions == 2;
            const u32 bits = m.base_bits;
            // unquantize(), branch-free: q = 0 and the largest field are special, and so are raw fields.
            const i32 top = field_range(bits, is_signed).hi;
            const bool raw = is_signed ? bits >= 16 : bits >= 15;
            const u32 shift = raw ? 0 : (is_signed ? 15 : 16);
            const i32 half = raw ? 0 : (is_signed ? 0x4000 : 0x8000);
            const u32 down = raw ? 0 : (is_signed ? bits - 1 : bits);
            const i32 high = raw ? top : (is_signed ? 0x7FFF : 0xFFFF);
            const auto unq = [&](i32 q) {
                const i32 mag = q < 0 ? -q : q;
                const i32 u = mag == 0 ? 0 : (mag >= top ? high : ((mag << shift) + half) >> down);
                return q < 0 ? -u : u;
            };
            const std::array<i32, 16>& w = lane_weights[two ? 1 : 0];
            Palettes p;
            for(u32 ch = 0; ch < 3; ++ch) {
                const i32 a0 = unq(c.q[0][ch]);
                const i32 b0 = unq(c.q[1][ch]);
                const i32 a1 = two ? unq(c.q[2][ch]) : a0;
                const i32 b1 = two ? unq(c.q[3][ch]) : b0;
                if(is_signed) {
                    SLOP_VECTOR
                    for(u32 k = 0; k < 16; ++k) {
                        const bool second = k >= 8 && two;
                        const i32 v = interpolate(second ? a1 : a0, second ? b1 : b0, w[k]);
                        const i32 mag = ((v < 0 ? -v : v) * 31) >> 5;
                        p[ch][k] = static_cast<f32>(v < 0 ? -mag : mag);
                    }
                } else {
                    SLOP_VECTOR
                    for(u32 k = 0; k < 16; ++k) {
                        const bool second = k >= 8 && two;
                        p[ch][k] = static_cast<f32>((interpolate(second ? a1 : a0, second ? b1 : b0, w[k]) * 31) >> 6);
                    }
                }
            }
            return p;
        }

        // Each pixel's nearest entry and the block's error. Pixels in vector lanes, the entries unrolled inside, so the
        // best error and index of each pixel stay in registers. Unweighted when every channel weight is 1 (the same
        // result: the products by 1 are exact).
        template<bool two, bool weighted>
        SLOP_INLINE auto nearest(const Block& b, const Palettes& p, u32 shape_mask, std::array<i32, 16>& index) -> f32 {
            constexpr u32 entries = two ? 8 : 16;
            alignas(64) Lanes best;
            const f32 w0 = b.w[0];
            const f32 w1 = b.w[1];
            const f32 w2 = b.w[2];
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) {
                const bool in1 = two && ((shape_mask >> i) & 1u) != 0;
                f32 lowest = no_error;
                i32 at = 0;
                SLOP_UNROLL
                for(u32 k = 0; k < entries; ++k) {
                    const f32 pr = in1 ? p[0][8 + (k & 7u)] : p[0][k];
                    const f32 pg = in1 ? p[1][8 + (k & 7u)] : p[1][k];
                    const f32 pb = in1 ? p[2][8 + (k & 7u)] : p[2][k];
                    const f32 dr = pr - b.x[0][i];
                    const f32 dg = pg - b.x[1][i];
                    const f32 db = pb - b.x[2][i];
                    f32 e = 0;
                    if constexpr(weighted) {
                        e = (w0 * (dr * dr)) + (w1 * (dg * dg)) + (w2 * (db * db));
                    } else {
                        e = (dr * dr) + (dg * dg) + (db * db);
                    }
                    const bool less = e < lowest;
                    lowest = less ? e : lowest;
                    at = less ? static_cast<i32>(k) : at;
                }
                best[i] = lowest;
                index[i] = at;
            }
            return sum16(best);
        }

        // The hill climb's quick test of moves of one region's two fields in one channel. The other channels stay as
        // they are, so each pixel's weighted squared distance to each entry in them is kept, and a move costs one
        // channel. The error it gives (the region's, summed in its own order) is compared only with its own values;
        // evaluate() judges a move that passes.
        struct ChannelScreen {
            alignas(64) std::array<Lanes, 16> other;  // [entry][pixel]
            u32 members = 0;
            u32 channel = 0;
            bool two = false;

            ChannelScreen(const Block& b, const Candidate& c, u32 region, u32 ch) : channel(ch) {
                const Palettes p = palettes_of(c, b.is_signed);
                two = modes[c.mode].regions == 2;
                const u32 mask = region_mask(modes[c.mode].regions, c.shape);
                members = region == 0 ? (~mask & 0xFFFFu) : mask;
                const u32 offset = 8 * region;
                const u32 c1 = (ch + 1) % 3;
                const u32 c2 = (ch + 2) % 3;
                const f32 w1 = b.w[c1];
                const f32 w2 = b.w[c2];
                for(u32 k = 0; k < (two ? 8u : 16u); ++k) {
                    const f32 p1 = p[c1][offset + k];
                    const f32 p2 = p[c2][offset + k];
                    SLOP_VECTOR
                    for(u32 i = 0; i < 16; ++i) {
                        const f32 d1 = p1 - b.x[c1][i];
                        const f32 d2 = p2 - b.x[c2][i];
                        other[k][i] = (w1 * (d1 * d1)) + (w2 * (d2 * d2));
                    }
                }
            }

            // The region's error with fields qa, qb (at `bits`) in the channel.
            [[nodiscard]] auto error(const Block& b, i32 qa, i32 qb, u32 bits) const -> f32 {
                const i32 ua = unquantize(qa, bits, b.is_signed);
                const i32 ub = unquantize(qb, bits, b.is_signed);
                const std::array<i32, 16>& w = lane_weights[two ? 1 : 0];
                alignas(64) Lanes entry;
                SLOP_VECTOR
                for(u32 k = 0; k < 16; ++k) { entry[k] = static_cast<f32>(finish(interpolate(ua, ub, w[k]), b.is_signed)); }
                return two ? error_of<8>(b, entry) : error_of<16>(b, entry);
            }

            template<u32 entries>
            [[nodiscard]] SLOP_INLINE auto error_of(const Block& b, const Lanes& entry) const -> f32 {
                const f32 wc = b.w[channel];
                const Lanes& x = b.x[channel];
                alignas(64) Lanes best;
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) {
                    f32 lowest = no_error;
                    SLOP_UNROLL
                    for(u32 k = 0; k < entries; ++k) {
                        const f32 d = entry[k] - x[i];
                        lowest = std::min(other[k][i] + (wc * (d * d)), lowest);
                    }
                    best[i] = ((members >> i) & 1u) != 0 ? lowest : 0.0f;
                }
                return sum16(best);
            }
        };

        // The judge of every candidate: its exact error, its indices, its anchors fixed.
        auto evaluate(const Block& b, const Candidate& c) -> Scored {
#ifdef SLOP_BC6H_COUNT_EVALUATIONS
            SLOP_BC6H_COUNT_EVALUATIONS;
#endif
            const Mode& m = modes[c.mode];
            const bool two = m.regions == 2;
            const Palettes p = palettes_of(c, b.is_signed);
            const u32 mask = region_mask(m.regions, c.shape);
            alignas(64) std::array<i32, 16> index;
            Scored s{.c = c};
            if(b.weighted) {
                s.error = two ? nearest<true, true>(b, p, mask, index) : nearest<false, true>(b, p, mask, index);
            } else {
                s.error = two ? nearest<true, false>(b, p, mask, index) : nearest<false, false>(b, p, mask, index);
            }

            const i32 top = two ? 7 : 15;
            const bool swap0 = index[0] > top / 2;
            const bool swap1 = two && index[bc6h::anchor2[c.shape]] > top / 2;
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) {
                const bool flip = ((mask >> i) & 1u) != 0 ? swap1 : swap0;
                s.index[i] = static_cast<u8>(flip ? top - index[i] : index[i]);
            }
            if(swap0) { std::swap(s.c.q[0], s.c.q[1]); }
            if(swap1) { std::swap(s.c.q[2], s.c.q[3]); }
            if(swap0 && m.transformed && !fits(m, s.c.q)) { s.error = no_error; }
            return s;
        }

        // ---- Writer --------------------------------------------------------------------------------------------------

        // Where each run of a mode's fields starts in the block (after the mode bits), and where the indices start: the
        // bits of a block are fixed by its mode, so a field's bits go straight to their place.
        struct Layout {
            std::array<std::array<u8, 24>, bc6h::mode_count> run = {};
            std::array<u8, bc6h::mode_count> indices = {};
        };
        constexpr Layout layout = [] {
            Layout l;
            for(u32 m = 0; m < bc6h::mode_count; ++m) {
                u32 at = modes[m].code_bits;
                for(u32 r = 0; r < modes[m].run_count; ++r) {
                    l.run[m][r] = static_cast<u8>(at);
                    at += modes[m].runs[r].count;
                }
                l.indices[m] = static_cast<u8>(at);
            }
            return l;
        }();
        // 65 header bits and 63 index bits for one region, 82 and 46 for two.
        static_assert([] {
            for(u32 m = 0; m < bc6h::mode_count; ++m) {
                if(layout.indices[m] != (modes[m].regions == 1 ? 65 : 82)) { return false; }
            }
            return true;
        }());

        // The lowest `count` bits of v in reverse order.
        [[nodiscard]] constexpr auto reverse_bits(u32 v, u32 count) -> u32 {
            v = ((v >> 1) & 0x55555555u) | ((v & 0x55555555u) << 1);
            v = ((v >> 2) & 0x33333333u) | ((v & 0x33333333u) << 2);
            v = ((v >> 4) & 0x0F0F0F0Fu) | ((v & 0x0F0F0F0Fu) << 4);
            v = ((v >> 8) & 0x00FF00FFu) | ((v & 0x00FF00FFu) << 8);
            v = (v >> 16) | (v << 16);
            return v >> (32 - count);
        }
        static_assert(reverse_bits(0b110100u, 6) == 0b001011u && reverse_bits(1u, 1) == 1u);

        // Mode M's block, its runs unrolled: every run's field, bits and place are constants. q[e][ch] is endpoint e's
        // field of channel ch (as Fields or i32[4][3]); index[i] the index of pixel i.
        template<u32 M, class Q>
        void write_mode(u32 shape, const Q& q, const u8* index, u8* out16) {
            constexpr Mode m = modes[M];
            constexpr auto mask = [](u32 bits) { return bits >= 32 ? ~0u : (1u << bits) - 1u; };
            u32 field[13];
            for(u32 e = 0; e < 2u * m.regions; ++e) {
                for(u32 ch = 0; ch < 3; ++ch) {
                    const bool delta = m.transformed && e != 0;
                    const i32 value = delta ? q[e][ch] - q[0][ch] : q[e][ch];
                    field[(e * 3) + ch] = static_cast<u32>(value) & (delta ? mask(m.delta_bits[ch]) : mask(m.base_bits));
                }
            }
            field[bc6h::field_d] = shape;
            // The 128 bits as lo (0 .. 63) and hi (64 .. 127).
            u64 lo = m.code;
            u64 hi = 0;
            [&]<std::size_t... R>(std::index_sequence<R...>) {
                const auto put = [&]<std::size_t r>(std::integral_constant<std::size_t, r>) {
                    constexpr bc6h::Run run = m.runs[r];
                    constexpr u32 at = layout.run[M][r];
                    u32 v = (field[run.field] >> run.lsb) & mask(run.count);
                    if constexpr(run.reversed) { v = reverse_bits(v, run.count); }  // highest bit first
                    if constexpr(at >= 64) {
                        hi |= static_cast<u64>(v) << (at - 64);
                    } else {
                        lo |= static_cast<u64>(v) << at;
                        if constexpr(at + run.count > 64) { hi |= static_cast<u64>(v) >> (64 - at); }
                    }
                };
                (put(std::integral_constant<std::size_t, R>{}), ...);
            }(std::make_index_sequence<m.run_count>{});
            // The indices, after the header: an anchor's index has one bit fewer (its top bit is 0).
            u64 bits = index[0];
            if constexpr(m.regions == 1) {
                for(u32 i = 1; i < 16; ++i) { bits |= static_cast<u64>(index[i]) << ((4 * i) - 1); }
            } else {
                // Each index at 3 i - 1, then the bits above region 1's anchor (whose top bit is 0) down by one.
                for(u32 i = 1; i < 16; ++i) { bits |= static_cast<u64>(index[i]) << ((3 * i) - 1); }
                const u64 below = (u64{1} << ((3 * bc6h::anchor2[shape]) + 1)) - 1;
                bits = (bits & below) | ((bits >> 1) & ~below);
            }
            hi |= bits << (layout.indices[M] - 64);
            store_u64le(out16, lo, 8);
            store_u64le(out16 + 8, hi, 8);
        }

        template<class Q>
        void write_any(u32 mode, u32 shape, const Q& q, const u8* index, u8* out16) {
            using Writer = void (*)(u32, const Q&, const u8*, u8*);
            static constexpr auto writers = []<std::size_t... M>(std::index_sequence<M...>) {
                return std::array<Writer, bc6h::mode_count>{&write_mode<static_cast<u32>(M), Q>...};
            }(std::make_index_sequence<bc6h::mode_count>{});
            writers[mode](shape, q, index, out16);
        }

        void write(const Candidate& c, const std::array<u8, 16>& index, u8* out16) { write_any(c.mode, c.shape, c.q, index.data(), out16); }

        // ---- Fitting -------------------------------------------------------------------------------------------------

        // Two endpoints in the encoder's domain (the decoded values they should have).
        struct Line {
            std::array<f32, 3> a = {};
            std::array<f32, 3> b = {};
        };
        using Lines = std::array<Line, 2>;  // per region

        [[nodiscard]] auto clamp_value(const Block& b, f32 v) -> f32 { return clamp_to(v, b.lowest(), static_cast<f32>(max_half)); }

        // The principal axis of the pixels in `members` (weighted by the channel weights) through their mean, from the
        // smallest to the largest projection.
        [[nodiscard]] auto principal_line(const Block& b, u32 members) -> Line {
            const Lanes in = lanes_of(members);
            const auto n = static_cast<f32>(std::popcount(members));
            std::array<f32, 3> mean = {};
            for(u32 c = 0; c < 3; ++c) {
                alignas(64) Lanes t;
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { t[i] = in[i] * b.x[c][i]; }
                mean[c] = sum16(t) / n;
            }
            // Weighted coordinates y = sqrt(w) (x - mean), 0 outside the region, and their scatter.
            alignas(64) std::array<Lanes, 3> y;
            for(u32 c = 0; c < 3; ++c) {
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { y[c][i] = in[i] * (b.root_w[c] * (b.x[c][i] - mean[c])); }
            }
            std::array<f32, 6> s = {};  // 00 01 02 11 12 22
            {
                constexpr std::array<std::array<u8, 2>, 6> pairs = {{{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}}};
                for(u32 j = 0; j < 6; ++j) {
                    alignas(64) Lanes t;
                    SLOP_VECTOR
                    for(u32 i = 0; i < 16; ++i) { t[i] = y[pairs[j][0]][i] * y[pairs[j][1]][i]; }
                    s[j] = sum16(t);
                }
            }
            Line line{.a = mean, .b = mean};
            // The scatter scaled by its trace (so the power iteration needs no rescaling), then power iteration from the
            // column of the largest diagonal entry.
            const f32 trace = s[0] + s[3] + s[5];
            if(!(trace > 0.0f)) { return line; }
            const f32 inv_trace = 1.0f / trace;
            for(f32& entry : s) { entry *= inv_trace; }
            std::array<f32, 3> v = {s[0], s[1], s[2]};
            if(s[3] > s[0] && s[3] >= s[5]) {
                v = {s[1], s[3], s[4]};
            } else if(s[5] > s[0] && s[5] > s[3]) {
                v = {s[2], s[4], s[5]};
            }
            for(u32 iteration = 0; iteration < 4; ++iteration) {
                v = {(s[0] * v[0]) + (s[1] * v[1]) + (s[2] * v[2]), (s[1] * v[0]) + (s[3] * v[1]) + (s[4] * v[2]), (s[2] * v[0]) + (s[4] * v[1]) + (s[5] * v[2])};
            }
            const f32 length = std::sqrt((v[0] * v[0]) + (v[1] * v[1]) + (v[2] * v[2]));
            if(!(length > 0.0f)) { return line; }
            v = {v[0] / length, v[1] / length, v[2] / length};
            alignas(64) Lanes tlo;
            alignas(64) Lanes thi;
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) {
                const f32 t = (y[0][i] * v[0]) + (y[1][i] * v[1]) + (y[2][i] * v[2]);
                tlo[i] = in[i] != 0.0f ? t : no_error;
                thi[i] = in[i] != 0.0f ? t : -no_error;
            }
            const f32 lo = min16(tlo);
            const f32 hi = max16(thi);
            for(u32 c = 0; c < 3; ++c) {
                const f32 u = b.root_w[c] > 0.0f ? v[c] / b.root_w[c] : 0.0f;
                line.a[c] = clamp_value(b, mean[c] + (u * lo));
                line.b[c] = clamp_value(b, mean[c] + (u * hi));
            }
            return line;
        }

        // The endpoints that minimise the squared error of the given indices over `members`. False when every pixel has
        // the same weight (the system is singular).
        [[nodiscard]] auto least_squares(const Block& b, u32 members, const std::array<u8, 16>& index, bool two, Line& line) -> bool {
            const Lanes in = lanes_of(members);
            alignas(64) Lanes alpha;
            alignas(64) Lanes beta;
            for(u32 i = 0; i < 16; ++i) {
                // Index -> weight (a table lookup; the compiler may gather).
                beta[i] = in[i] * (static_cast<f32>(two ? weights3[index[i] & 7u] : weights4[index[i] & 15u]) / 64.0f);
            }
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) { alpha[i] = in[i] - beta[i]; }
            const auto dot = [](const Lanes& p, const Lanes& q) {
                alignas(64) Lanes t;
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { t[i] = p[i] * q[i]; }
                return sum16(t);
            };
            const f32 aa = dot(alpha, alpha);
            const f32 ab = dot(alpha, beta);
            const f32 bb = dot(beta, beta);
            std::array<f32, 3> xa = {};
            std::array<f32, 3> xb = {};
            for(u32 c = 0; c < 3; ++c) {
                xa[c] = dot(alpha, b.x[c]);
                xb[c] = dot(beta, b.x[c]);
            }
            const f32 det = (aa * bb) - (ab * ab);
            if(!(det > 1e-4f * aa * bb)) { return false; }
            for(u32 c = 0; c < 3; ++c) {
                line.a[c] = clamp_value(b, ((xa[c] * bb) - (xb[c] * ab)) / det);
                line.b[c] = clamp_value(b, ((xb[c] * aa) - (xa[c] * ab)) / det);
            }
            return true;
        }

        // Swaps a line's ends when the anchor pixel is nearer its second end, so the anchor's index starts low.
        void orient(const Block& b, Line& line, u32 anchor) {
            f32 da = 0;
            f32 db = 0;
            for(u32 c = 0; c < 3; ++c) {
                const f32 x = b.x[c][anchor];
                da += b.w[c] * (x - line.a[c]) * (x - line.a[c]);
                db += b.w[c] * (x - line.b[c]) * (x - line.b[c]);
            }
            if(db < da) { std::swap(line.a, line.b); }
        }

        // A line's region of a candidate as decoded endpoints (for regions whose least squares is singular).
        [[nodiscard]] auto decoded_line(const Candidate& c, u32 region, bool is_signed) -> Line {
            const Mode& m = modes[c.mode];
            Line line;
            for(u32 ch = 0; ch < 3; ++ch) {
                line.a[ch] = static_cast<f32>(decoded_endpoint(c.q[2 * region][ch], m.base_bits, is_signed));
                line.b[ch] = static_cast<f32>(decoded_endpoint(c.q[(2 * region) + 1][ch], m.base_bits, is_signed));
            }
            return line;
        }

        // The (oriented) lines quantized at one precision, cached per precision for the modes that share it.
        struct Quantizer {
            const Lines* lines = nullptr;
            u32 regions = 1;
            bool is_signed = false;
            std::array<Fields, 17> by_bits;  // filled on demand, per the bits of `known`
            u32 known = 0;

            Quantizer(const Lines* l, u32 region_count, bool signed_values) : lines(l), regions(region_count), is_signed(signed_values) {}

            // False when some endpoint is surely beyond the reach of the base endpoint's deltas (by over two field
            // steps), so the mode's fields need not be computed to see that they do not fit.
            [[nodiscard]] auto may_fit(u32 mode) const -> bool {
                const Mode& m = modes[mode];
                if(!m.transformed) { return true; }
                const f32 step = static_cast<f32>(1 << (16 - m.base_bits)) * (is_signed ? 31.0f / 32.0f : 31.0f / 64.0f);
                const Line& l0 = (*lines)[0];
                for(u32 ch = 0; ch < 3; ++ch) {
                    f32 far = std::abs(l0.b[ch] - l0.a[ch]);
                    if(regions == 2) {
                        const Line& l1 = (*lines)[1];
                        far = std::max({far, std::abs(l1.a[ch] - l0.a[ch]), std::abs(l1.b[ch] - l0.a[ch])});
                    }
                    if(far > step * (static_cast<f32>(1 << (m.delta_bits[ch] - 1)) + 2.0f)) { return false; }
                }
                return true;
            }

            [[nodiscard]] auto fields(u32 bits) -> const Fields& {
                if(((known >> bits) & 1u) == 0) {
                    // Lanes: endpoint * 3 + channel.
                    alignas(64) Lanes target{};
                    for(u32 r = 0; r < regions; ++r) {
                        for(u32 ch = 0; ch < 3; ++ch) {
                            target[(6 * r) + ch] = (*lines)[r].a[ch];
                            target[(6 * r) + 3 + ch] = (*lines)[r].b[ch];
                        }
                    }
                    alignas(64) FieldLanes q;
                    nearest_fields(target, bits, is_signed, q);
                    Fields& f = by_bits[bits];
                    for(u32 e = 0; e < 4; ++e) {
                        for(u32 ch = 0; ch < 3; ++ch) { f[e][ch] = q[(3 * e) + ch]; }
                    }
                    known |= 1u << bits;
                }
                return by_bits[bits];
            }

            // The candidate of a mode: the fields, with each other endpoint of a transformed mode moved into the reach
            // of the base endpoint w. exact: nothing had to move.
            [[nodiscard]] auto candidate(u32 mode, u32 shape, bool* exact = nullptr) -> Candidate {
                const Mode& m = modes[mode];
                Candidate c{.mode = static_cast<u8>(mode), .shape = static_cast<u8>(shape), .q = fields(m.base_bits)};
                bool moved = false;
                if(m.transformed) {
                    const FieldRange range = field_range(m.base_bits, is_signed);
                    for(u32 e = 1; e < 2u * m.regions; ++e) {
                        for(u32 ch = 0; ch < 3; ++ch) {
                            const i32 limit = 1 << (m.delta_bits[ch] - 1);
                            const i32 lo = std::max(range.lo, c.q[0][ch] - limit);
                            const i32 hi = std::min(range.hi, c.q[0][ch] + limit - 1);
                            const i32 v = clamp_to(c.q[e][ch], lo, hi);
                            moved = moved || v != c.q[e][ch];
                            c.q[e][ch] = v;
                        }
                    }
                }
                if(exact != nullptr) { *exact = !moved; }
                return c;
            }
        };

        // Modes from the most precise down: one region (modes 14, 13, 12, 11), and two regions in groups of equal base
        // precision (modes 3-5, 1, 6, 7-9, 2, 10).
        constexpr std::array<u8, 4> ladder1 = {13, 12, 11, 10};
        constexpr std::array<u8, 10> ladder2 = {2, 3, 4, 0, 5, 6, 7, 8, 1, 9};
        constexpr std::array<u8, 10> group2 = {0, 0, 0, 1, 2, 3, 3, 3, 4, 5};

        struct ModeList {
            std::array<u8, 4> mode = {};
            u32 count = 0;
            void add(u32 m) {
                for(u32 i = 0; i < count; ++i) {
                    if(mode[i] == m) { return; }
                }
                mode[count++] = static_cast<u8>(m);
            }
        };

        // One region: the most precise mode whose deltas reach the line's ends (mode 11 reaches every line).
        [[nodiscard]] auto ranked1(Quantizer& qz) -> u32 {
            for(u32 i = 0; i + 1 < ladder1.size(); ++i) {
                if(!qz.may_fit(ladder1[i])) { continue; }
                bool exact = false;
                (void)qz.candidate(ladder1[i], 0, &exact);
                if(exact) { return ladder1[i]; }
            }
            return ladder1.back();
        }

        // Two regions: the most precise mode whose deltas reach all four ends, the first one of the next precision
        // that does, and mode 10 (four absolute 6-bit endpoints).
        [[nodiscard]] auto ranked2(Quantizer& qz, u32 shape, u32 groups, bool mode10) -> ModeList {
            ModeList list;
            u32 first_group = 99;
            for(u32 i = 0; i < ladder2.size() && groups > 0; ++i) {
                if(group2[i] == first_group || !qz.may_fit(ladder2[i])) { continue; }
                bool exact = false;
                (void)qz.candidate(ladder2[i], shape, &exact);
                if(!exact) { continue; }
                list.add(ladder2[i]);
                if(first_group != 99 || groups == 1) { break; }
                first_group = group2[i];
            }
            if(mode10 || list.count == 0) { list.add(9); }
            return list;
        }

        // ---- Shape ranking -------------------------------------------------------------------------------------------

        // Shape membership as 1/0 per pixel and shape, and each region's 1/pixel count, for the ranking.
        struct ShapeTables {
            std::array<std::array<f32, bc6h::shape_count>, 16> in1 = {};
            std::array<std::array<f32, bc6h::shape_count>, 2> inv_n = {};
        };
        constexpr ShapeTables shape_tables = [] {
            ShapeTables t;
            for(u32 s = 0; s < bc6h::shape_count; ++s) {
                u32 n1 = 0;
                for(u32 i = 0; i < 16; ++i) {
                    const bool in = ((bc6h::shapes[s] >> i) & 1u) != 0;
                    t.in1[i][s] = in ? 1.0f : 0.0f;
                    n1 += in ? 1u : 0u;
                }
                t.inv_n[1][s] = 1.0f / static_cast<f32>(n1);
                t.inv_n[0][s] = 1.0f / static_cast<f32>(16 - n1);
            }
            return t;
        }();

        // The 32 shapes ordered by how well one line per region fits their pixels: the scatter left off each region's
        // principal axis (its trace less its largest eigenvalue, from a short power iteration), best first, ties to the
        // lower shape.
        [[nodiscard]] auto rank_shapes(const Block& b) -> std::array<u8, bc6h::shape_count> {
            constexpr u32 n_shapes = bc6h::shape_count;
            using ShapeLanes = std::array<f32, n_shapes>;
            // Weighted values about the block mean, and their products.
            std::array<f32, 3> mean = {};
            for(u32 c = 0; c < 3; ++c) { mean[c] = sum16(b.x[c]) / 16.0f; }
            alignas(64) std::array<Lanes, 9> v;  // y0 y1 y2, y0y0 y0y1 y0y2 y1y1 y1y2 y2y2
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) {
                const f32 y0 = b.root_w[0] * (b.x[0][i] - mean[0]);
                const f32 y1 = b.root_w[1] * (b.x[1][i] - mean[1]);
                const f32 y2 = b.root_w[2] * (b.x[2][i] - mean[2]);
                v[0][i] = y0;
                v[1][i] = y1;
                v[2][i] = y2;
                v[3][i] = y0 * y0;
                v[4][i] = y0 * y1;
                v[5][i] = y0 * y2;
                v[6][i] = y1 * y1;
                v[7][i] = y1 * y2;
                v[8][i] = y2 * y2;
            }
            std::array<f32, 9> total = {};
            for(u32 k = 0; k < 9; ++k) { total[k] = sum16(v[k]); }
            // Per shape (in vector lanes): the sums over region 1.
            alignas(64) std::array<ShapeLanes, 9> one;
            for(u32 k = 0; k < 9; ++k) {
                SLOP_VECTOR
                for(u32 s = 0; s < n_shapes; ++s) {
                    f32 sum = 0;
                    SLOP_UNROLL
                    for(u32 i = 0; i < 16; ++i) { sum += shape_tables.in1[i][s] * v[k][i]; }
                    one[k][s] = sum;
                }
            }
            // The scatter left off each region's principal axis, all shapes at once. The scatter is scaled by its trace,
            // so the power iteration needs no rescaling.
            alignas(64) ShapeLanes score{};
            for(u32 region = 0; region < 2; ++region) {
                SLOP_VECTOR
                for(u32 s = 0; s < n_shapes; ++s) {
                    std::array<f32, 9> sum;
                    for(u32 k = 0; k < 9; ++k) { sum[k] = region == 1 ? one[k][s] : total[k] - one[k][s]; }
                    const f32 inv_n = shape_tables.inv_n[region][s];
                    // Scatter about the region's own mean.
                    const f32 m0 = sum[0] * inv_n;
                    const f32 m1 = sum[1] * inv_n;
                    const f32 m2 = sum[2] * inv_n;
                    f32 s0 = sum[3] - (sum[0] * m0);
                    f32 s1 = sum[4] - (sum[0] * m1);
                    f32 s2 = sum[5] - (sum[0] * m2);
                    f32 s3 = sum[6] - (sum[1] * m1);
                    f32 s4 = sum[7] - (sum[1] * m2);
                    f32 s5 = sum[8] - (sum[2] * m2);
                    const f32 trace = s0 + s3 + s5;
                    const f32 inv_t = trace > 0.0f ? 1.0f / trace : 0.0f;
                    s0 *= inv_t;
                    s1 *= inv_t;
                    s2 *= inv_t;
                    s3 *= inv_t;
                    s4 *= inv_t;
                    s5 *= inv_t;
                    // Power iteration from the column of the largest diagonal entry.
                    const bool c1 = s3 > s0 && s3 >= s5;
                    const bool c2 = !c1 && s5 > s0 && s5 > s3;
                    f32 e0 = c1 ? s1 : (c2 ? s2 : s0);
                    f32 e1 = c1 ? s3 : (c2 ? s4 : s1);
                    f32 e2 = c1 ? s4 : (c2 ? s5 : s2);
                    for(u32 iteration = 0; iteration < 3; ++iteration) {
                        const f32 f0 = (s0 * e0) + (s1 * e1) + (s2 * e2);
                        const f32 f1 = (s1 * e0) + (s3 * e1) + (s4 * e2);
                        const f32 f2 = (s2 * e0) + (s4 * e1) + (s5 * e2);
                        e0 = f0;
                        e1 = f1;
                        e2 = f2;
                    }
                    const f32 norm = (e0 * e0) + (e1 * e1) + (e2 * e2);
                    const f32 g0 = (s0 * e0) + (s1 * e1) + (s2 * e2);
                    const f32 g1 = (s1 * e0) + (s3 * e1) + (s4 * e2);
                    const f32 g2 = (s2 * e0) + (s4 * e1) + (s5 * e2);
                    const f32 lambda = norm > 0.0f ? ((e0 * g0) + (e1 * g1) + (e2 * g2)) / norm : 0.0f;
                    score[s] += trace * std::max(1.0f - lambda, 0.0f);
                }
            }
            // Ranks by score. The scores are not negative, so their bits order like them; the lowest five bits give way
            // to the shape number, which makes every key distinct and breaks near-ties toward the lower shape.
            alignas(64) std::array<i32, n_shapes> key;
            SLOP_VECTOR
            for(u32 s = 0; s < n_shapes; ++s) { key[s] = (std::bit_cast<i32>(score[s]) & ~31) | static_cast<i32>(s); }
            alignas(64) std::array<i32, n_shapes> rank{};
            for(u32 t = 0; t < n_shapes; ++t) {
                const i32 kt = key[t];
                SLOP_VECTOR
                for(u32 s = 0; s < n_shapes; ++s) { rank[s] += kt < key[s] ? 1 : 0; }
            }
            std::array<u8, n_shapes> order{};
            for(u32 s = 0; s < n_shapes; ++s) { order[static_cast<u32>(rank[s])] = static_cast<u8>(s); }
            return order;
        }

        // ---- The encoder ---------------------------------------------------------------------------------------------

        struct Encoder {
            const Block& b;
            Scored best1;                                       // the best one-region candidate
            Scored best2;                                       // the best two-region candidate
            std::array<Scored, bc6h::shape_count> shape_best;  // the best candidate of each shape
            std::array<u16, bc6h::shape_count> tried = {};      // per shape: modes tried on its principal lines
            u32 tried1 = 0;                                     // one-region modes tried on the principal line
            std::array<u8, bc6h::shape_count> order = {};
            bool ranked = false;
            Line line1;
            std::array<Lines, bc6h::shape_count> lines = {};
            u32 have_lines = 0;
            // Where earlier climbs ended (local optima of their moves), so a later stage does not climb them again.
            std::array<Candidate, 4> summits = {};
            std::array<bool, 4> summit_pairs = {};
            u32 summit_count = 0;

            explicit Encoder(const Block& block) : b(block) {}

            [[nodiscard]] auto best() const -> const Scored& { return best2.error < best1.error ? best2 : best1; }

            void consider(const Candidate& c) { record(evaluate(b, c)); }

            void record(const Scored& s) {
                if(modes[s.c.mode].regions == 1) {
                    if(s.error < best1.error) { best1 = s; }
                    return;
                }
                if(s.error < shape_best[s.c.shape].error) { shape_best[s.c.shape] = s; }
                if(s.error < best2.error) { best2 = s; }
            }

            void rank() {
                if(!ranked) {
                    order = rank_shapes(b);
                    ranked = true;
                }
            }

            [[nodiscard]] auto lines_of(u32 shape) -> const Lines& {
                if(((have_lines >> shape) & 1u) == 0) {
                    const u32 mask = bc6h::shapes[shape];
                    Lines& l = lines[shape];
                    l[0] = principal_line(b, ~mask & 0xFFFFu);
                    l[1] = principal_line(b, mask);
                    orient(b, l[0], 0);
                    orient(b, l[1], bc6h::anchor2[shape]);
                    have_lines |= 1u << shape;
                }
                return lines[shape];
            }

            // Modes of a shape on its principal lines: the ranked few, or all ten; each (shape, mode) once.
            void try_shape(u32 shape, bool all_modes, u32 groups = 2, bool mode10 = true) {
                const Lines& l = lines_of(shape);
                Quantizer qz{&l, 2, b.is_signed};
                if(all_modes) {
                    for(const u8 m : ladder2) {
                        if(((tried[shape] >> m) & 1u) == 0) {
                            tried[shape] = static_cast<u16>(tried[shape] | (1u << m));
                            consider(qz.candidate(m, shape));
                        }
                    }
                    return;
                }
                const ModeList list = ranked2(qz, shape, groups, mode10);
                for(u32 i = 0; i < list.count; ++i) {
                    const u32 m = list.mode[i];
                    if(((tried[shape] >> m) & 1u) != 0) { continue; }
                    tried[shape] = static_cast<u16>(tried[shape] | (1u << m));
                    consider(qz.candidate(m, shape));
                }
            }

            // A line widened by index steps beyond either end (cvtt's tweaks): tweak 1 the far end, 2 the anchor's end,
            // 3 both; `steps` is the index range less one.
            [[nodiscard]] auto widened(const Line& line, u32 tweak, u32 steps) const -> Line {
                const f32 units = tweak >= 4 ? 2.0f : 1.0f;  // tweaks 5-7: two steps
                const f32 lo_out = static_cast<f32>((tweak >> 1) & 1u) * units;
                const f32 hi_out = static_cast<f32>(tweak & 1u) * units;
                const f32 inside = static_cast<f32>(steps) - lo_out - hi_out;
                const f32 f0 = -lo_out / inside;
                const f32 f1 = 1.0f + (hi_out / inside);
                Line w;
                for(u32 ch = 0; ch < 3; ++ch) {
                    const f32 d = line.b[ch] - line.a[ch];
                    w.a[ch] = clamp_value(b, line.a[ch] + (d * f0));
                    w.b[ch] = clamp_value(b, line.a[ch] + (d * f1));
                }
                return w;
            }

            // A shape on its principal lines widened by each tweak of the mask, in the modes their ends allow (and mode
            // 10); the best candidate of each tweak then gets least squares.
            void try_tweaks(u32 shape, u32 tweak_mask) {
                const Lines& base = lines_of(shape);
                for(u32 t = 1; t < 8; ++t) {
                    if(((tweak_mask >> t) & 1u) == 0 || t == 4) { continue; }
                    const Lines l = {widened(base[0], t, 7), widened(base[1], t, 7)};
                    Quantizer qz{&l, 2, b.is_signed};
                    Scored local;
                    const auto take = [&](u32 m) {
                        const Scored s = evaluate(b, qz.candidate(m, shape));
                        record(s);
                        if(s.error < local.error) { local = s; }
                    };
                    const ModeList list = ranked2(qz, shape, 2, true);
                    for(u32 i = 0; i < list.count; ++i) { take(list.mode[i]); }
                    refine_from(local, tweak_refine);
                }
            }

            // Least squares from the indices of `s`, in its mode, while that improves it.
            void refine_from(Scored s, u32 passes) {
                const Mode& m = modes[s.c.mode];
                const bool two = m.regions == 2;
                const u32 mask = region_mask(m.regions, s.c.shape);
                for(u32 pass = 0; pass < passes; ++pass) {
                    if(s.error == no_error || s.error == 0.0f) { return; }
                    Lines l = {decoded_line(s.c, 0, b.is_signed), two ? decoded_line(s.c, 1, b.is_signed) : Line{}};
                    const bool any0 = least_squares(b, ~mask & 0xFFFFu, s.index, two, l[0]);
                    const bool any1 = two && least_squares(b, mask, s.index, true, l[1]);
                    if(!any0 && !any1) { return; }
                    orient(b, l[0], 0);
                    if(two) { orient(b, l[1], bc6h::anchor2[s.c.shape]); }
                    Quantizer qz{&l, m.regions, b.is_signed};
                    const Scored t = evaluate(b, qz.candidate(s.c.mode, s.c.shape));
                    record(t);
                    if(!(t.error < s.error)) { return; }
                    s = t;
                }
            }

            // One region on its principal line widened by each tweak of the mask, in every one-region mode.
            void try_tweaks1(u32 tweak_mask) {
                for(u32 t = 1; t < 8; ++t) {
                    if(((tweak_mask >> t) & 1u) == 0 || t == 4) { continue; }
                    const Lines l = {widened(line1, t, 15), Line{}};
                    Quantizer qz{&l, 1, b.is_signed};
                    for(const u8 m : ladder1) { consider(qz.candidate(m, 0)); }
                }
            }

            // Least squares on a shape's best candidate, in its mode, while that improves it.
            void refine_shape(u32 shape, u32 passes) { refine_from(shape_best[shape], passes); }

            // Least squares from the indices of the best one-region candidate, in the ranked mode of the new line (or
            // all four), while that improves it.
            void refine1(u32 passes, bool all_modes) {
                for(u32 pass = 0; pass < passes; ++pass) {
                    const Scored start = best1;
                    if(start.error == no_error || start.error == 0.0f) { return; }
                    Lines l = {decoded_line(start.c, 0, b.is_signed), Line{}};
                    if(!least_squares(b, 0xFFFFu, start.index, false, l[0])) { return; }
                    orient(b, l[0], 0);
                    Quantizer qz{&l, 1, b.is_signed};
                    if(all_modes) {
                        for(const u8 m : ladder1) { consider(qz.candidate(m, 0)); }
                    } else {
                        consider(qz.candidate(ranked1(qz), 0));
                    }
                    if(best1.error >= start.error) { return; }
                }
            }

            // Moves of one or both fields of a region's channel by one step, in a fixed order, keeping every move that
            // lowers the error, until a sweep finds none.
            void hill_climb(const Scored& start, bool pairs) {
                if(start.error == no_error || start.error == 0.0f) { return; }
                for(u32 k = 0; k < summit_count; ++k) {
                    const Candidate& c = summits[k];
                    if(c.mode == start.c.mode && c.shape == start.c.shape && c.q == start.c.q && (summit_pairs[k] || !pairs)) { return; }
                }
                Candidate summit;
                if(!climbed(start, pairs, summit)) { return; }  // stopped by the sweep limit: not a local optimum
                constexpr u32 most = static_cast<u32>(std::tuple_size_v<decltype(summits)>);
                const u32 k = summit_count < most ? summit_count++ : most - 1;
                summits[k] = summit;
                summit_pairs[k] = pairs;
            }

            // The climb from s; whether it reached a local optimum, which goes to `summit`.
            [[nodiscard]] auto climbed(Scored s, bool pairs, Candidate& summit) -> bool {
                const Mode& m = modes[s.c.mode];
                const FieldRange range = field_range(m.base_bits, b.is_signed);
                const auto inside = [&](i32 q) { return q >= range.lo && q <= range.hi; };
                // {field a, field b} steps: each alone, then (pairs) both together or apart.
                constexpr std::array<std::array<i32, 2>, 8> moves = {{{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}}};
                const u32 move_count = pairs ? 8u : 4u;
                // A region unchanged over a whole sweep already failed every move (its error depends on its own fields
                // only), so the next sweep skips it.
                std::array<bool, 2> changed = {true, true};
                for(u32 sweep = 0; sweep < hill_climb_sweeps; ++sweep) {
                    std::array<bool, 2> changing = {false, false};
                    for(u32 r = 0; r < m.regions; ++r) {
                        if(!changed[r]) { continue; }
                        for(u32 ch = 0; ch < 3; ++ch) {
                            ChannelScreen screen{b, s.c, r, ch};
                            f32 current = screen.error(b, s.c.q[2 * r][ch], s.c.q[(2 * r) + 1][ch], m.base_bits);
                            for(u32 mv = 0; mv < move_count; ++mv) {
                                Candidate c = s.c;
                                c.q[2 * r][ch] += moves[mv][0];
                                c.q[(2 * r) + 1][ch] += moves[mv][1];
                                if(!inside(c.q[2 * r][ch]) || !inside(c.q[(2 * r) + 1][ch]) || !fits(m, c.q)) { continue; }
                                const f32 e = screen.error(b, c.q[2 * r][ch], c.q[(2 * r) + 1][ch], m.base_bits);
                                if(!(e < current)) { continue; }
                                const Scored t = evaluate(b, c);
                                record(t);
                                if(!(t.error < s.error)) { continue; }
                                s = t;
                                changing[r] = true;
                                if(t.c.q != c.q) {
                                    // evaluate() swapped the region's endpoints: its entries are mirrored.
                                    screen = ChannelScreen{b, s.c, r, ch};
                                }
                                current = screen.error(b, s.c.q[2 * r][ch], s.c.q[(2 * r) + 1][ch], m.base_bits);
                            }
                        }
                    }
                    if(!(changing[0] || changing[1]) || s.error == 0.0f) {
                        summit = s.c;
                        return true;
                    }
                    changed = changing;
                }
                return false;
            }

            // ---- Stages ------------------------------------------------------------------------------------------
            // Each returns whether the block is finished (its error is 0): later stages cannot improve it.

            auto stage_realtime() -> bool {
                bool flat = true;
                for(u32 c = 0; c < 3; ++c) {
                    for(u32 i = 1; i < 16; ++i) { flat = flat && b.x[c][i] == b.x[c][0]; }
                }
                if(flat) {
                    // Mode 14 reaches every value: both endpoints on it, every index 0.
                    Candidate c{.mode = 13};
                    for(u32 ch = 0; ch < 3; ++ch) { c.q[0][ch] = c.q[1][ch] = nearest_field(b.x[ch][0], 16, b.is_signed); }
                    consider(c);
                    return best1.error == 0.0f;
                }
                line1 = principal_line(b, 0xFFFFu);
                orient(b, line1, 0);
                const Lines l = {line1, Line{}};
                Quantizer qz{&l, 1, b.is_signed};
                const u32 mode = ranked1(qz);
                tried1 |= 1u << mode;
                consider(qz.candidate(mode, 0));
                refine1(1, false);
                if(best1.error == no_error) {
                    // Every candidate's anchor swap moved a delta out of reach: mode 11 has no deltas.
                    tried1 |= 1u << 10;
                    consider(qz.candidate(10, 0));
                }
                return best1.error == 0.0f;
            }

            auto stage_fast() -> bool {
                if(best1.error <= fast_gate * 48.0f) { return false; }
                rank();
                for(u32 r = 0; r < fast_shapes; ++r) { try_shape(order[r], false, 1, false); }
                if(best2.error < no_error) { refine_shape(best2.c.shape, fast_passes); }
                return best().error == 0.0f;
            }

            SLOP_NOINLINE auto stage_balanced() -> bool {
                // One region: every mode on the principal line, then least squares into every mode.
                {
                    const Lines l = {line1, Line{}};
                    Quantizer qz{&l, 1, b.is_signed};
                    for(const u8 m : ladder1) {
                        if(((tried1 >> m) & 1u) == 0) {
                            tried1 |= 1u << m;
                            consider(qz.candidate(m, 0));
                        }
                    }
                    if(balanced_tweaks1 != 0) { try_tweaks1(balanced_tweaks1); }
                    refine1(balanced_passes, true);
                }
                if(best1.error > balanced_gate * 48.0f) {
                    rank();
                    for(u32 r = 0; r < balanced_shapes; ++r) { try_shape(order[r], false, 1, false); }
                    if(balanced_tweaks != 0) {
                        const auto list = by_error();
                        for(u32 r = 0; r < balanced_tweak_shapes; ++r) { try_tweaks(list[r], balanced_tweaks); }
                    }
                    refine_best(balanced_refine, balanced_passes);
                }
                return best().error == 0.0f;
            }

            // The shapes by the error of their best candidate, best first (ties in ranking order).
            [[nodiscard]] auto by_error() -> std::array<u8, bc6h::shape_count> {
                rank();
                std::array<u8, bc6h::shape_count> list = order;
                for(u32 i = 1; i < bc6h::shape_count; ++i) {
                    // Insertion sort: stable.
                    const u8 shape = list[i];
                    const f32 error = shape_best[shape].error;
                    u32 j = i;
                    while(j > 0 && shape_best[list[j - 1]].error > error) {
                        list[j] = list[j - 1];
                        --j;
                    }
                    list[j] = shape;
                }
                return list;
            }

            // Least squares on the `count` best shapes.
            void refine_best(u32 count, u32 passes) {
                if(count == 0 || best2.error == no_error) { return; }
                if(count == 1) {
                    refine_shape(best2.c.shape, passes);
                    return;
                }
                const auto list = by_error();
                for(u32 r = 0; r < count && r < bc6h::shape_count; ++r) {
                    if(shape_best[list[r]].error == no_error) { break; }
                    refine_shape(list[r], passes);
                }
            }

            // The hill climb on the best one-region candidate and the `count` best shapes.
            void climb_best(u32 count, bool pairs) {
                hill_climb(best1, pairs);
                if(count == 0 || best2.error == no_error) { return; }
                const auto list = by_error();
                for(u32 r = 0; r < count && r < bc6h::shape_count; ++r) {
                    if(shape_best[list[r]].error == no_error) { break; }
                    hill_climb(shape_best[list[r]], pairs);
                }
            }

            SLOP_NOINLINE auto stage_high() -> bool {
                rank();
                refine_best(high_refine, high_passes);
                climb_best(high_climbs, high_pairs != 0);
                return best().error == 0.0f;
            }

            SLOP_NOINLINE void stage_production() {
                for(u32 r = 0; r < production_shapes; ++r) { try_shape(order[r], r < production_full_shapes); }
                if(production_tweaks != 0) {
                    try_tweaks1(production_tweaks);
                    refine1(balanced_passes, true);
                    const auto list = by_error();
                    for(u32 r = 0; r < production_tweak_shapes; ++r) { try_tweaks(list[r], production_tweaks); }
                }
                refine_best(production_refine, production_passes);
                climb_best(production_climbs, true);
            }

            void run(Tier tier) {
                if(stage_realtime() || tier < Tier::Fast) { return; }
                if(stage_fast() || tier < Tier::Balanced) { return; }
                if(stage_balanced() || tier < Tier::High) { return; }
                if(stage_high() || tier < Tier::Production) { return; }
                stage_production();
            }
        };

        [[nodiscard]] auto encode_one(const u16* halves48, const Bc6hParams& params, u8* out16) -> f32 {
            const Block block = load(halves48, params);
            Encoder encoder{block};
            encoder.run(params.tier);
            const Scored& best = encoder.best();
            write(best.c, best.index, out16);
            return best.error;
        }
    }

    void encode_bc6h_blocks(const u16* halves, u32 count, const Bc6hParams& params, u8* out) {
        if(kernels_available()) {
            bc6h::encode_blocks_with(best_isa(), halves, count, params, out);
        } else {
            bc6h::encode_blocks_scalar(halves, count, params, out);
        }
    }

    namespace bc6h {
#if defined(SLOP_KERNEL_PROFILE)
        u64 profile_cycles[stage_count] = {};

        auto stage_name(u32 stage) -> const char* {
            constexpr const char* names[stage_count] = {"load", "realtime", "fast", "balanced", "high", "production", "hill climb", "store",
                "(in) evaluate", "(in) rank shapes", "(in) lines", "(in) quantize"};
            return stage < stage_count ? names[stage] : "";
        }
#endif

        void encode_blocks_scalar(const u16* halves, u32 count, const Bc6hParams& params, u8* out) {
            for(u32 b = 0; b < count; ++b) { (void)encode_one(halves + (static_cast<std::size_t>(b) * 48), params, out + (static_cast<std::size_t>(b) * 16)); }
        }

        auto kernel_params(const Bc6hParams& params) -> KernelParams {
            KernelParams k;
            k.is_signed = params.is_signed;
            k.tier = params.tier;
            k.weighted = params.weights[0] != 1.0f || params.weights[1] != 1.0f || params.weights[2] != 1.0f;
            for(u32 c = 0; c < 3; ++c) {
                k.w[c] = params.weights[c];
                k.root_w[c] = std::sqrt(params.weights[c]);
            }
            return k;
        }

        void encode_blocks_with(Isa isa, const u16* halves, u32 count, const Bc6hParams& params, u8* out) {
            // The kernels take some minimums in another order than this encoder, which gives the same bytes only while no
            // error is NaN: the weights must be finite and not negative. api.cpp makes them so, but its Rec. 709 scaling
            // can overflow a huge weight to infinity; such weights go to this encoder.
            for(const f32 w : params.weights) {
                if(!(w >= 0.0f && w <= std::numeric_limits<f32>::max())) {
                    encode_blocks_scalar(halves, count, params, out);
                    return;
                }
            }
            const KernelParams k = kernel_params(params);
            // A kernel keeps up to `chunk` blocks' state on the stack.
            for(u32 base = 0; base < count; base += chunk) {
                const u32 n = count - base < chunk ? count - base : chunk;
                const u16* h = halves + (static_cast<std::size_t>(base) * 48);
                u8* o = out + (static_cast<std::size_t>(base) * 16);
#if SLOP_KERNEL_SSE42
                if(isa == Isa::Sse42) { encode_bc6h_blocks_sse42(h, n, k, o); }
#endif
#if SLOP_KERNEL_AVX2
                if(isa == Isa::Avx2) { encode_bc6h_blocks_avx2(h, n, k, o); }
#endif
#if SLOP_KERNEL_AVXVNNI
                if(isa == Isa::AvxVnni) { encode_bc6h_blocks_avxvnni(h, n, k, o); }
#endif
#if SLOP_KERNEL_AVX512
                if(isa == Isa::Avx512) { encode_bc6h_blocks_avx512(h, n, k, o); }
#endif
#if SLOP_KERNEL_AVX512VNNI
                if(isa == Isa::Avx512Vnni) { encode_bc6h_blocks_avx512vnni(h, n, k, o); }
#endif
#if SLOP_KERNEL_DEFAULT
                if(isa == Isa::Default) { encode_bc6h_blocks_default(h, n, k, o); }
#endif
                static_cast<void>(isa);
                static_cast<void>(h);
                static_cast<void>(o);
            }
        }

        void write_raw(u32 mode, u32 shape, const i32 (&fields)[4][3], const u8 (&index)[16], u8* out16) { write_any(mode, shape, fields, index, out16); }

        void write_block(u32 mode, u32 shape, const Fields& fields, const std::array<u8, 16>& index, u8* out16) {
            write(Candidate{.mode = static_cast<u8>(mode), .shape = static_cast<u8>(shape), .q = fields}, index, out16);
        }

        auto decode(u32 mode, u32 shape, const Fields& fields, const std::array<u8, 16>& index, bool is_signed) -> std::array<u16, 48> {
            const Candidate c{.mode = static_cast<u8>(mode), .shape = static_cast<u8>(shape), .q = fields};
            const Palettes p = palettes_of(c, is_signed);
            const u32 mask = region_mask(modes[mode].regions, shape);
            std::array<u16, 48> out{};
            for(u32 i = 0; i < 16; ++i) {
                const u32 r = (mask >> i) & 1u;
                for(u32 ch = 0; ch < 3; ++ch) {
                    const auto v = static_cast<i32>(p[ch][(r * 8) + index[i]]);
                    out[(i * 3) + ch] = static_cast<u16>(v < 0 ? (0x8000 | -v) : v);
                }
            }
            return out;
        }

        auto field_limits(u32 bits, bool is_signed) -> std::array<i32, 2> {
            const FieldRange r = field_range(bits, is_signed);
            return {r.lo, r.hi};
        }

        auto encode_block(const u16* halves48, const Bc6hParams& params, u8* out16) -> f32 { return encode_one(halves48, params, out16); }
    }
}
