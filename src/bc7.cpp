#include "bc7.hpp"
#include "bc7_tables.hpp"

// The BC7 encoder (see bc7.hpp for the tiers).
//
// A candidate is a mode, a partition (modes 0-3 and 7) or a rotation and index selection (modes 4 and 5), the endpoint
// fields at the mode's precision and the p-bits. evaluate() is the single judge: it builds each subset's palette exactly
// as the decoder does, puts every pixel on its nearest entry (ties to the lower index), sums the squared differences
// weighted per channel, and fixes the anchors (an anchor index with its top bit set swaps the subset's endpoints and
// complements its indices: the weights are symmetric, so the decoded colours stay the same). A candidate replaces the
// best only when its error is strictly lower, and each tier runs the stages of every tier below it first, so a block's
// error never rises from one tier to the next.
//
// The decoded values and their differences are exact integers; the weighted squares are summed in f32 in a fixed order
// with no fused multiply-add (the library is built with -ffp-contract=off), so the bytes do not depend on the compiler's
// vectoriser or the instruction set. With unit weights every sum is an integer below 2^24, so the error is exact. The
// fitting (principal axes, least squares, partition ranking) is f32 as well.

#if defined(__clang__)
    #define SLOP_UNROLL _Pragma("clang loop unroll(full)")
#else
    #define SLOP_UNROLL
#endif

namespace slop::detail {
    namespace {
        using bc7::Mode;
        using bc7::modes;
        using bc7::PBits;

        // ---- Tuning ------------------------------------------------------------------------------------------------
        // SLOP_BC7_TUNABLE lets a tuning harness that compiles this file turn these into variables.
#ifndef SLOP_BC7_TUNABLE
    #define SLOP_BC7_TUNABLE constexpr
#endif

        // The error thresholds below are per pixel (the block's error over 16). Partitions are ranked by their
        // estimates (estimate_partitions), each mode by its own index count.
        //
        // Realtime: mode 6; on opaque blocks modes 4 and 5 (try_rotations' set) and mode 1 on its best partition among
        // the first realtime_rank, each when the error so far is above its gate; on blocks with alpha mode 5 and mode
        // 7; least squares on the best.
        SLOP_BC7_TUNABLE u32 realtime_passes = 1;        // least-squares passes on the best (opaque blocks)
        SLOP_BC7_TUNABLE u32 realtime_alpha_passes = 1;  // so for blocks with alpha
        SLOP_BC7_TUNABLE u32 realtime_rank = 16;         // partitions ranked for mode 1 (and mode 7)
        SLOP_BC7_TUNABLE f32 realtime_gate1 = 6.0f;      // mode 1 only when the error so far is above this
        SLOP_BC7_TUNABLE u32 realtime_45 = 6;            // try_rotations' set on opaque blocks
        SLOP_BC7_TUNABLE f32 realtime_gate45 = 4.0f;     // only when the error so far is above this
        SLOP_BC7_TUNABLE u32 realtime_order = 1;         // 1: modes 4 and 5 before mode 1
        SLOP_BC7_TUNABLE u32 realtime_alpha7 = 1;        // mode 7 on blocks with alpha
        SLOP_BC7_TUNABLE f32 realtime_gate7 = 16.0f;     // only when the error so far is above this
        // Fast: skipped when the error so far is at most fast_gate. Opaque blocks: modes 1 and 3 on their best
        // partitions among the first fast_rank2_parts, mode 0 on its best when the error is above fast_gate0, modes 4
        // and 5; blocks with alpha: modes 6, 7 and 4. Least squares (with p-bit search) on the best modes at the end.
        SLOP_BC7_TUNABLE f32 fast_gate = 1.0f;
        SLOP_BC7_TUNABLE u32 fast_parts2 = 1;           // partitions fitted per two-subset mode
        SLOP_BC7_TUNABLE u32 fast_parts3 = 1;           // so for mode 0
        SLOP_BC7_TUNABLE u32 fast_passes = 1;           // least-squares passes
        SLOP_BC7_TUNABLE u32 fast_search = 0;           // p-bit search in every fit
        SLOP_BC7_TUNABLE u32 fast_rank2_parts = 32;     // partitions ranked for the two-subset modes
        SLOP_BC7_TUNABLE f32 fast_gate0 = 24.0f;        // mode 0 only when the error so far is above this
        SLOP_BC7_TUNABLE u32 fast_refine = 1;           // 0: least squares on every fit; n: on the n best modes at the end
        SLOP_BC7_TUNABLE u32 fast_modes = 0x4B;         // bit m: mode m tried on opaque blocks (modes 0, 1, 3 and 6)
        SLOP_BC7_TUNABLE u32 fast_45 = 1;               // try_rotations' set on opaque blocks
        SLOP_BC7_TUNABLE u32 fast_refine_search = 1;    // p-bit search in those last least-squares passes
        // Balanced: skipped when the error so far is at most balanced_gate. More partitions of modes 1 and 3 (mode 7
        // and every rotation for blocks with alpha), mode 6 with p-bit search, least squares with p-bit search on the
        // best `refine` modes, then the hill climb on the best `climbs`.
        SLOP_BC7_TUNABLE f32 balanced_gate = 0.0f;
        SLOP_BC7_TUNABLE u32 balanced_parts2 = 2;       // partitions fitted per two-subset mode
        SLOP_BC7_TUNABLE u32 balanced_parts0 = 0;       // so for mode 0
        SLOP_BC7_TUNABLE u32 balanced_parts_m2 = 0;     // so for mode 2
        SLOP_BC7_TUNABLE u32 balanced_search = 0;       // p-bit search in every fit
        SLOP_BC7_TUNABLE u32 balanced_refine = 2;       // 0: least squares on every fit; n: on the n best modes
        SLOP_BC7_TUNABLE u32 balanced_passes = 2;
        SLOP_BC7_TUNABLE u32 balanced_45 = 1;           // try_rotations' set on opaque blocks
        SLOP_BC7_TUNABLE u32 balanced_climbs = 1;
        SLOP_BC7_TUNABLE u32 balanced_pairs = 0;        // the climb's paired moves
        SLOP_BC7_TUNABLE u32 balanced_rank_parts = 32;  // partitions ranked for the two-subset modes
        SLOP_BC7_TUNABLE u32 balanced_search6 = 1;      // mode 6 refitted with p-bit search
        SLOP_BC7_TUNABLE u32 balanced_refine_search = 1;
        // High: more partitions of every partitioned mode, every rotation and index selection of modes 4 and 5, least
        // squares with p-bit search on the best modes, then the hill climb on the best of different modes.
        SLOP_BC7_TUNABLE u32 high_parts2 = 4;
        SLOP_BC7_TUNABLE u32 high_parts0 = 1;
        SLOP_BC7_TUNABLE u32 high_parts_m2 = 1;
        SLOP_BC7_TUNABLE u32 high_search = 0;
        SLOP_BC7_TUNABLE u32 high_refine = 2;
        SLOP_BC7_TUNABLE u32 high_passes = 2;
        SLOP_BC7_TUNABLE u32 high_climbs = 3;
        // Production: still more partitions, with p-bit search; least squares on the best modes; the hill climb with
        // paired moves.
        SLOP_BC7_TUNABLE u32 production_parts2 = 8;
        SLOP_BC7_TUNABLE u32 production_parts0 = 4;
        SLOP_BC7_TUNABLE u32 production_parts_m2 = 4;
        SLOP_BC7_TUNABLE u32 production_passes = 2;
        SLOP_BC7_TUNABLE u32 production_search = 1;
        SLOP_BC7_TUNABLE u32 production_refine = 4;
        SLOP_BC7_TUNABLE u32 production_climbs = 4;
        SLOP_BC7_TUNABLE u32 production_pairs = 1;
        // The most sweeps of a hill climb.
        SLOP_BC7_TUNABLE u32 hill_climb_sweeps = 16;
        // Per stage: a partition is not fitted when its estimate is over this many times the best error so far (0:
        // always fitted). The estimate leaves out the endpoints' precision, so it seldom exceeds the fit's error.
        SLOP_BC7_TUNABLE f32 fast_skip = 1.0f;  // Realtime and Fast
        SLOP_BC7_TUNABLE f32 balanced_skip = 1.5f;
        SLOP_BC7_TUNABLE f32 high_skip = 1.5f;
        SLOP_BC7_TUNABLE f32 production_skip = 1.5f;

        constexpr f32 no_error = std::numeric_limits<f32>::infinity();

        using Lanes = std::array<f32, 16>;  // a value per pixel (or per field)
        using IndexLanes = std::array<i32, 16>;

        // ---- Blocks and candidates ---------------------------------------------------------------------------------

        struct Block {
            alignas(64) std::array<Lanes, 4> x = {};  // channel-major RGBA bytes
            alignas(64) Lanes alpha255 = {};          // per pixel: the alpha error of modes 0-3, w_a (255 - a)^2
            std::array<f32, 4> w = {1, 1, 1, 1};     // error weight per channel
            std::array<f32, 4> root_w = {1, 1, 1, 1};
            f32 alpha255_sum = 0;   // the alpha error of modes 0-3
            u32 channels = 0x7;     // the channels the principal axes use: RGB, and A when alpha varies
            u32 mask = 0xFF;        // the modes that may be used
            bool weighted = false;      // some channel weight is not 1
            bool weighted_rgb = false;  // some colour channel weight is not 1
            bool opaque = true;     // every alpha is 255
            bool solid = true;      // every pixel the same
            std::array<u32, 16> px = {};  // the pixels as loaded (R in the low byte)
        };

        struct Candidate {
            // No default member initialisers, so that the encoder's arrays of candidates cost nothing to set up; a
            // designated initialiser zeroes the members it leaves out.
            u8 mode;
            u8 partition;
            u8 rotation;
            u8 isel;
            std::array<std::array<u8, 4>, 6> q;  // [endpoint][field]: R G B colour fields, then the alpha field
            std::array<u8, 6> p;                 // p-bit per endpoint
        };

        // A judged candidate; the rest is meaningful only when the error is finite.
        struct Scored {
            Candidate c;
            f32 error = no_error;
            std::array<f32, 3> subset_error;
            std::array<u8, 16> index;   // colour (and alpha in modes 6 and 7)
            std::array<u8, 16> index2;  // modes 4 and 5: the alpha field's
        };

        [[nodiscard]] auto load(const u32* px, const Bc7Params& params) -> Block {
            Block b;
            b.mask = params.mode_mask == 0 ? 0xFFu : params.mode_mask;
            for(u32 c = 0; c < 4; ++c) {
                b.w[c] = params.weights[c];
                b.root_w[c] = std::sqrt(params.weights[c]);
                b.weighted = b.weighted || params.weights[c] != 1.0f;
                b.weighted_rgb = b.weighted_rgb || (c < 3 && params.weights[c] != 1.0f);
                for(u32 i = 0; i < 16; ++i) { b.x[c][i] = static_cast<f32>((px[i] >> (8 * c)) & 0xFFu); }
            }
            bool alpha_varies = false;
            for(u32 i = 0; i < 16; ++i) {
                b.opaque = b.opaque && px[i] >> 24 == 0xFFu;
                alpha_varies = alpha_varies || (px[i] >> 24) != (px[0] >> 24);
                b.solid = b.solid && px[i] == px[0];
            }
            b.channels = alpha_varies ? 0xFu : 0x7u;
            for(u32 i = 0; i < 16; ++i) { b.px[i] = px[i]; }
            for(u32 i = 0; i < 16; ++i) {
                const f32 d = 255.0f - b.x[3][i];
                b.alpha255[i] = b.w[3] * (d * d);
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

        // A subset's pixels as 1/0 lanes.
        [[nodiscard]] SLOP_INLINE auto lanes_of(u32 members) -> Lanes {
            alignas(64) Lanes m;
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) { m[i] = ((members >> i) & 1u) != 0 ? 1.0f : 0.0f; }
            return m;
        }

        // The pixels of each subset of a partition.
        [[nodiscard]] auto members_of(u32 subsets, u32 partition) -> std::array<u32, 3> {
            const bc7::Masks m = bc7::masks_of(subsets, partition);
            return {~(m.one | m.two) & 0xFFFFu, m.one, m.two};
        }

        // Which output channel each field holds: identity, or with rotation r the alpha field holds channel r - 1 and
        // that channel's colour field holds alpha (the decoder swaps them after interpolating).
        [[nodiscard]] constexpr auto perm_of(u32 rotation) -> std::array<u8, 4> {
            std::array<u8, 4> perm = {0, 1, 2, 3};
            if(rotation != 0) {
                perm[rotation - 1] = 3;
                perm[3] = static_cast<u8>(rotation - 1);
            }
            return perm;
        }

        // ---- Decoder model (bcdec / D3D) ---------------------------------------------------------------------------

        // Interpolation weights per index width, 16 lanes each (the 2- and 3-bit weights repeated).
        constexpr std::array<std::array<i32, 16>, 5> weight_lanes = [] {
            std::array<std::array<i32, 16>, 5> w{};
            for(u32 k = 0; k < 16; ++k) {
                w[2][k] = bc7::weights2[k & 3u];
                w[3][k] = weights3[k & 7u];
                w[4][k] = weights4[k];
            }
            return w;
        }();

        [[nodiscard]] constexpr auto interpolate(i32 a, i32 b, i32 weight) -> i32 { return (((64 - weight) * a) + (weight * b) + 32) >> 6; }

        // The decoded endpoints: per endpoint and field, 0..255 (255 for the alpha of modes 0-3).
        using Endpoints = std::array<std::array<i32, 4>, 6>;

        template<u32 M>
        [[nodiscard]] SLOP_INLINE auto decoded_of(const Candidate& c) -> Endpoints {
            constexpr Mode m = modes[M];
            constexpr u32 hp = m.pbits == PBits::None ? 0u : 1u;
            const auto q = std::bit_cast<std::array<u8, 24>>(c.q);
            alignas(32) std::array<i32, 24> d;
            for(u32 j = 0; j < 24; ++j) {
                const u32 field_bits = (j & 3u) < 3 ? m.color_bits : m.alpha_bits;
                const u32 n = field_bits + hp;
                const u32 code = (static_cast<u32>(q[j]) << hp) | (hp != 0 ? static_cast<u32>(c.p[j >> 2]) : 0u);
                d[j] = field_bits == 0 ? 255 : static_cast<i32>((code << (8 - n)) | (code >> ((2 * n) - 8)));
            }
            return std::bit_cast<Endpoints>(d);
        }

        [[nodiscard]] auto decoded(const Candidate& c) -> Endpoints {
            switch(c.mode) {
            case 0: return decoded_of<0>(c);
            case 1: return decoded_of<1>(c);
            case 2: return decoded_of<2>(c);
            case 3: return decoded_of<3>(c);
            case 4: return decoded_of<4>(c);
            case 5: return decoded_of<5>(c);
            case 6: return decoded_of<6>(c);
            default: return decoded_of<7>(c);
            }
        }

        // Index widths of modes 4 and 5: the colour fields' and the alpha field's.
        [[nodiscard]] constexpr auto split_bits(u32 mode, u32 isel) -> std::array<u32, 2> {
            if(mode == 4) { return isel != 0 ? std::array<u32, 2>{3, 2} : std::array<u32, 2>{2, 3}; }
            return {2, 2};
        }

        // The palettes of a candidate: [channel or field][subset * entries + entry].
        using Palette = std::array<std::array<f32, 32>, 4>;

        // Each pixel's nearest entry (pixels in vector lanes, entries unrolled) in the modes with one index set. extra
        // is added per pixel after the choice: the alpha error when the palette's alpha does not depend on the entry.
        // Unweighted when the weights of the channels compared are all 1 (the same result: the products by 1 are exact).
        template<u32 S, u32 E, bool alpha, bool weighted>
        SLOP_INLINE void nearest_joint(const Block& b, const Palette& p, bc7::Masks mk, const Lanes& extra, Lanes& best, IndexLanes& index) {
            const f32 w0 = b.w[0];
            const f32 w1 = b.w[1];
            const f32 w2 = b.w[2];
            const f32 w3 = b.w[3];
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) {
                // The subset's entries are picked with bit masks: a select between two loads becomes a gather.
                const u32 m1 = S >= 2 && ((mk.one >> i) & 1u) != 0 ? ~0u : 0u;
                const u32 m2 = S >= 3 && ((mk.two >> i) & 1u) != 0 ? ~0u : 0u;
                f32 lowest = no_error;
                i32 at = 0;
                SLOP_UNROLL
                for(u32 k = 0; k < E; ++k) {
                    const auto pick = [&](u32 ch) {
                        u32 v = std::bit_cast<u32>(p[ch][k]);
                        if constexpr(S >= 2) { v = (v & ~m1) | (std::bit_cast<u32>(p[ch][E + k]) & m1); }
                        if constexpr(S >= 3) { v = (v & ~m2) | (std::bit_cast<u32>(p[ch][(2 * E) + k]) & m2); }
                        return std::bit_cast<f32>(v);
                    };
                    const f32 d0 = pick(0) - b.x[0][i];
                    const f32 d1 = pick(1) - b.x[1][i];
                    const f32 d2 = pick(2) - b.x[2][i];
                    f32 e = 0;
                    if constexpr(weighted) {
                        e = (w0 * (d0 * d0)) + (w1 * (d1 * d1)) + (w2 * (d2 * d2));
                    } else {
                        e = (d0 * d0) + (d1 * d1) + (d2 * d2);
                    }
                    if constexpr(alpha) {
                        const f32 d3 = pick(3) - b.x[3][i];
                        if constexpr(weighted) {
                            e = e + (w3 * (d3 * d3));
                        } else {
                            e = e + (d3 * d3);
                        }
                    }
                    const bool less = e < lowest;
                    lowest = less ? e : lowest;
                    at = less ? static_cast<i32>(k) : at;
                }
                best[i] = lowest + extra[i];
                index[i] = at;
            }
        }

        // Modes 4 and 5: the colour fields' nearest entry and the alpha field's, each on its own indices. weighted: some
        // colour field's channel weight is not 1; otherwise drop (below 3) is a colour field whose weight is 0, left out
        // (alpha rotated into the colour fields of an opaque block whose alpha does not count). The alpha field's error
        // is always weighted.
        template<u32 EV, u32 ES, bool weighted, u32 drop>
        SLOP_INLINE void nearest_split(const Block& b, const Palette& p, const std::array<u8, 4>& perm, Lanes& best, IndexLanes& index, IndexLanes& index2) {
            const Lanes& x0 = b.x[perm[0]];
            const Lanes& x1 = b.x[perm[1]];
            const Lanes& x2 = b.x[perm[2]];
            const Lanes& xs = b.x[perm[3]];
            const f32 w0 = b.w[perm[0]];
            const f32 w1 = b.w[perm[1]];
            const f32 w2 = b.w[perm[2]];
            const f32 ws = b.w[perm[3]];
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) {
                f32 lowest = no_error;
                i32 at = 0;
                SLOP_UNROLL
                for(u32 k = 0; k < EV; ++k) {
                    const f32 d0 = p[0][k] - x0[i];
                    const f32 d1 = p[1][k] - x1[i];
                    const f32 d2 = p[2][k] - x2[i];
                    f32 e = 0;
                    if constexpr(weighted) {
                        e = (w0 * (d0 * d0)) + (w1 * (d1 * d1)) + (w2 * (d2 * d2));
                    } else if constexpr(drop == 0) {
                        e = (d1 * d1) + (d2 * d2);
                    } else if constexpr(drop == 1) {
                        e = (d0 * d0) + (d2 * d2);
                    } else if constexpr(drop == 2) {
                        e = (d0 * d0) + (d1 * d1);
                    } else {
                        e = (d0 * d0) + (d1 * d1) + (d2 * d2);
                    }
                    const bool less = e < lowest;
                    lowest = less ? e : lowest;
                    at = less ? static_cast<i32>(k) : at;
                }
                f32 lowest_s = no_error;
                i32 at_s = 0;
                SLOP_UNROLL
                for(u32 k = 0; k < ES; ++k) {
                    const f32 d = p[3][k] - xs[i];
                    const f32 e = ws * (d * d);
                    const bool less = e < lowest_s;
                    lowest_s = less ? e : lowest_s;
                    at_s = less ? static_cast<i32>(k) : at_s;
                }
                best[i] = lowest + lowest_s;
                index[i] = at;
                index2[i] = at_s;
            }
        }

        // The judge of every candidate in the modes with one index set (0-3, 6, 7): its exact error, its indices, its
        // anchors fixed (a subset whose anchor index has its top bit set swaps its endpoints and their p-bits and
        // complements its indices).
        template<u32 M>
        [[nodiscard]] auto evaluate_joint(const Block& b, const Candidate& c) -> Scored {
            constexpr Mode m = modes[M];
            constexpr u32 S = m.subsets;
            constexpr u32 E = 1u << m.index_bits;
            const Endpoints d = decoded_of<M>(c);
            const bc7::Masks mk = bc7::masks_of(S, c.partition);
            const std::array<i32, 16>& w = weight_lanes[m.index_bits];
            // The palette's alpha depends on the entry only when some subset's two alpha endpoints differ (and counts only
            // when its weight is not 0).
            bool alpha = false;
            if constexpr(m.alpha_bits != 0) {
                for(u32 r = 0; r < S; ++r) { alpha = alpha || d[2 * r][3] != d[(2 * r) + 1][3]; }
                alpha = alpha && b.w[3] != 0.0f;
            }
            alignas(64) Palette p;
            const u32 channels = alpha ? 4u : 3u;
            for(u32 r = 0; r < S; ++r) {
                for(u32 ch = 0; ch < channels; ++ch) {
                    const i32 a = d[2 * r][ch];
                    const i32 e = d[(2 * r) + 1][ch];
                    SLOP_VECTOR
                    for(u32 k = 0; k < E; ++k) { p[ch][(r * E) + k] = static_cast<f32>((((64 - w[k]) * a) + (w[k] * e) + 32) >> 6); }
                }
            }
            alignas(64) Lanes extra;
            if constexpr(m.alpha_bits == 0) {
                extra = b.alpha255;
            } else {
                const auto a0 = static_cast<f32>(d[0][3]);
                const auto a1 = static_cast<f32>(d[2][3]);
                const auto a2 = static_cast<f32>(d[4][3]);
                const f32 w3 = alpha ? 0.0f : b.w[3];
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) {
                    const bool in1 = S >= 2 && ((mk.one >> i) & 1u) != 0;
                    const bool in2 = S >= 3 && ((mk.two >> i) & 1u) != 0;
                    const f32 diff = (in2 ? a2 : (in1 ? a1 : a0)) - b.x[3][i];
                    extra[i] = w3 * (diff * diff);
                }
            }
            alignas(64) Lanes best;
            alignas(64) IndexLanes index;
            if(alpha) {
                if(b.weighted) {
                    nearest_joint<S, E, true, true>(b, p, mk, extra, best, index);
                } else {
                    nearest_joint<S, E, true, false>(b, p, mk, extra, best, index);
                }
            } else if(b.weighted_rgb) {
                nearest_joint<S, E, false, true>(b, p, mk, extra, best, index);
            } else {
                nearest_joint<S, E, false, false>(b, p, mk, extra, best, index);
            }
            Scored s;
            s.c = c;
            s.error = sum16(best);
            constexpr i32 top = static_cast<i32>(E) - 1;
            std::array<bool, 3> swap = {false, false, false};
            for(u32 r = 0; r < S; ++r) { swap[r] = index[bc7::anchor_of(S, c.partition, r)] > top / 2; }
            if constexpr(S == 1) {
                s.subset_error[0] = s.error;
                const bool flip = swap[0];
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { s.index[i] = static_cast<u8>(flip ? top - index[i] : index[i]); }
            } else {
                alignas(64) std::array<Lanes, 3> part;
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) {
                    const bool in1 = ((mk.one >> i) & 1u) != 0;
                    const bool in2 = S >= 3 && ((mk.two >> i) & 1u) != 0;
                    part[0][i] = in1 || in2 ? 0.0f : best[i];
                    part[1][i] = in1 ? best[i] : 0.0f;
                    part[2][i] = in2 ? best[i] : 0.0f;
                    const bool flip = in2 ? swap[2] : (in1 ? swap[1] : swap[0]);
                    s.index[i] = static_cast<u8>(flip ? top - index[i] : index[i]);
                }
                for(u32 r = 0; r < S; ++r) { s.subset_error[r] = sum16(part[r]); }
            }
            for(u32 r = 0; r < S; ++r) {
                if(swap[r]) {
                    std::swap(s.c.q[2 * r], s.c.q[(2 * r) + 1]);
                    std::swap(s.c.p[2 * r], s.c.p[(2 * r) + 1]);
                }
            }
            return s;
        }

        // The judge in modes 4 and 5: the colour fields and the alpha field each fix their own anchor (pixel 0).
        template<u32 M, u32 BV, u32 BS>
        [[nodiscard]] auto evaluate_split(const Block& b, const Candidate& c) -> Scored {
            const Endpoints d = decoded_of<M>(c);
            constexpr u32 EV = 1u << BV;
            constexpr u32 ES = 1u << BS;
            const std::array<i32, 16>& wv = weight_lanes[BV];
            const std::array<i32, 16>& ws = weight_lanes[BS];
            alignas(64) Palette p;
            for(u32 f = 0; f < 3; ++f) {
                const i32 a = d[0][f];
                const i32 e = d[1][f];
                SLOP_VECTOR
                for(u32 k = 0; k < EV; ++k) { p[f][k] = static_cast<f32>((((64 - wv[k]) * a) + (wv[k] * e) + 32) >> 6); }
            }
            {
                const i32 a = d[0][3];
                const i32 e = d[1][3];
                SLOP_VECTOR
                for(u32 k = 0; k < ES; ++k) { p[3][k] = static_cast<f32>((((64 - ws[k]) * a) + (ws[k] * e) + 32) >> 6); }
            }
            const std::array<u8, 4> perm = perm_of(c.rotation);
            alignas(64) Lanes best;
            alignas(64) IndexLanes index;
            alignas(64) IndexLanes index2;
            const f32 w0 = b.w[perm[0]];
            const f32 w1 = b.w[perm[1]];
            const f32 w2 = b.w[perm[2]];
            if(w0 == 1.0f && w1 == 1.0f && w2 == 1.0f) {
                nearest_split<EV, ES, false, 3>(b, p, perm, best, index, index2);
            } else if(w0 == 0.0f && w1 == 1.0f && w2 == 1.0f) {
                nearest_split<EV, ES, false, 0>(b, p, perm, best, index, index2);
            } else if(w0 == 1.0f && w1 == 0.0f && w2 == 1.0f) {
                nearest_split<EV, ES, false, 1>(b, p, perm, best, index, index2);
            } else if(w0 == 1.0f && w1 == 1.0f && w2 == 0.0f) {
                nearest_split<EV, ES, false, 2>(b, p, perm, best, index, index2);
            } else {
                nearest_split<EV, ES, true, 3>(b, p, perm, best, index, index2);
            }
            Scored s;
            s.c = c;
            s.error = sum16(best);
            s.subset_error[0] = s.error;
            constexpr i32 top_v = static_cast<i32>(EV) - 1;
            constexpr i32 top_s = static_cast<i32>(ES) - 1;
            const bool swap_v = index[0] > top_v / 2;
            const bool swap_s = index2[0] > top_s / 2;
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) {
                s.index[i] = static_cast<u8>(swap_v ? top_v - index[i] : index[i]);
                s.index2[i] = static_cast<u8>(swap_s ? top_s - index2[i] : index2[i]);
            }
            if(swap_v) {
                for(u32 f = 0; f < 3; ++f) { std::swap(s.c.q[0][f], s.c.q[1][f]); }
            }
            if(swap_s) { std::swap(s.c.q[0][3], s.c.q[1][3]); }
            return s;
        }

        // The judge of every candidate: its exact error, its indices, its anchors fixed.
        [[nodiscard]] auto evaluate(const Block& b, const Candidate& c) -> Scored {
#ifdef SLOP_BC7_COUNT_EVALUATIONS
            SLOP_BC7_COUNT_EVALUATIONS;
#endif
            switch(c.mode) {
            case 0: return evaluate_joint<0>(b, c);
            case 1: return evaluate_joint<1>(b, c);
            case 2: return evaluate_joint<2>(b, c);
            case 3: return evaluate_joint<3>(b, c);
            case 4: return c.isel != 0 ? evaluate_split<4, 3, 2>(b, c) : evaluate_split<4, 2, 3>(b, c);
            case 5: return evaluate_split<5, 2, 2>(b, c);
            case 6: return evaluate_joint<6>(b, c);
            default: return evaluate_joint<7>(b, c);
            }
        }

        // ---- Writer --------------------------------------------------------------------------------------------------

        template<u32 M>
        void write_mode(const Candidate& c, const std::array<u8, 16>& index, const std::array<u8, 16>& index2, u8* out16) {
            constexpr Mode m = modes[M];
            constexpr u32 ends = 2u * m.subsets;
            BitWriter128 bits;
            bits.put(1u << M, M + 1u);
            bits.put(c.partition, m.partition_bits);
            bits.put(c.rotation, m.rotation_bits);
            bits.put(c.isel, m.isel_bits);
            for(u32 f = 0; f < 3; ++f) {
                for(u32 e = 0; e < ends; ++e) { bits.put(c.q[e][f], m.color_bits); }
            }
            if constexpr(m.alpha_bits != 0) {
                for(u32 e = 0; e < ends; ++e) { bits.put(c.q[e][3], m.alpha_bits); }
            }
            if constexpr(m.pbits == PBits::Shared) {
                for(u32 r = 0; r < m.subsets; ++r) { bits.put(c.p[2 * r], 1); }
            } else if constexpr(m.pbits == PBits::Unique) {
                for(u32 e = 0; e < ends; ++e) { bits.put(c.p[e], 1); }
            }
            if constexpr(m.index2_bits == 0) {
                const u32 anchor1 = m.subsets >= 2 ? bc7::anchor_of(m.subsets, c.partition, 1) : 0u;
                const u32 anchor2 = m.subsets >= 3 ? bc7::anchor_of(m.subsets, c.partition, 2) : 0u;
                for(u32 i = 0; i < 16; ++i) {
                    const bool anchor = i == 0 || (m.subsets >= 2 && i == anchor1) || (m.subsets >= 3 && i == anchor2);
                    bits.put(index[i], m.index_bits - (anchor ? 1u : 0u));
                }
            } else {
                // The 2-bit set comes first: mode 4 with isel = 1 puts the alpha field's indices there.
                const bool swapped = M == 4 && c.isel != 0;
                const std::array<u8, 16>& primary = swapped ? index2 : index;
                const std::array<u8, 16>& secondary = swapped ? index : index2;
                for(u32 i = 0; i < 16; ++i) { bits.put(primary[i], m.index_bits - (i == 0 ? 1u : 0u)); }
                for(u32 i = 0; i < 16; ++i) { bits.put(secondary[i], m.index2_bits - (i == 0 ? 1u : 0u)); }
            }
            bits.store(out16);
        }

        void write(const Candidate& c, const std::array<u8, 16>& index, const std::array<u8, 16>& index2, u8* out16) {
            switch(c.mode) {
            case 0: write_mode<0>(c, index, index2, out16); break;
            case 1: write_mode<1>(c, index, index2, out16); break;
            case 2: write_mode<2>(c, index, index2, out16); break;
            case 3: write_mode<3>(c, index, index2, out16); break;
            case 4: write_mode<4>(c, index, index2, out16); break;
            case 5: write_mode<5>(c, index, index2, out16); break;
            case 6: write_mode<6>(c, index, index2, out16); break;
            default: write_mode<7>(c, index, index2, out16); break;
            }
        }

        // ---- Fitting -------------------------------------------------------------------------------------------------

        // Two endpoints per channel (RGBA), the values they should decode to.
        struct Line {
            std::array<f32, 4> a = {};
            std::array<f32, 4> b = {};
        };
        using Lines = std::array<Line, 3>;  // per subset

        // A line in a cache, left uninitialised until it is written.
        struct LineCache {
            std::array<f32, 4> a;
            std::array<f32, 4> b;
        };

        // The principal axis of the pixels in `members` through their mean, over the channels in chmask (weighted by
        // the channel weights): its unit direction in weighted coordinates and each pixel's projection on it.
        struct Axis {
            std::array<f32, 4> mean = {};
            std::array<f32, 4> v = {};
            alignas(64) Lanes t = {};
            f32 lo = 0;
            f32 hi = 0;
        };

        // C channels (those listed): their scatter about the mean, scaled by its trace, then a power iteration from the
        // column of the largest diagonal entry. The direction is left unnormalised: the projections divide by its
        // squared length.
        template<u32 C>
        [[nodiscard]] auto principal_axis_of(const Block& b, u32 members, const std::array<u8, 4>& list) -> Axis {
            Axis ax;
            const Lanes in = lanes_of(members);
            const f32 inv_n = 1.0f / static_cast<f32>(std::popcount(members));
            for(u32 c = 0; c < 4; ++c) {
                alignas(64) Lanes t;
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { t[i] = in[i] * b.x[c][i]; }
                ax.mean[c] = sum16(t) * inv_n;
            }
            // Weighted coordinates y = sqrt(w) (x - mean), 0 outside the subset.
            alignas(64) std::array<Lanes, C> y;
            for(u32 j = 0; j < C; ++j) {
                const u32 c = list[j];
                const f32 scale = b.root_w[c];
                const f32 mean = ax.mean[c];
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { y[j][i] = in[i] * (scale * (b.x[c][i] - mean)); }
            }
            std::array<std::array<f32, C>, C> m;
            for(u32 j = 0; j < C; ++j) {
                for(u32 k = j; k < C; ++k) {
                    alignas(64) Lanes t;
                    SLOP_VECTOR
                    for(u32 i = 0; i < 16; ++i) { t[i] = y[j][i] * y[k][i]; }
                    m[j][k] = sum16(t);
                    m[k][j] = m[j][k];
                }
            }
            f32 trace = 0;
            for(u32 j = 0; j < C; ++j) { trace += m[j][j]; }
            if(!(trace > 0.0f)) { return ax; }
            const f32 inv_trace = 1.0f / trace;
            std::array<f32, C> v;
            u32 column = 0;
            for(u32 j = 1; j < C; ++j) { column = m[j][j] > m[column][column] ? j : column; }
            for(u32 j = 0; j < C; ++j) {
                for(u32 k = 0; k < C; ++k) { m[j][k] *= inv_trace; }
            }
            for(u32 j = 0; j < C; ++j) { v[j] = m[j][column]; }
            for(u32 iteration = 0; iteration < 3; ++iteration) {
                std::array<f32, C> u{};
                for(u32 j = 0; j < C; ++j) {
                    for(u32 k = 0; k < C; ++k) { u[j] += m[j][k] * v[k]; }
                }
                v = u;
            }
            f32 vv = 0;
            for(u32 j = 0; j < C; ++j) { vv += v[j] * v[j]; }
            if(!(vv > 0.0f)) { return ax; }
            const f32 inv_vv = 1.0f / vv;
            for(u32 j = 0; j < C; ++j) { ax.v[list[j]] = v[j]; }
            alignas(64) Lanes tlo;
            alignas(64) Lanes thi;
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) {
                f32 dot = 0;
                for(u32 j = 0; j < C; ++j) { dot += y[j][i] * v[j]; }
                const f32 t = dot * inv_vv;
                ax.t[i] = t;
                tlo[i] = in[i] != 0.0f ? t : no_error;
                thi[i] = in[i] != 0.0f ? t : -no_error;
            }
            ax.lo = min16(tlo);
            ax.hi = max16(thi);
            return ax;
        }

        // The principal axis of the pixels in `members` through their mean, over the channels in chmask (2 to 4 of
        // them), weighted by the channel weights: its direction in weighted coordinates and each pixel's projection on
        // it (y ~ v t).
        [[nodiscard]] auto principal_axis(const Block& b, u32 members, u32 chmask) -> Axis {
            std::array<u8, 4> list = {};
            u32 count = 0;
            for(u32 c = 0; c < 4; ++c) {
                if(((chmask >> c) & 1u) != 0) { list[count++] = static_cast<u8>(c); }
            }
            if(count == 4) { return principal_axis_of<4>(b, members, list); }
            return count == 3 ? principal_axis_of<3>(b, members, list) : principal_axis_of<2>(b, members, list);
        }

        // The axis's extreme projections as endpoints (the channels left out sit at their mean).
        [[nodiscard]] auto line_of(const Block& b, const Axis& ax) -> Line {
            Line line{.a = ax.mean, .b = ax.mean};
            for(u32 c = 0; c < 4; ++c) {
                const f32 u = b.root_w[c] > 0.0f ? ax.v[c] / b.root_w[c] : 0.0f;
                line.a[c] = clamp_to(ax.mean[c] + (u * ax.lo), 0.0f, 255.0f);
                line.b[c] = clamp_to(ax.mean[c] + (u * ax.hi), 0.0f, 255.0f);
            }
            return line;
        }

        // The endpoints that minimise the squared error of the given weights (index weight / 64 per pixel, 0 outside
        // the subset) over the subset `in`, in the channels of chmask. False when every pixel has the same weight (the
        // system is singular); the line keeps its values then, and in the other channels.
        [[nodiscard]] auto least_squares(const Block& b, const Lanes& in, const Lanes& beta, u32 chmask, Line& line) -> bool {
            alignas(64) Lanes alpha;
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
            const f32 det = (aa * bb) - (ab * ab);
            if(!(det > 1e-4f * aa * bb)) { return false; }
            const f32 inv_det = 1.0f / det;
            for(u32 c = 0; c < 4; ++c) {
                if(((chmask >> c) & 1u) == 0) { continue; }
                const f32 xa = dot(alpha, b.x[c]);
                const f32 xb = dot(beta, b.x[c]);
                line.a[c] = clamp_to(((xa * bb) - (xb * ab)) * inv_det, 0.0f, 255.0f);
                line.b[c] = clamp_to(((xb * aa) - (xa * ab)) * inv_det, 0.0f, 255.0f);
            }
            return true;
        }

        // A candidate's decoded endpoints as lines per subset, in output channels.
        [[nodiscard]] auto decoded_lines(const Candidate& c) -> Lines {
            const Mode& m = modes[c.mode];
            const Endpoints d = decoded(c);
            const std::array<u8, 4> perm = perm_of(c.rotation);
            Lines l{};
            for(u32 r = 0; r < m.subsets; ++r) {
                for(u32 f = 0; f < 4; ++f) {
                    l[r].a[perm[f]] = static_cast<f32>(d[2 * r][f]);
                    l[r].b[perm[f]] = static_cast<f32>(d[(2 * r) + 1][f]);
                }
            }
            return l;
        }

        // ---- Quantization ----------------------------------------------------------------------------------------------

        // Per endpoint and p-bit value: the fields nearest the line's ends, and their weighted squared distance from
        // them.
        struct Quant {
            std::array<std::array<std::array<u8, 4>, 2>, 6> q;  // [endpoint][p][field]
            std::array<std::array<f32, 2>, 6> err;             // [endpoint][p]
        };

        // Lanes: endpoint, p-bit (in the modes that have them), field. The decoded values sit about evenly, so the
        // rounded estimate and its two neighbours hold the nearest field (ties to the lower). Without alpha the alpha
        // lanes are computed at the colour width and left out.
        template<u32 M>
        [[nodiscard]] auto quantize_mode(const Block& b, const std::array<u8, 4>& perm, const Lines& lines) -> Quant {
            constexpr Mode m = modes[M];
            constexpr i32 hp = m.pbits == PBits::None ? 0 : 1;
            constexpr u32 P = hp != 0 ? 2u : 1u;
            constexpr u32 L = 2u * m.subsets * P * 4u;
            constexpr i32 alpha_bits = m.alpha_bits == 0 ? static_cast<i32>(m.color_bits) : static_cast<i32>(m.alpha_bits);
            const std::array<f32, 4> wf = {b.w[perm[0]], b.w[perm[1]], b.w[perm[2]], m.alpha_bits == 0 ? 0.0f : b.w[perm[3]]};
            alignas(64) std::array<f32, L> target;
            alignas(64) std::array<f32, L> weight;
            for(u32 e = 0; e < 2u * m.subsets; ++e) {
                const std::array<f32, 4>& end = (e & 1u) != 0 ? lines[e >> 1].b : lines[e >> 1].a;
                for(u32 pb = 0; pb < P; ++pb) {
                    for(u32 f = 0; f < 4; ++f) {
                        target[(((e * P) + pb) * 4) + f] = end[perm[f]];
                        weight[(((e * P) + pb) * 4) + f] = wf[f];
                    }
                }
            }
            alignas(64) std::array<i32, L> q;
            alignas(64) std::array<f32, L> err;
            SLOP_VECTOR
            for(u32 i = 0; i < L; ++i) {
                const u32 f = i & 3u;
                const i32 pbit = hp != 0 ? static_cast<i32>((i >> 2) & 1u) : 0;
                const i32 bits = f < 3 ? static_cast<i32>(m.color_bits) : alpha_bits;
                const i32 n = bits + hp;
                const i32 top = (1 << bits) - 1;
                const f32 x = target[i] * (static_cast<f32>((1 << n) - 1) * (1.0f / 255.0f));
                const f32 estimate = hp != 0 ? (x - static_cast<f32>(pbit)) * 0.5f : x;
                const auto rounded = static_cast<i32>(std::max(estimate, 0.0f) + 0.5f);
                i32 best_q = 0;
                f32 best_e = no_error;
                SLOP_UNROLL
                for(i32 delta = -1; delta <= 1; ++delta) {
                    const i32 field = std::min(std::max(rounded + delta, 0), top);
                    const i32 code = (field << hp) | pbit;
                    const auto v = static_cast<f32>((code << (8 - n)) | (code >> ((2 * n) - 8)));
                    const f32 dv = v - target[i];
                    const f32 e = dv * dv;
                    const bool better = e < best_e;
                    best_e = better ? e : best_e;
                    best_q = better ? field : best_q;
                }
                q[i] = best_q;
                err[i] = weight[i] * best_e;
            }
            Quant out;
            for(u32 e = 0; e < 2u * m.subsets; ++e) {
                for(u32 pb = 0; pb < 2; ++pb) {
                    const u32 base = ((e * P) + (pb % P)) * 4;
                    for(u32 f = 0; f < 4; ++f) { out.q[e][pb][f] = f == 3 && m.alpha_bits == 0 ? u8{0} : static_cast<u8>(q[base + f]); }
                    out.err[e][pb] = ((err[base] + err[base + 1]) + err[base + 2]) + err[base + 3];
                }
            }
            return out;
        }

        [[nodiscard]] auto quantize(const Block& b, u32 mode, const std::array<u8, 4>& perm, const Lines& lines) -> Quant {
            switch(mode) {
            case 0: return quantize_mode<0>(b, perm, lines);
            case 1: return quantize_mode<1>(b, perm, lines);
            case 2: return quantize_mode<2>(b, perm, lines);
            case 3: return quantize_mode<3>(b, perm, lines);
            case 4: return quantize_mode<4>(b, perm, lines);
            case 5: return quantize_mode<5>(b, perm, lines);
            case 6: return quantize_mode<6>(b, perm, lines);
            default: return quantize_mode<7>(b, perm, lines);
            }
        }

        // ---- Partition ranking ---------------------------------------------------------------------------------------

        // Partition membership as 1/0 per pixel and partition, and each subset's 1/pixel count.
        struct PartitionTables {
            std::array<std::array<f32, 64>, 16> in2 = {};      // two subsets: subset 1
            std::array<std::array<f32, 64>, 16> in3a = {};     // three subsets: subset 1
            std::array<std::array<f32, 64>, 16> in3b = {};     // three subsets: subset 2
            std::array<std::array<f32, 64>, 2> inv2 = {};      // 1 / pixels, subsets 0 and 1
            std::array<std::array<f32, 64>, 3> inv3 = {};      // 1 / pixels, subsets 0, 1 and 2
            std::array<std::array<u32, 64>, 16> mask2 = {};    // the same memberships as all-ones bit masks
            std::array<std::array<u32, 64>, 16> mask3a = {};
            std::array<std::array<u32, 64>, 16> mask3b = {};
        };
        constexpr PartitionTables partition_tables = [] {
            PartitionTables t;
            for(u32 s = 0; s < 64; ++s) {
                u32 n2 = 0;
                u32 n3a = 0;
                u32 n3b = 0;
                for(u32 i = 0; i < 16; ++i) {
                    const bool a = ((bc7::partitions2[s] >> i) & 1u) != 0;
                    const bool b = ((bc7::partitions3[0][s] >> i) & 1u) != 0;
                    const bool c = ((bc7::partitions3[1][s] >> i) & 1u) != 0;
                    t.in2[i][s] = a ? 1.0f : 0.0f;
                    t.in3a[i][s] = b ? 1.0f : 0.0f;
                    t.in3b[i][s] = c ? 1.0f : 0.0f;
                    t.mask2[i][s] = a ? ~0u : 0u;
                    t.mask3a[i][s] = b ? ~0u : 0u;
                    t.mask3b[i][s] = c ? ~0u : 0u;
                    n2 += a ? 1u : 0u;
                    n3a += b ? 1u : 0u;
                    n3b += c ? 1u : 0u;
                }
                t.inv2[0][s] = 1.0f / static_cast<f32>(16 - n2);
                t.inv2[1][s] = 1.0f / static_cast<f32>(n2);
                t.inv3[0][s] = 1.0f / static_cast<f32>(16 - n3a - n3b);
                t.inv3[1][s] = 1.0f / static_cast<f32>(n3a);
                t.inv3[2][s] = 1.0f / static_cast<f32>(n3b);
            }
            return t;
        }();

        using PartitionLanes = std::array<f32, 64>;
        // Partitions by score, lowest first, ordered as they are asked for (most stages want only the first few). The
        // scores are not negative, so their bits order like them; the lowest six bits give way to the partition number,
        // which makes every key distinct and breaks near-ties toward the lower partition.
        struct Ranking {
            alignas(64) std::array<i32, 64> key;
            std::array<u8, 64> order;
            u32 count = 0;  // partitions ordered so far
            u32 size = 0;   // partitions ranked

            void reset(const PartitionLanes& score, u32 partitions) {
                SLOP_VECTOR
                for(u32 s = 0; s < 64; ++s) {
                    const i32 k = (std::bit_cast<i32>(std::max(score[s], 0.0f)) & ~63) | static_cast<i32>(s);
                    key[s] = s < partitions ? k : std::numeric_limits<i32>::max();
                }
                count = 0;
                size = partitions;
            }

            // The partition of rank r (below size).
            [[nodiscard]] auto at(u32 r) -> u32 {
                while(count <= r) {
                    i32 lowest = std::numeric_limits<i32>::max();
                    for(u32 s = 0; s < 64; ++s) { lowest = std::min(lowest, key[s]); }
                    const auto s = static_cast<u32>(lowest & 63);
                    order[count++] = static_cast<u8>(s);
                    key[s] = std::numeric_limits<i32>::max();
                }
                return order[r];
            }
        };

        // Per partition, in vector lanes: the estimated error of its fit with 2-bit and with 3-bit indices. Each
        // subset's pixels are projected on the subset's principal axis; the estimate is the scatter left off the axes
        // plus the error of snapping each projection to the nearest of the index levels spread evenly over its
        // subset's range. (Endpoint precision and p-bits are left out.)
        struct Estimates {
            alignas(64) PartitionLanes bits2;
            alignas(64) PartitionLanes bits3;
            // Each subset's principal line through its mean, over its range: per subset, channel (those of the
            // block) and end.
            alignas(64) std::array<std::array<std::array<PartitionLanes, 2>, 4>, 3> line;
        };

        // Subset r's principal axis, per partition, into dir[.][r]: two steps of power iteration from a start
        // direction (the block's axis), from the subset's moments (first moments, then the products c <= d). The axis
        // is left unnormalised (a square root would keep the loop from vectorising): inv_norm gets 1 / its squared
        // length, which turns squared projections into squared distances. Also its mean's projection on the axis; and
        // the subset's scatter left off the axis (about its mean, less the axis's Rayleigh quotient) added to off_axes.
        template<u32 C, u32 K, u32 S>
        SLOP_INLINE void subset_axis(const std::array<PartitionLanes, K>& sum, const PartitionLanes& inv_n, const std::array<f32, C>& start, u32 first,
            u32 last, u32 r, std::array<std::array<PartitionLanes, S>, C>& dir, PartitionLanes& off, PartitionLanes& inv_norm, PartitionLanes& off_axes) {
            SLOP_VECTOR
            for(u32 s = first; s < last; ++s) {
                std::array<std::array<f32, C>, C> m;
                u32 k = C;
                for(u32 c = 0; c < C; ++c) {
                    for(u32 d = c; d < C; ++d) {
                        const f32 e = sum[k++][s] - (sum[c][s] * (sum[d][s] * inv_n[s]));
                        m[c][d] = e;
                        m[d][c] = e;
                    }
                }
                f32 trace = 0;
                for(u32 c = 0; c < C; ++c) { trace += m[c][c]; }
                std::array<f32, C> e1{};
                for(u32 c = 0; c < C; ++c) {
                    for(u32 d = 0; d < C; ++d) { e1[c] += m[c][d] * start[d]; }
                }
                std::array<f32, C> e2{};
                for(u32 c = 0; c < C; ++c) {
                    for(u32 d = 0; d < C; ++d) { e2[c] += m[c][d] * e1[d]; }
                }
                // Scaled by 1 / trace, so that nothing overflows.
                const f32 inv_trace = trace > 0.0f ? 1.0f / trace : 0.0f;
                f32 norm = 0;
                for(u32 c = 0; c < C; ++c) {
                    e2[c] *= inv_trace;
                    norm += e2[c] * e2[c];
                }
                f32 quad = 0;
                for(u32 c = 0; c < C; ++c) {
                    f32 me = 0;
                    for(u32 d = 0; d < C; ++d) { me += m[c][d] * e2[d]; }
                    quad += e2[c] * me;
                }
                const f32 inv = norm > 0.0f ? 1.0f / norm : 0.0f;
                f32 o = 0;
                for(u32 c = 0; c < C; ++c) {
                    dir[c][r][s] = e2[c];
                    o += (sum[c][s] * inv_n[s]) * e2[c];
                }
                off[s] = o;
                inv_norm[s] = inv;
                off_axes[s] += std::max(trace - (quad * inv), 0.0f);
            }
        }

        // The estimates of partitions first .. last - 1 (multiples of 16), C channels (RGB, or RGBA), S subsets.
        template<u32 C, u32 S>
        void estimate_partitions(const Block& b, const Axis& axis, u32 first, u32 last, Estimates& out) {
            constexpr u32 K = C + ((C * (C + 1)) / 2);  // first moments, then the products c <= d
            const PartitionTables& tab = partition_tables;
            const auto& mk1 = S == 2 ? tab.mask2 : tab.mask3a;
            const auto& mk2 = tab.mask3b;
            const PartitionLanes* inv = S == 2 ? tab.inv2.data() : tab.inv3.data();
            std::array<f32, 4> mean = {};
            for(u32 c = 0; c < C; ++c) { mean[c] = sum16(b.x[c]) / 16.0f; }
            alignas(64) std::array<Lanes, K> v;
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) {
                std::array<f32, C> y;
                for(u32 c = 0; c < C; ++c) { y[c] = b.root_w[c] * (b.x[c][i] - mean[c]); }
                u32 k = 0;
                for(u32 c = 0; c < C; ++c) { v[k++][i] = y[c]; }
                for(u32 c = 0; c < C; ++c) {
                    for(u32 d = c; d < C; ++d) { v[k++][i] = y[c] * y[d]; }
                }
            }
            std::array<f32, K> total;
            for(u32 k = 0; k < K; ++k) { total[k] = sum16(v[k]); }
            // Per partition (in vector lanes): the moments of subsets 1 and 2, then of subset 0 (the rest).
            alignas(64) std::array<std::array<PartitionLanes, K>, S> sums;
            for(u32 r = 1; r < S; ++r) {
                const auto& in = r == 1 ? (S == 2 ? tab.in2 : tab.in3a) : tab.in3b;
                SLOP_VECTOR
                for(u32 s = first; s < last; ++s) {
                    std::array<f32, K> a{};
                    SLOP_UNROLL
                    for(u32 i = 0; i < 16; ++i) {
                        const f32 m = in[i][s];
                        for(u32 k = 0; k < K; ++k) { a[k] += m * v[k][i]; }
                    }
                    for(u32 k = 0; k < K; ++k) { sums[r][k][s] = a[k]; }
                }
            }
            for(u32 k = 0; k < K; ++k) {
                const f32 whole = total[k];
                SLOP_VECTOR
                for(u32 s = first; s < last; ++s) {
                    f32 rest = whole - sums[1][k][s];
                    if constexpr(S == 3) { rest -= sums[2][k][s]; }
                    sums[0][k][s] = rest;
                }
            }
            // The start of the power iteration: the block's principal axis (any direction when the block has none).
            std::array<f32, C> start;
            f32 length = 0;
            for(u32 c = 0; c < C; ++c) {
                start[c] = axis.v[c];
                length += start[c] * start[c];
            }
            if(!(length > 0.0f)) {
                start.fill(1.0f);
                length = static_cast<f32>(C);
            }
            const f32 inv_length = 1.0f / std::sqrt(length);
            for(u32 c = 0; c < C; ++c) { start[c] *= inv_length; }
            alignas(64) std::array<std::array<PartitionLanes, S>, C> dir;  // by channel, then subset
            alignas(64) std::array<PartitionLanes, S> off;
            alignas(64) std::array<PartitionLanes, S> inv_norm;
            alignas(64) PartitionLanes off_axes;
            for(u32 s = first; s < last; ++s) { off_axes[s] = 0.0f; }
            for(u32 r = 0; r < S; ++r) { subset_axis<C, K, S>(sums[r], inv[r], start, first, last, r, dir, off[r], inv_norm[r], off_axes); }
            // The value of the subset that holds pixel i, in partition s.
            const auto pick = [&](u32 i, u32 s, const std::array<PartitionLanes, S>& x) -> f32 {
                u32 bits = std::bit_cast<u32>(x[0][s]);
                const u32 m1 = mk1[i][s];
                bits = (bits & ~m1) | (std::bit_cast<u32>(x[1][s]) & m1);
                if constexpr(S == 3) {
                    const u32 m2 = mk2[i][s];
                    bits = (bits & ~m2) | (std::bit_cast<u32>(x[2][s]) & m2);
                }
                return std::bit_cast<f32>(bits);
            };
            // Each pixel's projection on its subset's axis, and the subsets' ranges.
            alignas(64) std::array<PartitionLanes, 16> t;
            alignas(64) std::array<PartitionLanes, S> lo;
            alignas(64) std::array<PartitionLanes, S> hi;
            SLOP_VECTOR
            for(u32 s = first; s < last; ++s) {
                std::array<f32, S> l;
                std::array<f32, S> h;
                for(u32 r = 0; r < S; ++r) {
                    l[r] = std::numeric_limits<f32>::max();
                    h[r] = std::numeric_limits<f32>::lowest();
                }
                SLOP_UNROLL
                for(u32 i = 0; i < 16; ++i) {
                    f32 p = 0;
                    for(u32 c = 0; c < C; ++c) { p += v[c][i] * pick(i, s, dir[c]); }
                    p -= pick(i, s, off);
                    t[i][s] = p;
                    const bool in1 = mk1[i][s] != 0;
                    bool in0 = !in1;
                    l[1] = in1 && p < l[1] ? p : l[1];
                    h[1] = in1 && p > h[1] ? p : h[1];
                    if constexpr(S == 3) {
                        const bool in2 = mk2[i][s] != 0;
                        in0 = in0 && !in2;
                        l[2] = in2 && p < l[2] ? p : l[2];
                        h[2] = in2 && p > h[2] ? p : h[2];
                    }
                    l[0] = in0 && p < l[0] ? p : l[0];
                    h[0] = in0 && p > h[0] ? p : h[0];
                }
                for(u32 r = 0; r < S; ++r) {
                    lo[r][s] = l[r];
                    hi[r][s] = h[r];
                }
            }
            // The principal lines, in the block's values.
            for(u32 r = 0; r < S; ++r) {
                for(u32 c = 0; c < C; ++c) {
                    const f32 inv_root = b.root_w[c] > 0.0f ? 1.0f / b.root_w[c] : 0.0f;
                    const f32 centre = mean[c];
                    SLOP_VECTOR
                    for(u32 s = first; s < last; ++s) {
                        const f32 m = centre + ((sums[r][c][s] * inv[r][s]) * inv_root);
                        const f32 u = (dir[c][r][s] * inv_norm[r][s]) * inv_root;
                        out.line[r][c][0][s] = clamp_to(m + (u * lo[r][s]), 0.0f, 255.0f);
                        out.line[r][c][1][s] = clamp_to(m + (u * hi[r][s]), 0.0f, 255.0f);
                    }
                }
            }
            // The snapping error: with 4 levels over a subset's range, a projection p is (p - lo) * scale steps from
            // its low end, and a squared step is `weight` in squared distance. 8 levels: 7/3 as many steps, each 9/49
            // as heavy.
            alignas(64) std::array<PartitionLanes, S> scale;
            alignas(64) std::array<PartitionLanes, S> base;
            alignas(64) std::array<PartitionLanes, S> weight;
            for(u32 r = 0; r < S; ++r) {
                SLOP_VECTOR
                for(u32 s = first; s < last; ++s) {
                    const f32 range = hi[r][s] - lo[r][s];
                    const f32 sc = range > 0.0f ? 3.0f / range : 0.0f;
                    const f32 step = range * (1.0f / 3.0f);
                    scale[r][s] = sc;
                    base[r][s] = lo[r][s] * sc;
                    weight[r][s] = (step * step) * inv_norm[r][s];
                }
            }
            SLOP_VECTOR
            for(u32 s = first; s < last; ++s) {
                f32 e4 = 0;
                f32 e8 = 0;
                SLOP_UNROLL
                for(u32 i = 0; i < 16; ++i) {
                    const f32 f4 = (t[i][s] * pick(i, s, scale)) - pick(i, s, base);
                    const f32 f8 = f4 * (7.0f / 3.0f);
                    const f32 w = pick(i, s, weight);
                    const f32 r4 = f4 - std::floor(f4 + 0.5f);
                    const f32 r8 = f8 - std::floor(f8 + 0.5f);
                    e4 += (r4 * r4) * w;
                    e8 += (r8 * r8) * w;
                }
                out.bits2[s] = off_axes[s] + e4;
                out.bits3[s] = off_axes[s] + (e8 * (9.0f / 49.0f));
            }
        }

        // ---- The hill climb's screen -----------------------------------------------------------------------------

        // A field of mode M decoded: q with p-bit p (when the mode has p-bits), field f (alpha is 255 without bits).
        template<u32 M>
        [[nodiscard]] constexpr auto decode_field(i32 q, u32 p, u32 f) -> i32 {
            constexpr Mode m = modes[M];
            constexpr u32 hp = m.pbits == PBits::None ? 0u : 1u;
            const u32 bits = f < 3 ? m.color_bits : m.alpha_bits;
            if(bits == 0) { return 255; }
            const u32 n = bits + hp;
            const u32 code = (static_cast<u32>(q) << hp) | (hp != 0 ? p : 0u);
            return static_cast<i32>((code << (8 - n)) | (code >> ((2 * n) - 8)));
        }

        // In the modes with one index set, moving a field of one subset's endpoints changes only that channel of that
        // subset's entries, and only that subset's error. Each pixel keeps its error in the other channels per entry of
        // its subset, so a move costs one channel per entry; the pixels still pick their nearest entries, so each
        // subset's error comes out as evaluate() gives it, but for the order of the sums when weighted (and alpha,
        // constant per pixel, is left out in modes 0-3). A move is screened in every subset at once.
        template<u32 M>
        struct FieldScreen {
            static constexpr Mode m = modes[M];
            static constexpr u32 S = m.subsets;
            static constexpr u32 E = 1u << m.index_bits;
            static constexpr u32 channels = m.alpha_bits != 0 ? 4u : 3u;
            using Errors = std::array<f32, S>;
            using Ends = std::array<i32, S>;
            alignas(64) std::array<Lanes, E> rest;  // per entry: each pixel's error in the other channels
            alignas(64) std::array<Lanes, S> in;    // per subset: 1 for its pixels, 0 for the others
            bc7::Masks mk;
            u32 field = 0;

            explicit FieldScreen(u32 partition) : mk(bc7::masks_of(S, partition)) {
                const std::array<u32, 3> members = members_of(S, partition);
                for(u32 r = 0; r < S; ++r) { in[r] = lanes_of(members[r]); }
            }

            // Pixel i's subset's value of v (subsets picked with bit masks: a select between loads becomes a gather).
            [[nodiscard]] SLOP_INLINE auto pick(u32 i, const std::array<f32, S>& v) const -> f32 {
                u32 x = std::bit_cast<u32>(v[0]);
                if constexpr(S >= 2) {
                    const u32 m1 = ((mk.one >> i) & 1u) != 0 ? ~0u : 0u;
                    x = (x & ~m1) | (std::bit_cast<u32>(v[1]) & m1);
                }
                if constexpr(S >= 3) {
                    const u32 m2 = ((mk.two >> i) & 1u) != 0 ? ~0u : 0u;
                    x = (x & ~m2) | (std::bit_cast<u32>(v[2]) & m2);
                }
                return std::bit_cast<f32>(x);
            }

            [[nodiscard]] auto sums(const Lanes& lowest) const -> Errors {
                Errors e;
                for(u32 r = 0; r < S; ++r) {
                    alignas(64) Lanes t;
                    SLOP_VECTOR
                    for(u32 i = 0; i < 16; ++i) { t[i] = in[r][i] * lowest[i]; }
                    e[r] = sum16(t);
                }
                return e;
            }

            // Field f to move, of the decoded endpoints d.
            void reset(const Block& b, const Endpoints& d, u32 f) {
                field = f;
                const std::array<i32, 16>& w = weight_lanes[m.index_bits];
                std::array<f32, 4> wc = {};
                for(u32 c = 0; c < channels; ++c) { wc[c] = c == f ? 0.0f : b.w[c]; }
                for(u32 k = 0; k < E; ++k) {
                    std::array<std::array<f32, S>, 4> entry = {};
                    for(u32 c = 0; c < channels; ++c) {
                        for(u32 r = 0; r < S; ++r) { entry[c][r] = static_cast<f32>(interpolate(d[2 * r][c], d[(2 * r) + 1][c], w[k])); }
                    }
                    alignas(64) Lanes t;  // (a local: the stores could alias the block)
                    SLOP_VECTOR
                    for(u32 i = 0; i < 16; ++i) {
                        f32 e = 0;
                        for(u32 c = 0; c < channels; ++c) {
                            const f32 diff = pick(i, entry[c]) - b.x[c][i];
                            e += wc[c] * (diff * diff);
                        }
                        t[i] = e;
                    }
                    rest[k] = t;
                }
            }

            // Each subset's error with the moved field decoding to lo[r] and hi[r] at subset r's endpoints.
            [[nodiscard]] auto error(const Block& b, const Ends& lo, const Ends& hi) const -> Errors {
                const std::array<i32, 16>& w = weight_lanes[m.index_bits];
                std::array<std::array<f32, S>, E> entry;
                for(u32 k = 0; k < E; ++k) {
                    for(u32 r = 0; r < S; ++r) { entry[k][r] = static_cast<f32>(interpolate(lo[r], hi[r], w[k])); }
                }
                const f32 wf = b.w[field];
                const Lanes& x = b.x[field];
                alignas(64) Lanes lowest;
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) {
                    f32 low = no_error;
                    SLOP_UNROLL
                    for(u32 k = 0; k < E; ++k) {
                        const f32 diff = pick(i, entry[k]) - x[i];
                        const f32 e = rest[k][i] + (wf * (diff * diff));
                        low = e < low ? e : low;
                    }
                    lowest[i] = low;
                }
                return sums(lowest);
            }

            // Each subset's error with the decoded endpoints d, in every channel.
            [[nodiscard]] auto whole(const Block& b, const Endpoints& d) const -> Errors {
                const std::array<i32, 16>& w = weight_lanes[m.index_bits];
                const std::array<f32, 4> wc = b.w;
                alignas(64) Lanes lowest;
                lowest.fill(no_error);
                for(u32 k = 0; k < E; ++k) {
                    std::array<std::array<f32, S>, 4> entry = {};
                    for(u32 c = 0; c < channels; ++c) {
                        for(u32 r = 0; r < S; ++r) { entry[c][r] = static_cast<f32>(interpolate(d[2 * r][c], d[(2 * r) + 1][c], w[k])); }
                    }
                    SLOP_VECTOR
                    for(u32 i = 0; i < 16; ++i) {
                        f32 e = 0;
                        for(u32 c = 0; c < channels; ++c) {
                            const f32 diff = pick(i, entry[c]) - b.x[c][i];
                            e += wc[c] * (diff * diff);
                        }
                        lowest[i] = e < lowest[i] ? e : lowest[i];
                    }
                }
                return sums(lowest);
            }
        };

        // ---- The encoder ---------------------------------------------------------------------------------------------

        struct Encoder {
            const Block& b;
            Scored best;
            std::array<Scored, bc7::mode_count> mode_best;
            bool have_axis = false;
            Axis axis;  // of the whole block
            Line whole;
            // The partitions ranked by estimated error: two subsets with 3-bit indices (mode 1) and with 2-bit (modes 3
            // and 7); three subsets with 3-bit (mode 0, the first 16) and with 2-bit (mode 2).
            std::array<Ranking, 4> ranks;
            f32 skip = 0.0f;  // the current stage's partition skip factor  // two subsets, by the scatter off the subsets' axes alone
            Estimates estimates2;
            Estimates estimates3;
            u32 estimated2 = 0;  // partitions estimated so far
            u32 estimated3 = 0;
            // The principal lines of the partitions' subsets, as they are needed (left uninitialised until then).
            u64 have2 = 0;
            u64 have3 = 0;
            std::array<std::array<LineCache, 2>, 64> lines2;
            std::array<std::array<LineCache, 3>, 64> lines3;
            // Per mode, the partitions (or rotation * 2 + isel) fitted: with p-bit search, or with the nearest p-bits.
            std::array<u64, bc7::mode_count> tried = {};
            std::array<u64, bc7::mode_count> tried_nearest = {};
            // Where earlier climbs ended (local optima of their moves), so a later stage does not climb them again.
            std::array<Candidate, 8> summits;
            std::array<bool, 8> summit_pairs = {};
            u32 summit_count = 0;
            u32 refined_mode = 8;  // the mode whose candidate Realtime refined

            explicit Encoder(const Block& block) : b(block) {}

            [[nodiscard]] auto allowed(u32 mode) const -> bool { return ((b.mask >> mode) & 1u) != 0; }
            // Modes 0-3 decode alpha as 255, so their error is at least that alpha error.
            [[nodiscard]] auto useful(u32 mode) const -> bool { return allowed(mode) && (mode >= 4 || b.alpha255_sum < best.error); }

            auto consider(const Candidate& c) -> Scored {
                const Scored s = evaluate(b, c);
                record(s);
                return s;
            }

            void record(const Scored& s) {
                if(s.error < mode_best[s.c.mode].error) { mode_best[s.c.mode] = s; }
                if(s.error < best.error) { best = s; }
            }

            auto block_axis() -> const Axis& {
                if(!have_axis) {
                    axis = principal_axis(b, 0xFFFFu, b.channels);
                    whole = line_of(b, axis);
                    have_axis = true;
                }
                return axis;
            }

            // Estimates partitions up to `partitions` (a multiple of 16), keeping those already estimated.
            void estimate_more(u32 subsets, u32 partitions) {
                u32& done = subsets == 2 ? estimated2 : estimated3;
                if(done >= partitions) { return; }
                Estimates& e = subsets == 2 ? estimates2 : estimates3;
                const Axis& ax = block_axis();
                if(b.channels == 0xFu) {
                    if(subsets == 2) {
                        estimate_partitions<4, 2>(b, ax, done, partitions, e);
                    } else {
                        estimate_partitions<4, 3>(b, ax, done, partitions, e);
                    }
                } else {
                    if(subsets == 2) {
                        estimate_partitions<3, 2>(b, ax, done, partitions, e);
                    } else {
                        estimate_partitions<3, 3>(b, ax, done, partitions, e);
                    }
                }
                done = partitions;
            }

            // A partitioned mode's ranking, of at least its first `partitions` partitions (rounded up to 16; mode 0
            // has only 16).
            auto ranking(u32 mode, u32 partitions = 64) -> Ranking& {
                const Mode& m = modes[mode];
                const bool three_bit = m.index_bits == 3;
                Ranking& rk = ranks[(m.subsets == 3 ? 2u : 0u) + (three_bit ? 0u : 1u)];
                const u32 n = std::min((partitions + 15u) & ~15u, mode == 0 ? 16u : 64u);
                if(rk.size >= n) { return rk; }
                estimate_more(m.subsets, n);
                const Estimates& e = m.subsets == 2 ? estimates2 : estimates3;
                rk.reset(three_bit ? e.bits3 : e.bits2, n);
                return rk;
            }

            // The principal lines of a partition's subsets (over the block's channels), cached per partition.
            [[nodiscard]] auto lines_of(u32 subsets, u32 partition) -> Lines {
                Lines l{};
                if(partition < (subsets == 2 ? estimated2 : estimated3)) {
                    // From the estimates; a constant alpha stays as it is.
                    const Estimates& e = subsets == 2 ? estimates2 : estimates3;
                    for(u32 r = 0; r < subsets; ++r) {
                        for(u32 c = 0; c < 4; ++c) {
                            const bool fitted = ((b.channels >> c) & 1u) != 0;
                            l[r].a[c] = fitted ? e.line[r][c][0][partition] : b.x[c][0];
                            l[r].b[c] = fitted ? e.line[r][c][1][partition] : b.x[c][0];
                        }
                    }
                    return l;
                }
                const std::array<u32, 3> members = members_of(subsets, partition);
                if(subsets == 2) {
                    if(((have2 >> partition) & 1u) == 0) {
                        for(u32 r = 0; r < 2; ++r) {
                            const Line line = line_of(b, principal_axis(b, members[r], b.channels));
                            lines2[partition][r] = {.a = line.a, .b = line.b};
                        }
                        have2 |= u64{1} << partition;
                    }
                    for(u32 r = 0; r < 2; ++r) { l[r] = {.a = lines2[partition][r].a, .b = lines2[partition][r].b}; }
                } else {
                    if(((have3 >> partition) & 1u) == 0) {
                        for(u32 r = 0; r < 3; ++r) {
                            const Line line = line_of(b, principal_axis(b, members[r], b.channels));
                            lines3[partition][r] = {.a = line.a, .b = line.b};
                        }
                        have3 |= u64{1} << partition;
                    }
                    for(u32 r = 0; r < 3; ++r) { l[r] = {.a = lines3[partition][r].a, .b = lines3[partition][r].b}; }
                }
                return l;
            }

            // A candidate from per-endpoint p-bit choices.
            [[nodiscard]] static auto make(u32 mode, u32 partition, u32 rotation, u32 isel, const Quant& qt, const std::array<u8, 6>& pick) -> Candidate {
                const Mode& m = modes[mode];
                Candidate c{.mode = static_cast<u8>(mode), .partition = static_cast<u8>(partition), .rotation = static_cast<u8>(rotation), .isel = static_cast<u8>(isel), .q = {}, .p = {}};
                for(u32 e = 0; e < 2u * m.subsets; ++e) {
                    c.q[e] = qt.q[e][pick[e]];
                    c.p[e] = m.pbits == PBits::None ? u8{0} : pick[e];
                }
                return c;
            }

            // The subsets of `s` whose pixels are all one colour, packed from the one-colour tables (exact for most
            // colours, where the fit's endpoints round to the nearest fields), judged against `s`.
            [[nodiscard]] auto one_colours(const Scored& s) -> Scored {
                const Mode& m = modes[s.c.mode];
                if(m.subsets < 2 || !(s.error > 0.0f)) { return s; }
                const std::array<u32, 3> members = members_of(m.subsets, s.c.partition);
                const bool alpha = m.alpha_bits != 0;
                const u32 channels = alpha ? 4u : 3u;
                std::array<const bc7::OneTable*, 4> tables = {};
                u32 combos = 4;
                switch(s.c.mode) {
                case 0: tables = {&bc7::one0_00, &bc7::one0_10, &bc7::one0_01, &bc7::one0_11}; break;
                case 1: tables = {&bc7::one1_0, &bc7::one1_1, nullptr, nullptr}; combos = 2; break;
                case 2: tables = {&bc7::one2, nullptr, nullptr, nullptr}; combos = 1; break;
                case 3: tables = {&bc7::one3_00, &bc7::one3_10, &bc7::one3_01, &bc7::one3_11}; break;
                default: tables = {&bc7::one7_00, &bc7::one7_10, &bc7::one7_01, &bc7::one7_11}; break;
                }
                const u32 compared = alpha ? 0xFFFFFFFFu : 0x00FFFFFFu;
                Candidate c = s.c;
                bool any = false;
                for(u32 r = 0; r < m.subsets; ++r) {
                    const u32 in = members[r];
                    const auto first = static_cast<u32>(std::countr_zero(in));
                    if(!(s.subset_error[r] > 0.0f)) { continue; }
                    const u32 colour = b.px[first] & compared;
                    u32 same = 0;
                    SLOP_VECTOR
                    for(u32 i = 0; i < 16; ++i) { same |= ((b.px[i] & compared) == colour ? 1u : 0u) << i; }
                    if((same & in) != in) { continue; }
                    std::array<u32, 4> v = {};
                    for(u32 ch = 0; ch < channels; ++ch) { v[ch] = static_cast<u32>(b.x[ch][first]); }
                    u32 pick = 0;
                    f32 lowest = no_error;
                    for(u32 j = 0; j < combos; ++j) {
                        f32 miss = 0;
                        for(u32 ch = 0; ch < channels; ++ch) { miss += b.w[ch] * static_cast<f32>((*tables[j])[v[ch]].miss); }
                        if(miss < lowest) {
                            lowest = miss;
                            pick = j;
                        }
                    }
                    for(u32 ch = 0; ch < channels; ++ch) {
                        const bc7::OnePair pair = (*tables[pick])[v[ch]];
                        c.q[2 * r][ch] = pair.q0;
                        c.q[(2 * r) + 1][ch] = pair.q1;
                    }
                    const auto p0 = static_cast<u8>(m.pbits == PBits::None ? 0u : (pick & 1u));
                    const auto p1 = static_cast<u8>(m.pbits == PBits::None ? 0u : (m.pbits == PBits::Shared ? pick : (pick >> 1)));
                    c.p[2 * r] = p0;
                    c.p[(2 * r) + 1] = p1;
                    any = true;
                }
                if(!any) { return s; }
                const Scored t = consider(c);
                return t.error < s.error ? t : s;
            }

            // The lines of a (mode, partition, rotation, isel) quantized: with the nearest p-bits, or (search) every
            // p-bit choice of each subset, the best of each subset combined. Every candidate is judged; the best of them
            // comes back, then its subsets of one colour packed exactly.
            auto fit(const Lines& lines, u32 mode, u32 partition, u32 rotation, u32 isel, bool search) -> Scored {
                const Mode& m = modes[mode];
                const Quant qt = quantize(b, mode, perm_of(rotation), lines);
                std::array<u8, 6> pick = {};
                if(m.pbits == PBits::None) { return one_colours(consider(make(mode, partition, rotation, isel, qt, pick))); }
                if(!search) {
                    for(u32 r = 0; r < m.subsets; ++r) {
                        const u32 e0 = 2 * r;
                        const u32 e1 = e0 + 1;
                        if(m.pbits == PBits::Shared) {
                            const u8 p = (qt.err[e0][1] + qt.err[e1][1]) < (qt.err[e0][0] + qt.err[e1][0]) ? 1 : 0;
                            pick[e0] = p;
                            pick[e1] = p;
                        } else {
                            pick[e0] = qt.err[e0][1] < qt.err[e0][0] ? 1 : 0;
                            pick[e1] = qt.err[e1][1] < qt.err[e1][0] ? 1 : 0;
                        }
                    }
                    return one_colours(consider(make(mode, partition, rotation, isel, qt, pick)));
                }
                const u32 combos = m.pbits == PBits::Shared ? 2 : 4;
                Scored winner;
                std::array<u32, 3> choice = {};
                std::array<f32, 3> choice_error = {no_error, no_error, no_error};
                for(u32 j = 0; j < combos; ++j) {
                    for(u32 r = 0; r < m.subsets; ++r) {
                        pick[2 * r] = static_cast<u8>(m.pbits == PBits::Shared ? j : (j & 1u));
                        pick[(2 * r) + 1] = static_cast<u8>(m.pbits == PBits::Shared ? j : (j >> 1));
                    }
                    const Scored s = consider(make(mode, partition, rotation, isel, qt, pick));
                    if(s.error < winner.error) { winner = s; }
                    for(u32 r = 0; r < m.subsets; ++r) {
                        if(s.subset_error[r] < choice_error[r]) {
                            choice_error[r] = s.subset_error[r];
                            choice[r] = j;
                        }
                    }
                }
                bool mixed = false;
                for(u32 r = 1; r < m.subsets; ++r) { mixed = mixed || choice[r] != choice[0]; }
                if(mixed) {
                    for(u32 r = 0; r < m.subsets; ++r) {
                        const u32 j = choice[r];
                        pick[2 * r] = static_cast<u8>(m.pbits == PBits::Shared ? j : (j & 1u));
                        pick[(2 * r) + 1] = static_cast<u8>(m.pbits == PBits::Shared ? j : (j >> 1));
                    }
                    const Scored s = consider(make(mode, partition, rotation, isel, qt, pick));
                    if(s.error < winner.error) { winner = s; }
                }
                return one_colours(winner);
            }

            // Least squares from the indices of `s`, in its mode, partition and rotation, while that improves it.
            void refine(Scored s, u32 passes, bool search) {
                const Mode& m = modes[s.c.mode];
                for(u32 pass = 0; pass < passes; ++pass) {
                    if(s.error == no_error || !(s.error > 0.0f)) { return; }
                    Lines l = decoded_lines(s.c);
                    bool any = false;
                    if(m.index2_bits == 0) {
                        // Alpha only where it is encoded and varies; an opaque block's alpha ends stay at 255.
                        const u32 ls_channels = m.alpha_bits != 0 && !b.opaque ? 0xFu : 0x7u;
                        if(m.alpha_bits != 0 && b.opaque) {
                            for(u32 r = 0; r < m.subsets; ++r) {
                                l[r].a[3] = 255.0f;
                                l[r].b[3] = 255.0f;
                            }
                        }
                        const std::array<i32, 16>& w = weight_lanes[m.index_bits];
                        const std::array<u32, 3> members = members_of(m.subsets, s.c.partition);
                        for(u32 r = 0; r < m.subsets; ++r) {
                            const Lanes in = lanes_of(members[r]);
                            alignas(64) Lanes beta;
                            for(u32 i = 0; i < 16; ++i) { beta[i] = in[i] * (static_cast<f32>(w[s.index[i]]) * (1.0f / 64.0f)); }
                            any = least_squares(b, in, beta, ls_channels, l[r]) || any;
                        }
                    } else {
                        const auto [bits_v, bits_s] = split_bits(s.c.mode, s.c.isel);
                        const std::array<i32, 16>& wv = weight_lanes[bits_v];
                        const std::array<i32, 16>& ws = weight_lanes[bits_s];
                        const std::array<u8, 4> perm = perm_of(s.c.rotation);
                        const Lanes in = lanes_of(0xFFFFu);
                        alignas(64) Lanes beta;
                        for(u32 i = 0; i < 16; ++i) { beta[i] = static_cast<f32>(wv[s.index[i]]) * (1.0f / 64.0f); }
                        any = least_squares(b, in, beta, 0xFu & ~(1u << perm[3]), l[0]) || any;
                        for(u32 i = 0; i < 16; ++i) { beta[i] = static_cast<f32>(ws[s.index2[i]]) * (1.0f / 64.0f); }
                        any = least_squares(b, in, beta, 1u << perm[3], l[0]) || any;
                    }
                    if(!any) { return; }
                    const Scored t = fit(l, s.c.mode, s.c.partition, s.c.rotation, s.c.isel, search);
                    if(!(t.error < s.error)) { return; }
                    s = t;
                }
            }

            // A partitioned mode on a partition's principal lines, then least squares; each (mode, partition) once per
            // p-bit policy.
            void try_partition(u32 mode, u32 partition, bool search, u32 passes) {
                const Mode& m = modes[mode];
                const u64 bit = u64{1} << partition;
                const bool exhaustive = search || m.pbits == PBits::None;
                if((tried[mode] & bit) != 0 || (!exhaustive && (tried_nearest[mode] & bit) != 0)) { return; }
                // The estimate leaves out the endpoints' precision, so it is seldom above the error of the fit: past the
                // best error so far, the fit would rarely win.
                if(skip != 0.0f && partition < (m.subsets == 2 ? estimated2 : estimated3)) {
                    const Estimates& e = m.subsets == 2 ? estimates2 : estimates3;
                    const f32 estimate = m.index_bits == 3 ? e.bits3[partition] : e.bits2[partition];
                    if(!(estimate < best.error * skip)) { return; }
                }
                if(exhaustive) { tried[mode] |= bit; }
                tried_nearest[mode] |= bit;
                const Scored s = fit(lines_of(m.subsets, partition), mode, partition, 0, 0, search);
                refine(s, passes, search);
            }

            // The best `count` partitions of a mode in ranking order (mode 0 has only the first 16).
            void try_partitions(u32 mode, u32 count, bool search, u32 passes) {
                if(!useful(mode)) { return; }
                Ranking& rk = ranking(mode);
                for(u32 r = 0; r < count && r < rk.size; ++r) { try_partition(mode, rk.at(r), search, passes); }
            }

            // Mode 4 or 5 with a rotation and index selection: the other channels on their principal axis, the
            // rotated channel on its range; then least squares.
            void try_rotation(u32 mode, u32 rotation, u32 isel, u32 passes) {
                if(!allowed(mode)) { return; }
                const u64 bit = u64{1} << ((rotation * 2) + isel);
                if((tried[mode] & bit) != 0) { return; }
                tried[mode] |= bit;
                tried_nearest[mode] |= bit;
                const std::array<u8, 4> perm = perm_of(rotation);
                const u32 scalar = perm[3];
                Lines l{};
                l[0] = line_of(b, principal_axis(b, 0xFFFFu, b.channels & ~(1u << scalar)));
                l[0].a[scalar] = min16(b.x[scalar]);
                l[0].b[scalar] = max16(b.x[scalar]);
                const Scored s = fit(l, mode, 0, rotation, isel, false);
                refine(s, passes, false);
            }

            // Modes 4 and 5 on an opaque block, as the bits of `set` say. 1: mode 5 with the stray channel (the one
            // farthest off the block's axis) rotated into alpha; 2: mode 4 so, the stray channel on 3-bit indices; 4:
            // mode 4 so, on 2-bit; 8: mode 5 without rotation; 16: mode 4 without rotation, colour on 3-bit indices.
            void try_rotations(u32 set, u32 passes) {
                if(set == 0) { return; }
                const u32 rotation = stray_channel() + 1;
                if((set & 1u) != 0) { try_rotation(5, rotation, 0, passes); }
                if((set & 2u) != 0) { try_rotation(4, rotation, 0, passes); }
                if((set & 4u) != 0) { try_rotation(4, rotation, 1, passes); }
                if((set & 8u) != 0) { try_rotation(5, 0, 0, passes); }
                if((set & 16u) != 0) { try_rotation(4, 0, 1, passes); }
            }

            // Mode 6 on the block's principal line, then least squares.
            void try_mode6(bool search, u32 passes) {
                if(!allowed(6)) { return; }
                const bool exhaustive = search;
                if((tried[6] & 1u) != 0 || (!exhaustive && (tried_nearest[6] & 1u) != 0)) { return; }
                if(exhaustive) { tried[6] |= 1u; }
                tried_nearest[6] |= 1u;
                (void)block_axis();
                Lines l{};
                l[0] = whole;
                const Scored s = fit(l, 6, 0, 0, 0, search);
                refine(s, passes, search);
            }

            // For modes 4 and 5 on opaque blocks: the colour channel that strays furthest from the block's principal
            // axis, which gains most from its own indices.
            [[nodiscard]] auto stray_channel() -> u32 {
                const Axis& ax = block_axis();
                u32 worst = 0;
                f32 worst_error = -1.0f;
                for(u32 c = 0; c < 3; ++c) {
                    alignas(64) Lanes t;
                    SLOP_VECTOR
                    for(u32 i = 0; i < 16; ++i) {
                        const f32 y = b.root_w[c] * (b.x[c][i] - ax.mean[c]);
                        const f32 r = y - (ax.v[c] * ax.t[i]);
                        t[i] = r * r;
                    }
                    const f32 e = sum16(t);
                    if(e > worst_error) {
                        worst_error = e;
                        worst = c;
                    }
                }
                return worst;
            }

            // Moves of one or both fields of an endpoint pair's channel by one step, and flips of p-bits, in a fixed
            // order, keeping every move that lowers the error, until a sweep finds none.
            void hill_climb(const Scored& start, bool pairs) {
                if(start.error == no_error || !(start.error > 0.0f)) { return; }
                for(u32 k = 0; k < summit_count; ++k) {
                    const Candidate& c = summits[k];
                    if(c.mode == start.c.mode && c.partition == start.c.partition && c.rotation == start.c.rotation && c.isel == start.c.isel &&
                        c.q == start.c.q && c.p == start.c.p && (summit_pairs[k] || !pairs)) {
                        return;
                    }
                }
                Candidate summit;
                if(!climbed(start, pairs, summit)) { return; }  // stopped by the sweep limit: not a local optimum
                constexpr u32 most = static_cast<u32>(std::tuple_size_v<decltype(summits)>);
                const u32 k = summit_count < most ? summit_count++ : most - 1;
                summits[k] = summit;
                summit_pairs[k] = pairs;
            }

            // Moves of one or both fields of an endpoint pair by one step, and flips of p-bits, in a fixed order, each
            // judged and kept when it lowers the error, until a sweep keeps none. (A move that raises the error of its
            // fields with the indices kept often wins once the pixels pick new indices, so the screen re-picks them.)
            [[nodiscard]] auto climbed(const Scored& s, bool pairs, Candidate& summit) -> bool {
                switch(s.c.mode) {
                case 0: return climbed_joint<0>(s, pairs, summit);
                case 1: return climbed_joint<1>(s, pairs, summit);
                case 2: return climbed_joint<2>(s, pairs, summit);
                case 3: return climbed_joint<3>(s, pairs, summit);
                case 6: return climbed_joint<6>(s, pairs, summit);
                case 7: return climbed_joint<7>(s, pairs, summit);
                default: return climbed_split(s, pairs, summit);
                }
            }

            static constexpr std::array<std::array<i32, 2>, 8> climb_moves = {{{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}}};

            // The subsets are independent (a move changes only its own subset's error), so every move is screened in
            // all of them at once and kept in those it improves; the summit is judged once.
            template<u32 M>
            [[nodiscard]] auto climbed_joint(const Scored& start, bool pairs, Candidate& summit) -> bool {
                constexpr Mode m = modes[M];
                constexpr u32 S = m.subsets;
                using Screen = FieldScreen<M>;
                const u32 move_count = pairs ? 8u : 4u;
                // Opaque blocks keep alpha at 255 in modes 6 and 7: moving it cannot help.
                const u32 fields = m.alpha_bits != 0 && !b.opaque ? 4u : 3u;
                // The steps of a sweep: each field's moves, then the p-bit flips. A step's outcome depends only on the
                // candidate, so once a full cycle of steps has kept nothing the climb is at a summit, without finishing
                // the sweep.
                const u32 steps = fields + (m.pbits != PBits::None ? 1u : 0u);
                const u32 limit = hill_climb_sweeps * steps;
                Candidate c = start.c;
                Screen screen{c.partition};
                u32 quiet = 0;
                for(u32 n = 0, step = 0; n < limit && quiet < steps; ++n, step = step + 1 == steps ? 0 : step + 1) {
                    bool changed = false;
                    if(step < fields) {
                        const u32 f = step;
                        const i32 top = (1 << (f < 3 ? m.color_bits : m.alpha_bits)) - 1;
                        const Endpoints d = decoded_of<M>(c);
                        screen.reset(b, d, f);
                        typename Screen::Ends lo;
                        typename Screen::Ends hi;
                        for(u32 r = 0; r < S; ++r) {
                            lo[r] = d[2 * r][f];
                            hi[r] = d[(2 * r) + 1][f];
                        }
                        typename Screen::Errors current = screen.error(b, lo, hi);
                        for(u32 mv = 0; mv < move_count; ++mv) {
                            typename Screen::Ends lo2 = lo;
                            typename Screen::Ends hi2 = hi;
                            std::array<bool, S> moved = {};
                            bool any = false;
                            for(u32 r = 0; r < S; ++r) {
                                const i32 qa = c.q[2 * r][f] + climb_moves[mv][0];
                                const i32 qb = c.q[(2 * r) + 1][f] + climb_moves[mv][1];
                                if(qa < 0 || qb < 0 || qa > top || qb > top || !(current[r] > 0.0f)) { continue; }
                                lo2[r] = decode_field<M>(qa, c.p[2 * r], f);
                                hi2[r] = decode_field<M>(qb, c.p[(2 * r) + 1], f);
                                moved[r] = true;
                                any = true;
                            }
                            if(!any) { continue; }
                            const typename Screen::Errors e = screen.error(b, lo2, hi2);
                            for(u32 r = 0; r < S; ++r) {
                                if(!moved[r] || !(e[r] < current[r])) { continue; }
                                c.q[2 * r][f] = static_cast<u8>(c.q[2 * r][f] + climb_moves[mv][0]);
                                c.q[(2 * r) + 1][f] = static_cast<u8>(c.q[(2 * r) + 1][f] + climb_moves[mv][1]);
                                lo[r] = lo2[r];
                                hi[r] = hi2[r];
                                current[r] = e[r];
                                changed = true;
                            }
                        }
                    } else if constexpr(m.pbits != PBits::None) {
                        // p-bit flips, screened by each subset's error in every channel.
                        typename Screen::Errors current = screen.whole(b, decoded_of<M>(c));
                        const u32 flips = m.pbits == PBits::Unique ? 2u : 1u;
                        for(u32 e = 0; e < flips; ++e) {
                            Candidate t = c;
                            for(u32 r = 0; r < S; ++r) {
                                if(m.pbits == PBits::Unique) {
                                    t.p[(2 * r) + e] ^= 1u;
                                } else {
                                    t.p[2 * r] ^= 1u;
                                    t.p[(2 * r) + 1] ^= 1u;
                                }
                            }
                            const typename Screen::Errors flipped = screen.whole(b, decoded_of<M>(t));
                            for(u32 r = 0; r < S; ++r) {
                                if(!(flipped[r] < current[r])) { continue; }
                                c.p[2 * r] = t.p[2 * r];
                                c.p[(2 * r) + 1] = t.p[(2 * r) + 1];
                                current[r] = flipped[r];
                                changed = true;
                            }
                        }
                    }
                    quiet = changed ? 0u : quiet + 1;
                }
                (void)consider(c);
                summit = c;
                return quiet >= steps;
            }

            // Modes 4 and 5: every move judged by evaluate(); done once a full cycle of fields keeps nothing.
            [[nodiscard]] auto climbed_split(Scored s, bool pairs, Candidate& summit) -> bool {
                const Mode& m = modes[s.c.mode];
                const u32 move_count = pairs ? 8u : 4u;
                const u32 limit = hill_climb_sweeps * 4;
                u32 quiet = 0;
                for(u32 n = 0; n < limit && quiet < 4 && s.error > 0.0f; ++n) {
                    const u32 f = n & 3u;
                    const i32 top = (1 << (f < 3 ? m.color_bits : m.alpha_bits)) - 1;
                    bool changed = false;
                    for(u32 mv = 0; mv < move_count; ++mv) {
                        Candidate c = s.c;
                        const i32 qa = c.q[0][f] + climb_moves[mv][0];
                        const i32 qb = c.q[1][f] + climb_moves[mv][1];
                        if(qa < 0 || qb < 0 || qa > top || qb > top) { continue; }
                        c.q[0][f] = static_cast<u8>(qa);
                        c.q[1][f] = static_cast<u8>(qb);
                        const Scored t = consider(c);
                        if(t.error < s.error) {
                            s = t;
                            changed = true;
                        }
                    }
                    quiet = changed ? 0u : quiet + 1;
                }
                summit = s.c;
                return quiet >= 4 || !(s.error > 0.0f);
            }

            // The best candidates of different modes, best first.
            [[nodiscard]] auto modes_by_error() const -> std::array<u8, bc7::mode_count> {
                std::array<u8, bc7::mode_count> list = {0, 1, 2, 3, 4, 5, 6, 7};
                for(u32 i = 1; i < bc7::mode_count; ++i) {
                    const u8 mode = list[i];
                    const f32 error = mode_best[mode].error;
                    u32 j = i;
                    while(j > 0 && mode_best[list[j - 1]].error > error) {
                        list[j] = list[j - 1];
                        --j;
                    }
                    list[j] = mode;
                }
                return list;
            }

            void refine_modes(u32 passes) {
                for(u32 mode = 0; mode < bc7::mode_count; ++mode) {
                    if(mode_best[mode].error < no_error) { refine(mode_best[mode], passes, true); }
                }
            }

            void climb_best(u32 count, bool pairs) {
                const auto list = modes_by_error();
                for(u32 r = 0; r < count && r < bc7::mode_count; ++r) {
                    if(mode_best[list[r]].error == no_error) { break; }
                    hill_climb(mode_best[list[r]], pairs);
                }
            }

            // ---- Stages ------------------------------------------------------------------------------------------
            // Each returns whether the block is finished (its error is 0): later stages cannot improve it.

            [[nodiscard]] auto solid_candidate() const -> Candidate {
                Candidate c{.mode = 5, .partition = 0, .rotation = 0, .isel = 0, .q = {}, .p = {}};
                for(u32 f = 0; f < 3; ++f) {
                    const bc7::SolidPair pair = bc7::solid5[static_cast<u32>(b.x[f][0])];
                    c.q[0][f] = pair.q0;
                    c.q[1][f] = pair.q1;
                }
                c.q[0][3] = static_cast<u8>(b.x[3][0]);
                c.q[1][3] = c.q[0][3];
                return c;
            }

            // When the mask leaves out every mode Realtime tries: the first allowed of 6, 5, 1, 3, 4, 7, 0, 2.
            void fallback() {
                for(const u32 mode : {6u, 5u, 1u, 3u, 4u, 7u, 0u, 2u}) {
                    if(!allowed(mode)) { continue; }
                    if(mode == 6) {
                        try_mode6(false, realtime_passes);
                    } else if(mode == 4 || mode == 5) {
                        try_rotation(mode, 0, 0, realtime_passes);
                    } else {
                        try_partition(mode, ranking(mode).at(0), false, realtime_passes);
                    }
                    return;
                }
            }

            auto stage_realtime() -> bool {
                skip = fast_skip;
                if(b.solid && allowed(5)) {
                    consider(solid_candidate());
                    if(best.error == 0.0f) { return true; }
                }
                // Each mode fitted once, least squares on the better.
                try_mode6(false, 0);
                if(b.opaque) {
                    if(realtime_order != 0 && best.error > realtime_gate45 * 16.0f) { try_rotations(realtime_45, 0); }
                    if(useful(1) && best.error > realtime_gate1 * 16.0f) {
                        try_partition(1, ranking(1, realtime_rank).at(0), false, 0);
                    }
                    if(realtime_order == 0 && best.error > realtime_gate45 * 16.0f) { try_rotations(realtime_45, 0); }
                } else {
                    try_rotation(5, 0, 0, 0);
                    if(realtime_alpha7 != 0 && allowed(7) && best.error > realtime_gate7 * 16.0f) { try_partition(7, ranking(7, realtime_rank).at(0), false, 0); }
                }
                if(best.error == no_error) { fallback(); }
                const u32 passes = b.opaque ? realtime_passes : realtime_alpha_passes;
                if(passes != 0) {
                    refined_mode = best.c.mode;
                    refine(best, passes, false);
                }
                return best.error == 0.0f;
            }

            auto stage_fast() -> bool {
                if(best.error <= fast_gate * 16.0f) { return false; }
                const bool search = fast_search != 0;
                const u32 passes = fast_refine == 0 ? fast_passes : 0u;
                if(fast_refine == 0) {
                    // The candidates Realtime fitted but did not refine.
                    for(const u32 mode : {6u, 1u, 5u}) {
                        if(mode != refined_mode && mode_best[mode].error < no_error) { refine(mode_best[mode], fast_passes, false); }
                    }
                }
                if(b.opaque) {
                    if(((fast_modes >> 6) & 1u) != 0) { try_mode6(search, passes); }
                    for(u32 r = 0; r < fast_parts2; ++r) {
                        if(((fast_modes >> 1) & 1u) != 0 && useful(1)) { try_partition(1, ranking(1, fast_rank2_parts).at(r), search, passes); }
                        if(((fast_modes >> 3) & 1u) != 0 && useful(3)) { try_partition(3, ranking(3, fast_rank2_parts).at(r), search, passes); }
                    }
                    if((fast_modes & 1u) != 0 && best.error > fast_gate0 * 16.0f) { try_partitions(0, fast_parts3, search, passes); }
                    try_rotations(fast_45, passes);
                } else {
                    try_mode6(search, passes);
                    if(allowed(7)) {
                        for(u32 r = 0; r < fast_parts2; ++r) { try_partition(7, ranking(7, fast_rank2_parts).at(r), search, passes); }
                    }
                    try_rotation(4, 0, 0, passes);
                    try_rotation(4, 0, 1, passes);
                }
                if(fast_refine != 0) {
                    const auto list = modes_by_error();
                    for(u32 r = 0; r < fast_refine && mode_best[list[r]].error < no_error; ++r) {
                        if(list[r] != refined_mode || r > 0 || fast_refine_search != 0) { refine(mode_best[list[r]], fast_passes, fast_refine_search != 0); }
                    }
                }
                return best.error == 0.0f;
            }

            // The best `count` modes so far refined: least squares, with p-bit search or not.
            void refine_best(u32 count, u32 passes, bool search) {
                const auto list = modes_by_error();
                for(u32 r = 0; r < count && r < bc7::mode_count && mode_best[list[r]].error < no_error; ++r) { refine(mode_best[list[r]], passes, search); }
            }

            SLOP_NOINLINE auto stage_balanced() -> bool {
                skip = balanced_skip;
                if(best.error <= balanced_gate * 16.0f) { return false; }
                const bool search = balanced_search != 0;
                const u32 passes = balanced_refine == 0 ? balanced_passes : 0u;
                if(b.opaque) {
                    for(u32 r = 0; r < balanced_parts2; ++r) {
                        if(useful(1)) { try_partition(1, ranking(1, balanced_rank_parts).at(r), search, passes); }
                        if(useful(3)) { try_partition(3, ranking(3, balanced_rank_parts).at(r), search, passes); }
                    }
                    if(balanced_parts0 != 0 && useful(0)) {
                        try_partitions(0, balanced_parts0, search, passes);
                    }
                    if(balanced_parts_m2 != 0 && useful(2)) {
                        try_partitions(2, balanced_parts_m2, search, passes);
                    }
                    try_rotations(balanced_45, passes);
                } else {
                    try_partitions(7, balanced_parts2, search, passes);
                    for(u32 rotation = 0; rotation < 4; ++rotation) {
                        try_rotation(5, rotation, 0, passes);
                        try_rotation(4, rotation, 0, passes);
                    }
                    // Nearly opaque blocks can still do well in the opaque modes.
                    try_partitions(1, balanced_parts2, search, passes);
                    try_partitions(3, balanced_parts2, search, passes);
                }
                try_mode6(balanced_search6 != 0, passes);
                if(balanced_refine != 0) { refine_best(balanced_refine, balanced_passes, balanced_refine_search != 0); }
                climb_best(balanced_climbs, balanced_pairs != 0);
                return best.error == 0.0f;
            }

            SLOP_NOINLINE auto stage_high() -> bool {
                skip = high_skip;
                const bool search = high_search != 0;
                const u32 passes = high_refine == 0 ? high_passes : 0u;
                if(b.opaque) {
                    try_partitions(1, high_parts2, search, passes);
                    try_partitions(3, high_parts2, search, passes);
                    if(high_parts0 != 0 && useful(0)) {
                        try_partitions(0, high_parts0, search, passes);
                    }
                    if(high_parts_m2 != 0 && useful(2)) {
                        try_partitions(2, high_parts_m2, search, passes);
                    }
                } else {
                    try_partitions(7, high_parts2, search, passes);
                    try_partitions(1, balanced_parts2, search, passes);
                    try_partitions(3, balanced_parts2, search, passes);
                }
                for(u32 rotation = 0; rotation < 4; ++rotation) {
                    try_rotation(5, rotation, 0, passes);
                    try_rotation(4, rotation, 0, passes);
                    try_rotation(4, rotation, 1, passes);
                }
                if(high_refine != 0) { refine_best(high_refine, high_passes, true); }
                climb_best(high_climbs, false);
                return best.error == 0.0f;
            }

            SLOP_NOINLINE void stage_production() {
                skip = production_skip;
                const bool search = production_search != 0;
                const u32 passes = production_refine == 0 ? production_passes : 0u;
                try_partitions(1, production_parts2, search, passes);
                try_partitions(3, production_parts2, search, passes);
                try_partitions(7, production_parts2, search, passes);
                try_partitions(0, production_parts0, search, passes);
                try_partitions(2, production_parts_m2, search, passes);
                if(production_refine != 0) { refine_best(production_refine, production_passes, true); }
                climb_best(production_climbs, production_pairs != 0);
            }

            void run(Tier tier) {
                if(stage_realtime() || tier < Tier::Fast) { return; }
                if(stage_fast() || tier < Tier::Balanced) { return; }
                if(stage_balanced() || tier < Tier::High) { return; }
                if(stage_high() || tier < Tier::Production) { return; }
                stage_production();
            }
        };

        [[nodiscard]] auto encode_one(const u32* pixels16, const Bc7Params& params, u8* out16) -> f32 {
            const Block block = load(pixels16, params);
            Encoder encoder{block};
            encoder.run(params.tier);
            const Scored& best = encoder.best;
            write(best.c, best.index, best.index2, out16);
            return best.error;
        }
    }

    void encode_bc7_blocks(const u32* pixels, u32 count, const Bc7Params& params, u8* out) {
        for(u32 b = 0; b < count; ++b) { (void)encode_one(pixels + (static_cast<std::size_t>(b) * 16), params, out + (static_cast<std::size_t>(b) * 16)); }
    }

    namespace bc7 {
        namespace {
            [[nodiscard]] auto candidate_of(const Contents& c) -> Candidate {
                return Candidate{.mode = c.mode, .partition = c.partition, .rotation = c.rotation, .isel = c.isel, .q = c.q, .p = c.p};
            }
        }

        void write_block(const Contents& c, u8* out16) { write(candidate_of(c), c.index, c.index2, out16); }

        auto decode(const Contents& c) -> std::array<u8, 64> {
            const Candidate cand = candidate_of(c);
            const Mode& m = modes[c.mode];
            const Endpoints d = decoded(cand);
            const std::array<u32, 3> members = members_of(m.subsets, c.partition);
            std::array<u8, 64> out{};
            for(u32 i = 0; i < 16; ++i) {
                std::array<i32, 4> field{};
                if(m.index2_bits == 0) {
                    u32 r = 0;
                    while(((members[r] >> i) & 1u) == 0) { ++r; }
                    const i32 w = weight_lanes[m.index_bits][c.index[i]];
                    for(u32 f = 0; f < 4; ++f) { field[f] = interpolate(d[2 * r][f], d[(2 * r) + 1][f], w); }
                } else {
                    const auto [bits_v, bits_s] = split_bits(c.mode, c.isel);
                    const i32 wv = weight_lanes[bits_v][c.index[i]];
                    const i32 ws = weight_lanes[bits_s][c.index2[i]];
                    for(u32 f = 0; f < 3; ++f) { field[f] = interpolate(d[0][f], d[1][f], wv); }
                    field[3] = interpolate(d[0][3], d[1][3], ws);
                }
                const std::array<u8, 4> perm = perm_of(c.rotation);
                for(u32 f = 0; f < 4; ++f) { out[(i * 4) + perm[f]] = static_cast<u8>(field[f]); }
            }
            return out;
        }

        auto encode_block(const u32* pixels16, const Bc7Params& params, u8* out16) -> f32 { return encode_one(pixels16, params, out16); }
    }
}
