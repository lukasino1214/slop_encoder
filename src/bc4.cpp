#include "bc4.hpp"

// The single-channel encoder of BC4, BC5 and BC3's alpha (see bc4.hpp for the tiers).
//
// Every candidate endpoint pair is judged by its exact decoded error: the decoder's palette, then each pixel's squared
// distance to its nearest entry. The stages only propose pairs. A pair replaces the best one only when its error is
// strictly lower (ties keep the earlier pair), and a tier runs the stages of every tier below it and then its own, so a
// block's error never rises from one tier to the next. Everything is integer arithmetic except one f32 division per
// least-squares endpoint, so the bytes do not depend on the compiler's vectoriser or the instruction set.
//
// Two evaluators compute the same errors:
//   - fit_of() / error_of() take one pair, with the 16 pixels in vector lanes (single candidates, and the winner's
//     indices).
//   - row() takes every pair of one mode and span d = |e0 - e1| over a range of base endpoints (e1 in the 8-value
//     mode, e0 in the 6-value mode). The D3D weights of each interpolant sum to 65536, so a palette is its base
//     endpoint plus offsets that depend on d alone, and a pixel's error along the row is one table of d read at an
//     offset. The candidates sit in vector lanes, at a few operations per pair; the searches are made of rows.

// Marks a loop that should stay one vector operation per iteration instead of being unrolled first.
#if defined(__clang__)
    #define SLOP_VECTOR _Pragma("clang loop unroll(disable)")
#else
    #define SLOP_VECTOR
#endif
// For the small evaluators on the Realtime path, and to keep a large frame out of its caller.
#if defined(_MSC_VER) && !defined(__clang__)
    #define SLOP_INLINE __forceinline
    #define SLOP_NOINLINE __declspec(noinline)
#else
    #define SLOP_INLINE [[gnu::always_inline]] inline
    #define SLOP_NOINLINE [[gnu::noinline]]
#endif

namespace slop::detail {
    namespace {
        // ---- Tuning ------------------------------------------------------------------------------------------------

        // A search region around a range [l, h] of the block's values, as rows of spans d and base endpoints. In
        // quarters of the palette step (the span / 7 in the 8-value mode, / 5 in the 6-value mode), each plus `margin`
        // values: either endpoint may move inside the range by up to `inset` (leaving the outermost values to the
        // nearest entry) and outside it by up to `outset`, and both together outside by up to `extend` (the span grows
        // by at most that). In the 6-value mode, up to `trim` of the smallest or largest inner values may also go to the
        // fixed 0 / max entries.
        struct Region {
            i32 inset = 0;
            i32 outset = 0;
            i32 extend = 0;
            i32 margin = 0;
            u32 trim = 0;
        };

        // An outset that never binds (more quarter steps than any span has).
        constexpr i32 any = 1000;

        // The regions of Balanced, High and Production (stages 0, 1, 2), each per mode: the 8-value mode, then the
        // 6-value mode for blocks with a 0 or max value, then for the other blocks (where it seldom wins, so Balanced
        // tries only their range). Tuned on the real masks and normal maps against the exhaustive optimum: the
        // image-mean PSNR gaps are about 0.026 / 0.017 dB (masks / normals) at Balanced, 0.009 / 0.007 at High and
        // 0.0017 / 0.0011 at Production.
        constexpr std::array<std::array<Region, 3>, 3> regions = {{
            {{{.inset = 4, .outset = any, .extend = 5, .margin = 1},
                {.inset = 6, .outset = any, .extend = 8, .margin = 1, .trim = 1},
                {}}},
            {{{.inset = 4, .outset = any, .extend = 12, .margin = 2},
                {.inset = 6, .outset = any, .extend = 12, .margin = 2, .trim = 2},
                {.inset = 2, .outset = 2, .extend = 4, .margin = 1, .trim = 1}}},
            {{{.inset = 6, .outset = 6, .extend = 24, .margin = 3},
                {.inset = 6, .outset = 6, .extend = 24, .margin = 3, .trim = 2},
                {.inset = 6, .outset = any, .extend = 12, .margin = 3, .trim = 2}}},
        }};
        [[nodiscard]] constexpr auto region_of(u32 stage, bool eight, bool extreme) -> const Region& { return regions[stage][eight ? 0 : (extreme ? 1 : 2)]; }

        constexpr u32 lanes = 16;  // base endpoints per row chunk
        constexpr u32 refine_passes = 2;
        constexpr u32 hill_climb_steps = 64;

        // D3D interpolation weights (out of 65536) of the 8-value and 6-value modes, as bcdec's precise path uses.
        constexpr std::array<u32, 6> w6 = {9363, 18724, 28086, 37450, 46812, 56173};
        constexpr std::array<u32, 4> w4 = {13107, 26215, 39321, 52429};

        struct alignas(16) Values : std::array<u8, 16> {};
        struct alignas(8) Palette : std::array<u8, 8> {};

        [[nodiscard]] auto interpolate8(u32 e0, u32 e1, u32 k) -> u32 { return (w6[5 - k] * e0 + w6[k] * e1 + 32768) >> 16; }
        [[nodiscard]] auto interpolate6(u32 e0, u32 e1, u32 k) -> u32 { return (w4[3 - k] * e0 + w4[k] * e1 + 32768) >> 16; }

        // The 8 values a decoder derives from two endpoints. e0 > e1 is the 8-value mode; otherwise the 6-value mode,
        // whose last two entries are 0 and max_value.
        SLOP_INLINE auto palette(u32 e0, u32 e1, u32 max_value) -> Palette {
            Palette p;
            p[0] = static_cast<u8>(e0);
            p[1] = static_cast<u8>(e1);
            if(e0 > e1) {
                for(u32 k = 0; k < 6; ++k) { p[k + 2] = static_cast<u8>(interpolate8(e0, e1, k)); }
            } else {
                for(u32 k = 0; k < 4; ++k) { p[k + 2] = static_cast<u8>(interpolate6(e0, e1, k)); }
                p[6] = 0;
                p[7] = static_cast<u8>(max_value);
            }
            return p;
        }

        // palette() of a pair known to be in the 8-value mode (e0 > e1).
        SLOP_INLINE auto palette8(u32 e0, u32 e1) -> Palette {
            Palette p;
            p[0] = static_cast<u8>(e0);
            p[1] = static_cast<u8>(e1);
            for(u32 k = 0; k < 6; ++k) { p[k + 2] = static_cast<u8>(interpolate8(e0, e1, k)); }
            return p;
        }

        // The palette of span d minus its base endpoint (e1 in the 8-value mode, e0 in the 6-value mode), without the
        // 6-value mode's fixed entries; that mode repeats offset 0 in the last two places.
        [[nodiscard]] auto offsets(bool eight, u32 d) -> std::array<i32, 8> {
            std::array<i32, 8> o = {};
            o[1] = static_cast<i32>(d);
            if(eight) {
                for(u32 k = 0; k < 6; ++k) { o[k + 2] = static_cast<i32>((w6[5 - k] * d + 32768) >> 16); }
            } else {
                for(u32 k = 0; k < 4; ++k) { o[k + 2] = static_cast<i32>((w4[k] * d + 32768) >> 16); }
            }
            return o;
        }

        [[nodiscard]] auto absdiff(u8 a, u8 b) -> u8 { return static_cast<u8>(std::max(a, b) - std::min(a, b)); }

        // One pair's error: each pixel's squared distance to its nearest palette entry, summed.
        SLOP_INLINE auto error_of(const Values& v, const Palette& p) -> u32 {
            Values nearest;
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) { nearest[i] = absdiff(v[i], p[0]); }
            for(u32 k = 1; k < 8; ++k) {
                const u8 pk = p[k];
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { nearest[i] = std::min(nearest[i], absdiff(v[i], pk)); }
            }
            u32 error = 0;
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) { error += u32{nearest[i]} * nearest[i]; }
            return error;
        }

        // The index field of 16 indices: neighbouring bytes merged into pairs of 6 bits (as u16), pairs into quads of 12
        // bits (as u32), quads into octets of 24 bits (as u64), then the two octets into 48 bits.
        SLOP_INLINE auto pack_indices(const Values& index) -> u64 {
            if constexpr(std::endian::native == std::endian::little) {
                std::array<u16, 8> pair;
                std::memcpy(pair.data(), index.data(), sizeof pair);  // index 2i in the low byte
                SLOP_VECTOR
                for(u32 i = 0; i < 8; ++i) { pair[i] = static_cast<u16>((pair[i] & 0x07u) | ((pair[i] >> 5) & 0x38u)); }
                std::array<u32, 4> quad;
                std::memcpy(quad.data(), pair.data(), sizeof quad);
                SLOP_VECTOR
                for(u32 i = 0; i < 4; ++i) { quad[i] = (quad[i] & 0x3Fu) | ((quad[i] >> 10) & 0xFC0u); }
                std::array<u64, 2> octet;
                std::memcpy(octet.data(), quad.data(), sizeof octet);
                SLOP_VECTOR
                for(u32 i = 0; i < 2; ++i) { octet[i] = (octet[i] & 0xFFFu) | ((octet[i] >> 20) & 0xFFF000u); }
                return octet[0] | (octet[1] << 24);
            } else {
                u64 bits = 0;
                for(u32 i = 0; i < 16; ++i) { bits |= u64{index[i]} << (3 * i); }
                return bits;
            }
        }

        // One pair's nearest palette index per pixel (ties go to the lowest index) and its error: the distance to each
        // entry, their minimum, then the lowest entry at that minimum. All in bytes, without a conditional update.
        struct Fit {
            u64 bits = 0;  // the 16 indices of 3 bits, least significant first (the block's index field)
            u32 error = 0;
        };

        SLOP_INLINE auto fit_of(const Values& v, const Palette& p) -> Fit {
            std::array<Values, 8> distance;
            for(u32 k = 0; k < 8; ++k) {
                const u8 pk = p[k];
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { distance[k][i] = absdiff(v[i], pk); }
            }
            Values nearest = distance[0];
            for(u32 k = 1; k < 8; ++k) {
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { nearest[i] = std::min(nearest[i], distance[k][i]); }
            }
            Values index;
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) { index[i] = 7; }
            for(u32 k = 7; k-- > 0;) {
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { index[i] = distance[k][i] == nearest[i] ? static_cast<u8>(k) : index[i]; }
            }
            u32 error = 0;
            SLOP_VECTOR
            for(u32 i = 0; i < 16; ++i) { error += u32{nearest[i]} * nearest[i]; }
            return {.bits = pack_indices(index), .error = error};
        }

        struct Pair {
            u32 e0 = 0;
            u32 e1 = 0;
            u32 error = std::numeric_limits<u32>::max();
        };

        // The most entries a row's table needs: bases and values each span at most 256, plus the lanes past the end.
        constexpr u32 table_size = 512 + 2 * lanes;
        // Read from lanes - count on: 0 for the count lanes of a chunk inside the row, all ones for the rest.
        constexpr auto past_end = [] {
            std::array<u16, 2 * lanes> p = {};
            for(u32 l = lanes; l < 2 * lanes; ++l) { p[l] = 0xFFFF; }
            return p;
        }();

        // The tables of the rows a block has run, by mode and span, for the rows of later stages to reuse. Each covers a
        // window of base endpoints: the widest any stage of the tier asks for at that span, so the later rows find
        // theirs inside it.
        struct RowTables {
            static constexpr u32 capacity = 16384;  // entries in all; a block that needs more builds the rest per row
            struct Slot {
                u32 block = 0;  // the block it belongs to (none while 0)
                u16 at = 0;     // first entry in the arena
                i16 first = 0;  // its window of bases
                i16 last = 0;
            };
            u32 block = 0;
            u32 used = 0;
            std::array<Slot, 512> slots;  // 8-value spans at 256 + d, 6-value ones at d
            alignas(64) std::array<u16, capacity> arena;

            void next_block() {
                if(++block == 0) {  // after 2^32 blocks: forget every slot
                    slots.fill({});
                    block = 1;
                }
                used = 0;
            }
        };

        struct Encoder {
            const Values& v;
            u32 max_value;
            RowTables* tables = nullptr;  // none: every row builds its own table
            u32 top_stage = 0;            // the tier's last search stage: 0 Balanced, 1 High, 2 Production
            Pair best;   // over both modes
            Pair best8;  // e0 > e1
            Pair best6;  // e0 <= e1
            u32 lo = 255;
            u32 hi = 0;
            u32 inner_lo = 255;  // range of the values other than 0 and max_value
            u32 inner_hi = 0;
            Fit best_fit;        // indices of `best` while best_fit_valid
            bool best_fit_valid = false;
            std::array<u16, 16> fixed6;  // squared distance of each pixel to the 6-value mode's fixed 0 / max entries
            u16 fixed6_least = 0;        // the least of them
            Values ordered;                         // the values in the order the rows add them up
            std::array<u16, 16> ordered_fixed6;     // fixed6 in that order

            // Each a plain reduction, one vector minimum or maximum.
            Encoder(const Values& values, u32 max) : v(values), max_value(max) {
                u8 l = 255;
                u8 h = 0;
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { l = std::min(l, v[i]); }
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { h = std::max(h, v[i]); }
                lo = inner_lo = l;  // without a 0 or max_value, the inner range is the whole range
                hi = inner_hi = h;
                if(touches_extreme()) { find_inner(); }
            }

            // The inner range leaves out 0 (from the minimum) and max_value (from the maximum) only: with any other
            // value present they cannot change the other end, and without one the range comes out empty
            // (inner_lo > inner_hi) all the same.
            void find_inner() {
                const auto top = static_cast<u8>(max_value);
                Values no_zero;
                Values no_top;
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { no_zero[i] = v[i] == 0 ? u8{255} : v[i]; }
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { no_top[i] = v[i] == top ? u8{0} : v[i]; }
                u8 il = 255;
                u8 ih = 0;
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { il = std::min(il, no_zero[i]); }
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { ih = std::max(ih, no_top[i]); }
                inner_lo = il;
                inner_hi = ih;
            }

            void prepare_rows() {
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) {
                    const u32 f = std::min<u32>(v[i], max_value - v[i]);
                    fixed6[i] = static_cast<u16>(f * f);
                }
                u16 m = 0xFFFF;
                SLOP_VECTOR
                for(u32 i = 0; i < 16; ++i) { m = std::min(m, fixed6[i]); }
                fixed6_least = m;
                // The rows add the pixels up in this order: the smallest and largest values alternately (the ones most
                // pairs miss), so the first half of a sum already rules most pairs out.
                std::array<u16, 16> key;
                for(u32 i = 0; i < 16; ++i) { key[i] = static_cast<u16>(u32{v[i]} << 4 | i); }
                std::sort(key.begin(), key.end());
                for(u32 k = 0; k < 8; ++k) {
                    const u32 small = key[k] & 15u;
                    const u32 large = key[15 - k] & 15u;
                    // Pixels 0..3 and 4..7 go to two sums, so the smallest four and the largest four come first.
                    const u32 at_small = k < 4 ? k : 8 + (k - 4);
                    const u32 at_large = k < 4 ? 4 + k : 12 + (k - 4);
                    ordered[at_small] = v[small];
                    ordered[at_large] = v[large];
                    ordered_fixed6[at_small] = fixed6[small];
                    ordered_fixed6[at_large] = fixed6[large];
                }
            }

            [[nodiscard]] auto has_inner() const -> bool { return inner_lo <= inner_hi; }
            [[nodiscard]] auto touches_extreme() const -> bool { return lo == 0 || hi == max_value; }

            void judge(u32 a, u32 b, u32 error) {
                const Pair pair{.e0 = a, .e1 = b, .error = error};
                if(error < best.error) {
                    best = pair;
                    best_fit_valid = false;
                }
                Pair& mode = a > b ? best8 : best6;
                if(error < mode.error) { mode = pair; }
            }

            // One candidate. Endpoints outside [0, max_value] are clamped.
            void consider(i32 e0, i32 e1) {
                const auto a = static_cast<u32>(clamp_to<i32>(e0, 0, static_cast<i32>(max_value)));
                const auto b = static_cast<u32>(clamp_to<i32>(e1, 0, static_cast<i32>(max_value)));
                judge(a, b, error_of(v, palette(a, b, max_value)));
            }

            // As consider(), keeping the indices when the pair wins (for a block that ends with it).
            void consider_fit(u32 a, u32 b) {
                const Fit fit = fit_of(v, palette(a, b, max_value));
                const bool wins = fit.error < best.error;
                judge(a, b, fit.error);
                if(wins) {
                    best_fit = fit;
                    best_fit_valid = true;
                }
            }

            // A row's table: entry j is the squared distance from u = top - 256 - j to the nearest of the offsets
            // (biased by 256 as well), capped at 255 squared; then a vector of all ones for the lanes past the end.
            static void build_table(u16* __restrict out, u32 needed, u16 top, const std::array<u16, 8> biased) {
                for(u16 j = 0; j < static_cast<u16>(needed); ++j) {
                    const auto u = static_cast<u16>(top - j);
                    u16 m = std::max(u, biased[0]) - std::min(u, biased[0]);
                    for(u32 k = 1; k < 8; ++k) { m = std::min<u16>(m, std::max(u, biased[k]) - std::min(u, biased[k])); }
                    m = std::min<u16>(m, 255);
                    out[j] = static_cast<u16>(m * m);
                }
                SLOP_VECTOR
                for(u32 l = 0; l < lanes; ++l) { out[needed + l] = 0xFFFF; }
            }

            // Adds 8 pixels' table entries into sum, in two sums of 4 to shorten the chain of dependent adds. bounded:
            // each entry is at most the pixel's bound (the 6-value mode's fixed entries).
            using Sums = std::array<u16, lanes>;
            template<bool bounded>
            [[nodiscard]] SLOP_INLINE static auto add_pixels(const u16* __restrict at, const i32* __restrict offset, const u16* __restrict bound, Sums sum) -> Sums {
                Sums other = {};
                for(u32 i = 0; i < 4; ++i) {
                    const u16* g = at + offset[i];
                    const u16* h = at + offset[i + 4];
                    const u16 f = bounded ? bound[i] : u16{0xFFFF};
                    const u16 fh = bounded ? bound[i + 4] : u16{0xFFFF};
                    SLOP_VECTOR
                    for(u32 l = 0; l < lanes; ++l) { sum[l] = static_cast<u16>(std::min<u32>(u32{sum[l]} + (bounded ? std::min(g[l], f) : g[l]), 0xFFFF)); }
                    SLOP_VECTOR
                    for(u32 l = 0; l < lanes; ++l) { other[l] = static_cast<u16>(std::min<u32>(u32{other[l]} + (bounded ? std::min(h[l], fh) : h[l]), 0xFFFF)); }
                }
                SLOP_VECTOR
                for(u32 l = 0; l < lanes; ++l) { sum[l] = static_cast<u16>(std::min<u32>(u32{sum[l]} + other[l], 0xFFFF)); }
                return sum;
            }

            // Every pair of one mode and span d whose base endpoint (e1 in the 8-value mode, e0 in the 6-value mode)
            // lies in [first, last] but not in [skip_first, skip_last], and keeps both endpoints in [0, max_value], in
            // ascending order of the base. [wide_first, wide_last]: the widest range of bases a later stage's row of
            // this span may ask for (it sizes the shared table). Lane l of a chunk holds base c + l; pixel value x reads
            // the table entry for x - (c + l), its squared distance to the nearest entry of the palette at that base
            // (sums saturate at 65535, above any error that can win: the bounding box alone keeps every pixel within 19
            // of an entry).
            void row(bool eight, u32 d, i32 first, i32 last, i32 skip_first, i32 skip_last, i32 wide_first, i32 wide_last) {
                first = std::max(first, 0);
                last = std::min(last, static_cast<i32>(max_value - d));
                if(skip_first <= skip_last) {
                    // Trim the skipped part off either end; what is left in the middle is the gap.
                    if(skip_first <= first) { first = std::max(first, skip_last + 1); }
                    if(skip_last >= last) { last = std::min(last, skip_first - 1); }
                }
                if(first > last) { return; }
                alignas(64) std::array<u16, table_size> own;
                i32 t_first = first;
                const u16* table = table_for(eight, d, first, last, wide_first, wide_last, own.data(), t_first);
                scan(eight, d, table, t_first, first, last, skip_first, skip_last);
            }

            // The table of a row (see row()), shared or built into own; t_first: the first base it covers.
            auto table_for(bool eight, u32 d, i32 first, i32 last, i32 wide_first, i32 wide_last, u16* own, i32& t_first) -> const u16* {
                // The table covers the bases [t_first, t_last] (at least [first, last]): entry j is for pixel value
                // minus base u = hi - t_first - j, as u16 u + 256 (below 0 a value is over 255 away: clamped to 255).
                const u16* table = own;
                i32 t_last = last;
                RowTables::Slot* slot = nullptr;
                if(tables != nullptr) {
                    slot = &tables->slots[(eight ? 256u : 0u) + d];
                    if(slot->block != tables->block) {
                        t_first = std::min(first, std::max(wide_first, 0));
                        t_last = std::max(last, std::min(wide_last, static_cast<i32>(max_value - d)));
                    } else if(slot->first <= first && last <= slot->last) {
                        table = tables->arena.data() + slot->at;
                        t_first = slot->first;
                        t_last = slot->last;
                        slot = nullptr;  // found
                    } else {
                        t_first = std::min(std::min(first, std::max(wide_first, 0)), i32{slot->first});
                        t_last = std::max(std::max(last, std::min(wide_last, static_cast<i32>(max_value - d))), i32{slot->last});
                    }
                }
                if(table == own) {
                    // The lanes inside the window read the first `needed` entries (whole vectors); the lanes past it
                    // read up to a vector more.
                    u32 needed = (static_cast<u32>(t_last - t_first) + (hi - lo) + lanes) / lanes * lanes;
                    u16* out = own;
                    if(slot != nullptr && tables->used + needed + lanes <= RowTables::capacity) {
                        out = tables->arena.data() + tables->used;
                        *slot = {.block = tables->block, .at = static_cast<u16>(tables->used), .first = static_cast<i16>(t_first), .last = static_cast<i16>(t_last)};
                        tables->used += needed + lanes;
                    } else {
                        t_first = first;  // no room: just this row
                        t_last = last;
                        needed = (static_cast<u32>(t_last - t_first) + (hi - lo) + lanes) / lanes * lanes;
                    }
                    const std::array<i32, 8> o = offsets(eight, d);
                    std::array<u16, 8> biased;
                    for(u32 k = 0; k < 8; ++k) { biased[k] = static_cast<u16>(o[k] + 256); }
                    const auto top = static_cast<u16>(static_cast<i32>(hi) - t_first + 256);
                    build_table(out, needed, top, biased);
                    table = out;
                }
                return table;
            }

            // The chunks of a row over its table.
            void scan(bool eight, u32 d, const u16* __restrict table, i32 t_first, i32 first, i32 last, i32 skip_first, i32 skip_last) {
                const i32 t0 = t_first - static_cast<i32>(hi);
                // Pixel i of the chunk at base c reads from table + c + offset[i].
                std::array<i32, 16> offset;
                for(u32 i = 0; i < 16; ++i) { offset[i] = -static_cast<i32>(ordered[i]) - t0; }
                const std::array<u16, 16> bound = ordered_fixed6;
                // In the 6-value mode a pixel costs at most its distance to the fixed 0 / max entries. When every
                // such distance is at least the mode's best error, leaving that bound out changes no sum that can
                // win: a sum it would lower is at least that error either way (the best only falls along the row).
                const bool plain = eight || fixed6_least >= best6.error;
                // The bases left of the gap, then right of it (one segment when there is no gap).
                // Pairs in the gap were judged before, so judging them again cannot change anything (only a strictly
                // lower error replaces a pair); skip the gap only when that takes fewer chunks.
                const auto chunks = [](i32 n) { return (n + static_cast<i32>(lanes) - 1) / static_cast<i32>(lanes); };
                const bool gap = skip_first <= skip_last && skip_first > first && skip_last < last &&
                                 chunks(skip_first - first) + chunks(last - skip_last) < chunks(last - first + 1);
                const std::array<std::array<i32, 2>, 2> segments = {{{first, gap ? skip_first - 1 : last}, {gap ? skip_last + 1 : last + 1, last}}};
                for(const auto& [seg_first, seg_last] : segments) {
                    for(i32 c = seg_first; c <= seg_last; c += static_cast<i32>(lanes)) {
                        const u16* at = table + c;
                        const auto count = std::min<u32>(lanes, static_cast<u32>(seg_last - c) + 1);
                        const u16* pad = past_end.data() + lanes - count;
                        Sums sum;
                        SLOP_VECTOR
                        for(u32 l = 0; l < lanes; ++l) { sum[l] = pad[l]; }
                        if(plain) {
                            sum = add_pixels<false>(at, offset.data(), bound.data(), sum);
                        } else {
                            sum = add_pixels<true>(at, offset.data(), bound.data(), sum);
                        }
                        {
                            // Only a sum below the mode's best can change anything; half a sum is already a bound.
                            u16 part = 0xFFFF;
                            SLOP_VECTOR
                            for(u32 l = 0; l < lanes; ++l) { part = std::min(part, sum[l]); }
                            if(part >= (eight ? best8.error : best6.error)) { continue; }
                        }
                        if(plain) {
                            sum = add_pixels<false>(at, offset.data() + 8, bound.data() + 8, sum);
                        } else {
                            sum = add_pixels<true>(at, offset.data() + 8, bound.data() + 8, sum);
                        }
                        u16 low = 0xFFFF;
                        SLOP_VECTOR
                        for(u32 l = 0; l < lanes; ++l) { low = std::min(low, sum[l]); }
                        // Only a sum below the mode's best can change anything (the best over both modes is no higher).
                        if(low >= (eight ? best8.error : best6.error)) { continue; }
                        u32 hits = 0;
                        SLOP_VECTOR
                        for(u32 l = 0; l < lanes; ++l) { hits |= (sum[l] == low ? 1u : 0u) << l; }
                        const auto base = static_cast<u32>(c) + static_cast<u32>(std::countr_zero(hits));
                        if(eight) {
                            judge(base + d, base, low);
                        } else {
                            judge(base, base + d, low);
                        }
                    }
                }
            }

            // A Region around [l, h] in one mode (steps: 7 in the 8-value mode, 5 in the 6-value mode), as rows of
            // spans d ascending, each with the bases in ascending order. Pairs inside `inside` (a smaller region
            // around the same range that already ran) are skipped. `widest`: the largest region around [l, h] a stage
            // of the tier runs (it sizes the shared tables).
            void region(bool eight, u32 l, u32 h, const Region& g, const Region* inside, const Region& widest) {
                const i32 steps = eight ? 7 : 5;
                const auto span = static_cast<i32>(h - l);
                const auto low = static_cast<i32>(l);
                const auto high = static_cast<i32>(h);
                struct Bounds {
                    i32 in = 0;   // how far an endpoint may move inside
                    i32 out = 0;  // and outside
                    i32 d_lo = 1;
                    i32 d_hi = 0;
                    // The bases of span d: the low endpoint within [low - out, low + in], the high one (base + d)
                    // within [high - in, high + out].
                    [[nodiscard]] auto first(i32 lo_value, i32 hi_value, i32 d) const -> i32 { return std::max(lo_value - out, hi_value - in - d); }
                    [[nodiscard]] auto last(i32 lo_value, i32 hi_value, i32 d) const -> i32 { return std::min(lo_value + in, hi_value + out - d); }
                };
                const auto bounds = [&](const Region& r) {
                    const auto quarters = [&](i32 q) { return (q * span + 4 * steps - 1) / (4 * steps) + r.margin; };
                    Bounds b;
                    b.in = quarters(r.inset);
                    b.out = quarters(r.outset);
                    b.d_lo = std::max(eight ? 1 : 0, span - 2 * b.in);
                    b.d_hi = std::min(std::min(static_cast<i32>(max_value), span + quarters(r.extend)), span + 2 * b.out);
                    return b;
                };
                const Bounds outer = bounds(g);
                const Bounds inner = inside != nullptr ? bounds(*inside) : Bounds{};
                const Bounds wide = bounds(widest);
                for(i32 d = outer.d_lo; d <= outer.d_hi; ++d) {
                    const i32 first = outer.first(low, high, d);
                    const i32 last = outer.last(low, high, d);
                    const bool skip = d >= inner.d_lo && d <= inner.d_hi;
                    row(eight, static_cast<u32>(d), first, last, skip ? inner.first(low, high, d) : 1, skip ? inner.last(low, high, d) : 0, wide.first(low, high, d),
                        wide.last(low, high, d));
                }
            }

            // The 6-value regions: around the inner range, and around ranges that leave up to g.trim of the smallest
            // or largest distinct inner values to the fixed 0 / max entries (when that alone costs less than the best
            // error so far).
            void regions6(const Region& g, const Region* inside, const Region& widest) {
                if(!has_inner()) { return; }
                // The g.trim + 1 smallest and largest distinct inner values, ascending / descending.
                constexpr u32 most = 3;
                std::array<u32, most> low = {inner_lo, 256, 256};
                std::array<u32, most> high = {inner_hi, 0, 0};
                u32 n_low = 1;
                for(; n_low <= g.trim && n_low < most; ++n_low) {
                    u8 next = 255;
                    u8 found = 0;
                    const auto after = static_cast<u8>(low[n_low - 1]);
                    SLOP_VECTOR
                    for(u32 i = 0; i < 16; ++i) {
                        const bool above = v[i] > after && v[i] != max_value;
                        next = std::min(next, above ? v[i] : u8{255});
                        found = std::max(found, above ? u8{1} : u8{0});
                    }
                    if(found == 0) { break; }
                    low[n_low] = next;
                }
                u32 n_high = 1;
                for(; n_high <= g.trim && n_high < most; ++n_high) {
                    u8 next = 0;
                    u8 found = 0;
                    const auto below = static_cast<u8>(high[n_high - 1]);
                    SLOP_VECTOR
                    for(u32 i = 0; i < 16; ++i) {
                        const bool under = v[i] < below && v[i] != 0;
                        next = std::max(next, under ? v[i] : u8{0});
                        found = std::max(found, under ? u8{1} : u8{0});
                    }
                    if(found == 0) { break; }
                    high[n_high] = next;
                }
                const u32 inside_trim = inside != nullptr ? inside->trim : 0;
                for(u32 tl = 0; tl <= g.trim && tl < n_low; ++tl) {
                    for(u32 th = 0; tl + th <= g.trim && th < n_high; ++th) {
                        if(low[tl] > high[th]) { continue; }
                        u32 cost = 0;  // what the dropped values cost on the fixed 0 / max entries alone
                        if(tl + th != 0) {
                            for(u32 i = 0; i < 16; ++i) {
                                const u32 x = v[i];
                                if(x != 0 && x < low[tl]) { cost += x * x; }
                                if(x != max_value && x > high[th]) { cost += (max_value - x) * (max_value - x); }
                            }
                        }
                        if(cost >= best.error) { continue; }
                        region(false, low[tl], high[th], g, tl + th <= inside_trim ? inside : nullptr, widest);
                    }
                }
            }

            // Least squares for the indices of a mode's best pair: the endpoints that minimise the squared error of
            // those indices, rounded down and up. Pixels on the 6-value mode's fixed 0 / max entries are left out.
            // Returns whether the mode's best pair improved.
            auto refine(bool eight) -> bool {
                const Pair start = eight ? best8 : best6;
                if(start.error == std::numeric_limits<u32>::max()) { return false; }
                const bool known = best_fit_valid && start.e0 == best.e0 && start.e1 == best.e1;
                const u64 bits = known ? best_fit.bits : fit_of(v, palette(start.e0, start.e1, max_value)).bits;
                const i32 steps = eight ? 7 : 5;  // t = weight of e1, out of steps
                i32 a = 0;                        // sum (steps - t)^2
                i32 b = 0;                        // sum (steps - t) t
                i32 c = 0;                        // sum t^2
                i32 x = 0;                        // sum (steps - t) v
                i32 y = 0;                        // sum t v
                for(u32 i = 0; i < 16; ++i) {
                    const auto k = static_cast<i32>((bits >> (3 * i)) & 7);
                    if(!eight && k >= 6) { continue; }
                    const i32 t = k == 0 ? 0 : (k == 1 ? steps : k - 1);
                    const i32 s = steps - t;
                    const i32 value = v[i];
                    a += s * s;
                    b += s * t;
                    c += t * t;
                    x += s * value;
                    y += t * value;
                }
                const i32 det = a * c - b * b;
                if(det == 0) { return false; }
                // e0 = steps (x c - y b) / det, e1 = steps (a y - b x) / det: integers up to about 1.6e8, divided in f32.
                const f32 q0 = static_cast<f32>(steps * (x * c - y * b)) / static_cast<f32>(det);
                const f32 q1 = static_cast<f32>(steps * (a * y - b * x)) / static_cast<f32>(det);
                const f32 limit = static_cast<f32>(max_value) + 1.0f;
                const auto f0 = static_cast<i32>(std::floor(clamp_to(q0, -1.0f, limit)));
                const auto f1 = static_cast<i32>(std::floor(clamp_to(q1, -1.0f, limit)));
                const u32 before = (eight ? best8 : best6).error;
                consider(f0, f1);
                consider(f0 + 1, f1);
                consider(f0, f1 + 1);
                consider(f0 + 1, f1 + 1);
                return (eight ? best8 : best6).error < before;
            }

            void refine_passes_of(bool eight, u32 passes) {
                for(u32 pass = 0; pass < passes; ++pass) {
                    if(!refine(eight)) { break; }
                }
            }

            // +-1 steps of either or both endpoints from the best pair, in a fixed order, while one lowers the error.
            void hill_climb() {
                static constexpr std::array<std::array<i32, 2>, 8> moves = {{{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {1, 1}, {-1, 1}, {1, -1}}};
                const i32 m = static_cast<i32>(max_value);
                for(u32 step = 0; step < hill_climb_steps; ++step) {
                    const Pair start = best;
                    for(const auto& move : moves) {
                        const i32 a = static_cast<i32>(start.e0) + move[0];
                        const i32 b = static_cast<i32>(start.e1) + move[1];
                        if(a >= 0 && a <= m && b >= 0 && b <= m) { consider(a, b); }
                    }
                    if(best.error >= start.error) { break; }
                }
            }

            // ---- Stages ------------------------------------------------------------------------------------------
            // Each returns whether the block is finished (its error is 0): later stages cannot improve it. Realtime and
            // Fast are forced inline into the block loop (out of line they cost Realtime about 12%); the searches stay out
            // of line so they do not crowd it.

            SLOP_INLINE auto stage_realtime() -> bool {
                if(lo == hi) {
                    // e0 == e1: the 6-value mode, every pixel on index 0.
                    best = best6 = {.e0 = lo, .e1 = lo, .error = 0};
                    best_fit = {};
                    best_fit_valid = true;
                    return true;
                }
                // The 8-value box, and the box pulled in by a 24th of the range at both ends (the outermost values are
                // usually few, and the rest gain from the finer palette; below a span of 12 it is the box again). Both
                // are evaluated and the better one selected without a branch, as either wins about as often.
                const u32 inset = (hi - lo + 12) / 24;
                const Fit box = fit_of(v, palette8(hi, lo));
                best = best8 = {.e0 = hi, .e1 = lo, .error = box.error};
                best_fit = box;
                best_fit_valid = true;
                if(inset != 0) {
                    const Fit pulled = fit_of(v, palette8(hi - inset, lo + inset));
                    const bool in = pulled.error < box.error;
                    best = best8 = {.e0 = in ? hi - inset : hi, .e1 = in ? lo + inset : lo, .error = in ? pulled.error : box.error};
                    best_fit = in ? pulled : box;
                }
                if(best.error == 0) { return true; }
                if(touches_extreme() && has_inner()) { consider_fit(inner_lo, inner_hi); }
                return best.error == 0;
            }

            SLOP_INLINE auto stage_fast() -> bool {
                // One least-squares pass from each mode's best pair. Realtime tried the 6-value mode only on blocks with
                // a 0 or max value; the others reach it from Balanced on (it seldom wins without them).
                refine(true);
                refine(false);
                return best.error == 0;
            }

            // The region of the tier's last stage (Balanced: 0, High: 1, Production: 2) per mode, for the tables.
            [[nodiscard]] auto widest(bool eight) const -> Region { return region_of(top_stage, eight, touches_extreme()); }

            SLOP_NOINLINE auto stage_balanced() -> bool {
                prepare_rows();
                const Region r8 = region_of(0, true, true);
                const Region r6 = region_of(0, false, touches_extreme());
                region(true, lo, hi, r8, nullptr, widest(true));
                regions6(r6, nullptr, widest(false));
                refine_passes_of(true, refine_passes);
                refine_passes_of(false, refine_passes);
                return best.error == 0;
            }

            SLOP_NOINLINE auto stage_high() -> bool {
                const Region r8 = region_of(1, true, true);
                const Region r6 = region_of(1, false, touches_extreme());
                const Region i8 = region_of(0, true, true);
                const Region i6 = region_of(0, false, touches_extreme());
                region(true, lo, hi, r8, &i8, widest(true));
                regions6(r6, &i6, widest(false));
                refine_passes_of(true, refine_passes);
                refine_passes_of(false, refine_passes);
                hill_climb();
                return best.error == 0;
            }

            SLOP_NOINLINE void stage_production() {
                const Region r8 = region_of(2, true, true);
                const Region r6 = region_of(2, false, touches_extreme());
                const Region i8 = region_of(1, true, true);
                const Region i6 = region_of(1, false, touches_extreme());
                region(true, lo, hi, r8, &i8, widest(true));
                regions6(r6, &i6, widest(false));
                refine_passes_of(true, refine_passes);
                refine_passes_of(false, refine_passes);
                hill_climb();
            }

            SLOP_INLINE void run(Tier tier) {
                if(stage_realtime() || tier < Tier::Fast) { return; }
                if(stage_fast() || tier < Tier::Balanced) { return; }
                if(stage_balanced() || tier < Tier::High) { return; }
                if(stage_high() || tier < Tier::Production) { return; }
                stage_production();
            }
        };

        // shared: the tier is High or Production, whose stages repeat spans and share their tables (Balanced runs each
        // span once).
        template<bool shared>
        void encode_block(const Values& values, const ChannelParams& params, RowTables* tables, u8* out8) {
            Encoder encoder{values, params.max_value};
            if constexpr(shared) {
                tables->next_block();
                encoder.tables = tables;
                encoder.top_stage = params.tier >= Tier::Production ? 2 : 1;
            }
            encoder.run(params.tier);
            const Pair best = encoder.best;
            const u64 bits = encoder.best_fit_valid ? encoder.best_fit.bits : fit_of(values, palette(best.e0, best.e1, params.max_value)).bits;
            const u32 offset = params.snorm ? 127 : 0;  // SNORM stores e - 127, two's complement
            const u64 block = u64{static_cast<u8>(best.e0 - offset)} | (u64{static_cast<u8>(best.e1 - offset)} << 8) | (bits << 16);
            if constexpr(std::endian::native == std::endian::little) {
                std::memcpy(out8, &block, 8);
            } else {
                store_u64le(out8, block, 8);
            }
        }
    }

    namespace {
        // High and Production, with the shared row tables (about 38 KB, kept off the stack of the faster tiers).
        SLOP_NOINLINE void encode_shared(const u8* values, u32 count, const ChannelParams& params, u8* out, std::size_t stride) {
            RowTables tables;
            for(u32 b = 0; b < count; ++b) {
                Values block;
                std::memcpy(block.data(), values + static_cast<std::size_t>(b) * 16, 16);
                encode_block<true>(block, params, &tables, out + b * stride);
            }
        }
    }

    void encode_channel_blocks(const u8* values, u32 count, const ChannelParams& params, u8* out, std::size_t stride) {
        if(params.tier >= Tier::High) {
            encode_shared(values, count, params, out, stride);
            return;
        }
        for(u32 b = 0; b < count; ++b) {
            Values block;
            std::memcpy(block.data(), values + static_cast<std::size_t>(b) * 16, 16);
            encode_block<false>(block, params, nullptr, out + b * stride);
        }
    }

    void encode_bc2_alpha(const u32* pixel16, u8* out8) {
        u64 bits = 0;
        for(u32 i = 0; i < 16; ++i) {
            const u32 a4 = ((pixel16[i] >> 24) + 8) / 17;  // nearest multiple of 17
            bits |= static_cast<u64>(a4) << (4 * i);
        }
        store_u64le(out8, bits, 8);
    }
}
