#pragma once

// One block of the BC6H encoder on the GPU: src/bc6h.cpp written for a thread. The stages, their order and what they do are
// described there and in bc6h.hpp; here are the differences.
//
// Both encoders must give the same bytes, so a float operation that decides something is the same operation in the same
// order as there (and the compiler may not fuse any, see cmake/cuda.cmake). Where this code computes something another way,
// the result is exact both ways:
//   - The pixels are kept relative to an origin inside the block, and the fields of a candidate as floats: integers.
//   - A palette entry comes from fused operations that round to an integer (channel_entry).
//   - Without channel weights a pixel's squared distance to an entry is an integer. Below 2^24 every way to add it up gives
//     the float the CPU encoder has, so the operations may fuse (Path). A larger one is worked out as on the CPU.
//   - The sums of the least squares are multiples of 1/64, and exact below 2^18.

#include "common.cuh"

#include "bc6h.hpp"
#include "bc6h_tables.hpp"
#include "bc6h_tuning.hpp"

namespace slop::detail::bc6h::gpu {
    using namespace slop::detail::gpu;
    using namespace tuning;

    constexpr f32 infinity = std::numeric_limits<f32>::infinity();
    constexpr f32 max_half = 31743.0f;   // 0x7BFF, the largest finite half as an integer
    constexpr f32 exact = 16777216.0f;   // 2^24: the integers up to it are floats
    constexpr f32 unit = 8388608.0f;     // 2^23: from here to 2^24 a float is an integer
    constexpr f32 bias = 12582912.0f;    // 1.5 * 2^23: adding it to a float of less than 2^22 rounds that to an integer
    constexpr u32 bias_bits = 0x4B400000u;

    // An integer in a biased float.
    [[nodiscard]] SLOP_GPU auto to_int(f32 small) -> i32 { return static_cast<i32>(__float_as_uint(small + bias) - bias_bits); }
    [[nodiscard]] SLOP_GPU auto to_float(i32 small) -> f32 { return __uint_as_float(bias_bits + static_cast<u32>(small)) - bias; }

    // Whether v holds for all running threads of the warp. Only for a choice between two ways to the same result.
    [[nodiscard]] SLOP_GPU auto whole_warp(bool v) -> bool { return __all_sync(__activemask(), v) != 0; }

    // ---- Tables ----

    // A mode's fields, and the reach of its deltas. A field q in 1 .. top - 1 unquantizes to q * p + h.
    struct ModeData {
        f32 p;
        f32 h;
        f32 top;       // the largest field, which unquantizes to high
        f32 high;
        f32 step;      // the decoded distance of two fields: p * 31 / 64 (UF16) or 31 / 32 (SF16)
        f32 scale;     // 31 / step, a power of two
        f32 limit[3];  // the deltas are in [-limit, limit); without deltas so large that everything is
        f32 reach[3];  // ends of a line further apart than this are surely out of reach (bc6h.cpp's Quantizer::may_fit)
        // For nearest_field: up to first the nearest field is 0, above last it is top; between them it is q up to
        // step * q + shift. below: a little less than 1 / step. (Not for 16 bits, nor for UF16's 12.)
        f32 first;
        f32 last;
        f32 shift;
        f32 below;
    };
    constexpr f32 no_limit = 1048576.0f;

    struct ModeTable {
        ModeData mode[2][mode_count];  // UF16, SF16
    };
    constexpr auto make_mode_table() -> ModeTable {
        ModeTable t{};
        for(u32 s = 0; s < 2; ++s) {
            for(u32 m = 0; m < mode_count; ++m) {
                const bool is_signed = s == 1;
                const i32 bits = modes[m].base_bits;
                const bool raw = bits == 16;
                ModeData& d = t.mode[s][m];
                d.p = raw ? 1.0f : static_cast<f32>(1 << (16 - bits));
                d.h = raw ? 0.0f : static_cast<f32>(1 << (15 - bits));
                d.top = static_cast<f32>(is_signed ? (1 << (bits - 1)) - 1 : (1 << bits) - 1);
                d.high = raw ? d.top : (is_signed ? 32767.0f : 65535.0f);
                d.step = d.p * (is_signed ? 31.0f / 32.0f : 31.0f / 64.0f);
                d.scale = 31.0f / d.step;
                const auto floored = [](f32 v) { return static_cast<f32>(static_cast<i32>(v)); };
                d.first = floored(1.5f * d.step) * 0.5f;
                d.last = (floored((d.top - 0.5f) * d.step) + max_half) * 0.5f;
                d.shift = d.step >= 62.0f ? d.step : d.step - 0.5f;
                d.below = (1.0f - 0x1p-20f) / d.step;
                for(u32 c = 0; c < 3; ++c) {
                    d.limit[c] = modes[m].transformed ? static_cast<f32>(1 << (modes[m].delta_bits[c] - 1)) : no_limit;
                    d.reach[c] = d.step * (d.limit[c] + 2.0f);
                }
            }
        }
        return t;
    }
    __constant__ constexpr ModeTable mode_table = make_mode_table();
    template<bool Signed>
    [[nodiscard]] SLOP_GPU auto mode_data(u32 mode) -> ModeData { return mode_table.mode[Signed ? 1 : 0][mode]; }

    // The interpolation weights of the indices, as fractions.
    struct IndexWeights {
        f32 one[16];  // one region: 4 bits
        f32 two[8];
    };
    constexpr auto make_index_weights() -> IndexWeights {
        IndexWeights w{};
        for(u32 k = 0; k < 16; ++k) { w.one[k] = static_cast<f32>(weights4[k]) / 64.0f; }
        for(u32 k = 0; k < 8; ++k) { w.two[k] = static_cast<f32>(weights3[k]) / 64.0f; }
        return w;
    }
    __constant__ constexpr IndexWeights index_weights = make_index_weights();

    struct ShapeData {
        u32 mask[shape_count];  // bit i: pixel i is in region 1
        u32 anchor[shape_count];
        f32 inv_n[2][shape_count];  // per region: 1 / its pixels
    };
    constexpr auto make_shape_data() -> ShapeData {
        ShapeData t{};
        for(u32 s = 0; s < shape_count; ++s) {
            t.mask[s] = shapes[s];
            t.anchor[s] = anchor2[s];
            t.inv_n[1][s] = 1.0f / static_cast<f32>(shape_lists.count[s]);
            t.inv_n[0][s] = 1.0f / static_cast<f32>(16 - shape_lists.count[s]);
        }
        return t;
    }
    __constant__ constexpr ShapeData shape_data = make_shape_data();

    // The pixels of a shape in slots: those of its larger region from slot 0 up (8 to 13 of them), those of the other one from
    // slot 15 down, both from the region's anchor on. So the anchors are in the same slots for all shapes, and of both regions
    // together only 21 slots need a look: 0 to 12 and 8 to 15.
    struct SlotData {
        u64 pixel[shape_count];  // 4 bits for each slot
        u32 count[shape_count];  // of the larger region
        u32 large[shape_count];  // which one that is
    };
    constexpr u32 most_pixels = 13;  // of a region
    constexpr auto make_slot_data() -> SlotData {
        SlotData t{};
        for(u32 s = 0; s < shape_count; ++s) {
            t.large[s] = shape_lists.count[s] > 8 ? 1 : 0;
            u32 up = 0;
            u32 down = 15;
            for(u32 pass = 0; pass < 2; ++pass) {
                for(u32 i = 0; i < 16; ++i) {
                    const u32 r = (static_cast<u32>(shapes[s]) >> i) & 1u;
                    if((i == (r == 0 ? 0u : static_cast<u32>(anchor2[s]))) != (pass == 0)) { continue; }
                    t.pixel[s] |= static_cast<u64>(i) << (4 * (r == t.large[s] ? up++ : down--));
                }
            }
            t.count[s] = up;
        }
        return t;
    }
    static_assert([] {
        const SlotData t = make_slot_data();
        for(const u32 n : t.count) {
            if(n < 8 || n > most_pixels) { return false; }
        }
        return true;
    }());
    __constant__ constexpr SlotData slot_data = make_slot_data();

    // How rank_shapes goes along shape_walk with few sums in registers: which shape each step looks at, the slot that has the
    // prefix it goes on from (where it shares one with the last shape), and the slot to save the sums in after so many pixels
    // (`slots`: none).
    struct WalkPlan {
        static constexpr u32 slots = 3;
        u8 shape[shape_count];
        u8 from[shape_count];
        u8 save[shape_count][shape_walk.longest + 1];
    };
    constexpr auto make_walk_plan() -> WalkPlan {
        WalkPlan p{};
        u32 length[WalkPlan::slots + 1] = {};  // of the saved prefixes, the shortest first
        u32 used = 0;
        for(u32 t = 0; t < shape_count; ++t) {
            const u32 shared = shape_walk.shared[t];
            const u32 count = shape_lists.count[shape_walk.shape[t]];
            p.shape[t] = shape_walk.shape[t];
            p.from[t] = WalkPlan::slots;
            while(used > 0 && length[used - 1] > shared) { --used; }
            if(shared > 0) { p.from[t] = static_cast<u8>(used - 1); }  // (it is there: its length is checked below)
            if(shared > 0 && length[used - 1] != shared) { p.from[t] = 255; }
            for(u8& slot : p.save[t]) { slot = WalkPlan::slots; }
            for(u32 d = shared + 1; d <= count; ++d) {
                // Whether a later shape goes on from here.
                bool wanted = false;
                u32 least = count;
                for(u32 u = t + 1; u < shape_count && least >= d; ++u) {
                    wanted = wanted || shape_walk.shared[u] == d;
                    least = std::min<u32>(least, shape_walk.shared[u]);
                }
                if(wanted) {
                    p.save[t][d] = static_cast<u8>(used);
                    length[used++] = d;
                }
            }
        }
        return p;
    }
    constexpr WalkPlan walk_plan = make_walk_plan();
    static_assert([] {
        for(u32 t = 0; t < shape_count; ++t) {
            if((walk_plan.from[t] < WalkPlan::slots) != (shape_walk.shared[t] > 0)) { return false; }
        }
        return true;
    }());
    __constant__ constexpr WalkPlan walk_data = walk_plan;

    // The groups of two-region modes of equal precision, from the most precise down (the modes of ladder2, group2): the first
    // mode of each, the reach of its deltas, and whether there are three of them, the c-th with twice the reach in channel c.
    // The last one, mode 10, has no deltas.
    struct ModeGroup {
        u32 mode;
        f32 limit;
        bool three;
    };
    constexpr u32 group_count = 6;
    constexpr u32 absolute_group = 5;
    constexpr ModeGroup make_group(u32 g) {
        constexpr u32 first[group_count] = {2, 0, 5, 6, 1, 9};
        const Mode& m = modes[first[g]];
        const u32 bits = std::min(m.delta_bits[0], m.delta_bits[1]);
        return {first[g], g == absolute_group ? no_limit : static_cast<f32>(1 << (bits - 1)), m.delta_bits[0] != m.delta_bits[1]};
    }
    static_assert([] {
        // The groups list the modes of ladder2 in its order.
        u32 at = 0;
        for(u32 g = 0; g < group_count; ++g) {
            const ModeGroup group = make_group(g);
            for(u32 k = 0; k < (group.three ? 3u : 1u); ++k, ++at) {
                if(ladder2[at] != group.mode + k || group2[at] != static_cast<i32>(g)) { return false; }
                for(u32 c = 0; c < 3 && g != absolute_group; ++c) {
                    if(static_cast<f32>(1 << (modes[ladder2[at]].delta_bits[c] - 1)) != group.limit * (group.three && c == k ? 2.0f : 1.0f)) { return false; }
                }
            }
        }
        return at == 10;
    }());
    // ladder2, 4 bits each.
    constexpr u64 ladder2_modes = [] {
        u64 packed = 0;
        for(u32 k = 0; k < 10; ++k) { packed |= static_cast<u64>(ladder2[k]) << (4 * k); }
        return packed;
    }();
    struct GroupTable {
        ModeGroup group[group_count];
    };
    constexpr auto make_group_table() -> GroupTable {
        GroupTable t{};
        for(u32 g = 0; g < group_count; ++g) { t.group[g] = make_group(g); }
        return t;
    }
    __constant__ constexpr GroupTable group_table = make_group_table();

    // bc6h.cpp's widened(): the ends of the line a + d t widened by tweak t are at these two t.
    struct Widening {
        f32 at[2][8][2];  // one region (15 steps), two regions (7)
    };
    constexpr auto make_widening() -> Widening {
        Widening w{};
        for(u32 r = 0; r < 2; ++r) {
            for(u32 t = 1; t < 8; ++t) {
                const f32 units = t >= 4 ? 2.0f : 1.0f;
                const f32 lo_out = static_cast<f32>((t >> 1) & 1u) * units;
                const f32 hi_out = static_cast<f32>(t & 1u) * units;
                const f32 inside = (r == 0 ? 15.0f : 7.0f) - lo_out - hi_out;
                w.at[r][t][0] = -lo_out / inside;
                w.at[r][t][1] = 1.0f + (hi_out / inside);
            }
        }
        return w;
    }
    __constant__ constexpr Widening widening = make_widening();

    // ---- Fields ----

    // The decoded value of field q >= 0. Raw: the field may have 16 bits (mode 14 only).
    template<bool Signed, bool Raw>
    [[nodiscard]] SLOP_GPU auto decoded(f32 q, const ModeData& d) -> f32 {
        if(Raw && d.p == 1.0f) { return __fmaf_rd(q, Signed ? 31.0f / 32.0f : 31.0f / 64.0f, unit) - unit; }
        // floor((q p + h) * 31 / 64), h being p / 2.
        const f32 v = __fmaf_rd(q + 0.5f, d.step, unit) - unit;
        return q >= d.top ? max_half : (q < 1.0f ? 0.0f : v);
    }

    // bc6h.cpp's nearest_field: the field whose decoded value is nearest to the target, the lower magnitude of two as near.
    // (The same field for every float in range; all of them compared.) Regular: a precision of at most 11 bits, or 12 for SF16,
    // as the modes of two regions have it.
    template<bool Signed, bool Regular>
    [[nodiscard]] SLOP_GPU auto nearest_field(f32 target, const ModeData& d) -> f32 {
        const f32 m = Signed ? fminf(fabsf(target), max_half) : fminf(fmaxf(target, 0.0f), max_half);
        f32 q;
        if constexpr(Regular) {
            // The field or the one before it; then exactly.
            q = __fmaf_rz(m, d.below, unit) - unit;
            q = m > __fmaf_rn(q, d.step, d.shift) ? q + 1.0f : q;
            q = fminf(fmaxf(q, 1.0f), d.top - 1.0f);
            q = m > d.first ? q : 0.0f;
            q = m > d.last ? d.top : q;
        } else if(d.p == 1.0f) {
            // 16-bit fields: about two decode to each value. The nearest value, then the first field that decodes to it (the
            // factor is a little below 64 / 31 or 32 / 31, so that a whole product does not round up).
            const f32 value = fmaxf(__fadd_ru(m, unit - 0.5f) - unit, 0.0f);
            q = __fmaf_ru(value, Signed ? 0x1.084210p+0f : 0x1.084210p+1f, unit) - unit;
        } else {
            // m / 31, rounded as the division is; then the field at or below m, and the one on the other side of m.
            const f32 a = m * (1.0f / 31.0f);
            const f32 m31 = __fmaf_rn(__fmaf_rn(-31.0f, a, m), 1.0f / 31.0f, a);
            const f32 q0 = __fadd_rz(m31 * d.scale, unit) - unit;
            const f32 e0 = decoded<Signed, false>(q0, d) - m;
            const f32 q1 = e0 <= 0.0f ? q0 + 1.0f : q0 - 1.0f;
            const f32 e1 = decoded<Signed, false>(q1, d) - m;
            const bool other = e0 <= 0.0f ? fabsf(e1) < fabsf(e0) : fabsf(e1) <= fabsf(e0);
            q = other ? q1 : q0;
        }
        return Signed ? copysignf(q, target) : q;
    }

    // Field -> 16-bit intermediate.
    template<bool Signed>
    [[nodiscard]] SLOP_GPU auto unquantize(f32 q, const ModeData& d) -> f32 {
        const f32 m = Signed ? fabsf(q) : q;
        f32 u = __fmaf_rn(m, d.p, d.h);
        u = m < 1.0f ? 0.0f : u;
        u = m >= d.top ? d.high : u;
        return Signed ? copysignf(u, q) : u;
    }

    // ---- Writer ----

    // The block of a one-region mode: endpoint fields a and b (two's complement), and the indices, 4 bits each.
    SLOP_GPU auto write_one(u32 mode, const i32 (&a)[3], const i32 (&b)[3], u32 index0, u32 index1) -> uint4 {
        // Per channel: 10 bits of a from bit 5 on; from bit 35 on 10 more, the lowest of them the delta (mode 11: all of b),
        // the others the bits of a from 10 on, highest first.
        const u32 delta_bits = mode == 10 ? 10 : (mode == 11 ? 9 : (mode == 12 ? 8 : 4));
        const u32 code = 0x0F0B0703u >> (8 * (mode - 10)) & 0xFFu;
        u32 low[3];
        u32 high[3];
#pragma unroll
        for(u32 c = 0; c < 3; ++c) {
            const u32 delta = static_cast<u32>(mode == 10 ? b[c] : b[c] - a[c]) & ((1u << delta_bits) - 1u);
            low[c] = static_cast<u32>(a[c]) & 1023u;
            high[c] = delta | (mode == 10 ? 0u : (__brev(static_cast<u32>(a[c]) >> 10) >> 22 & 1023u & ~((1u << delta_bits) - 1u)));
        }
        uint4 w;
        w.x = code | (low[0] << 5) | (low[1] << 15) | (low[2] << 25);
        w.y = (low[2] >> 7) | (high[0] << 3) | (high[1] << 13) | (high[2] << 23);
        // Bit 64 is the header's last; the first index has 3 bits, so that index i > 0 starts at bit 64 + 4 i.
        w.z = (high[2] >> 9) | ((index0 & 7u) << 1) | (index0 & ~15u);
        w.w = index1;
        return w;
    }

    // Mode M's block, its runs unrolled as in bc6h.cpp's write_mode. index: 3 bits for each pixel.
    template<u32 M>
    SLOP_GPU auto write_mode(u32 shape, const i32 (&q)[4][3], u64 index) -> uint4 {
        constexpr Mode m = modes[M];
        static_assert(m.regions == 2);
        u32 field[13];
#pragma unroll
        for(u32 e = 0; e < 4; ++e) {
#pragma unroll
            for(u32 c = 0; c < 3; ++c) { field[e * 3 + c] = static_cast<u32>(m.transformed && e != 0 ? q[e][c] - q[0][c] : q[e][c]); }
        }
        field[field_d] = shape;
        u32 w[3] = {m.code, 0, 0};
        const auto put = [&]<u32 R>(std::integral_constant<u32, R>) {
            constexpr Run run = m.runs[R];
            constexpr u32 at = layout.run[M][R];
            static_assert(!run.reversed);
            const u32 v = (field[run.field] >> run.lsb) & ((1u << run.count) - 1u);
            w[at / 32] |= v << (at % 32);
            if constexpr(at % 32 + run.count > 32) { w[at / 32 + 1] |= v >> (32 - at % 32); }
        };
        [&]<u32... R>(std::integer_sequence<u32, R...>) { (put(std::integral_constant<u32, R>{}), ...); }(std::make_integer_sequence<u32, m.run_count>{});
        // The indices from bit 82 on, the anchors' without their top bit (which is 0).
        u64 bits = (index & 3u) | ((index >> 1) & ~u64{3});
        const u64 below = (u64{1} << (3 * shape_data.anchor[shape] + 1)) - 1;
        bits = (bits & below) | ((bits >> 1) & ~below);
        return make_uint4(w[0], w[1], w[2] | static_cast<u32>(bits << 18), static_cast<u32>(bits >> 14));
    }
    SLOP_GPU auto write_two(u32 mode, u32 shape, const i32 (&q)[4][3], u64 index) -> uint4 {
        switch(mode) {
        case 0: return write_mode<0>(shape, q, index);
        case 1: return write_mode<1>(shape, q, index);
        case 2: return write_mode<2>(shape, q, index);
        case 3: return write_mode<3>(shape, q, index);
        case 4: return write_mode<4>(shape, q, index);
        case 5: return write_mode<5>(shape, q, index);
        case 6: return write_mode<6>(shape, q, index);
        case 7: return write_mode<7>(shape, q, index);
        case 8: return write_mode<8>(shape, q, index);
        default: return write_mode<9>(shape, q, index);
        }
    }

    // ---- Candidates ----

    // The ends of a line, as decoded values.
    struct Line {
        f32 a[3];
        f32 b[3];
    };

    // A candidate as it was judged. Where an anchor's index had its top bit set, the encoder goes on with the region's ends
    // swapped; the fields here are those before, so that judging them again gives the same indices.
    struct One {
        f32 q[2][3];
        u32 mode;
        bool swap;
        f32 error;
    };
    struct Two {
        f32 q[4][3];
        u32 mode;
        u32 shape;
        bool swap[2];
        f32 error;
    };

    // A region's palette: entry k is entry(a + d w), w being the index's weight. a is biased, and d is 1 / 128 above the
    // difference of the ends, so that the decoder's halves round up.
    struct Ends {
        f32 a[3];
        f32 d[3];
    };

    template<bool Signed>
    SLOP_GPU void channel_ends(f32 qa, f32 qb, const ModeData& m, f32& a, f32& d) {
        const f32 u = unquantize<Signed>(qa, m);
        d = (unquantize<Signed>(qb, m) - u) + 0.0078125f;
        a = u + (Signed ? bias : unit);
    }
    // The decoded entry of weight w (a fraction) in a channel, less the origin.
    template<bool Signed>
    [[nodiscard]] SLOP_GPU auto channel_entry(f32 a, f32 d, f32 w, f32 origin) -> f32 {
        // (a (64 - w) + b w + 32) >> 6: the floats around the biased sum are the integers.
        const f32 v = __fmaf_rn(d, w, a);
        if constexpr(Signed) {
            // The magnitude times 31 / 32, rounded down.
            const f32 s = v - bias;
            const f32 towards = copysignf(unit, s);
            return (__fmaf_rz(s, 31.0f / 32.0f, towards) - towards) - origin;
        } else {
            // Times 31 / 64, rounded down.
            return __fmaf_rd(v, 31.0f / 64.0f, (bias - unit * (31.0f / 64.0f)) - origin) - bias;
        }
    }

    // How the squared distances e of a pixel to the entries are worked out. The least e counts, and its first entry.
    enum class Path : u32 {
        Narrow,  // |entry|^2 / 2 - x . entry, exact while pixels and entries are near the origin (near()): sum_low() does the rest
        Wide,    // the differences' squares, fused: exact where the least e is below 2^24, else at least 2^24
        Plain,   // as the CPU encoder does it
    };

    // Candidates between the passes: the fields as 16-bit integers in pairs, the error, and the rest in a word. A candidate's
    // `time` says when the CPU encoder would have found it (of equal errors the first counts), `summit` that a hill climb
    // ended at it.
    constexpr u32 summit_bit = 1u << 11;
    [[nodiscard]] SLOP_GPU auto pack(f32 a, f32 b) -> u32 { return __byte_perm(__float_as_uint(a + bias), __float_as_uint(b + bias), 0x5410u); }
    template<bool Signed>
    SLOP_GPU void unpack(u32 word, f32& a, f32& b) {
        constexpr f32 zero = Signed ? unit + 32768.0f : unit;
        const u32 flipped = Signed ? word ^ 0x80008000u : word;
        a = __uint_as_float(__byte_perm(flipped, 0x4B00u, 0x5410u)) - zero;
        b = __uint_as_float(__byte_perm(flipped, 0x4B00u, 0x5432u)) - zero;
    }
    [[nodiscard]] SLOP_GPU auto pack(const f32 (&a)[3], const f32 (&b)[3], u32 last) -> uint4 { return make_uint4(pack(a[0], b[0]), pack(a[1], b[1]), pack(a[2], b[2]), last); }
    template<bool Signed>
    SLOP_GPU void unpack(uint4 v, f32 (&a)[3], f32 (&b)[3]) {
        unpack<Signed>(v.x, a[0], b[0]);
        unpack<Signed>(v.y, a[1], b[1]);
        unpack<Signed>(v.z, a[2], b[2]);
    }
    [[nodiscard]] SLOP_GPU auto meta_of(const One& c) -> u32 { return c.mode | (c.swap ? 1u << 9 : 0u); }
    [[nodiscard]] SLOP_GPU auto meta_of(const Two& c, u32 time) -> u32 { return c.mode | (c.shape << 4) | (c.swap[0] ? 1u << 9 : 0u) | (c.swap[1] ? 1u << 10 : 0u) | (time << 16); }
    [[nodiscard]] SLOP_GPU auto pack(const One& c) -> uint4 { return pack(c.q[0], c.q[1], __float_as_uint(c.error)); }
    template<bool Signed>
    [[nodiscard]] SLOP_GPU auto unpack_one(uint4 v, u32 meta) -> One {
        One c;
        unpack<Signed>(v, c.q[0], c.q[1]);
        c.error = __uint_as_float(v.w);
        c.mode = meta & 15u;
        c.swap = (meta & (1u << 9)) != 0;
        return c;
    }
    template<bool Signed>
    [[nodiscard]] SLOP_GPU auto unpack_two(uint4 v, uint4 w) -> Two {
        Two c;
        unpack<Signed>(v, c.q[0], c.q[1]);
        unpack<Signed>(w, c.q[2], c.q[3]);
        c.error = __uint_as_float(v.w);
        c.mode = w.w & 15u;
        c.shape = (w.w >> 4) & 31u;
        c.swap[0] = (w.w & (1u << 9)) != 0;
        c.swap[1] = (w.w & (1u << 10)) != 0;
        return c;
    }

    // A two-region candidate in two words of pack() each, its time added later.
    struct Packed {
        uint4 v;
        uint4 w;
        [[nodiscard]] SLOP_GPU auto error() const -> f32 { return __uint_as_float(v.w); }
        [[nodiscard]] SLOP_GPU auto shape() const -> u32 { return (w.w >> 4) & 31u; }
    };
    [[nodiscard]] SLOP_GPU auto pack(const Two& c) -> Packed { return {pack(c.q[0], c.q[1], __float_as_uint(c.error)), pack(c.q[2], c.q[3], meta_of(c, 0))}; }
    // None yet of a shape.
    [[nodiscard]] SLOP_GPU auto none(u32 shape) -> Packed { return {make_uint4(0, 0, 0, __float_as_uint(infinity)), make_uint4(0, 0, 0, shape << 4)}; }

    // The pixels of a block in their order, less the origin, to be indexed: so in local memory. Apart from the rest, as the
    // compiler keeps no part of an indexed object in registers.
    struct Kept {
        f32 at[16][3];
    };

    // The pixels of a block and what is done with them. For the one-region modes and the shape ranking they are in their order.
    // For what judges and fits two regions they are in the slots of a shape: lines_of() or arrange() come first, and keep()
    // before these.
    template<bool Signed, bool Weighted>
    struct Block {
        const KernelParams& p;
        f32 x[3][16];     // the pixels, less the origin
        f32 xx[4];        // the squared distances to the origin, summed for 4 pixels each (for Path::Narrow)
        Kept* kept;       // the pixels in their order
        u64 pixel_of;     // slot_data's, of the shape they are arranged for
        u32 count;
        u32 large;
        f32 origin[3];  // in the middle of the values
        f32 far[3];     // the greatest |x|
        f32 sum[3];     // of x

        // (Without pixels to keep: for one region only.)
        explicit SLOP_GPU Block(const KernelParams& params, Kept* pixels = nullptr) : p{params}, kept{pixels} {}

        SLOP_GPU void load(const Source& source, u32 b) {
            u32 rg[16];
            u32 ba[16];
            load_block_half(source, b, rg, ba);
            // The halves as integers, made representable (half.hpp's sanitize_half), in floats of 2^23 + v.
            const auto value = [](u32 word, bool high) -> f32 {
                if constexpr(Signed) {
                    const u32 h = high ? word >> 16 : word;
                    const f32 m = __uint_as_float(0x4B000000u | (h & 0x7FFFu));
                    const f32 v = (m > unit + 31744.0f ? unit : fminf(m, unit + max_half)) - unit;
                    return __uint_as_float(__float_as_uint(v) | ((h & 0x8000u) << 16));
                } else {
                    const f32 v = __uint_as_float(__byte_perm(word, 0x4B00u, high ? 0x5432u : 0x5410u));
                    return v > unit + 31744.0f ? unit : fminf(v, unit + max_half);  // NaN and the negative ones are above
                }
            };
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
                x[0][i] = value(rg[i], false);
                x[1][i] = value(rg[i], true);
                x[2][i] = value(ba[i], false);
            }
            constexpr f32 zero = Signed ? 0.0f : unit;
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                f32 lo = x[c][0];
                f32 hi = x[c][0];
#pragma unroll
                for(u32 i = 1; i < 16; ++i) {
                    lo = fminf(lo, x[c][i]);
                    hi = fmaxf(hi, x[c][i]);
                }
                lo -= zero;
                hi -= zero;
                origin[c] = ((lo + hi) * 0.5f + bias) - bias;
                far[c] = fmaxf(hi - origin[c], origin[c] - lo);
                const f32 shift = origin[c] + zero;
                sum[c] = 0.0f;
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    x[c][i] -= shift;
                    sum[c] += x[c][i];
                }
            }
            sum_squares();
        }
        SLOP_GPU void sum_squares() {
#pragma unroll
            for(u32 g = 0; g < 4; ++g) {
                xx[g] = 0.0f;
#pragma unroll
                for(u32 i = 4 * g; i < 4 * g + 4; ++i) { xx[g] = __fmaf_rn(x[0][i], x[0][i], __fmaf_rn(x[1][i], x[1][i], __fmaf_rn(x[2][i], x[2][i], xx[g]))); }
            }
        }

        SLOP_GPU void keep() {
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
                kept->at[i][0] = x[0][i];
                kept->at[i][1] = x[1][i];
                kept->at[i][2] = x[2][i];
            }
        }
        SLOP_GPU void take(u32 slot, u32 pixel) {
            x[0][slot] = kept->at[pixel][0];
            x[1][slot] = kept->at[pixel][1];
            x[2][slot] = kept->at[pixel][2];
        }
        // The pixels in their order again.
        SLOP_GPU void restore() {
#pragma unroll
            for(u32 i = 0; i < 16; ++i) { take(i, i); }
            sum_squares();
        }
        // In the slots of a shape.
        SLOP_GPU void arrange(u32 shape) {
            pixel_of = slot_data.pixel[shape];
            count = slot_data.count[shape];
            large = slot_data.large[shape];
#pragma unroll
            for(u32 i = 0; i < 16; ++i) { take(i, pixel_at(i)); }
            sum_squares();
        }
        [[nodiscard]] SLOP_GPU auto pixel_at(u32 slot) const -> u32 { return ((slot < 8 ? static_cast<u32>(pixel_of) : static_cast<u32>(pixel_of >> 32)) >> (4 * (slot % 8))) & 15u; }
        // Whether a slot's pixel is in the larger region.
        [[nodiscard]] SLOP_GPU auto in_large(u32 slot) const -> bool { return slot < 8 || (slot < most_pixels && slot < count); }

        // Pixel i's value, as the CPU encoder has it.
        [[nodiscard]] SLOP_GPU auto value(u32 c, u32 i) const -> f32 { return x[c][i] + origin[c]; }
        [[nodiscard]] static SLOP_GPU auto clamp_value(f32 v) -> f32 { return fminf(fmaxf(v, Signed ? -max_half : 0.0f), max_half); }

        // Sums of 16 values in the CPU encoder's order.
        [[nodiscard]] static SLOP_GPU auto sum16(const f32 (&v)[16]) -> f32 {
            f32 h[4];
#pragma unroll
            for(u32 i = 0; i < 4; ++i) { h[i] = (v[i] + v[i + 8]) + (v[i + 4] + v[i + 12]); }
            return (h[0] + h[2]) + (h[1] + h[3]);
        }
        // The same for the values of the slots.
        [[nodiscard]] SLOP_GPU auto sum_slots(const f32 (&v)[16]) const -> f32 {
            f32 t[16];
#pragma unroll
            for(u32 i = 0; i < 16; ++i) { t[pixel_at(i)] = v[i]; }
            return sum16(t);
        }

        // ---- The judge ----

        [[nodiscard]] static SLOP_GPU auto ends_of(const f32 (&qa)[3], const f32 (&qb)[3], const ModeData& m) -> Ends {
            Ends e;
#pragma unroll
            for(u32 c = 0; c < 3; ++c) { channel_ends<Signed>(qa[c], qb[c], m, e.a[c], e.d[c]); }
            return e;
        }
        // The decoded entry of weight w (a fraction) in channel c, less the origin.
        [[nodiscard]] SLOP_GPU auto entry(const Ends& e, u32 c, f32 w) const -> f32 { return channel_entry<Signed>(e.a[c], e.d[c], w, origin[c]); }

        [[nodiscard]] SLOP_GPU auto near(const Ends& e) const -> bool {
            f32 total = 0.0f;
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                const f32 t = fmaxf(fabsf(entry(e, c, 0.0f)), fabsf(entry(e, c, 1.0f))) + far[c];
                total = __fmaf_rn(t, t, total);
            }
            return total <= 16700000.0f;
        }
        // Whether the sums xx are exact, with room for errors.
        [[nodiscard]] SLOP_GPU auto small() const -> bool { return fmaxf(fmaxf(xx[0], xx[1]), fmaxf(xx[2], xx[3])) <= 16700000.0f; }
        // The sum of 16 pixels' least distances as scan gives them. Exact up to 2^24; above, no less than `nearly`.
        static constexpr f32 nearly = exact - 1024.0f;
        template<Path How>
        [[nodiscard]] SLOP_GPU auto sum_low(const f32 (&low)[16]) const -> f32 {
            if constexpr(How == Path::Narrow) {
                f32 total[4];
#pragma unroll
                for(u32 g = 0; g < 4; ++g) { total[g] = __fmaf_rn((low[4 * g] + low[4 * g + 1]) + (low[4 * g + 2] + low[4 * g + 3]), 2.0f, xx[g]); }
                return (total[0] + total[1]) + (total[2] + total[3]);
            } else {
                return sum16(low);
            }
        }

        // The least e (Path) over the N entries of a palette for `Count` pixels from the `First` one on, and that entry's weight (Index).
        // upper: whether the entry of pixel (or slot) `Anchor` is in the upper half.
        template<u32 N, Path How, bool Index, u32 First, u32 Count, u32 Anchor>
        SLOP_GPU void scan(const Ends& ends, f32 (&low)[Count], f32 (&at)[Count], bool& upper) const {
            f32 half = 0.0f;
#pragma unroll
            for(u32 i = 0; i < Count; ++i) {
                low[i] = infinity;
                if constexpr(Index) { at[i] = 0.0f; }
            }
            const f32* weights = N == 16 ? index_weights.one : index_weights.two;
#pragma unroll
            for(u32 h = 0; h < 2; ++h) {
#pragma unroll 1
                for(u32 k = 0; k < N / 2; ++k) {
                    const f32 w = weights[h * (N / 2) + k];
                    const f32 e0 = entry(ends, 0, w);
                    const f32 e1 = entry(ends, 1, w);
                    const f32 e2 = entry(ends, 2, w);
                    const f32 half_square = How == Path::Narrow ? 0.5f * __fmaf_rn(e0, e0, __fmaf_rn(e1, e1, e2 * e2)) : 0.0f;
#pragma unroll
                    for(u32 j = 0; j < Count; ++j) {
                        const u32 i = First + j;
                        f32 e;
                        if constexpr(How == Path::Narrow) {
                            e = __fmaf_rn(-x[0][i], e0, __fmaf_rn(-x[1][i], e1, __fmaf_rn(-x[2][i], e2, half_square)));
                        } else {
                            const f32 d0 = e0 - x[0][i];
                            const f32 d1 = e1 - x[1][i];
                            const f32 d2 = e2 - x[2][i];
                            if constexpr(How == Path::Wide) {
                                e = __fmaf_rn(d2, d2, __fmaf_rn(d1, d1, d0 * d0));
                            } else if constexpr(Weighted) {
                                e = (p.w[0] * (d0 * d0)) + (p.w[1] * (d1 * d1)) + (p.w[2] * (d2 * d2));
                            } else {
                                e = (d0 * d0) + (d1 * d1) + (d2 * d2);
                            }
                        }
                        if constexpr(Index) { at[j] = e < low[j] ? w : at[j]; }
                        low[j] = fminf(e, low[j]);
                    }
                }
                if(h == 0) { half = low[Anchor - First]; }
            }
            upper = low[Anchor - First] < half;
        }

        // Judges a one-region candidate (bc6h.cpp's evaluate): sets its error and swap, and with Index the weight of each
        // pixel's entry, counted from the end that is the first after the swap. An error near 2^24 or above is exact only where
        // `limit`, the error it will be compared with, is as large.
        template<bool Index>
        SLOP_GPU void judge(One& c, const ModeData& m, f32 limit, f32 (&at)[16]) const {
            const Ends ends = ends_of(c.q[0], c.q[1], m);
            f32 low[16];
            bool upper;
            bool again = Weighted;
            if constexpr(!Weighted) {
                if(whole_warp(near(ends) && small())) {
                    scan<16, Path::Narrow, Index, 0, 16, 0>(ends, low, at, upper);
                    c.error = sum_low<Path::Narrow>(low);
                } else {
                    scan<16, Path::Wide, Index, 0, 16, 0>(ends, low, at, upper);
                    c.error = sum_low<Path::Wide>(low);
                }
                again = c.error >= nearly && limit > nearly;
            }
            if(again) {
                scan<16, Path::Plain, Index, 0, 16, 0>(ends, low, at, upper);
                c.error = sum16(low);
            }
            c.swap = upper;
            bool fits = true;
#pragma unroll
            for(u32 ch = 0; ch < 3; ++ch) {
                const f32 delta = c.q[0][ch] - c.q[1][ch];
                fits = fits && delta >= -m.limit[ch] && delta < m.limit[ch];
            }
            if(c.swap && !fits) { c.error = infinity; }
            if constexpr(Index) {
#pragma unroll
                for(f32& w : at) { w = c.swap ? 1.0f - w : w; }
            }
        }

        // The same for two regions, with the pixels and weights in the slots of the candidate's shape.
        template<bool Index>
        SLOP_GPU void judge(Two& c, const ModeData& m, f32 limit, f32 (&at)[16]) const {
            Ends ends[2];  // the larger region's first
#pragma unroll
            for(u32 ch = 0; ch < 3; ++ch) {
                channel_ends<Signed>(large == 0 ? c.q[0][ch] : c.q[2][ch], large == 0 ? c.q[1][ch] : c.q[3][ch], m, ends[0].a[ch], ends[0].d[ch]);
                channel_ends<Signed>(large == 0 ? c.q[2][ch] : c.q[0][ch], large == 0 ? c.q[3][ch] : c.q[1][ch], m, ends[1].a[ch], ends[1].d[ch]);
            }
            bool upper[2];
            const auto run = [&]<Path How>(std::integral_constant<Path, How>) {
                f32 low0[most_pixels];
                f32 low1[8];
                f32 at0[most_pixels];
                f32 at1[8];
                scan<8, How, Index, 0, most_pixels, 0>(ends[0], low0, at0, upper[0]);
                scan<8, How, Index, 8, 8, 15>(ends[1], low1, at1, upper[1]);
                f32 error[16];
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    error[i] = in_large(i) ? low0[i < most_pixels ? i : 0] : low1[i % 8];
                    if constexpr(Index) { at[i] = in_large(i) ? at0[i < most_pixels ? i : 0] : at1[i % 8]; }
                }
                // (In any order while the sum is exact.)
                c.error = How == Path::Plain ? sum_slots(error) : sum_low<How>(error);
            };
            bool again = Weighted;
            if constexpr(!Weighted) {
                if(whole_warp(near(ends[0]) && near(ends[1]) && small())) {
                    run(std::integral_constant<Path, Path::Narrow>{});
                } else {
                    run(std::integral_constant<Path, Path::Wide>{});
                }
                again = c.error >= nearly && limit > nearly;
            }
            if(again) { run(std::integral_constant<Path, Path::Plain>{}); }
            c.swap[0] = large == 0 ? upper[0] : upper[1];
            c.swap[1] = large == 0 ? upper[1] : upper[0];
            bool fits = true;
#pragma unroll
            for(u32 ch = 0; ch < 3; ++ch) {
#pragma unroll
                for(u32 e = 0; e < 4; ++e) {
                    const f32 delta = c.q[e][ch] - c.q[1][ch];
                    fits = fits && delta >= -m.limit[ch] && delta < m.limit[ch];
                }
            }
            if(c.swap[0] && !fits) { c.error = infinity; }
            if constexpr(Index) {
#pragma unroll
                for(u32 i = 0; i < 16; ++i) { at[i] = (in_large(i) ? upper[0] : upper[1]) ? 1.0f - at[i] : at[i]; }
            }
        }

        // ---- Fitting ----

        // bc6h.cpp's principal_line of n pixels: a region's (Masked: the bits of members) or all 16.
        template<bool Masked>
        [[nodiscard]] SLOP_GPU auto principal_line(u32 members, f32 n) const -> Line {
            f32 mean[3];
            f32 y[3][16];
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                // The sum of the values is exact in any order.
                f32 total = sum[c];
                if constexpr(Masked) {
                    total = 0.0f;
#pragma unroll
                    for(u32 i = 0; i < 16; ++i) { total += ((members >> i) & 1u) != 0 ? x[c][i] : 0.0f; }
                }
                mean[c] = __fmaf_rn(origin[c], n, total) / n;
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    y[c][i] = value(c, i) - mean[c];
                    if constexpr(Weighted) { y[c][i] = p.root_w[c] * y[c][i]; }
                    if constexpr(Masked) { y[c][i] = ((members >> i) & 1u) != 0 ? y[c][i] : 0.0f; }
                }
            }
            f32 s[6];
            const auto scatter = [&](u32 j, u32 a, u32 b) {
                f32 t[16];
#pragma unroll
                for(u32 i = 0; i < 16; ++i) { t[i] = y[a][i] * y[b][i]; }
                s[j] = sum16(t);
            };
            scatter(0, 0, 0);
            scatter(1, 0, 1);
            scatter(2, 0, 2);
            scatter(3, 1, 1);
            scatter(4, 1, 2);
            scatter(5, 2, 2);
            Line line;
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                line.a[c] = mean[c];
                line.b[c] = mean[c];
            }
            const f32 trace = s[0] + s[3] + s[5];
            if(!(trace > 0.0f)) { return line; }
            const f32 inv_trace = 1.0f / trace;
#pragma unroll
            for(f32& entry : s) { entry = entry * inv_trace; }
            const bool c1 = s[3] > s[0] && s[3] >= s[5];
            const bool c2 = !c1 && s[5] > s[0] && s[5] > s[3];
            f32 v[3] = {c1 ? s[1] : (c2 ? s[2] : s[0]), c1 ? s[3] : (c2 ? s[4] : s[1]), c1 ? s[4] : (c2 ? s[5] : s[2])};
#pragma unroll
            for(u32 iteration = 0; iteration < 4; ++iteration) {
                const f32 n0 = (s[0] * v[0]) + (s[1] * v[1]) + (s[2] * v[2]);
                const f32 n1 = (s[1] * v[0]) + (s[3] * v[1]) + (s[4] * v[2]);
                const f32 n2 = (s[2] * v[0]) + (s[4] * v[1]) + (s[5] * v[2]);
                v[0] = n0;
                v[1] = n1;
                v[2] = n2;
            }
            const f32 length = sqrtf((v[0] * v[0]) + (v[1] * v[1]) + (v[2] * v[2]));
            if(!(length > 0.0f)) { return line; }
#pragma unroll
            for(f32& entry : v) { entry = entry / length; }
            f32 lo = infinity;
            f32 hi = -infinity;
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
                const f32 t = (y[0][i] * v[0]) + (y[1][i] * v[1]) + (y[2][i] * v[2]);
                const bool in = !Masked || ((members >> i) & 1u) != 0;
                lo = in ? fminf(lo, t) : lo;
                hi = in ? fmaxf(hi, t) : hi;
            }
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                f32 u = v[c];
                if constexpr(Weighted) { u = p.root_w[c] > 0.0f ? v[c] / p.root_w[c] : 0.0f; }
                line.a[c] = clamp_value(mean[c] + (u * lo));
                line.b[c] = clamp_value(mean[c] + (u * hi));
            }
            return line;
        }

        // bc6h.cpp's least_squares, `at` being the weights of the pixels' entries: over all of them, or over the n pixels of the
        // larger region or of the other one. False: singular, line is unchanged.
        enum class Of : u32 { All, Large, Small };
        template<Of Which>
        [[nodiscard]] SLOP_GPU auto least_squares(f32 n, const f32 (&at)[16], Line& line) const -> bool {
            constexpr u32 begin = Which == Of::Small ? 8 : 0;
            constexpr u32 end = Which == Of::Large ? most_pixels : 16;
            const auto in = [this](u32 i) { return Which == Of::All || in_large(i) == (Which == Of::Large); };
            f32 beta[16];
            f32 b1 = 0.0f;
            f32 bb = 0.0f;
#pragma unroll
            for(u32 i = begin; i < end; ++i) {
                beta[i] = in(i) ? at[i] : 0.0f;
                b1 += beta[i];
                bb = __fmaf_rn(beta[i], beta[i], bb);
            }
            // (alpha is 1 - beta.)
            const f32 ab = b1 - bb;
            const f32 aa = (n - b1) - ab;
            f32 xa[3];
            f32 xb[3];
            f32 most = 0.0f;
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                f32 total = Which == Of::All ? sum[c] : 0.0f;
                f32 b = 0.0f;
#pragma unroll
                for(u32 i = begin; i < end; ++i) {
                    b = __fmaf_rn(beta[i], x[c][i], b);
                    if constexpr(Which != Of::All) { total += in(i) ? x[c][i] : 0.0f; }
                }
                xb[c] = __fmaf_rn(origin[c], b1, b);
                xa[c] = __fmaf_rn(origin[c], n, total) - xb[c];
                most = fmaxf(most, Signed ? (fabsf(origin[c]) + far[c]) * 16.0f : fmaxf(xa[c], xb[c]));
            }
            if(most > 262144.0f) {
                // Bright pixels: the sums round, so in the CPU encoder's order.
#pragma unroll
                for(u32 c = 0; c < 3; ++c) {
                    f32 ta[16];
                    f32 tb[16];
#pragma unroll
                    for(u32 i = 0; i < 16; ++i) {
                        const bool here = i >= begin && i < end && in(i);
                        const f32 v = value(c, i);
                        ta[i] = here ? (1.0f - beta[i]) * v : 0.0f;
                        tb[i] = here ? beta[i] * v : 0.0f;
                    }
                    xa[c] = Which == Of::All ? sum16(ta) : sum_slots(ta);
                    xb[c] = Which == Of::All ? sum16(tb) : sum_slots(tb);
                }
            }
            const f32 det = (aa * bb) - (ab * ab);
            if(!(det > 1e-4f * aa * bb)) { return false; }
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                line.a[c] = clamp_value(((xa[c] * bb) - (xb[c] * ab)) / det);
                line.b[c] = clamp_value(((xb[c] * aa) - (xa[c] * ab)) / det);
            }
            return true;
        }

        // Swaps a line's ends when the anchor pixel (its values v) is nearer the second one.
        SLOP_GPU void orient(Line& line, const f32 (&v)[3]) const {
            f32 da = 0.0f;
            f32 db = 0.0f;
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                f32 a = v[c] - line.a[c];
                f32 b = v[c] - line.b[c];
                if constexpr(Weighted) {
                    da += p.w[c] * a * a;
                    db += p.w[c] * b * b;
                } else {
                    da += a * a;
                    db += b * b;
                }
            }
            const bool swap = db < da;
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                const f32 a = line.a[c];
                line.a[c] = swap ? line.b[c] : a;
                line.b[c] = swap ? a : line.b[c];
            }
        }
        SLOP_GPU void orient(Line& line) const {
            const f32 v[3] = {value(0, 0), value(1, 0), value(2, 0)};
            orient(line, v);
        }
        // The lines of two regions, whose anchors are in the first and the last slot.
        SLOP_GPU void orient(Line (&lines)[2]) const {
            f32 v[2][3];
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                v[0][c] = value(c, 0);
                v[1][c] = value(c, 15);
            }
#pragma unroll
            for(u32 r = 0; r < 2; ++r) {
                const f32 anchor[3] = {large == r ? v[0][0] : v[1][0], large == r ? v[0][1] : v[1][1], large == r ? v[0][2] : v[1][2]};
                orient(lines[r], anchor);
            }
        }

        // Tweak t of a line (bc6h.cpp's widened) in a palette of one or two regions.
        [[nodiscard]] static SLOP_GPU auto widened(const Line& line, u32 regions, u32 t) -> Line {
            const f32 f0 = widening.at[regions - 1][t][0];
            const f32 f1 = widening.at[regions - 1][t][1];
            Line w;
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                const f32 d = line.b[c] - line.a[c];
                w.a[c] = clamp_value(line.a[c] + (d * f0));
                w.b[c] = clamp_value(line.a[c] + (d * f1));
            }
            return w;
        }

        // ---- One region ----

        // The candidate of a line in a mode, its second end moved into the reach of the first. True: it was in reach.
        SLOP_GPU auto quantize(const Line& line, u32 mode, const ModeData& m, One& c) const -> bool {
            bool inside = true;
            c.mode = mode;
#pragma unroll
            for(u32 ch = 0; ch < 3; ++ch) {
                const f32 a = nearest_field<Signed, false>(line.a[ch], m);
                const f32 b = nearest_field<Signed, false>(line.b[ch], m);
                const f32 moved = fminf(fmaxf(b, a - m.limit[ch]), a + (m.limit[ch] - 1.0f));
                c.q[0][ch] = a;
                c.q[1][ch] = moved;
                inside = inside && moved == b;
            }
            return inside;
        }

        // The candidate of a line in the most precise mode that reaches both ends (bc6h.cpp's ranked1). Its data is in m.
        SLOP_GPU void quantize_ranked(const Line& line, ModeData& m, One& c) const {
#pragma unroll 1
            for(u32 i = 0; i < 4; ++i) {
                const u32 mode = 13 - i;
                m = mode_data<Signed>(mode);
                bool may_fit = true;
#pragma unroll
                for(u32 ch = 0; ch < 3; ++ch) { may_fit = may_fit && !(fabsf(line.b[ch] - line.a[ch]) > m.reach[ch]); }
                if(may_fit && quantize(line, mode, m, c)) { return; }
            }
        }

        // Realtime: the best one-region candidate, and its indices (indices_of).
        SLOP_GPU auto realtime(u32 (&index)[2]) const -> One {
            Line line = principal_line<false>(0, 16.0f);
            orient(line);
            const Line principal = line;
            One best;
            best.error = infinity;
            f32 at[16];
            // The line; then least squares from its indices; and mode 11, which has no deltas, where the anchor swap put
            // those of every candidate out of reach. (A flat block's line is its value, which mode 14 has exactly.)
#pragma unroll 1
            for(u32 step = 0; step < 3; ++step) {
                One c;
                ModeData m;
                if(step == 2) {
                    if(best.error < infinity) { break; }
                    m = mode_data<Signed>(10);
                    (void)quantize(principal, 10, m, c);
                } else {
                    if(step == 1) {
                        if(best.error == infinity || best.error == 0.0f) { continue; }
                        if(!least_squares<Of::All>(16.0f, at, line)) { break; }
                        orient(line);
                    }
                    quantize_ranked(line, m, c);
                }
                judge<true>(c, m, best.error, at);
                if(c.error < best.error) {
                    best = c;
                    indices_of(at, index);
                }
            }
            return best;
        }

        // The one-region part of Balanced and Production: every mode on the principal line (tweak 0) and on it widened by the
        // tweaks of the mask, then least squares into every mode for as long as that helps.
        SLOP_GPU void every_mode(u32 tweaks, One& best) const {
            Line base = principal_line<false>(0, 16.0f);
            orient(base);
            f32 start = infinity;
            u32 passes = 0;
            while(true) {
                Line line;
                if(tweaks != 0) {
                    const auto t = static_cast<u32>(__ffs(static_cast<int>(tweaks)) - 1);
                    tweaks &= tweaks - 1;
                    line = t == 0 ? base : widened(base, 1, t);
                } else {
                    if(passes++ == balanced_passes || best.error == 0.0f || !(best.error < start)) { return; }
                    start = best.error;
                    One s = best;
                    f32 at[16];
                    judge<true>(s, mode_data<Signed>(s.mode), start, at);
                    if(!least_squares<Of::All>(16.0f, at, line)) { return; }
                    orient(line);
                }
#pragma unroll 1
                for(u32 mode = 13; mode >= 10; --mode) {
                    const ModeData m = mode_data<Signed>(mode);
                    One c;
                    (void)quantize(line, mode, m, c);
                    f32 unused[16];
                    judge<false>(c, m, best.error, unused);
                    if(c.error < best.error) { best = c; }
                }
            }
        }

        // The indices of one region, 4 bits each. An index is its weight times 15, rounded, which leaves it in the float's low
        // bits.
        static SLOP_GPU void indices_of(const f32 (&at)[16], u32 (&index)[2]) {
#pragma unroll
            for(u32 i = 0; i < 16; ++i) { index[i / 8] = __funnelshift_r(i % 8 == 0 ? 0u : index[i / 8], __float_as_uint(__fmaf_rn(at[i], 15.0f, bias)), 4); }
        }

        [[nodiscard]] static SLOP_GPU auto write(const One& c, const u32 (&index)[2]) -> uint4 {
            i32 a[3];
            i32 b[3];
#pragma unroll
            for(u32 ch = 0; ch < 3; ++ch) {
                a[ch] = to_int(c.swap ? c.q[1][ch] : c.q[0][ch]);
                b[ch] = to_int(c.swap ? c.q[0][ch] : c.q[1][ch]);
            }
            return write_one(c.mode, a, b, index[0], index[1]);
        }

        // ---- Two regions ----

        // v, but what is computed from it stays where it is in the code: out of a loop and into registers it would not pay.
        [[nodiscard]] static SLOP_GPU auto here(f32 v) -> f32 {
            asm volatile("" : "+f"(v));
            return v;
        }

        // bc6h.cpp's rank_shapes: the first `Count` shapes, best first. (Not const: x is less its mean meanwhile.)
        template<u32 Count>
        SLOP_GPU void rank_shapes(u32 (&order)[Count]) {
            f32 mean[3];
            f32 total[9];
            i32 best[Count];
            // (Exact both ways: the mean of 16 integers has 4 more bits.)
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                mean[c] = sum[c] / 16.0f;
#pragma unroll
                for(u32 i = 0; i < 16; ++i) { x[c][i] -= mean[c]; }
            }
            constexpr u32 product_of[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
            const auto y = [this](u32 c, u32 i) { return Weighted ? p.root_w[c] * x[c][i] : x[c][i]; };
#pragma unroll
            for(u32 k = 0; k < 9; ++k) {
                f32 t[16];
#pragma unroll
                for(u32 i = 0; i < 16; ++i) { t[i] = k < 3 ? y(k % 3, i) : y(product_of[(k + 3) % 6][0], i) * y(product_of[(k + 3) % 6][1], i); }
                total[k] = sum16(t);
            }
            // (Compared as signed integers: a sum may round to a little below 0.)
#pragma unroll
            for(i32& key : best) { key = std::numeric_limits<i32>::max(); }
            // The sums over region 1, each shape's from the prefix it shares with the one before (shape_walk). A loop with a
            // switch, as the code of 32 shapes would not fit in the instruction cache.
            f32 now[9];
            f32 saved[WalkPlan::slots][9];
#pragma unroll 1
            for(u32 t = 0; t < shape_count; ++t) {
                const auto sums = [&]<u32 T>(std::integral_constant<u32, T>) {
                    constexpr u32 s = shape_walk.shape[T];
                    constexpr u32 shared = shape_walk.shared[T];
                    constexpr u32 from = walk_plan.from[T];
                    if constexpr(shared > 0) {
#pragma unroll
                        for(u32 k = 0; k < 9; ++k) { now[k] = saved[from][k]; }
                    }
                    const auto add = [&]<u32 D>(std::integral_constant<u32, D>) {
                        if constexpr(D >= shared) {
                            constexpr u32 i = shape_lists.pixel[s][D];
                            const f32 y0 = here(y(0, i));
                            const f32 y1 = here(y(1, i));
                            const f32 y2 = here(y(2, i));
                            const f32 v[9] = {y0, y1, y2, y0 * y0, y0 * y1, y0 * y2, y1 * y1, y1 * y2, y2 * y2};
#pragma unroll
                            for(u32 k = 0; k < 9; ++k) { now[k] = D == 0 ? v[k] : now[k] + v[k]; }
                            constexpr u32 slot = walk_plan.save[T][D + 1];
                            if constexpr(slot < WalkPlan::slots) {
#pragma unroll
                                for(u32 k = 0; k < 9; ++k) { saved[slot][k] = now[k]; }
                            }
                        }
                    };
                    [&]<u32... D>(std::integer_sequence<u32, D...>) { (add(std::integral_constant<u32, D>{}), ...); }(std::make_integer_sequence<u32, shape_lists.count[s]>{});
                };
                [&]<u32... T>(std::integer_sequence<u32, T...>) {
                    (void)((t == T && (sums(std::integral_constant<u32, T>{}), true)) || ...);
                }(std::make_integer_sequence<u32, shape_count>{});
                f32 rest[9];
#pragma unroll
                for(u32 k = 0; k < 9; ++k) { rest[k] = total[k] - now[k]; }
                const u32 shape = walk_data.shape[t];
                const f32 score = off_axis(rest, shape_data.inv_n[0][shape]) + off_axis(now, shape_data.inv_n[1][shape]);
                u32 bits = __float_as_uint(score);
                // With channel weights far apart (1e12 and more) a score can overflow: a NaN is negative on x86, and comes first.
                if constexpr(Weighted) { bits = score != score ? 0xFFC00000u : bits; }
                i32 key = static_cast<i32>((bits & ~31u) | shape);
#pragma unroll
                for(i32& b : best) {
                    const i32 less = min(key, b);
                    key = max(key, b);
                    b = less;
                }
            }
#pragma unroll
            for(u32 k = 0; k < Count; ++k) { order[k] = static_cast<u32>(best[k]) & 31u; }
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
#pragma unroll
                for(u32 i = 0; i < 16; ++i) { x[c][i] += mean[c]; }
            }
        }

        // The scatter a region's pixels leave off its principal axis, from their sums.
        [[nodiscard]] static SLOP_GPU auto off_axis(const f32 (&total)[9], f32 inv_n) -> f32 {
            const f32 m0 = total[0] * inv_n;
            const f32 m1 = total[1] * inv_n;
            const f32 m2 = total[2] * inv_n;
            f32 s0 = total[3] - (total[0] * m0);
            f32 s1 = total[4] - (total[0] * m1);
            f32 s2 = total[5] - (total[0] * m2);
            f32 s3 = total[6] - (total[1] * m1);
            f32 s4 = total[7] - (total[1] * m2);
            f32 s5 = total[8] - (total[2] * m2);
            const f32 trace = s0 + s3 + s5;
            const f32 inv_t = trace > 0.0f ? 1.0f / trace : 0.0f;
            s0 *= inv_t;
            s1 *= inv_t;
            s2 *= inv_t;
            s3 *= inv_t;
            s4 *= inv_t;
            s5 *= inv_t;
            const bool c1 = s3 > s0 && s3 >= s5;
            const bool c2 = !c1 && s5 > s0 && s5 > s3;
            f32 e0 = c1 ? s1 : (c2 ? s2 : s0);
            f32 e1 = c1 ? s3 : (c2 ? s4 : s1);
            f32 e2 = c1 ? s4 : (c2 ? s5 : s2);
            f32 g0 = 0.0f;
            f32 g1 = 0.0f;
            f32 g2 = 0.0f;
#pragma unroll
            for(u32 iteration = 0; iteration < 4; ++iteration) {
                g0 = (s0 * e0) + (s1 * e1) + (s2 * e2);
                g1 = (s1 * e0) + (s3 * e1) + (s4 * e2);
                g2 = (s2 * e0) + (s4 * e1) + (s5 * e2);
                if(iteration == 3) { break; }
                e0 = g0;
                e1 = g1;
                e2 = g2;
            }
            const f32 norm = (e0 * e0) + (e1 * e1) + (e2 * e2);
            const f32 lambda = norm > 0.0f ? ((e0 * g0) + (e1 * g1) + (e2 * g2)) / norm : 0.0f;
            const f32 rest = 1.0f - lambda;
            return trace * (Weighted ? (rest < 0.0f ? 0.0f : rest) : fmaxf(rest, 0.0f));  // (NaN stays: see rank_shapes)
        }

        // The principal lines of a shape's regions, oriented. Arranges the pixels for the shape.
        SLOP_GPU void lines_of(u32 shape, Line (&lines)[2]) {
            const u32 mask = shape_data.mask[shape];
            const f32 n1 = static_cast<f32>(__popc(mask));
            restore();
#pragma unroll 1
            for(u32 r = 0; r < 2; ++r) {
                const Line line = principal_line<true>(r == 0 ? ~mask : mask, r == 0 ? 16.0f - n1 : n1);
                if(r == 0) {
                    lines[0] = line;
                } else {
                    lines[1] = line;
                }
            }
            arrange(shape);
            orient(lines);
        }

        // The lines' fields at a precision (that of mode data m).
        static SLOP_GPU void quantize(const Line (&lines)[2], const ModeData& m, f32 (&q)[4][3]) {
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                q[0][c] = nearest_field<Signed, true>(lines[0].a[c], m);
                q[1][c] = nearest_field<Signed, true>(lines[0].b[c], m);
                q[2][c] = nearest_field<Signed, true>(lines[1].a[c], m);
                q[3][c] = nearest_field<Signed, true>(lines[1].b[c], m);
            }
        }
        // Moves the other ends into the reach of the first one. True: they were.
        static SLOP_GPU auto move_inside(const ModeData& m, f32 (&q)[4][3]) -> bool {
            bool inside = true;
#pragma unroll
            for(u32 e = 1; e < 4; ++e) {
#pragma unroll
                for(u32 c = 0; c < 3; ++c) {
                    const f32 moved = fminf(fmaxf(q[e][c], q[0][c] - m.limit[c]), q[0][c] + (m.limit[c] - 1.0f));
                    inside = inside && moved == q[e][c];
                    q[e][c] = moved;
                }
            }
            return inside;
        }

        // The modes of bc6h.cpp's ranked2 for a pair of lines, one at a time.
        struct Ladder {
            f32 far[3];     // the greatest distance of the other ends from the first
            u32 group = 0;  // the next one to look at
            u32 wanted;     // modes with deltas still to find
            bool absolute;  // whether mode 10 comes last; it also does where no other mode reaches the ends
            bool found = false;

            SLOP_GPU Ladder(const Line (&lines)[2], u32 groups, bool mode10) : wanted{groups}, absolute{mode10} {
#pragma unroll
                for(u32 c = 0; c < 3; ++c) {
                    far[c] = fmaxf(fmaxf(fabsf(lines[0].b[c] - lines[0].a[c]), fabsf(lines[1].a[c] - lines[0].a[c])), fabsf(lines[1].b[c] - lines[0].a[c]));
                }
            }

            // The mode of a group that has these distances within reach (less than limit + slack steps): group_count: none.
            [[nodiscard]] static SLOP_GPU auto fitting(const ModeGroup& g, const f32 (&distance)[3], f32 step, f32 slack) -> u32 {
                const f32 one = step * (g.limit + slack);
                const f32 two = step * (2.0f * g.limit + slack);
                const bool over0 = distance[0] > one;
                const bool over1 = distance[1] > one;
                const bool over2 = distance[2] > one;
                if(!(over0 || over1 || over2)) { return g.mode; }
                const bool single = (over0 ? 1 : 0) + (over1 ? 1 : 0) + (over2 ? 1 : 0) == 1;
                const bool reach = fmaxf(fmaxf(distance[0], distance[1]), distance[2]) <= two;
                return g.three && single && reach ? g.mode + (over0 ? 0u : (over1 ? 1u : 2u)) : mode_count;
            }

            // The next candidate of the lines: false when there is none.
            SLOP_GPU auto next(const Line (&lines)[2], ModeData& m, Two& c) -> bool {
                while(true) {
                    const bool deltas = wanted > 0 && group < absolute_group;
                    if(!deltas && found && !absolute) { return false; }
                    const ModeGroup g = group_table.group[deltas ? group++ : absolute_group];
                    m = mode_data<Signed>(g.mode);
                    if(deltas && fitting(g, far, m.step, 2.0f) == mode_count) { continue; }
                    quantize(lines, m, c.q);
                    c.mode = g.mode;
                    if(deltas) {
                        // The deltas d as distances: d in [-limit, limit) is |d + 1/2| <= limit - 1/2.
                        f32 distance[3];
#pragma unroll
                        for(u32 ch = 0; ch < 3; ++ch) {
                            const f32 base = c.q[0][ch] - 0.5f;
                            distance[ch] = fmaxf(fmaxf(fabsf(c.q[1][ch] - base), fabsf(c.q[2][ch] - base)), fabsf(c.q[3][ch] - base));
                        }
                        const u32 mode = fitting(g, distance, 1.0f, -0.5f);
                        if(mode == mode_count) { continue; }
                        c.mode = mode;
                        if(mode != g.mode) { m = mode_data<Signed>(mode); }
                        --wanted;
                    } else {
                        wanted = 0;
                        absolute = false;
                    }
                    found = true;
                    return true;
                }
            }
        };

        // Least squares from candidate c, `at` being its weights, in its mode (whose data is m): false when both regions are
        // singular, and c is unchanged.
        [[nodiscard]] SLOP_GPU auto refit(const f32 (&at)[16], const ModeData& m, Two& c) const -> bool {
            Line lines[2];
#pragma unroll
            for(u32 ch = 0; ch < 3; ++ch) {
                const auto value_of = [&m](f32 q) {
                    const f32 v = decoded<Signed, false>(fabsf(q), m);
                    return Signed ? copysignf(v, q) : v;
                };
                lines[0].a[ch] = value_of(c.swap[0] ? c.q[1][ch] : c.q[0][ch]);
                lines[0].b[ch] = value_of(c.swap[0] ? c.q[0][ch] : c.q[1][ch]);
                lines[1].a[ch] = value_of(c.swap[1] ? c.q[3][ch] : c.q[2][ch]);
                lines[1].b[ch] = value_of(c.swap[1] ? c.q[2][ch] : c.q[3][ch]);
            }
            Line first = large == 0 ? lines[0] : lines[1];
            Line second = large == 0 ? lines[1] : lines[0];
            const f32 n = static_cast<f32>(count);
            const bool any0 = least_squares<Of::Large>(n, at, first);
            const bool any1 = least_squares<Of::Small>(16.0f - n, at, second);
            if(!any0 && !any1) { return false; }
            lines[0] = large == 0 ? first : second;
            lines[1] = large == 0 ? second : first;
            orient(lines);
            quantize(lines, m, c.q);
            (void)move_inside(m, c.q);
            return true;
        }

        // Least squares from `start` for as long as the error falls (bc6h.cpp's refine_from), keeping what is better than best.
        // The last pass that found something better, from 1 on, or 0.
        SLOP_GPU auto refine(const Packed& start, u32 passes, Packed& best) const -> u32 {
            u32 last = 0;
            f32 error = start.error();
            if(error == infinity || error == 0.0f) { return last; }
            Two c = unpack_two<Signed>(start.v, start.w);
            const ModeData m = mode_data<Signed>(c.mode);
#pragma unroll 1
            for(u32 pass = 0;; ++pass) {
                // (First the start itself, for its weights.)
                f32 at[16];
                judge<true>(c, m, error, at);
                if(pass > 0) {
                    if(!(c.error < error)) { return last; }
                    error = c.error;
                    if(error < best.error()) {
                        best = pack(c);
                        last = pass;
                    }
                }
                if(pass == passes || error == 0.0f || !refit(at, m, c)) { return last; }
            }
        }

        // Fast: the best candidate of a shape and its indices (indices_of).
        SLOP_GPU auto fast(u32 shape, u64& index) -> Packed {
            static_assert(fast_shapes == 1 && fast_passes == 1);
            Packed best = none(shape);
            Two c;
            c.shape = shape;
            ModeData m;
            {
                Line lines[2];
                lines_of(shape, lines);
                Ladder ladder{lines, 1, false};
                (void)ladder.next(lines, m, c);
            }
            f32 at[16];
#pragma unroll 1
            for(u32 step = 0; step < 2; ++step) {
                if(step == 1 && (best.error() == infinity || best.error() == 0.0f || !refit(at, m, c))) { break; }
                judge<true>(c, m, best.error(), at);
                if(c.error < best.error()) {
                    best = pack(c);
                    index = indices_of(at);
                }
            }
            return best;
        }

        // The candidates of a pair of lines that a Ladder gives, or (groups 0) one in every mode: keeps what is better than best,
        // which has the lines' shape.
        SLOP_GPU void try_lines(const Line (&lines)[2], u32 groups, bool mode10, Packed& best) const {
            Ladder ladder{lines, groups, mode10};
            Two c;
            c.shape = best.shape();
            ModeData m;
            u32 k = 0;
            bool inside = false;
            f32 judged = 0.0f;  // the precision (its step) of the last good candidate that was in reach as it was
#pragma unroll 1
            while(true) {
                if(groups == 0) {
                    // Modes of the same precision have the same candidate where all its deltas are in reach: once is enough.
                    bool again;
                    do {
                        if(k == 10) { return; }
                        c.mode = static_cast<u32>(ladder2_modes >> (4 * k++)) & 15u;
                        m = mode_data<Signed>(c.mode);
                        quantize(lines, m, c.q);
                        inside = move_inside(m, c.q);
                        again = inside && m.step == judged;
                    } while(again);
                } else if(!ladder.next(lines, m, c)) {
                    return;
                }
                f32 unused[16];
                judge<false>(c, m, best.error(), unused);
                if(c.error < best.error()) { best = pack(c); }
                if(inside && c.error < infinity) { judged = m.step; }
            }
        }

        // bc6h.cpp's try_tweaks: best's shape on its principal lines widened by each tweak of the mask.
        SLOP_GPU void try_tweaks(u32 tweaks, Packed& best) {
            Line base[2];
            lines_of(best.shape(), base);
            while(tweaks != 0) {
                const auto t = static_cast<u32>(__ffs(static_cast<int>(tweaks)) - 1);
                tweaks &= tweaks - 1;
                const Line lines[2] = {widened(base[0], 2, t), widened(base[1], 2, t)};
                Packed c = none(best.shape());
                try_lines(lines, 2, true, c);
                if(c.error() < best.error()) { best = c; }
                (void)refine(c, tweak_refine, best);
            }
        }

        // The indices of two regions, 3 bits each, in the order of the pixels.
        [[nodiscard]] SLOP_GPU auto indices_of(const f32 (&at)[16]) const -> u64 {
            u64 index = 0;
#pragma unroll
            for(u32 i = 0; i < 16; ++i) { index |= static_cast<u64>(__float_as_uint(__fmaf_rn(at[i], 7.0f, bias)) & 7u) << (3 * pixel_at(i)); }
            return index;
        }

        [[nodiscard]] static SLOP_GPU auto write(const Two& c, u64 index) -> uint4 {
            i32 q[4][3];
#pragma unroll
            for(u32 ch = 0; ch < 3; ++ch) {
                q[0][ch] = to_int(c.swap[0] ? c.q[1][ch] : c.q[0][ch]);
                q[1][ch] = to_int(c.swap[0] ? c.q[0][ch] : c.q[1][ch]);
                q[2][ch] = to_int(c.swap[1] ? c.q[3][ch] : c.q[2][ch]);
                q[3][ch] = to_int(c.swap[1] ? c.q[2][ch] : c.q[3][ch]);
            }
            return write_two(c.mode, c.shape, q, index);
        }
    };
}
