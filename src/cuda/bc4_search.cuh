#pragma once

// The region search of the BC4/BC5 encoder on the GPU: the best endpoint pair in a region around the range of a channel's
// values (Search::region and regions6 of src/bc4_kernel.hpp; the regions are explained in bc4_tuning.hpp). A region is a job:
// a thread of the pass before writes it (make_job), and a warp searches 32 of them together (Search).
//
// Here a pair is its base b, the low endpoint (e1 in the 8-value mode, e0 in the 6-value mode), and its top t, the high one.
// The region's corner is its highest base with its lowest top, the smallest span; from there the bases go down and the tops up.
//
// Few pairs have to be scored. Only one with an error below the mode's best so far, the target, can change anything, so
//   - the bases and tops where the values below or above them alone cost that much are out: that moves the corner;
//   - a cell of n x n neighbouring pairs is out if a bound of their errors is not below the least error found so far. The
//     search goes from cells of 8x8 pairs to those of 4x4 and 2x2 in it and then to the pairs. Small regions start further down.
// The cells wait in shared memory, whichever job they are of, and the lanes take one each.
//
// The bound: palette entry k of a pair of the cell with the highest base b and the lowest top t is, before rounding, at most
// (n - 1) / 2 away from b - (n - 1) / 2 + k (t - b + n - 1) / steps, entry k of the cell's middle, and the rounding moves it by
// less than 1/2. So a value whose nearest entry of the middle is `a` away is more than a - n / 2 away from every entry of
// every pair. That distance is an integer, and `a` is not (n is even), so it is at least floor(a) - n / 2 + 1.

#include "bc4_block.cuh"

namespace slop::detail::bc4::gpu {
    constexpr u32 all_lanes = 0xFFFFFFFFu;

    // ---- Jobs ----

    // The pairs of a region: bases [base_lo, base_hi], tops [top_lo, top_hi] and spans up to span_hi (the least one follows from
    // these and from the mode).
    struct Area {
        i32 base_lo;
        i32 base_hi;
        i32 top_lo;
        i32 top_hi;
        i32 span_hi;
    };

    // How far a base may go above l, or a top (Top) below h, up to `most`, until the values beyond it alone cost the target.
    template<bool Eight, bool Top>
    [[nodiscard]] SLOP_GPU auto inset_of(const Channel& c, i32 end, i32 most, f32 target) -> i32 {
        i32 good = 0;
        i32 bad = most + 1;
        while(bad - good > 1) {
            const i32 middle = (good + bad) >> 1;
            const f32 at = to_float(Top ? end - middle : end + middle);
            f32 sum = 0.0f;
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
                f32 miss = fmaxf(Top ? c.v[i] - at : at - c.v[i], 0.0f);
                if constexpr(!Eight) { miss = fminf(miss, c.fixed(i)); }
                sum = __fmaf_rn(miss, miss, sum);
            }
            const bool below = sum < target;
            good = below ? middle : good;
            bad = below ? bad : middle;
        }
        return good;
    }

    // Region r around [l, h].
    [[nodiscard]] SLOP_GPU auto area_of(bool eight, const Region& r, i32 l, i32 h, i32 max_value) -> Area {
        const i32 span = h - l;
        const auto quarters = [&](i32 q) {
            const auto n = static_cast<u32>(q * span);
            return static_cast<i32>(eight ? (n + 27) / 28 : (n + 19) / 20) + r.margin;
        };
        const i32 in = quarters(r.inset);
        const i32 out = quarters(r.outset);
        return {.base_lo = max(l - out, 0),
            .base_hi = min(l + in, max_value),
            .top_lo = max(h - in, 0),
            .top_hi = min(h + out, max_value),
            .span_hi = min(min(max_value, span + quarters(r.extend)), span + 2 * out)};
    }
    // The same without the bases and tops where the values below or above them alone cost the target already.
    template<bool Eight>
    [[nodiscard]] SLOP_GPU auto area_of(const Channel& c, const Region& r, i32 l, i32 h, f32 target) -> Area {
        Area a = area_of(Eight, r, l, h, c.p.max_value);
        a.base_hi = l + inset_of<Eight, false>(c, l, a.base_hi - l, target);
        a.top_lo = h - inset_of<Eight, true>(c, h, h - a.top_lo, target);
        return a;
    }

    // A region to search in 8 bytes: base_hi | top_lo << 8 | base_lo << 16 | top_hi << 24; and
    // span_hi | (8-value mode) << 8 | 1 << 9 | (target - 1) << 16, or 0 for none. (The pairs on the values' range itself, which
    // every channel starts from, cost up to 16 * 26^2, so the target fits.)
    using Job = uint2;
    [[nodiscard]] SLOP_GPU auto make_job(bool eight, const Area& a, f32 target) -> Job {
        const u32 ends = static_cast<u32>(a.base_hi) | (static_cast<u32>(a.top_lo) << 8) | (static_cast<u32>(a.base_lo) << 16) | (static_cast<u32>(a.top_hi) << 24);
        return make_uint2(ends, static_cast<u32>(a.span_hi) | (eight ? 0x100u : 0u) | 0x200u | (static_cast<u32>(to_int(target + bias) - 1) << 16));
    }

    [[nodiscard]] SLOP_GPU auto area_of(const Job& job) -> Area {
        const auto byte = [](u32 word, u32 k) { return static_cast<i32>((word >> (8 * k)) & 0xFFu); };
        return {.base_lo = byte(job.x, 2), .base_hi = byte(job.x, 0), .top_lo = byte(job.x, 1), .top_hi = byte(job.x, 3), .span_hi = byte(job.y, 0)};
    }

    // What a job finds: error << 16 | span << 8 | base of the first of the best pairs, spans ascending, then bases; or nothing in
    // the low half where no pair is below the target.
    constexpr u32 nothing = 0xFFFFu;
    SLOP_GPU void judge_found(Channel& c, bool eight, u32 found) {
        if((found & 0xFFFFu) == nothing) { return; }
        const auto base = static_cast<i32>(found & 0xFFu);
        const i32 top = base + static_cast<i32>((found >> 8) & 0xFFu);
        c.judge(eight ? top : base, eight ? base : top, to_float(static_cast<i32>(found >> 16)));
    }

    // ---- The search ----

    // Here a value v is the float v / 256: then __saturatef keeps differences from going below 0. A float of 1.5 * 2^15 + v / 256
    // has v in its low bits, and adding to it rounds to a whole value.
    constexpr f32 unit_bias = 49152.0f;
    constexpr u32 unit_bias_bits = 0x47400000u;
    [[nodiscard]] SLOP_GPU auto to_unit(i32 value) -> f32 { return __uint_as_float(unit_bias_bits + static_cast<u32>(value)) - unit_bias; }

    // An area that has been searched, as floats: ends beyond the possible values where it reaches them, for cells that do too.
    struct Searched {
        f32 base_lo;
        f32 base_hi;
        f32 top_lo;
        f32 top_hi;
        f32 span_hi;
    };

    struct Shared {
        uint4 values[32];  // of each job: ascending, a byte each
        Job job[32];
        u32 best[32];   // the error to stay below or at, and what is found (as `nothing` says)
        u32 first[32];  // the number of the job's first root (a cell that the search starts with)
        u32 root[32];   // its roots' level | bases per row << 8 (0: they are by diagonals)
        Searched searched[32];  // the previous stage's region, which has no better pair
        // Cells that wait: slot | level << 5 | i << 8 | j << 16, of 2^level pairs a side, with their highest base i cells below the
        // region's and their lowest top j cells above.
        u32 cells[31 + 128];  // of level 2 and 3
        u32 quads[31 + 128];  // of level 1
    };

    // Near: with the 6-value mode's fixed entries. (Without them a pair's error is too high, but not one below the target if every
    // value's distance to them alone costs as much as that.)
    // Again: from the second stage on, with m.searched.
    template<bool Near, bool Again>
    struct Search {
        Shared& m;
        const u32 lane;
        const i32 max_value;

        // Puts the calling lanes' values into the lists' free places, in which there is room for all.
        SLOP_GPU void push(u32 (&list)[31 + 128], u32& count, bool wanted, u32 item) const {
            const u32 mask = __ballot_sync(all_lanes, wanted);
            if(wanted) { list[count + __popc(mask & ((1u << lane) - 1u))] = item; }
            count += __popc(mask);
        }

        // Takes a job for each lane (y = 0: none), as the jobs of the slots 0 to 31. Returns their number of roots.
        // before: the previous stage's regions of the 8-value and the 6-value mode.
        [[nodiscard]] SLOP_GPU auto load(const uint4& values, const Job& job, const Region& before8, const Region& before6) const -> u32 {
            u32 roots = 0;
            if(job.y != 0) {
                const Area area = area_of(job);
                // The region in cells of a level: a triangle of diagonals, or a rectangle where that is smaller.
                u32 level = 1;
                u32 wide = 0;
                for(;; ++level) {
                    const auto cells = [&](i32 pairs) { return static_cast<u32>((pairs + (1 << level) - 1) >> level); };
                    const u32 bases = cells(area.base_hi - area.base_lo + 1);
                    const u32 rectangle = bases * cells(area.top_hi - area.top_lo + 1);
                    const u32 diagonals = cells(area.span_hi - (area.top_lo - area.base_hi) + 1);
                    const u32 triangle = diagonals * (diagonals + 1) / 2;
                    wide = rectangle < triangle ? bases : 0;
                    roots = min(rectangle, triangle);
                    if(roots <= (level == 1 ? 20 : 32) || level == 3) { break; }
                }
                m.values[lane] = values;
                m.job[lane] = job;
                m.root[lane] = level | (wide << 8);
                if constexpr(Again) {
                    const bool eight = (job.y & 0x100u) != 0;
                    const Area a = area_of(eight, eight ? before8 : before6, static_cast<i32>(values.x & 0xFFu), static_cast<i32>(values.w >> 24), max_value);
                    m.searched[lane] = {.base_lo = to_unit(a.base_lo) - (a.base_lo == 0 ? 1.0f : 0.0f),
                        .base_hi = to_unit(a.base_hi),
                        .top_lo = to_unit(a.top_lo),
                        .top_hi = to_unit(a.top_hi) + (a.top_hi == max_value ? 1.0f : 0.0f),
                        .span_hi = to_unit(a.span_hi) + (a.span_hi == max_value ? 1.0f : 0.0f)};
                }
            }
            m.best[lane] = job.y | nothing;
            u32 sum = roots;
#pragma unroll
            for(u32 k = 1; k < 32; k *= 2) {
                const u32 before = __shfl_up_sync(all_lanes, sum, k);
                if(lane >= k) { sum += before; }
            }
            m.first[lane] = sum - roots;
            return __shfl_sync(all_lanes, sum, 31);
        }

        // Root r of all.
        SLOP_GPU void root(u32 r, u32& cells, u32& quads, u32 total) const {
            u32 item = 0;
            bool inside = false;
            if(r < total) {
                u32 slot = 0;
#pragma unroll
                for(u32 k = 16; k > 0; k /= 2) { slot += m.first[slot + k] <= r ? k : 0; }
                const Area area = area_of(m.job[slot]);
                const u32 level = m.root[slot] & 0xFFu;
                const u32 wide = m.root[slot] >> 8;
                const u32 k = r - m.first[slot];
                u32 i;
                u32 j;
                if(wide != 0) {
                    j = k / wide;
                    i = k - j * wide;
                } else {
                    // Diagonal n starts at n (n + 1) / 2.
                    const auto n = static_cast<u32>(sqrtf(static_cast<f32>(2 * k) + 0.25f) - 0.5f);
                    i = k - n * (n + 1) / 2;
                    j = n - i;
                }
                const i32 b = area.base_hi - static_cast<i32>(i << level);
                const i32 t = area.top_lo + static_cast<i32>(j << level);
                inside = b >= area.base_lo && t <= area.top_hi && t - b <= area.span_hi;
                item = slot | (level << 5) | (i << 8) | (j << 16);
            }
            push(m.cells, cells, inside && ((item >> 5) & 3u) != 1, item);
            push(m.quads, quads, inside && ((item >> 5) & 3u) == 1, item);
        }

        // Splits a cell into 2x2 smaller ones. Leaf: into pairs, which it scores; otherwise into cells, and keeps those with a bound
        // that is low enough.
        template<bool Leaf>
        SLOP_GPU void split(u32 item, bool on, u32& cells, u32& quads) const {
            const u32 slot = item & 31u;
            const u32 level = Leaf ? 0 : ((item >> 5) & 3u) - 1;  // of the smaller ones
            f32 v[16];
            f32 biased[16];
            f32 fixed[16];
            // The first smaller cell's highest base and lowest top, the region, and what the errors may be.
            f32 base0 = 0.0f;
            f32 top0 = 0.0f;
            f32 base_lo = 0.0f;
            f32 top_hi = 0.0f;
            f32 span_hi = 0.0f;
            f32 steps = 0.0f;
            f32 step = 0.0f;
            f32 limit = 0.0f;
            Searched searched{};
            if(on) {
                const Job job = m.job[slot];
                const uint4 bytes = m.values[slot];
                const u32 words[4] = {bytes.x, bytes.y, bytes.z, bytes.w};
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    biased[i] = __uint_as_float(__byte_perm(words[i / 4], unit_bias_bits, 0x7650u | (i % 4)));
                    v[i] = biased[i] - unit_bias;
                    if constexpr(Near) { fixed[i] = fminf(v[i], to_unit(max_value) - v[i]); }
                }
                const auto unit_of = [&](u32 word, u32 byte) { return __uint_as_float(__byte_perm(word, unit_bias_bits, 0x7650u | byte)) - unit_bias; };
                base0 = unit_of(job.x, 0) - to_unit(static_cast<i32>(((item >> 8) & 0xFFu) << (level + 1)));
                top0 = unit_of(job.x, 1) + to_unit(static_cast<i32>((item >> 16) << (level + 1)));
                base_lo = unit_of(job.x, 2);
                top_hi = unit_of(job.x, 3);
                span_hi = unit_of(job.y, 0);
                const bool eight = (job.y & 0x100u) != 0;
                steps = eight ? 7.0f : 5.0f;
                step = eight ? 1.0f / 7.0f : 1.0f / 5.0f;
                if constexpr(Again) { searched = m.searched[slot]; }
                limit = to_unit(static_cast<i32>(m.best[slot] >> 16)) * (1.0f / 256.0f);
            }
            __syncwarp();
            // The pairs along a side of a smaller cell, and those but one.
            const f32 side = Leaf ? 1.0f / 256.0f : (level == 1 ? 2.0f / 256.0f : 4.0f / 256.0f);
            const f32 others = side - 1.0f / 256.0f;
            const f32 slack = unit_bias + (level == 2 ? 1.0f / 256.0f : 0.0f);  // what the bound takes off, half a side less 1
            const auto known = [&](f32 low, f32 high, f32 span) {
                return low <= searched.base_hi && low - others >= searched.base_lo && high >= searched.top_lo && high + others <= searched.top_hi && span + 2.0f * others <= searched.span_hi;
            };
            const u32 smaller = slot | (level << 5) | ((item & 0x7FFF7F00u) << 1);
            const bool mixed = !Leaf && __any_sync(all_lanes, on && level != 1);
#pragma unroll
            for(u32 q = 0; q < 4; ++q) {
                const f32 low = (q & 1u) != 0 ? base0 - side : base0;
                const f32 high = (q >> 1) != 0 ? top0 + side : top0;
                f32 span = high - low;
                bool good = on && low >= base_lo && high <= top_hi && span <= span_hi;
                if constexpr(Again) { good = good && !known(low, high, span); }
                // (A span of 0 is the 6-value mode's.)
                if constexpr(Leaf) { good = good && span >= (steps == 7.0f ? 1.0f / 256.0f : 0.0f); }
                f32 sum = 0.0f;
                if(good) {
                    // The pair, or the cell's middle.
                    const f32 base = Leaf ? low : low - 0.5f * others;
                    if constexpr(!Leaf) { span = span + others; }
                    f32 slope;
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(slope) : "f"(span));
                    const f32 origin = -base * slope;
                    const f32 unit = span * step;
                    const f32 start = base + unit_bias;  // (exact for a leaf)
#pragma unroll
                    for(u32 k = 0; k < 16; ++k) {
                        // The nearest entry's position. (Where two are as near, either gives the same.)
                        const f32 x = __saturatef(__fmaf_rn(v[k], slope, origin));
                        const f32 at = __fmaf_rn(x, steps, bias) - bias;
                        f32 miss;
                        if constexpr(Leaf) {
                            miss = biased[k] - __fmaf_rn(at, unit, start);
                            if constexpr(Near) { miss = fminf(fabsf(miss), fixed[k]); }
                        } else {
                            const f32 a = __fmaf_rn(at, unit, base) - v[k];
                            miss = __saturatef(__fadd_rd(fabsf(a), unit_bias) - slack);
                            if constexpr(Near) { miss = fminf(miss, fixed[k]); }
                        }
                        sum = __fmaf_rn(miss, miss, sum);
                    }
                    good = sum <= limit;
                }
                if constexpr(Leaf) {
                    if(good) {
                        const u32 error = __float_as_uint(sum + 192.0f) << 16;  // 1.5 * 2^7: the sum's last bit is 2^-16
                        const u32 pair = ((__float_as_uint(span + unit_bias) & 0xFFu) << 8) | (__float_as_uint(low + unit_bias) & 0xFFu);
                        (void)atomicMin(&m.best[slot], error | pair);
                    }
                } else {
                    const u32 cell = smaller + ((q & 1u) << 8) + ((q >> 1) << 16);
                    if(mixed) { push(m.cells, cells, good && level != 1, cell); }
                    push(m.quads, quads, good && level == 1, cell);
                }
            }
            __syncwarp();
        }

        // Runs the jobs taken by `load`, which returned `total`. What they find is in m.best then.
        SLOP_GPU void run(u32 total) const {
            u32 next = 0;
            u32 cells = 0;
            u32 quads = 0;
            __syncwarp();
            for(;;) {
                const auto pop = [&](u32& count) {
                    const u32 before = count;
                    count -= min(count, 32u);
                    return before;
                };
                if(quads >= 32 || (quads > 0 && cells == 0 && next >= total)) {
                    const u32 end = pop(quads);
                    const bool on = quads + lane < end;
                    split<true>(on ? m.quads[quads + lane] : 0, on, cells, quads);
                } else if(cells >= 32 || (cells > 0 && next >= total)) {
                    const u32 end = pop(cells);
                    const bool on = cells + lane < end;
                    split<false>(on ? m.cells[cells + lane] : 0, on, cells, quads);
                } else if(next < total) {
                    root(next + lane, cells, quads, total);
                    next += 32;
                    __syncwarp();
                } else {
                    break;
                }
            }
        }
    };

    // The search for the few blocks with values so near to 0 or the maximum that the 6-value mode's fixed entries matter. There a
    // region depends on what the one before found, so a warp runs all regions of a stage for one block.
    struct SlowSearch {
        Shared& m;
        const u32 lane;
        const uint4 values;  // ascending

        template<bool Eight>
        SLOP_GPU void region(i32 l, i32 h, const Region& r, Channel& c) const {
            const f32 target = (Eight ? c.best8 : c.best6).error;
            const Job job = make_job(Eight, area_of<Eight>(c, r, l, h, target), target);
            const Search<!Eight, false> search{m, lane, c.p.max_value};
            search.run(search.load(values, lane == 0 ? job : make_uint2(0, 0), r, r));
            judge_found(c, Eight, m.best[0]);
            __syncwarp();
        }

        // The 6-value regions: around the range of the values other than 0 and max_value, and around the ranges that leave up to
        // r.trim of the smallest or largest of them to the fixed entries, when that alone costs less than the best error so far.
        SLOP_GPU void regions6(const Region& r, Channel& c) const {
            const auto at = [&](i32 i) {
                const u32 word = (i & 8) != 0 ? ((i & 4) != 0 ? values.w : values.z) : ((i & 4) != 0 ? values.y : values.x);
                return static_cast<i32>((word >> (8 * (i & 3))) & 0xFFu);
            };
            i32 first = 0;
            i32 end = 15;
            while(first < 16 && at(first) == 0) { ++first; }
            while(end >= 0 && at(end) == c.p.max_value) { --end; }
            i32 low_cost = 0;
            for(u32 low = 0; low <= r.trim && first <= end; ++low) {
                i32 cost = low_cost;
                i32 last = end;
                for(u32 high = 0; low + high <= r.trim && first <= last; ++high) {
                    if(to_float(cost) < c.best().error) { region<false>(at(first), at(last), r, c); }
                    const i32 value = at(last);
                    for(; last >= 0 && at(last) == value; --last) { cost += (c.p.max_value - value) * (c.p.max_value - value); }
                }
                const i32 value = at(first);
                for(; first < 16 && at(first) == value; ++first) { low_cost += value * value; }
            }
        }
    };
}
