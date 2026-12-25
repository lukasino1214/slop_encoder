#pragma once

// The cluster fit's scan on the GPU: finds the best of up to 969 ordered splits of a block's points (its distinct colours)
// into clusters, along a direction, scored as split_error does. This is where the slower tiers spend their time.
//
// A warp scans 32 blocks at once, one per lane. The lanes sort their points and test which splits can still be the best in
// step with each other, as that is the same work for every block. How many splits pass is not: from a few to hundreds. So
// the lanes put those in a pool in shared memory, and once 32 wait there every lane scores one, whichever block it is of.

#include "bc1_block.cuh"

namespace slop::detail::bc1::gpu {
    constexpr u32 all_lanes = 0xFFFFFFFFu;

    // The options, and the weights as the bound of Scan::scan uses them: over a power of 4 (1 / unit) that brings the largest
    // near 1, so that no weights overflow there.
    struct Params : KernelParams {
        f32 unit = 1;
        f32 unit_w[3] = {};
        f32 unit_scale[3] = {};  // their square roots
    };

    // An f32 as a u32 with the same order.
    [[nodiscard]] SLOP_GPU auto ordered(f32 v) -> u32 {
        const u32 bits = __float_as_uint(v);
        return bits ^ (static_cast<u32>(static_cast<i32>(bits) >> 31) | 0x80000000u);
    }
    [[nodiscard]] SLOP_GPU auto from_ordered(u32 v) -> f32 { return __uint_as_float(v ^ (static_cast<u32>(static_cast<i32>(~v) >> 31) | 0x80000000u)); }

    // A split and its error as one number: the least is the least error, then the smallest key.
    constexpr u64 no_split = ~u64{0};
    [[nodiscard]] SLOP_GPU auto scored(f32 error, u32 key) -> u64 { return error < infinity ? (static_cast<u64>(ordered(error)) << 32) | key : no_split; }
    [[nodiscard]] SLOP_GPU auto error_of(u64 split) -> f32 { return from_ordered(static_cast<u32>(split >> 32)); }  // NaN for no_split

    // What a warp keeps in shared memory: of the block of each lane its sums and best splits, and the pool. Ends: 1, or 8 for a
    // scan that finds more than one split.
    constexpr u32 pool_size = 128;
    template<u32 Ends>
    struct Pool {
        uint2 sum[17][32];    // of a block's first n points: red | blue << 16, green | pixels << 16
        u64 best[Ends][32];   // the best split of a block, or of each cluster end in the half being scanned
        u32 list[pool_size];  // block << 15 | (i + 1) << 10 | j << 5 | (32 - last), or with i << 10: 16 - last
        u16 pixels[17][32];   // of a block's first n points: their pixels, a bit each
    };

    // A 16-bit half of v as a float plus 2^23 (whose low bits then are the integer). Differences of these are exact.
    [[nodiscard]] SLOP_GPU auto biased_low(u32 v) -> f32 { return __uint_as_float((v & 0xFFFFu) | 0x4B000000u); }
    [[nodiscard]] SLOP_GPU auto biased_high(u32 v) -> f32 { return __uint_as_float(__funnelshift_r(v, 0x4B00u, 16)); }
    constexpr f32 bias = 8388608.0f;

    // A lane's block in the scan. Every lane of the warp calls every function; those without work pass on = false, and any
    // block's pixels.
    template<u32 Ends>
    struct Scan {
        const Params& p;
        Pool<Ends>& m;
        const u32 lane;
        const u32 below;  // the lanes before this one

        u32 rgba[16];
        u32 opaque = 0;
        u32 group[16];    // the pixels of the point whose first pixel is i, a bit each; 0 when i is not one
        u32 leaders = 0;  // the first pixel of each point, a bit each
        i32 count = 0;    // the number of points
        u64 order = 0;    // the points' first pixels in order, 4 bits each

        SLOP_GPU Scan(const Params& params, Pool<Ends>& pool, u32 l, const u32 (&pixels)[16]) : p{params}, m{pool}, lane{l}, below{(1u << l) - 1u} {
            u32 repeats = 0;
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
                rgba[i] = pixels[i];
                group[i] = 1u << i;
                if((rgba[i] >> 24) >= p.alpha_threshold) { opaque |= 1u << i; }
            }
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
#pragma unroll
                for(u32 j = i + 1; j < 16; ++j) {
                    if(((rgba[i] ^ rgba[j]) & 0x00FFFFFFu) == 0) {
                        group[i] |= 1u << j;
                        if(((opaque >> i) & 1u) != 0) { repeats |= 1u << j; }
                    }
                }
            }
            leaders = opaque & ~repeats;
            count = __popc(leaders);
            for(u32 i = 0; i < 16; ++i) { group[i] = ((leaders >> i) & 1u) != 0 ? group[i] & opaque : 0u; }
        }

        // Sorts the points along a direction, equal keys in the order of their first pixels. False when that is the order
        // they were in.
        SLOP_GPU auto sort(const f32 (&direction)[3]) -> bool {
            const f32 a0 = direction[0] * p.scale[0];
            const f32 a1 = direction[1] * p.scale[1];
            const f32 a2 = direction[2] * p.scale[2];
            f32 key[16];
            u32 id[16];  // first pixel << 16 | pixels
            u32 rb[16];
            u32 gw[16];
            for(u32 i = 0; i < 16; ++i) {
                const u32 w = __popc(group[i]);
                const u32 c = rgba[i];
                key[i] = w != 0 ? static_cast<f32>(c & 0xFFu) * a0 + static_cast<f32>((c >> 8) & 0xFFu) * a1 + static_cast<f32>((c >> 16) & 0xFFu) * a2 : infinity;  // (keys of points are finite)
                id[i] = (i << 16) | group[i];
                rb[i] = (c & 0x00FF00FFu) * w;
                gw[i] = (((c >> 8) & 0xFFu) | 0x10000u) * w;
            }
            const auto put = [&](u32 a, u32 b) {
                const bool swap = key[b] < key[a] || (key[b] == key[a] && id[b] < id[a]);
                const f32 ka = key[a];
                const u32 ia = id[a];
                const u32 ra = rb[a];
                const u32 ga = gw[a];
                key[a] = swap ? key[b] : ka;
                id[a] = swap ? id[b] : ia;
                rb[a] = swap ? rb[b] : ra;
                gw[a] = swap ? gw[b] : ga;
                key[b] = swap ? ka : key[b];
                id[b] = swap ? ia : id[b];
                rb[b] = swap ? ra : rb[b];
                gw[b] = swap ? ga : gw[b];
            };
            // Green's sorting network: 60 comparisons.
            for(u32 i = 0; i < 16; i += 2) { put(i, i + 1); }
            for(u32 i = 0; i < 16; i += 4) { put(i, i + 2); put(i + 1, i + 3); }
            for(u32 i = 0; i < 16; i += 8) {
                for(u32 k = 0; k < 4; ++k) { put(i + k, i + k + 4); }
            }
            for(u32 k = 0; k < 8; ++k) { put(k, k + 8); }
            put(5, 10); put(6, 9); put(3, 12); put(13, 14); put(7, 11); put(1, 2); put(4, 8);
            put(1, 4); put(7, 13); put(2, 8); put(11, 14);
            put(2, 4); put(5, 6); put(9, 10); put(11, 13); put(3, 8); put(7, 12);
            put(6, 8); put(10, 12); put(3, 5); put(7, 9);
            put(3, 4); put(5, 6); put(7, 8); put(9, 10); put(11, 12);
            put(6, 7); put(8, 9);

            u32 sum_rb = 0;
            u32 sum_gw = 0;
            u32 pixels = 0;
            u64 sorted = 0;
            m.sum[0][lane] = make_uint2(0u, 0u);
            m.pixels[0][lane] = 0;
#pragma unroll
            for(u32 n = 0; n < 16; ++n) {
                sum_rb += rb[n];
                sum_gw += gw[n];
                pixels |= id[n] & 0xFFFFu;
                m.sum[n + 1][lane] = make_uint2(sum_rb, sum_gw);
                m.pixels[n + 1][lane] = static_cast<u16>(pixels);
                if(static_cast<i32>(n) < count) { sorted |= static_cast<u64>(id[n] >> 16) << (4 * n); }
            }
            const bool changed = sorted != order;
            order = sorted;
            return changed;
        }

        // Finds the K best splits, no two with the same cluster end (last), in order; no_split when there are fewer. Scans all
        // splits, or with Window those with i and j within 1 of near, the clusters of a good solution (clusters_of).
        //
        // Most splits are ruled out without computing their error. The error of a split is at least that of its least
        // squares endpoints before they are snapped, which has a short closed form: with q(n) the sum of the first n points'
        // colours less the mean, w(n) their weight, W the weight of all,
        //     error >= -W |mean|^2 - |v|^2 / s
        //     4 colours: v = q(i) + q(j) + q(last), s = 9 W - w(i) - 3 w(j) - 5 w(last) - (3 W - w(i) - w(j) - w(last))^2 / W
        //     3 colours: v = q(i) + q(last),        s = 4 W - w(i) - 3 w(last) - (2 W - w(i) - w(last))^2 / W
        // so a split can only be among the best when |v|^2 + need * s >= 0, with need = W |mean|^2 + (the best error so far),
        // plus a margin for the rounding of both sides.
        //
        // The cluster ends are scanned in two halves, 9 to 16 and 1 to 8: what the bound needs of each end stays in registers.
        template<u32 Colors, u32 K, bool Window>
        SLOP_GPU void scan(const i32 (&near)[3], bool on, u64 (&found)[K]) {
            static_assert(K == 1 || Ends >= 8);
            const uint2 total = m.sum[16][lane];
            const f32 all_w = biased_high(total.y) - bias;
            const f32 all_x = biased_low(total.x) - bias;
            const f32 all_y = biased_low(total.y) - bias;
            const f32 all_z = biased_high(total.x) - bias;
            const f32 r = 1.0f / all_w;
            const f32 mean_x = p.unit_scale[0] * (all_x * r);
            const f32 mean_y = p.unit_scale[1] * (all_y * r);
            const f32 mean_z = p.unit_scale[2] * (all_z * r);
            const f32 energy = all_w * (mean_x * mean_x + mean_y * mean_y + mean_z * mean_z);
            // The rounding of split_error: about 30 operations on values up to 2 * 255 * sum(x), and at the smallest weights the
            // last place of a denormal.
            const f32 margin = 8e-4f * (p.unit_w[0] * all_x + p.unit_w[1] * all_y + p.unit_w[2] * all_z) + 4e-45f * p.unit;
            const f32 largest = 16.0f * 255.0f * 255.0f * (p.unit_w[0] + p.unit_w[1] + p.unit_w[2]);  // no error is larger
            // q(n), w(n)
            const auto centred = [&](u32 n) {
                const uint2 v = m.sum[n][lane];
                const f32 w = biased_high(v.y) - bias;
                return make_float4(__fmaf_rn(-w, mean_x, p.unit_scale[0] * (biased_low(v.x) - bias)), __fmaf_rn(-w, mean_y, p.unit_scale[1] * (biased_low(v.y) - bias)),
                    __fmaf_rn(-w, mean_z, p.unit_scale[2] * (biased_high(v.x) - bias)), w);
            };
            // The error of a split in the bound's unit; `largest` for no_split (fminf takes the number, not the NaN).
            const auto unit_error = [&](u64 split) { return fminf(error_of(split) * p.unit, largest); };
            const auto needed = [&](f32 error) {
                const f32 gap = error + energy;
                return gap + 1e-5f * fabsf(gap) + margin;
            };

            const i32 most = max_lanes(on ? count : 0);
            for(u32 k = 0; k < K; ++k) { found[k] = no_split; }
            if constexpr(K == 1) { m.best[0][lane] = no_split; }
            bool seeded = false;
            for(i32 before = most > 8 ? 8 : 0; before >= 0; before -= 8) {  // the ends before + 1 to before + 8
                // Of each cluster end: 2 q, w, and the parts of the bound that depend on it alone.
                f32 qx[8];
                f32 qy[8];
                f32 qz[8];
                f32 qw[8];
                f32 qc[8];
                f32 qn[K == 1 ? 1 : 8];
#pragma unroll
                for(u32 n = 0; n < 8; ++n) {
                    const float4 q = centred(static_cast<u32>(before) + n + 1);
                    qx[n] = 2.0f * q.x;
                    qy[n] = 2.0f * q.y;
                    qz[n] = 2.0f * q.z;
                    qw[n] = q.w;
                }
                // Takes over the best errors so far.
                f32 need = 0;
                const auto refresh = [&] {
                    if constexpr(K == 1) {
                        need = needed(unit_error(m.best[0][lane]));
#pragma unroll
                        for(u32 n = 0; n < 8; ++n) { qc[n] = 0.25f * (qx[n] * qx[n] + qy[n] * qy[n] + qz[n] * qz[n]) - need * (qw[n] * qw[n] * r); }
                    } else {
                        // A split has to beat the best of its own end and the K-th best of all ends.
                        f32 least[K];
                        f32 error[8];
                        for(u32 k = 0; k < K; ++k) { least[k] = unit_error(found[k]); }
#pragma unroll
                        for(u32 n = 0; n < 8; ++n) {
                            error[n] = unit_error(m.best[n][lane]);
                            least[K - 1] = fminf(least[K - 1], error[n]);
#pragma unroll
                            for(u32 k = K - 1; k > 0; --k) {
                                const f32 a = least[k - 1];
                                least[k - 1] = fminf(a, least[k]);
                                least[k] = fmaxf(a, least[k]);
                            }
                        }
#pragma unroll
                        for(u32 n = 0; n < 8; ++n) {
                            qn[n] = needed(fminf(error[n], least[K - 1]));
                            qc[n] = 0.25f * (qx[n] * qx[n] + qy[n] * qy[n] + qz[n] * qz[n]) - qn[n] * (qw[n] * qw[n] * r);
                        }
                    }
                };

                if constexpr(K > 1) {
#pragma unroll
                    for(u32 n = 0; n < 8; ++n) { m.best[n][lane] = no_split; }
                }
                // The pool starts with 4 splits of each block, so that the first bound is a good one.
                u32 pending = 0;  // splits in the pool
                if(K > 1 || !seeded) {
                    const bool seeds = on && (K == 1 || count > before);
                    const u32 lanes = __ballot_sync(all_lanes, seeds);
                    const u32 every = __popc(lanes);
#pragma unroll
                    for(u32 k = 0; k < pool_size / 32; ++k) {
                        if(seeds) { m.list[pending + __popc(lanes & below)] = (lane << 15) | seed_split<Colors, K, Window>(near, k, before); }
                        pending += every;
                    }
                    seeded = true;
                }

                // The rows (i, j), two at a time: i and i + 1.
                const i32 last_row = min(most, before + 8);
                i32 i = 0;
                i32 j = 0;
                u32 since = 3;      // steps since the last refresh; it is due before the first row
                bool stale = true;  // there is a better split since
                u32 mask = 0;       // the splits of the two rows that passed, a bit each: 32 - last and 16 - last
                u32 entry = 0;      // the two rows, as in Pool::list
                float4 qj = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for(;;) {
                    while(pending < 32) {
                        if(!__any_sync(all_lanes, mask != 0)) {
                            if(Window ? i == 6 : i > last_row) { break; }
                            if(stale && since >= 3) {
                                refresh();
                                stale = false;
                                since = 0;
                            }
                            ++since;
                            const i32 row_i = Window ? near[0] - 1 + 2 * (i & 1) : i;
                            const i32 row_j = Colors == 3 ? row_i : (Window ? near[1] - 1 + (i >> 1) : j);
                            const bool two = !Window || (i & 1) == 0;
                            if constexpr(Colors == 4) {
                                if(Window || i == 0) { qj = centred(static_cast<u32>(clamp_i(row_j, 0, 16))); }
                            }
                            f32 vx[2];
                            f32 vy[2];
                            f32 vz[2];
                            f32 s0[2];
                            f32 s1[2];
                            f32 base[2];
                            u32 fails[2];
#pragma unroll
                            for(u32 k = 0; k < 2; ++k) {
                                const float4 qi = centred(static_cast<u32>(clamp_i(row_i + static_cast<i32>(k), 0, 16)));
                                vx[k] = qi.x;
                                vy[k] = qi.y;
                                vz[k] = qi.z;
                                // s = s0 + s1 w(last) - w(last)^2 / W
                                if constexpr(Colors == 4) {
                                    vx[k] = vx[k] + qj.x;
                                    vy[k] = vy[k] + qj.y;
                                    vz[k] = vz[k] + qj.z;
                                    const f32 rest = 3.0f * all_w - qi.w - qj.w;
                                    s0[k] = 9.0f * all_w - qi.w - 3.0f * qj.w - rest * rest * r;
                                    s1[k] = 2.0f * rest * r - 5.0f;
                                } else {
                                    const f32 rest = 2.0f * all_w - qi.w;
                                    s0[k] = 4.0f * all_w - qi.w - rest * rest * r;
                                    s1[k] = 2.0f * rest * r - 3.0f;
                                }
                                base[k] = vx[k] * vx[k] + vy[k] * vy[k] + vz[k] * vz[k];
                                if constexpr(K == 1) {
                                    base[k] = base[k] + need * s0[k];
                                    s1[k] = need * s1[k];
                                }
                                fails[k] = 0xFFFFFFFFu;
                            }
                            // The tests, 4 ends at a time where the row has them. The sign of each goes into a bit of fails.
#pragma unroll
                            for(u32 g = 0; g < 2; ++g) {
                                if(Window || row_j <= before + static_cast<i32>(4 * g + 4)) {
#pragma unroll
                                    for(u32 n = 4 * g; n < 4 * g + 4; ++n) {
#pragma unroll
                                        for(u32 k = 0; k < 2; ++k) {
                                            f32 d;
                                            if constexpr(K == 1) {
                                                d = __fmaf_rn(s1[k], qw[n], qc[n]);
                                            } else {
                                                d = __fmaf_rn(qn[n], __fmaf_rn(s1[k], qw[n], s0[k]), qc[n]);
                                            }
                                            d = __fmaf_rn(vx[k], qx[n], __fmaf_rn(vy[k], qy[n], __fmaf_rn(vz[k], qz[n], d))) + base[k];
                                            fails[k] = __funnelshift_l(__float_as_uint(d), fails[k], 1);
                                        }
                                    }
                                }
                            }
                            // The ends from the row's j (or i) on, up to the number of points.
                            const auto ends = [&](i32 at_i, i32 at_j, bool used) {
                                return used && on && at_i >= 0 && at_i <= at_j && at_j <= count ? (0xFFFFFFFFu << (16 - count)) & ((2u << (16 - max(at_j, 1))) - 1u) & (0xFFu << (8 - before)) : 0u;
                            };
                            mask = (((~fails[0] << (8 - before)) & ends(row_i, row_j, true)) << 16) | ((~fails[1] << (8 - before)) & ends(row_i + 1, Colors == 3 ? row_i + 1 : row_j, two));
                            entry = (lane << 15) | (static_cast<u32>(row_i + 1) << 10) | (Colors == 4 ? static_cast<u32>(row_j) << 5 : 0u);
                            // The next rows.
                            i += Window ? 1 : 2;
                            if constexpr(Colors == 4 && !Window) {
                                if(i > j) {
                                    ++j;
                                    i = j > last_row ? last_row + 1 : 0;
                                }
                            }
                            if constexpr(Colors == 3 && Window) {
                                if(i == 2) { i = 6; }
                            }
                            if(!__any_sync(all_lanes, mask != 0)) { continue; }
                        }
                        pending = put_in_pool(pending, entry, mask);
                    }
                    if(pending == 0) { break; }
                    const u32 taken = min(pending, 32u);
                    pending -= taken;
                    __syncwarp();
                    const bool better = lane < taken && score<Colors, K>(m.list[pending + lane]);
                    stale = __any_sync(all_lanes, stale || better) != 0;
                    __syncwarp();
                }
                if constexpr(K > 1) {
#pragma unroll
                    for(u32 n = 0; n < 8; ++n) {
                        u64 v = m.best[n][lane];
#pragma unroll
                        for(u32 k = 0; k < K; ++k) {
                            const u64 a = found[k];
                            found[k] = v < a ? v : a;
                            v = v < a ? a : v;
                        }
                    }
                }
            }
            if constexpr(K == 1) { found[0] = m.best[0][lane]; }
        }

        // Puts the splits of every lane's mask in the pool behind the `pending` there, as many as fit, and clears their bits.
        // Returns the new number.
        SLOP_GPU auto put_in_pool(u32 pending, u32 entry, u32& mask) -> u32 {
            const u32 own = __popc(mask);
            u32 up_to = own;  // of this lane and those before it
#pragma unroll
            for(u32 step = 1; step < 32; step *= 2) {
                const u32 up = __shfl_up_sync(all_lanes, up_to, step);
                up_to += lane >= step ? up : 0u;
            }
            const u32 all = __shfl_sync(all_lanes, up_to, 31);
            u32 at = pending + up_to - own;
            while(mask != 0 && at < pool_size) {
                const u32 bit = 31u - static_cast<u32>(__clz(static_cast<int>(mask)));
                mask ^= 1u << bit;
                m.list[at++] = entry + bit;
            }
            return min(pending + all, pool_size);
        }

        // Scores a split from the pool, of any lane's block. True when it is that block's best so far.
        template<u32 Colors, u32 K>
        SLOP_GPU auto score(u32 split) -> bool {
            const u32 block = split >> 15;
            const u32 last = 16u - (split & 15u);
            const u32 j = (split >> 5) & 31u;
            const u32 i = ((split >> 10) & 31u) - ((split >> 4) & 1u);
            // The clusters' sums, as differences of the sums of the first points.
            const uint2 to_i = m.sum[i][block];
            const uint2 to_last = m.sum[last][block];
            const uint2 all = m.sum[16][block];
            const auto minus = [](const uint2& u, const uint2& v) {
                return make_float4(biased_low(u.x) - biased_low(v.x), biased_low(u.y) - biased_low(v.y), biased_high(u.x) - biased_high(v.x), biased_high(u.y) - biased_high(v.y));
            };
            const float4 c0 = make_float4(biased_low(to_i.x) - bias, biased_low(to_i.y) - bias, biased_high(to_i.x) - bias, biased_high(to_i.y) - bias);
            f32 error;
            if constexpr(Colors == 4) {
                const uint2 to_j = m.sum[j][block];
                error = split_score<4>(p, c0, minus(to_j, to_i), minus(to_last, to_j), minus(all, to_last));
            } else {
                error = split_score<3>(p, c0, minus(to_last, to_i), c0, minus(all, to_last));
            }
            const u64 v = scored(error, split_key(i, j, last));
            u64* best = &m.best[K == 1 ? 0 : (last - 1) & 7u][block];
            if(v >= *best) { return false; }
            atomicMin(best, v);
            return true;
        }

        // The largest v of the warp.
        [[nodiscard]] SLOP_GPU static auto max_lanes(i32 v) -> i32 {
#pragma unroll
            for(u32 step = 16; step > 0; step /= 2) { v = max(v, __shfl_xor_sync(all_lanes, v, step)); }
            return v;
        }

        // One of the 4 splits a block starts with: near the clusters of a good one, and with ends after `before` when K > 1. As in
        // Pool::list, without the block.
        template<u32 Colors, u32 K, bool Window>
        [[nodiscard]] SLOP_GPU auto seed_split(const i32 (&near)[3], u32 seed, i32 before) const -> u32 {
            i32 last = Colors == 4 ? near[2] : near[1];
            i32 i = near[0];
            i32 j = near[1];
            if constexpr(Window) {
                last = clamp_i(last + (seed == 1 ? 1 : (seed == 2 ? -1 : 0)), max(Colors == 4 ? j : i, 1), max(count, 1));
            } else if constexpr(K == 1) {
                last = clamp_i(last + (seed == 1 ? 1 : (seed == 2 ? -1 : 0)), 1, max(count, 1));
                if(seed == 3) { j = j + 1; }
            } else {
                last = max(min(clamp_i(last - 1, before + 1, before + 5) + static_cast<i32>(seed), count), before + 1);
            }
            j = Colors == 4 ? clamp_i(j, 0, last) : 0;
            i = clamp_i(i, 0, Colors == 4 ? j : last);
            return static_cast<u32>(((i + 1) << 10) | (j << 5) | (32 - last));
        }

        // The pixel indices a split stands for: 1 for each cluster start at or before the pixel's point. 0 for no_split.
        template<u32 Colors>
        [[nodiscard]] SLOP_GPU auto split_indices(u64 split) const -> u32 {
            if(split == no_split) { return 0; }
            const u32 key = static_cast<u32>(split);
            const u32 from_i = opaque & ~static_cast<u32>(m.pixels[(key >> 5) & 31u][lane]);
            const u32 from_last = opaque & ~static_cast<u32>(m.pixels[(key >> 10) & 31u][lane]);
            u32 lo = from_i ^ from_last;
            u32 hi = from_last;
            if constexpr(Colors == 4) {
                hi = opaque & ~static_cast<u32>(m.pixels[key & 31u][lane]);
                lo ^= hi;
            }
            return spread_bits(lo) | (spread_bits(hi) << 1);
        }

        // Where the clusters of a solution start among the sorted points: the number of points before them.
        SLOP_GPU void clusters_of(u32 index, i32 (&at)[3]) const {
            const u32 lo = gather_bits(index);
            const u32 hi = gather_bits(index >> 1);
            at[0] = __popc(leaders & ~lo & ~hi);
            at[1] = at[0] + __popc(leaders & lo & ~hi);
            at[2] = at[1] + __popc(leaders & ~lo & hi);
        }
    };
}
