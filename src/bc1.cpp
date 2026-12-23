#include "bc1.hpp"

#include "bc1_tables.hpp"

// The colour encoder of BC1, BC2 and BC3.
//
// Every candidate endpoint pair is judged by evaluate(), which builds the palette exactly as the decoder does and picks
// the nearest entry for every pixel. The stages below only propose candidates; a candidate replaces the best one only
// when its exact error is strictly lower. A tier runs the stages of every tier below it and then its own, so a block's
// error never rises from one tier to the next.
//
// Inside the encoder palette entries are in linear order: 0 = q0, then the interpolants, then q1 (t = 0, 1/3, 2/3, 1 in
// 4-colour mode; 0, 1/2, 1 in 3-colour mode). The BC1 order is applied only when the block is stored. Swapping the two
// endpoints (and reversing the indices) gives exactly the same decoded colours, so the endpoint order the decoder
// needs to pick a mode costs nothing.

// Marks a loop over the 16 pixels (or lanes) of a block. Clang would otherwise unroll such a short loop completely
// before the loop vectoriser runs, and the straight-line code is often turned back into vectors badly; kept as a loop,
// it becomes one 16-lane operation.
#if defined(__clang__)
    #define SLOP_LANES _Pragma("clang loop unroll(disable)")
#else
    #define SLOP_LANES
#endif

namespace slop::detail {
    namespace {
        using bc1::expand;
        using bc1::field_max;
        using bc1::half;
        using bc1::third;

        // One value per pixel of a block, aligned so that a 16-lane vector access never straddles cache lines.
        template<typename T>
        struct alignas(64) Lanes : std::array<T, 16> {};

        using Vec16 = Lanes<f32>;
        using Fields = std::array<i32, 3>;                  // R5 G6 B5
        using Palette = std::array<std::array<f32, 3>, 4>;  // linear order

        struct alignas(16) Indices : std::array<u8, 16> {};  // linear order

        constexpr f32 infinity = std::numeric_limits<f32>::infinity();

        // ---- Tuning ------------------------------------------------------------------------------------------------
        constexpr u32 power_iterations = 3;
        constexpr u32 realtime_iterations = 2;  // least squares passes
        constexpr i32 refine_radius = 1;        // per-channel endpoint search, in field steps
        constexpr u32 fast_iterations = 2;      // refine passes
        constexpr u32 three_color_iterations = 2;
        constexpr u32 split_iterations = 2;     // refine passes from a cluster split
        constexpr i32 window = 1;               // Balanced: cluster boundaries tried on each side of the current ones
        // Mean squared error per pixel and channel (times the channel weights): the cluster fits run above it, the
        // single-colour fit of the mean below the flat one.
        constexpr f32 cluster_gate = 0.5f;
        constexpr f32 flat_gate = 4.0f;
        constexpr u32 production_rounds = 2;
        constexpr std::size_t production_splits = 4;  // best cluster splits refined per round
        constexpr u32 hill_climb_steps = 32;

        [[nodiscard]] auto pack565(const Fields& q) -> u16 { return static_cast<u16>((q[0] << 11) | (q[1] << 5) | q[2]); }

        // A fixed-order (pairwise) sum, so the loops that fill v can be vectorised and the result never depends on it.
        [[nodiscard]] auto sum16(const Vec16& v) -> f32 {
            std::array<f32, 8> s{};
            for(u32 i = 0; i < 8; ++i) { s[i] = v[i] + v[i + 8]; }
            for(u32 i = 0; i < 4; ++i) { s[i] += s[i + 4]; }
            for(u32 i = 0; i < 2; ++i) { s[i] += s[i + 2]; }
            return s[0] + s[1];
        }

        // Fixed-order minimum and maximum (float min / max reductions are not reordered by the compiler otherwise).
        [[nodiscard]] auto min16(const Vec16& v) -> f32 {
            std::array<f32, 8> s{};
            for(u32 i = 0; i < 8; ++i) { s[i] = std::min(v[i], v[i + 8]); }
            for(u32 i = 0; i < 4; ++i) { s[i] = std::min(s[i], s[i + 4]); }
            for(u32 i = 0; i < 2; ++i) { s[i] = std::min(s[i], s[i + 2]); }
            return std::min(s[0], s[1]);
        }

        [[nodiscard]] auto max16(const Vec16& v) -> f32 {
            std::array<f32, 8> s{};
            for(u32 i = 0; i < 8; ++i) { s[i] = std::max(v[i], v[i + 8]); }
            for(u32 i = 0; i < 4; ++i) { s[i] = std::max(s[i], s[i + 4]); }
            for(u32 i = 0; i < 2; ++i) { s[i] = std::max(s[i], s[i + 2]); }
            return std::max(s[0], s[1]);
        }

        // The first lane equal to value (which must occur).
        [[nodiscard]] auto first_equal(const Vec16& v, f32 value) -> u32 {
            u32 bits = 0;
            SLOP_LANES for(u32 i = 0; i < 16; ++i) { bits |= (v[i] == value ? 1u : 0u) << i; }
            return static_cast<u32>(std::countr_zero(bits));
        }

        // The nearest field to an 8-bit value given as a float (clamped to 0..255).
        [[nodiscard]] auto quantize(u32 channel, f32 value) -> i32 {
            const f32 v = value > 0.0f ? (value < 255.0f ? value : 255.0f) : 0.0f;
            return bc1::tables[channel].nearest[static_cast<std::size_t>(v + 0.5f)];
        }

        // One channel of the palette of fields a, b, in linear order.
        [[nodiscard]] auto channel_palette(u32 channel, i32 a, i32 b, u32 colors) -> std::array<i32, 4> {
            const i32 ea = expand(channel, a);
            const i32 eb = expand(channel, b);
            if(colors == 4) { return {ea, third(channel, 2 * a + b), third(channel, a + 2 * b), eb}; }
            return {ea, half(channel, a + b), eb, 0};
        }

        // For one channel and fixed indices: the fields (a, b) within radius of (base0, base1) with the least exact
        // error, sum over k of P_k * (count_k * P_k - 2 * sum_k) (the squared error up to a constant; exact in 32 bits).
        // Every candidate is scored side by side so the loops vectorise; the first minimum in (a, b) order wins.
        template<u32 Channel, u32 Colors, i32 Radius>
        void search_channel(const std::array<i32, 4>& count, const std::array<i32, 4>& sum, i32 base0, i32 base1, i32& q0, i32& q1) {
            constexpr i32 side = 2 * Radius + 1;
            constexpr auto n = static_cast<std::size_t>(side * side);
            constexpr i32 max = field_max[Channel];
            std::array<i32, n> a{};
            std::array<i32, n> b{};
            std::array<i32, n> e{};
            for(std::size_t m = 0; m < n; ++m) {
                a[m] = std::clamp(base0 + static_cast<i32>(m) / side - Radius, 0, max);
                b[m] = std::clamp(base1 + static_cast<i32>(m) % side - Radius, 0, max);
            }
            for(std::size_t m = 0; m < n; ++m) {
                const i32 ea = expand(Channel, a[m]);
                const i32 eb = expand(Channel, b[m]);
                i32 v = ea * (count[0] * ea - 2 * sum[0]);
                if constexpr(Colors == 4) {
                    const i32 p1 = third(Channel, 2 * a[m] + b[m]);
                    const i32 p2 = third(Channel, a[m] + 2 * b[m]);
                    v += p1 * (count[1] * p1 - 2 * sum[1]) + p2 * (count[2] * p2 - 2 * sum[2]) + eb * (count[3] * eb - 2 * sum[3]);
                } else {
                    const i32 p1 = half(Channel, a[m] + b[m]);
                    v += p1 * (count[1] * p1 - 2 * sum[1]) + eb * (count[2] * eb - 2 * sum[2]);
                }
                e[m] = v;
            }
            i32 least = e[0];
            for(std::size_t m = 1; m < n; ++m) { least = std::min(least, e[m]); }
            std::size_t at = 0;
            for(std::size_t m = n; m-- > 0;) { at = e[m] == least ? m : at; }
            q0 = a[at];
            q1 = b[at];
        }

        template<u32 Colors, i32 Radius>
        void search_channels(const std::array<i32, 4>& count, const std::array<std::array<i32, 4>, 3>& sum, Fields& q0, Fields& q1) {
            search_channel<0, Colors, Radius>(count, sum[0], q0[0], q1[0], q0[0], q1[0]);
            search_channel<1, Colors, Radius>(count, sum[1], q0[1], q1[1], q0[1], q1[1]);
            search_channel<2, Colors, Radius>(count, sum[2], q0[2], q1[2], q0[2], q1[2]);
        }

        struct Solution {
            Fields q0{};
            Fields q1{};
            u32 colors = 0;  // palette entries in use: 4, 3, or 1 (equal endpoints when 3-colour mode is not allowed)
            f32 error = infinity;
            Indices index{};
        };

        // A partition of the points sorted along an axis into contiguous clusters: [0, i), [i, j), [j, k), [k, n) for
        // 4 colours; [0, i), [i, j), [j, n) for 3.
        struct Split {
            f32 error = infinity;
            u8 i = 0;
            u8 j = 0;
            u8 k = 0;
        };

        // Inserts a split into a list kept sorted by error, best first.
        template<std::size_t K>
        void keep(std::array<Split, K>& top, const Split& s) {
            if(!(s.error < top[K - 1].error)) { return; }
            std::size_t m = K - 1;
            while(m > 0 && s.error < top[m - 1].error) {
                top[m] = top[m - 1];
                --m;
            }
            top[m] = s;
        }
        // The distinct colours of the counted pixels, for the cluster fit.
        struct Points {
            u32 count = 0;
            std::array<Vec16, 3> x{};
            Vec16 weight{};
            std::array<u8, 16> id_of_pixel{};
            std::array<u8, 16> order{};  // ids sorted along the current axis
            std::array<u8, 16> rank{};   // position of each id in order
        };

        class ColorEncoder {
        public:
            ColorEncoder(const BlockRgba8& pixels, const Settings& settings, bool four_color_only) : four_only_{four_color_only} {
                for(u32 c = 0; c < 3; ++c) {
                    w_[c] = settings.weights.w[c];
                    scale_[c] = std::sqrt(w_[c]);
                }
                // Whole pixels as integers (R in the low byte), so the channels split with shifts, 16 lanes at a time.
                if constexpr(std::endian::native == std::endian::little) {
                    std::memcpy(rgba_.data(), pixels.data(), sizeof(rgba_));
                } else {
                    for(u32 i = 0; i < 16; ++i) {
                        rgba_[i] = u32{pixels[i * 4]} | (u32{pixels[i * 4 + 1]} << 8) | (u32{pixels[i * 4 + 2]} << 16) | (u32{pixels[i * 4 + 3]} << 24);
                    }
                }
                for(u32 c = 0; c < 3; ++c) {
                    for(u32 i = 0; i < 16; ++i) {
                        xi_[c][i] = static_cast<i32>((rgba_[i] >> (8 * c)) & 0xFFu);
                        x_[c][i] = static_cast<f32>(xi_[c][i]);
                    }
                }
                mask_.fill(1.0f);
                one_.fill(1);
                keep_.fill(~u64{0});
                opaque_ = 16;
                if(!four_color_only && settings.bc1_alpha_threshold > 0) {
                    for(u32 i = 0; i < 16; ++i) {
                        const bool transparent = (rgba_[i] >> 24) < settings.bc1_alpha_threshold;
                        transparent_ |= (transparent ? 1u : 0u) << i;
                        mask_[i] = transparent ? 0.0f : 1.0f;
                        one_[i] = transparent ? 0 : 1;
                        keep_[i] = transparent ? 0 : ~u64{0};
                        opaque_ -= transparent ? 1u : 0u;
                    }
                }
                four_ = four_color_only || transparent_ == 0;
                three_ = !four_color_only && (transparent_ != 0 || settings.bc1_allow_three_color);
                gate_unit_ = static_cast<f32>(opaque_) * (w_[0] + w_[1] + w_[2]);
            }

            [[nodiscard]] auto all_transparent() const -> bool { return opaque_ == 0; }

            void run(Tier tier) {
                realtime();
                if(done() || tier < Tier::Fast) { return; }
                fast();
                if(done() || tier < Tier::Balanced) { return; }
                balanced();
                if(done() || tier < Tier::High) { return; }
                high();
                if(done() || tier < Tier::Production) { return; }
                production();
            }

            void store(u8* out8) const {
                u16 c0 = pack565(best_.q0);
                u16 c1 = pack565(best_.q1);
                const bool four = best_.colors == 4;
                // The decoder picks the mode from the endpoint order: c0 > c1 for 4 colours, c0 <= c1 for 3. Swapping
                // the endpoints reverses the linear indices.
                const bool swap = four ? c0 < c1 : c0 > c1;
                if(swap) { std::swap(c0, c1); }
                const u32 last = four ? 3u : 2u;
                u32 bits = 0;
                SLOP_LANES for(u32 i = 0; i < 16; ++i) {
                    const u32 k = swap ? last - best_.index[i] : u32{best_.index[i]};
                    // Linear order to BC1 order: 4 colours 0 1 2 3 -> 0 2 3 1, 3 colours 0 1 2 -> 0 2 1.
                    const u32 hi = k >> 1;
                    const u32 lo = k & 1u;
                    u32 code = four ? (((hi ^ lo) << 1) | hi) : ((lo << 1) | hi);
                    code = ((transparent_ >> i) & 1u) != 0 ? 3u : code;
                    bits |= code << (2 * i);
                }
                store_u16le(out8, c0);
                store_u16le(out8 + 2, c1);
                store_u32le(out8 + 4, bits);
            }

        private:
            bool four_only_ = false;   // BC2/BC3: always decoded in 4-colour mode
            bool four_ = true;         // 4-colour mode allowed (no transparent pixels)
            bool three_ = false;       // 3-colour mode allowed
            u32 transparent_ = 0;      // bit i: pixel i is transparent and gets index 3
            u32 opaque_ = 0;
            Lanes<u32> rgba_{};
            std::array<Lanes<i32>, 3> xi_{};  // the channels, as integers
            std::array<Vec16, 3> x_{};        // and as floats
            Vec16 mask_{};                    // 1 for the pixels the error counts, 0 for transparent ones
            Lanes<i32> one_{};                // the same as integers
            Lanes<u64> keep_{};               // and as an all-ones / zero mask
            std::array<f32, 3> w_{};
            std::array<f32, 3> scale_{};  // sqrt of the weights: the space in which the error is Euclidean
            f32 gate_unit_ = 0;

            Solution best_;
            bool solid_ = false;
            std::array<f32, 3> mean_{};
            std::array<f32, 3> axis_{1, 1, 1};  // principal axis, in the weighted space
            Fields low_{};                       // the pixels with the lowest and highest projection, quantized
            Fields high_{};
            Points points_;
            bool have_points_ = false;

            [[nodiscard]] auto done() const -> bool { return solid_ || best_.error <= 0.0f; }

            void consider(const Solution& s) {
                if(s.error < best_.error) { best_ = s; }
            }

            // ---- Exact evaluation --------------------------------------------------------------------------------

            // Palette entries outside, pixels inside: every inner loop is 16 lanes wide.
            // One pass over the pixels with the palette unrolled inside, so the running best stays in registers.
            template<u32 N>
            [[nodiscard]] auto select(const Palette& p, Indices& index) const -> f32 {
                Vec16 err{};
                for(u32 i = 0; i < 16; ++i) {
                    f32 best = 0;
                    u32 best_k = 0;
                    for(u32 k = 0; k < N; ++k) {
                        const f32 d0 = x_[0][i] - p[k][0];
                        const f32 d1 = x_[1][i] - p[k][1];
                        const f32 d2 = x_[2][i] - p[k][2];
                        const f32 d = w_[0] * d0 * d0 + w_[1] * d1 * d1 + w_[2] * d2 * d2;
                        const bool less = k == 0 || d < best;
                        best = less ? d : best;
                        best_k = less ? k : best_k;
                    }
                    index[i] = static_cast<u8>(best_k);
                    err[i] = best * mask_[i];
                }
                return sum16(err);
            }

            // The decoder's palette for endpoints q0, q1 in the requested mode, the nearest entry for every pixel, and
            // the exact weighted error. Equal endpoints decode in 3-colour mode in BC1, whatever was requested.
            [[nodiscard]] auto evaluate(const Fields& q0, const Fields& q1, u32 colors) const -> Solution {
                Solution s{.q0 = q0, .q1 = q1, .colors = colors};
                if(colors == 4 && !four_only_ && pack565(q0) == pack565(q1)) { s.colors = three_ ? 3 : 1; }
                Palette p{};
                for(u32 c = 0; c < 3; ++c) {
                    const auto entries = channel_palette(c, q0[c], q1[c], s.colors == 4 ? 4 : 3);
                    for(u32 k = 0; k < 4; ++k) { p[k][c] = static_cast<f32>(entries[k]); }
                }
                switch(s.colors) {
                case 4: s.error = select<4>(p, s.index); break;
                case 3: s.error = select<3>(p, s.index); break;
                default: s.error = select<1>(p, s.index); break;
                }
                return s;
            }

            // ---- Endpoints from indices --------------------------------------------------------------------------

            // Least squares endpoints for fixed indices, then for each channel separately the pair of fields within
            // Radius of their rounding that minimises the exact error for those indices.
            template<u32 Colors, i32 Radius>
            [[nodiscard]] auto fit_endpoints(const Indices& index, Fields& q0, Fields& q1) const -> bool {
                // Pixel count and colour sum per index, accumulated as four 16-bit fields of one integer (index k in
                // bits 16k..16k+15; a sum is at most 16 * 255), so there is no per-index memory traffic.
                u64 packed_count = 0;
                std::array<u64, 3> packed_sum{};
                SLOP_LANES for(u32 i = 0; i < 16; ++i) {
                    const u32 shift = 16u * index[i];
                    packed_count += (u64{1} << shift) & keep_[i];
                    for(u32 c = 0; c < 3; ++c) { packed_sum[c] += (u64{static_cast<u32>(xi_[c][i])} << shift) & keep_[i]; }
                }
                std::array<i32, 4> count{};
                std::array<std::array<i32, 4>, 3> sum{};
                for(u32 k = 0; k < 4; ++k) {
                    count[k] = static_cast<i32>((packed_count >> (16 * k)) & 0xFFFFu);
                    for(u32 c = 0; c < 3; ++c) { sum[c][k] = static_cast<i32>((packed_sum[c] >> (16 * k)) & 0xFFFFu); }
                }
                // Weights of the endpoints in palette entry k: (1 - t, t) with t = k / (Colors - 1).
                constexpr f32 step = 1.0f / static_cast<f32>(Colors - 1);
                f32 aa = 0;
                f32 ab = 0;
                f32 bb = 0;
                for(u32 k = 0; k < Colors; ++k) {
                    const f32 t = static_cast<f32>(k) * step;
                    const auto n = static_cast<f32>(count[k]);
                    aa += n * (1.0f - t) * (1.0f - t);
                    ab += n * (1.0f - t) * t;
                    bb += n * t * t;
                }
                const f32 det = aa * bb - ab * ab;
                if(!(det > 1e-4f)) { return false; }  // every pixel on one index
                const f32 inv = 1.0f / det;
                for(u32 c = 0; c < 3; ++c) {
                    f32 ax = 0;
                    f32 bx = 0;
                    for(u32 k = 0; k < Colors; ++k) {
                        const f32 t = static_cast<f32>(k) * step;
                        ax += (1.0f - t) * static_cast<f32>(sum[c][k]);
                        bx += t * static_cast<f32>(sum[c][k]);
                    }
                    q0[c] = quantize(c, (bb * ax - ab * bx) * inv);
                    q1[c] = quantize(c, (aa * bx - ab * ax) * inv);
                }
                if constexpr(Radius > 0) { search_channels<Colors, Radius>(count, sum, q0, q1); }
                return true;
            }

            // From a starting assignment: endpoints from its indices, re-index, repeat while the error drops.
            template<u32 Colors, i32 Radius>
            void refine(const Solution& start, u32 iterations) {
                Solution current = start;
                for(u32 it = 0; it < iterations; ++it) {
                    Fields q0{};
                    Fields q1{};
                    if(!fit_endpoints<Colors, Radius>(current.index, q0, q1)) { return; }
                    const Solution next = evaluate(q0, q1, Colors);
                    // Equal endpoints may decode in another mode; that solution is final.
                    if(!(next.error < current.error)) { return; }
                    current = next;
                    consider(current);
                    if(current.error <= 0.0f || current.colors != Colors) { return; }
                }
            }

            void refine(const Solution& start, i32 radius, u32 iterations) {
                if(start.colors == 4) {
                    switch(radius) {
                    case 0: refine<4, 0>(start, iterations); break;
                    case 1: refine<4, 1>(start, iterations); break;
                    default: refine<4, 2>(start, iterations); break;
                    }
                } else if(start.colors == 3) {
                    switch(radius) {
                    case 0: refine<3, 0>(start, iterations); break;
                    case 1: refine<3, 1>(start, iterations); break;
                    default: refine<3, 2>(start, iterations); break;
                    }
                }
            }

            // ---- Single colours ----------------------------------------------------------------------------------

            // The best encodings of one colour: the nearest endpoint; the 4-colour interpolant nearest to it; the
            // 3-colour midpoint nearest to it. For a solid block, the best of these is the best encoding there is.
            void solid_candidates(const std::array<i32, 3>& colour) {
                Fields nearest{};
                Fields t0{};
                Fields t1{};
                Fields h0{};
                Fields h1{};
                for(u32 c = 0; c < 3; ++c) {
                    const auto v = static_cast<std::size_t>(colour[c]);
                    const auto& t = bc1::tables[c];
                    nearest[c] = t.nearest[v];
                    t0[c] = t.third[v].q0;
                    t1[c] = t.third[v].q1;
                    h0[c] = t.half[v].q0;
                    h1[c] = t.half[v].q1;
                }
                consider(evaluate(nearest, nearest, four_ ? 4 : 3));
                if(four_) {
                    // Equal endpoints would decode in 3-colour mode: move one channel to another pair with the same
                    // 2a + b, which keeps the interpolant.
                    if(!four_only_ && pack565(t0) == pack565(t1)) {
                        for(u32 c = 0; c < 3; ++c) {
                            const i32 m = t0[c];
                            if(m >= 1 && m + 2 <= field_max[c]) {
                                t0[c] = m - 1;
                                t1[c] = m + 2;
                                break;
                            }
                            if(m >= 2 && m + 1 <= field_max[c]) {
                                t0[c] = m + 1;
                                t1[c] = m - 2;
                                break;
                            }
                        }
                    }
                    consider(evaluate(t0, t1, 4));
                }
                if(three_) { consider(evaluate(h0, h1, 3)); }
            }

            // ---- Stages ------------------------------------------------------------------------------------------

            void principal_axis() {
                // Integer moments: n * covariance = n * sum(xy) - sum(x) * sum(y) is exact in 32 bits.
                std::array<i32, 3> s{};
                std::array<i32, 6> ss{};  // rr rg rb gg gb bb
                for(u32 i = 0; i < 16; ++i) {
                    const i32 r = xi_[0][i] * one_[i];
                    const i32 g = xi_[1][i] * one_[i];
                    const i32 b = xi_[2][i] * one_[i];
                    s[0] += r;
                    s[1] += g;
                    s[2] += b;
                    ss[0] += r * r;
                    ss[1] += r * g;
                    ss[2] += r * b;
                    ss[3] += g * g;
                    ss[4] += g * b;
                    ss[5] += b * b;
                }
                const auto n = static_cast<i32>(opaque_);
                for(u32 c = 0; c < 3; ++c) { mean_[c] = static_cast<f32>(s[c]) / static_cast<f32>(n); }
                constexpr std::array<std::array<u32, 3>, 3> entry = {{{0, 1, 2}, {1, 3, 4}, {2, 4, 5}}};
                std::array<std::array<f32, 3>, 3> cov{};
                for(u32 a = 0; a < 3; ++a) {
                    for(u32 b = 0; b < 3; ++b) { cov[a][b] = static_cast<f32>(n * ss[entry[a][b]] - s[a] * s[b]) * scale_[a] * scale_[b]; }
                }
                u32 largest = 0;
                for(u32 c = 1; c < 3; ++c) {
                    if(cov[c][c] > cov[largest][largest]) { largest = c; }
                }
                if(!(cov[largest][largest] > 0.0f)) { return; }  // keep (1, 1, 1)
                // Scaled so the largest entry is 1, the iterates stay small without normalising each step (only the
                // direction matters).
                const f32 unit = 1.0f / cov[largest][largest];
                for(auto& row : cov) {
                    for(f32& e : row) { e *= unit; }
                }
                std::array<f32, 3> v = {cov[0][largest], cov[1][largest], cov[2][largest]};
                for(u32 it = 0; it < power_iterations; ++it) {
                    std::array<f32, 3> next{};
                    for(u32 r = 0; r < 3; ++r) { next[r] = cov[r][0] * v[0] + cov[r][1] * v[1] + cov[r][2] * v[2]; }
                    v = next;
                }
                if(!(std::abs(v[0]) + std::abs(v[1]) + std::abs(v[2]) > 0.0f)) { return; }
                axis_ = v;
            }

            // Projection of each pixel on the axis, in the weighted space.
            [[nodiscard]] auto project(const std::array<f32, 3>& axis) const -> Vec16 {
                const std::array<f32, 3> a = {axis[0] * scale_[0], axis[1] * scale_[1], axis[2] * scale_[2]};
                Vec16 t{};
                SLOP_LANES for(u32 i = 0; i < 16; ++i) { t[i] = x_[0][i] * a[0] + x_[1][i] * a[1] + x_[2][i] * a[2]; }
                return t;
            }

            void realtime() {
                // Solid: every counted pixel has the same colour.
                const auto first = static_cast<u32>(std::countr_zero(~transparent_ & 0xFFFFu));
                const u32 reference = rgba_[first];
                u32 differs = 0;
                for(u32 i = 0; i < 16; ++i) { differs |= (rgba_[i] ^ reference) & 0x00FFFFFFu & static_cast<u32>(keep_[i]); }
                if(differs == 0) {
                    solid_ = true;
                    solid_candidates({xi_[0][first], xi_[1][first], xi_[2][first]});
                    return;
                }

                principal_axis();
                // The counted pixels with the lowest and highest projection (the first of equals), without branches.
                const Vec16 t = project(axis_);
                Vec16 low{};
                Vec16 high{};
                SLOP_LANES for(u32 i = 0; i < 16; ++i) {
                    low[i] = mask_[i] > 0.0f ? t[i] : infinity;
                    high[i] = mask_[i] > 0.0f ? t[i] : -infinity;
                }
                const f32 low_t = min16(low);
                const f32 high_t = max16(high);
                const u32 lo = first_equal(low, low_t);
                const u32 hi = first_equal(high, high_t);
                for(u32 c = 0; c < 3; ++c) {
                    low_[c] = bc1::tables[c].nearest[static_cast<std::size_t>(xi_[c][lo])];
                    high_[c] = bc1::tables[c].nearest[static_cast<std::size_t>(xi_[c][hi])];
                }
                // Indices from the position between the extremes, then least squares. The block is not solid, so the
                // extremes differ, but their projections may still be equal when the axis is degenerate.
                const u32 colors = four_ ? 4u : 3u;
                if(high_t > low_t) {
                    const f32 to_index = static_cast<f32>(colors - 1) / (high_t - low_t);
                    Solution start{.colors = colors, .error = infinity};
                    SLOP_LANES for(u32 i = 0; i < 16; ++i) {
                        const f32 k = std::floor((t[i] - low_t) * to_index + 0.5f);
                        start.index[i] = static_cast<u8>(std::clamp(k, 0.0f, static_cast<f32>(colors - 1)));
                    }
                    refine(start, 0, realtime_iterations);
                }
                // Least squares fails when every pixel got one index: the extremes themselves.
                if(!(best_.error < infinity)) { consider(evaluate(low_, high_, colors)); }
            }

            void fast() { refine(best_, refine_radius, fast_iterations); }

            void balanced() {
                // Opaque BC1 blocks that may use the 3-colour mode: its own fit from the axis extremes (blocks with
                // transparent pixels use the mode from the start).
                if(four_ && three_) {
                    const Solution start = evaluate(low_, high_, 3);
                    consider(start);
                    refine(start, refine_radius, three_color_iterations);
                }
                // Near-flat blocks: the mean as one palette entry (from the single-colour tables).
                if(best_.error <= flat_gate * gate_unit_) {
                    const f32 before = best_.error;
                    std::array<i32, 3> mean{};
                    for(u32 c = 0; c < 3; ++c) { mean[c] = static_cast<i32>(mean_[c] + 0.5f); }
                    solid_candidates(mean);
                    if(best_.error < before) { refine(best_, refine_radius, fast_iterations); }
                }
                if(done() || best_.colors < 3 || best_.error <= cluster_gate * gate_unit_) { return; }
                // The cluster fit, near the clusters of the best solution so far.
                const std::array<i32, 2> at = sort_along_best();
                if(best_.colors == 4) {
                    refine_split(scan<4, true, 1>({at[0] - window, at[0] + window, at[1] - window, at[1] + window})[0], 4);
                } else {
                    refine_split(scan<3, true, 1>({at[0] - window, at[0] + window, 0, 16})[0], 3);
                }
            }

            // ---- Cluster fit ---------------------------------------------------------------------------------------

            void build_points() {
                Points& p = points_;
                // Colour keys; transparent pixels get keys no colour has, and are skipped.
                Lanes<u32> key{};
                SLOP_LANES for(u32 i = 0; i < 16; ++i) { key[i] = ((transparent_ >> i) & 1u) != 0 ? 0x80000000u | (i << 24) : rgba_[i] & 0x00FFFFFFu; }
                // same[i]: the pixels with pixel i's colour. A colour's first pixel leads it; the points are the leaders
                // in pixel order.
                std::array<u32, 16> same{};
                for(u32 i = 0; i < 16; ++i) {
                    u32 bits = 0;
                    SLOP_LANES for(u32 j = 0; j < 16; ++j) { bits |= (key[j] == key[i] ? 1u : 0u) << j; }
                    same[i] = bits;
                }
                u32 leaders = 0;
                for(u32 i = 0; i < 16; ++i) { leaders |= (std::countr_zero(same[i]) == static_cast<i32>(i) ? 1u : 0u) << i; }
                leaders &= ~transparent_;
                p.count = static_cast<u32>(std::popcount(leaders));
                for(u32 i = 0; i < 16; ++i) {
                    const auto first = static_cast<u32>(std::countr_zero(same[i]));
                    const auto id = static_cast<u32>(std::popcount(leaders & ((1u << first) - 1u)));
                    p.id_of_pixel[i] = static_cast<u8>(id);
                    if(first == i && ((leaders >> i) & 1u) != 0) {
                        for(u32 c = 0; c < 3; ++c) { p.x[c][id] = x_[c][i]; }
                        p.weight[id] = static_cast<f32>(std::popcount(same[i]));
                    }
                }
                have_points_ = true;
                sort_points(axis_);
            }

            // Sorts the points along an axis of the weighted space (ascending, equal keys in id order); false when the
            // order did not change. The rank of a point is the number of points before it.
            auto sort_points(const std::array<f32, 3>& axis) -> bool {
                Points& p = points_;
                const std::array<f32, 3> a = {axis[0] * scale_[0], axis[1] * scale_[1], axis[2] * scale_[2]};
                Vec16 key{};
                SLOP_LANES for(u32 id = 0; id < 16; ++id) { key[id] = p.x[0][id] * a[0] + p.x[1][id] * a[1] + p.x[2][id] * a[2]; }
                const u32 used = (1u << p.count) - 1u;  // count <= 16
                std::array<u8, 16> order{};
                for(u32 id = 0; id < p.count; ++id) {
                    u32 before = 0;
                    SLOP_LANES for(u32 m = 0; m < 16; ++m) { before |= (key[m] < key[id] || (key[m] == key[id] && m < id) ? 1u : 0u) << m; }
                    const auto rank = static_cast<u32>(std::popcount(before & used));
                    p.rank[id] = static_cast<u8>(rank);
                    order[rank] = static_cast<u8>(id);
                }
                const bool changed = order != p.order;
                p.order = order;
                return changed;
            }

            // Prefix sums of the sorted points: weight and weighted colour of points [0, n), for n up to 16.
            struct Prefix {
                std::array<f32, 17> w{};
                std::array<std::array<f32, 17>, 3> x{};
                Vec16 w_to{};  // w[l + 1] and x[c][l + 1] in lane l, for aligned vector loads
                std::array<Vec16, 3> x_to{};
            };

            [[nodiscard]] auto prefix() const -> Prefix {
                const Points& p = points_;
                Prefix s;
                for(u32 n = 0; n < 16; ++n) {
                    const u32 id = p.order[n];
                    const f32 w = n < p.count ? p.weight[id] : 0.0f;  // past the last point: the totals repeat
                    s.w[n + 1] = s.w[n] + w;
                    s.w_to[n] = s.w[n + 1];
                    for(u32 c = 0; c < 3; ++c) {
                        s.x[c][n + 1] = s.x[c][n] + w * p.x[c][id];
                        s.x_to[c][n] = s.x[c][n + 1];
                    }
                }
                return s;
            }

            // Error of the least squares endpoints a, b for cluster moments, up to a constant (the weighted sum of
            // the squared colours): either at the unconstrained optimum, or with a and b snapped to the 565 grid.
            // Infinite when the moments are degenerate (all weight on one palette entry). Branch-free, so the loops
            // over splits vectorise.
            // The weights come in by value: read through `this` inside the lane loop, Clang loads them with gathers.
            template<bool Snap>
            [[nodiscard]] static auto split_error(const std::array<f32, 3>& w, f32 aa, f32 ab, f32 bb, const std::array<f32, 3>& ax, const std::array<f32, 3>& bx) -> f32 {
                const f32 det = aa * bb - ab * ab;
                const bool valid = det > 1e-4f;
                const f32 inv = 1.0f / (valid ? det : 1.0f);
                f32 e = 0;
                for(u32 c = 0; c < 3; ++c) {
                    if constexpr(Snap) {
                        // The nearest field (rounding the scaled value), expanded as the decoder does: (q * m + o) >> 6
                        // with m, o = 527, 23 (5 bits) or 259, 33 (6 bits). In floats every step is exact (q * m + o
                        // stays below 2^24, and m / 64, o / 64 are exact), so this equals expand() without integer
                        // multiplies or conversions.
                        const f32 to_field = static_cast<f32>(field_max[c]) / 255.0f;
                        const f32 m = c == 1 ? 259.0f / 64.0f : 527.0f / 64.0f;
                        const f32 o = c == 1 ? 33.0f / 64.0f : 23.0f / 64.0f;
                        const auto snap = [to_field, m, o](f32 v) {
                            const f32 clamped = v > 0.0f ? (v < 255.0f ? v : 255.0f) : 0.0f;
                            const f32 q = std::floor(clamped * to_field + 0.5f);
                            return std::floor(q * m + o);
                        };
                        const f32 a = snap((bb * ax[c] - ab * bx[c]) * inv);
                        const f32 b = snap((aa * bx[c] - ab * ax[c]) * inv);
                        e += w[c] * (aa * a * a + bb * b * b + 2.0f * ab * a * b - 2.0f * a * ax[c] - 2.0f * b * bx[c]);
                    } else {
                        e -= w[c] * (bb * ax[c] * ax[c] - 2.0f * ab * ax[c] * bx[c] + aa * bx[c] * bx[c]) * inv;
                    }
                }
                return valid ? e : infinity;
            }

            // Every split of the sorted points into contiguous clusters; the best K, best first.
            //
            // The last split point (k for 4 colours, j for 3) runs over 16 lanes, lane l standing for l + 1 (0 can
            // only start a degenerate split), so the innermost loop is always one full vector. Lanes outside the valid
            // range score infinity. Each lane keeps its own best split with branch-free selects; the lanes' winners
            // are merged at the end (for K > 1 the result is the best K of the 16 lane winners).
            template<u32 Colors, bool Snap, std::size_t K>
            [[nodiscard]] auto scan(std::array<i32, 4> window_of = {0, 16, 0, 16}) const -> std::array<Split, K> {
                const Prefix s = prefix();
                const auto n = static_cast<i32>(points_.count);
                const std::array<f32, 3> w = w_;
                Vec16 best{};
                best.fill(infinity);
                Lanes<i32> best_at{};  // (i << 5) | j of each lane's best
                constexpr f32 third1 = 1.0f / 3.0f;
                constexpr f32 third2 = 2.0f / 3.0f;
                const auto score = [&](i32 i, i32 j) {
                    const f32 w0 = s.w[static_cast<u32>(i)];
                    Vec16 err{};
                    for(u32 l = 0; l < 16; ++l) {
                        const auto last = static_cast<i32>(l) + 1;
                        if constexpr(Colors == 3) {
                            const f32 w1 = s.w_to[l] - w0;
                            const f32 aa = w0 + 0.25f * w1;
                            const f32 bb = (s.w[16] - s.w_to[l]) + 0.25f * w1;
                            const f32 ab = 0.25f * w1;
                            std::array<f32, 3> ax{};
                            std::array<f32, 3> bx{};
                            for(u32 c = 0; c < 3; ++c) {
                                const f32 x1 = s.x_to[c][l] - s.x[c][static_cast<u32>(i)];
                                ax[c] = s.x[c][static_cast<u32>(i)] + 0.5f * x1;
                                bx[c] = (s.x[c][16] - s.x_to[c][l]) + 0.5f * x1;
                            }
                            const f32 e = split_error<Snap>(w, aa, ab, bb, ax, bx);
                            err[l] = last >= i && last <= n ? e : infinity;
                        } else {
                            const f32 w1 = s.w[static_cast<u32>(j)] - w0;
                            const f32 w2 = s.w_to[l] - s.w[static_cast<u32>(j)];
                            const f32 aa = w0 + (4.0f / 9.0f) * w1 + (1.0f / 9.0f) * w2;
                            const f32 bb = (s.w[16] - s.w_to[l]) + (1.0f / 9.0f) * w1 + (4.0f / 9.0f) * w2;
                            const f32 ab = (2.0f / 9.0f) * (w1 + w2);
                            std::array<f32, 3> ax{};
                            std::array<f32, 3> bx{};
                            for(u32 c = 0; c < 3; ++c) {
                                const f32 x1 = s.x[c][static_cast<u32>(j)] - s.x[c][static_cast<u32>(i)];
                                const f32 x2 = s.x_to[c][l] - s.x[c][static_cast<u32>(j)];
                                ax[c] = s.x[c][static_cast<u32>(i)] + third2 * x1 + third1 * x2;
                                bx[c] = (s.x[c][16] - s.x_to[c][l]) + third1 * x1 + third2 * x2;
                            }
                            const f32 e = split_error<Snap>(w, aa, ab, bb, ax, bx);
                            err[l] = last >= j && last <= n ? e : infinity;
                        }
                    }
                    const i32 at = (i << 5) | j;
                    for(u32 l = 0; l < 16; ++l) {
                        const bool less = err[l] < best[l];
                        best[l] = less ? err[l] : best[l];
                        best_at[l] = less ? at : best_at[l];
                    }
                };
                for(i32 i = std::max(window_of[0], 0); i <= std::min(window_of[1], n); ++i) {
                    if constexpr(Colors == 3) {
                        score(i, 0);
                    } else {
                        for(i32 j = std::max(window_of[2], i); j <= std::min(window_of[3], n); ++j) { score(i, j); }
                    }
                }
                std::array<Split, K> top{};
                if constexpr(K == 1) {
                    const f32 least = min16(best);
                    if(!(least < infinity)) { return top; }
                    const u32 l = first_equal(best, least);
                    const auto i = static_cast<u8>(best_at[l] >> 5);
                    const auto j = static_cast<u8>(best_at[l] & 31);
                    const auto last = static_cast<u8>(l + 1);
                    top[0] = Colors == 3 ? Split{least, i, last, 0} : Split{least, i, j, last};
                    return top;
                }
                for(u32 l = 0; l < 16; ++l) {
                    const auto i = static_cast<u8>(best_at[l] >> 5);
                    const auto j = static_cast<u8>(best_at[l] & 31);
                    const auto last = static_cast<u8>(l + 1);
                    keep(top, Colors == 3 ? Split{best[l], i, last, 0} : Split{best[l], i, j, last});
                }
                return top;
            }

            // The pixel indices a split stands for.
            [[nodiscard]] auto split_indices(const Split& split, u32 colors) const -> Indices {
                Indices index{};
                for(u32 i = 0; i < 16; ++i) {
                    if(((transparent_ >> i) & 1u) != 0) { continue; }
                    const u32 r = points_.rank[points_.id_of_pixel[i]];
                    u32 k = (r >= split.i ? 1u : 0u) + (r >= split.j ? 1u : 0u);
                    if(colors == 4) { k += r >= split.k ? 1u : 0u; }
                    index[i] = static_cast<u8>(k);
                }
                return index;
            }

            // Endpoints from a split, refined.
            void refine_split(const Split& split, u32 colors) {
                if(!(split.error < infinity)) { return; }
                Solution start{.colors = colors, .error = infinity, .index = split_indices(split, colors)};
                refine(start, refine_radius, split_iterations);
            }

            // Sorts the points along the endpoints of the best solution, and returns where its index 1 and index 2
            // clusters start in that order (its clusters are nearly contiguous there).
            auto sort_along_best() -> std::array<i32, 2> {
                if(!have_points_) { build_points(); }
                std::array<f32, 3> axis{};
                for(u32 c = 0; c < 3; ++c) { axis[c] = static_cast<f32>(expand(c, best_.q1[c]) - expand(c, best_.q0[c])) * scale_[c]; }
                if(std::abs(axis[0]) + std::abs(axis[1]) + std::abs(axis[2]) > 0.0f) { sort_points(axis); }
                std::array<i32, 4> count{};
                u32 seen = 0;
                for(u32 i = 0; i < 16; ++i) {
                    const u32 bit = 1u << points_.id_of_pixel[i];
                    if(((transparent_ >> i) & 1u) != 0 || (seen & bit) != 0) { continue; }
                    seen |= bit;
                    ++count[best_.index[i]];
                }
                return {count[0], count[0] + count[1]};
            }

            // Every split of the points along the best endpoints (4-colour mode; 3-colour mode for blocks with
            // transparent pixels).
            void high() {
                if(best_.error <= cluster_gate * gate_unit_) { return; }
                sort_along_best();
                if(four_) {
                    refine_split(scan<4, true, 1>()[0], 4);
                } else {
                    refine_split(scan<3, true, 1>()[0], 3);
                }
            }

            // Least squares endpoints of a split, as floats, for the next axis.
            [[nodiscard]] auto split_axis(const Split& split, u32 colors) const -> std::array<f32, 3> {
                const Indices index = split_indices(split, colors);
                std::array<f32, 3> axis{};
                f32 aa = 0;
                f32 ab = 0;
                f32 bb = 0;
                std::array<f32, 3> ax{};
                std::array<f32, 3> bx{};
                const f32 step = colors == 4 ? 1.0f / 3.0f : 0.5f;
                for(u32 i = 0; i < 16; ++i) {
                    if(((transparent_ >> i) & 1u) != 0) { continue; }
                    const f32 t = static_cast<f32>(index[i]) * step;
                    aa += (1.0f - t) * (1.0f - t);
                    ab += (1.0f - t) * t;
                    bb += t * t;
                    for(u32 c = 0; c < 3; ++c) {
                        ax[c] += (1.0f - t) * x_[c][i];
                        bx[c] += t * x_[c][i];
                    }
                }
                const f32 det = aa * bb - ab * ab;
                if(!(det > 1e-4f)) { return axis_; }
                for(u32 c = 0; c < 3; ++c) {
                    const f32 a = (bb * ax[c] - ab * bx[c]) / det;
                    const f32 b = (aa * bx[c] - ab * ax[c]) / det;
                    axis[c] = (b - a) * scale_[c];  // the direction in the weighted space
                }
                return axis;
            }

            void hill_climb() {
                for(u32 step = 0; step < hill_climb_steps && best_.error > 0.0f; ++step) {
                    const u32 colors = best_.colors == 1 ? (four_ ? 4u : 3u) : best_.colors;
                    Solution step_best = best_;
                    for(u32 c = 0; c < 3; ++c) {
                        for(u32 end = 0; end < 2; ++end) {
                            for(const i32 delta : {-1, 1}) {
                                Fields q0 = best_.q0;
                                Fields q1 = best_.q1;
                                i32& f = end == 0 ? q0[c] : q1[c];
                                f += delta;
                                if(f < 0 || f > field_max[c]) { continue; }
                                const Solution s = evaluate(q0, q1, colors);
                                if(s.error < step_best.error) { step_best = s; }
                            }
                        }
                    }
                    if(!(step_best.error < best_.error)) { return; }
                    best_ = step_best;
                }
            }

            void production() {
                if(!have_points_) { build_points(); }
                for(const u32 colors : {4u, 3u}) {
                    if((colors == 4 && !four_) || (colors == 3 && !three_)) { continue; }
                    sort_points(axis_);
                    if(colors == 3 && four_) {
                        // Opaque blocks: one pass of the 3-colour mode is enough (more rounds gain next to nothing).
                        refine_split(scan<3, true, 1>()[0], 3);
                        continue;
                    }
                    for(u32 round = 0; round < production_rounds; ++round) {
                        const auto top = colors == 4 ? scan<4, true, production_splits>() : scan<3, true, production_splits>();
                        for(const Split& split : top) { refine_split(split, colors); }
                        if(!(top[0].error < infinity) || !sort_points(split_axis(top[0], colors))) { break; }
                    }
                }
                hill_climb();
            }
        };
    }

    void encode_color_block(const BlockRgba8& pixels, const Settings& settings, bool four_color_only, u8* out8) {
        ColorEncoder encoder{pixels, settings, four_color_only};
        if(encoder.all_transparent()) {
            store_u16le(out8, 0);
            store_u16le(out8 + 2, 0);
            store_u32le(out8 + 4, 0xFFFFFFFFu);
            return;
        }
        encoder.run(settings.tier);
        encoder.store(out8);
    }
}
