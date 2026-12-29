#include "decode.hpp"

#include "bc6h_tables.hpp"
#include "bc7_tables.hpp"
#include "half.hpp"

namespace slop::detail::decode {
    namespace {
        [[nodiscard]] auto load_u16(const u8* p) -> u32 { return static_cast<u32>(p[0]) | (static_cast<u32>(p[1]) << 8); }

        [[nodiscard]] auto load_u64(const u8* p) -> u64 {
            u64 v = 0;
            for(u32 i = 0; i < 8; ++i) { v |= static_cast<u64>(p[i]) << (8 * i); }
            return v;
        }

        [[nodiscard]] auto rgba(u32 r, u32 g, u32 b, u32 a) -> u32 { return r | (g << 8) | (b << 16) | (a << 24); }

        // The BC6H / BC7 interpolation of two endpoints by a weight out of 64.
        [[nodiscard]] auto interpolate(i32 a, i32 b, i32 w) -> i32 { return ((a * (64 - w)) + (b * w) + 32) >> 6; }

        // A 128-bit block, its bits numbered from the lowest bit of its first byte.
        struct Bits128 {
            u64 lo = 0;
            u64 hi = 0;

            explicit Bits128(const u8* block) : lo{load_u64(block)}, hi{load_u64(block + 8)} {}

            // count (<= 32) bits from bit `at`, the first one lowest.
            [[nodiscard]] auto at(u32 at, u32 count) const -> u32 {
                u64 v = 0;
                if(at >= 64) {
                    v = hi >> (at - 64);
                } else {
                    v = lo >> at;
                    if(at != 0) { v |= hi << (64 - at); }
                }
                return static_cast<u32>(v & ((u64{1} << count) - 1u));
            }
        };

        // The same, read in order.
        struct BitReader {
            Bits128 bits;
            u32 position = 0;

            [[nodiscard]] auto read(u32 count) -> u32 {
                if(count == 0) { return 0; }
                const u32 v = bits.at(position, count);
                position += count;
                return v;
            }
        };

        // ---- BC1 ---------------------------------------------------------------------------------------------------
        // bcdec's integer forms of the 565 expansion and of the 1/3, 2/3 and 1/2 points (the same as src/bc1_tables.hpp,
        // written out here so that the decoder shares no inline function with the kernels).
        [[nodiscard]] auto expand5(u32 q) -> u32 { return ((q * 527) + 23) >> 6; }
        [[nodiscard]] auto expand6(u32 q) -> u32 { return ((q * 259) + 33) >> 6; }
        [[nodiscard]] auto third5(u32 s) -> u32 { return ((s * 351) + 61) >> 7; }
        [[nodiscard]] auto third6(u32 s) -> u32 { return ((s * 2763) + 1039) >> 11; }
        [[nodiscard]] auto half5(u32 s) -> u32 { return ((s * 1053) + 125) >> 8; }
        [[nodiscard]] auto half6(u32 s) -> u32 { return ((s * 4145) + 1019) >> 11; }

        // ---- BC4 ---------------------------------------------------------------------------------------------------
        // The D3D weights out of 65536 of the 6 inner entries of the 8-value mode and the 4 of the 6-value mode.
        constexpr std::array<i32, 6> weights6 = {9363, 18724, 28086, 37450, 46812, 56173};
        constexpr std::array<i32, 4> weights4_of_5 = {13107, 26215, 39321, 52429};

        // ---- BC6H --------------------------------------------------------------------------------------------------
        constexpr u8 reserved_mode = 0xFF;

        // The mode index of each value of the first five bits: the 2-bit codes (low bits 00 and 01) whatever follows them,
        // the 5-bit codes, and the reserved ones.
        constexpr std::array<u8, 32> bc6h_mode_of = [] {
            std::array<u8, 32> table = {};
            for(u32 c = 0; c < 32; ++c) {
                table[c] = reserved_mode;
                for(u32 m = 0; m < bc6h::mode_count; ++m) {
                    const bc6h::Mode& mode = bc6h::modes[m];
                    const u32 mask = (1u << mode.code_bits) - 1u;
                    if((c & mask) == mode.code && (mode.code_bits == 5 || (c & 3u) < 2u)) { table[c] = static_cast<u8>(m); }
                }
            }
            return table;
        }();
        static_assert(bc6h_mode_of[0x13] == reserved_mode && bc6h_mode_of[0x17] == reserved_mode && bc6h_mode_of[0x1B] == reserved_mode &&
            bc6h_mode_of[0x1F] == reserved_mode && bc6h_mode_of[0x04] == 0 && bc6h_mode_of[0x1D] == 1 && bc6h_mode_of[0x0F] == 13);

        [[nodiscard]] auto reverse_bits(u32 v, u32 count) -> u32 {
            u32 r = 0;
            for(u32 i = 0; i < count; ++i) { r |= ((v >> i) & 1u) << (count - 1 - i); }
            return r;
        }

        [[nodiscard]] auto sign_extend(i32 v, u32 bits) -> i32 {
            const u32 shift = 32 - bits;
            return static_cast<i32>(static_cast<u32>(v) << shift) >> shift;
        }

        // Endpoint field -> 16-bit intermediate, as bcdec / D3D.
        [[nodiscard]] auto unquantize(i32 q, u32 bits, bool is_signed) -> i32 {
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

        // The interpolated intermediate scaled to the half's bits: x31/64 unsigned, x31/32 of the magnitude signed.
        [[nodiscard]] auto finish(i32 v, bool is_signed) -> u16 {
            if(!is_signed) { return static_cast<u16>((v * 31) >> 6); }
            if(v < 0) {
                const i32 m = ((-v) * 31) >> 5;
                return static_cast<u16>(m == 0 ? 0 : (0x8000 | m));
            }
            return static_cast<u16>((v * 31) >> 5);
        }

        // ---- BC7 ---------------------------------------------------------------------------------------------------
        // A field of n bits (the p-bit included) widened to 8 bits: its top bits repeated below it.
        [[nodiscard]] auto expand_field(u32 v, u32 n) -> u32 {
            v <<= 8 - n;
            return v | (v >> n);
        }

        [[nodiscard]] auto weight_of(u32 bits, u32 index) -> i32 {
            if(bits == 2) { return bc7::weights2[index]; }
            return bits == 3 ? weights3[index] : weights4[index];
        }

        // ---- The palettes of BC1-BC5 -------------------------------------------------------------------------------
        // BC1 colours (8 bytes): the 4 palette entries as RGBA words (R in the low byte), and the 32 index bits, pixel 0
        // lowest. four_only: the colour half of BC2 / BC3, always in the 4-colour mode. Otherwise c0 <= c1 is the
        // 3-colour mode, whose entry 3 is transparent black.
        SLOP_INLINE auto color_palette(const u8* block, bool four_only, u32 (&palette)[4]) -> u32 {
            const u32 c0 = load_u16(block);
            const u32 c1 = load_u16(block + 2);
            const u32 r0 = (c0 >> 11) & 31u;
            const u32 g0 = (c0 >> 5) & 63u;
            const u32 b0 = c0 & 31u;
            const u32 r1 = (c1 >> 11) & 31u;
            const u32 g1 = (c1 >> 5) & 63u;
            const u32 b1 = c1 & 31u;
            palette[0] = rgba(expand5(r0), expand6(g0), expand5(b0), 255);
            palette[1] = rgba(expand5(r1), expand6(g1), expand5(b1), 255);
            if(c0 > c1 || four_only) {
                palette[2] = rgba(third5((2 * r0) + r1), third6((2 * g0) + g1), third5((2 * b0) + b1), 255);
                palette[3] = rgba(third5(r0 + (2 * r1)), third6(g0 + (2 * g1)), third5(b0 + (2 * b1)), 255);
            } else {
                palette[2] = rgba(half5(r0 + r1), half6(g0 + g1), half5(b0 + b1), 255);
                palette[3] = 0;
            }
            return load_u16(block + 4) | (load_u16(block + 6) << 16);
        }

        // A BC4 block (8 bytes), also BC3's alpha and each half of BC5: the 8 entries of the D3D palette (weights out of
        // 65536, rounded), and the 48 index bits, 3 per pixel, pixel 0 lowest. Signed: the endpoints are int8, -128 read
        // as -127, and the values -127..127.
        SLOP_INLINE auto channel_palette(const u8* block, bool is_signed, i32 (&palette)[8]) -> u64 {
            const u64 bits = load_u64(block);
            if(is_signed) {
                palette[0] = std::max<i32>(static_cast<i8>(block[0]), -127);
                palette[1] = std::max<i32>(static_cast<i8>(block[1]), -127);
            } else {
                palette[0] = block[0];
                palette[1] = block[1];
            }
            const i32 a = palette[0];
            const i32 b = palette[1];
            if(a > b) {
                for(u32 k = 1; k <= 6; ++k) { palette[k + 1] = ((weights6[6 - k] * a) + (weights6[k - 1] * b) + 32768) >> 16; }
            } else {
                for(u32 k = 1; k <= 4; ++k) { palette[k + 1] = ((weights4_of_5[4 - k] * a) + (weights4_of_5[k - 1] * b) + 32768) >> 16; }
                palette[6] = is_signed ? -127 : 0;
                palette[7] = is_signed ? 127 : 255;
            }
            return bits >> 16;
        }
    }

    void bc6h_block(const u8* block, bool is_signed, u16 (&halves)[48]) {
        const Bits128 bits(block);
        const u8 m = bc6h_mode_of[bits.at(0, 5)];
        if(m == reserved_mode) {
            for(u16& h : halves) { h = 0; }
            return;
        }
        const bc6h::Mode& mode = bc6h::modes[m];

        // The fields from their runs: endpoint * 3 + channel, then the shape.
        i32 field[13] = {};
        for(u32 r = 0; r < mode.run_count; ++r) {
            const bc6h::Run& run = mode.runs[r];
            u32 v = bits.at(bc6h::layout.run[m][r], run.count);
            if(run.reversed) { v = reverse_bits(v, run.count); }
            field[run.field] |= static_cast<i32>(v << run.lsb);
        }

        // Absolute endpoints (bcdec's order of sign extension and transform), then unquantized.
        const u32 endpoints = 2u * mode.regions;
        const u32 base = mode.base_bits;
        i32 e[4][3] = {};
        for(u32 c = 0; c < 3; ++c) {
            for(u32 i = 0; i < endpoints; ++i) { e[i][c] = field[(i * 3) + c]; }
            if(is_signed) { e[0][c] = sign_extend(e[0][c], base); }
            if(mode.transformed || is_signed) {
                for(u32 i = 1; i < endpoints; ++i) { e[i][c] = sign_extend(e[i][c], mode.delta_bits[c]); }
            }
            if(mode.transformed) {
                for(u32 i = 1; i < endpoints; ++i) {
                    e[i][c] = (e[i][c] + e[0][c]) & static_cast<i32>((1u << base) - 1u);
                    if(is_signed) { e[i][c] = sign_extend(e[i][c], base); }
                }
            }
            for(u32 i = 0; i < endpoints; ++i) { e[i][c] = unquantize(e[i][c], base, is_signed); }
        }

        // The indices: 4 bits with one region, 3 with two; each anchor's has one bit less.
        const bool two = mode.regions == 2;
        const u32 shape = two ? static_cast<u32>(field[bc6h::field_d]) : 0u;
        const u32 mask = two ? bc6h::shapes[shape] : 0u;
        const u32 anchor = two ? bc6h::anchor2[shape] : 0u;
        const u32 index_bits = two ? 3u : 4u;
        u32 position = bc6h::layout.indices[m];
        for(u32 i = 0; i < 16; ++i) {
            const u32 count = index_bits - ((i == 0 || (two && i == anchor)) ? 1u : 0u);
            const u32 index = bits.at(position, count);
            position += count;
            const i32 w = two ? weights3[index] : weights4[index];
            const u32 region = (mask >> i) & 1u;
            for(u32 c = 0; c < 3; ++c) { halves[(i * 3) + c] = finish(interpolate(e[2 * region][c], e[(2 * region) + 1][c], w), is_signed); }
        }
    }

    void bc7_block(const u8* block, u32 (&out)[16]) {
        if(block[0] == 0) {
            for(u32& pixel : out) { pixel = 0; }
            return;
        }
        const u32 m = static_cast<u32>(std::countr_zero(block[0]));
        const bc7::Mode& mode = bc7::modes[m];
        BitReader in{.bits = Bits128(block), .position = m + 1};
        const u32 partition = in.read(mode.partition_bits);
        const u32 rotation = in.read(mode.rotation_bits);
        const u32 isel = in.read(mode.isel_bits);

        const u32 endpoints = 2u * mode.subsets;
        u32 e[6][4] = {};
        for(u32 c = 0; c < 3; ++c) {
            for(u32 j = 0; j < endpoints; ++j) { e[j][c] = in.read(mode.color_bits); }
        }
        for(u32 j = 0; j < endpoints; ++j) { e[j][3] = in.read(mode.alpha_bits); }

        const u32 pbit = mode.pbits == bc7::PBits::None ? 0u : 1u;
        if(mode.pbits == bc7::PBits::Unique) {
            for(u32 j = 0; j < endpoints; ++j) {
                const u32 p = in.read(1);
                for(u32& v : e[j]) { v = (v << 1) | p; }
            }
        } else if(mode.pbits == bc7::PBits::Shared) {
            for(u32 s = 0; s < mode.subsets; ++s) {
                const u32 p = in.read(1);
                for(u32 j = 2 * s; j < (2 * s) + 2; ++j) {
                    for(u32& v : e[j]) { v = (v << 1) | p; }
                }
            }
        }
        for(u32 j = 0; j < endpoints; ++j) {
            for(u32 c = 0; c < 3; ++c) { e[j][c] = expand_field(e[j][c], mode.color_bits + pbit); }
            e[j][3] = mode.alpha_bits == 0 ? 255u : expand_field(e[j][3], mode.alpha_bits + pbit);
        }

        // Which subset each pixel is in, and the anchors (pixel 0 for subset 0).
        u32 one = 0;
        u32 two = 0;
        u32 anchor1 = 0;
        u32 anchor2 = 0;
        if(mode.subsets == 2) {
            one = bc7::partitions2[partition];
            anchor1 = bc7::anchors2[partition];
        } else if(mode.subsets == 3) {
            one = bc7::partitions3[0][partition];
            two = bc7::partitions3[1][partition];
            anchor1 = bc7::anchors3[0][partition];
            anchor2 = bc7::anchors3[1][partition];
        }

        u32 index[16] = {};
        for(u32 i = 0; i < 16; ++i) {
            const bool anchor = i == 0 || (mode.subsets >= 2 && i == anchor1) || (mode.subsets == 3 && i == anchor2);
            index[i] = in.read(mode.index_bits - (anchor ? 1u : 0u));
        }
        u32 index2[16] = {};
        if(mode.index2_bits != 0) {
            for(u32 i = 0; i < 16; ++i) { index2[i] = in.read(mode.index2_bits - (i == 0 ? 1u : 0u)); }
        }

        for(u32 i = 0; i < 16; ++i) {
            const u32 s = ((one >> i) & 1u) != 0 ? 1u : (((two >> i) & 1u) != 0 ? 2u : 0u);
            const u32* a = e[2 * s];
            const u32* b = e[(2 * s) + 1];
            i32 wc = weight_of(mode.index_bits, index[i]);
            i32 wa = wc;
            if(mode.index2_bits != 0) {
                const i32 w2 = weight_of(mode.index2_bits, index2[i]);
                if(isel == 0) {
                    wa = w2;
                } else {
                    wa = wc;
                    wc = w2;
                }
            }
            u32 v[4] = {};
            for(u32 c = 0; c < 4; ++c) { v[c] = static_cast<u32>(interpolate(static_cast<i32>(a[c]), static_cast<i32>(b[c]), c == 3 ? wa : wc)); }
            if(rotation != 0) { std::swap(v[3], v[rotation - 1]); }
            out[i] = rgba(v[0], v[1], v[2], v[3]);
        }
    }
}

namespace slop {
    namespace {
        using namespace detail;

        // Keeps clang from turning the lookups of two palettes into gathers from the palettes it has just written to
        // the stack, which is slower than the loads (BC2 / BC3 / BC5 run about 10-20% faster without). One palette
        // (BC1 / BC4) is faster left to clang.
#if defined(__clang__)
    #define SLOP_DECODE_NO_GATHER _Pragma("clang loop vectorize(disable) unroll(disable)")
#else
    #define SLOP_DECODE_NO_GATHER
#endif

        SLOP_INLINE void store_u32(u8* out, u32 v) {
            if constexpr(std::endian::native == std::endian::little) {
                std::memcpy(out, &v, 4);
            } else {
                for(u32 b = 0; b < 4; ++b) { out[b] = static_cast<u8>(v >> (8 * b)); }
            }
        }

        // A row of 4 pixels of 16 bytes or less to out.
        template<typename T>
        SLOP_INLINE void store_row(u8* out, const T* values, usize count) {
            if constexpr(std::endian::native == std::endian::little || sizeof(T) == 1) {
                std::memcpy(out, values, count * sizeof(T));
            } else {
                for(usize i = 0; i < count; ++i) {
                    const auto bits = std::bit_cast<std::conditional_t<sizeof(T) == 2, u16, u32>>(values[i]);
                    for(usize b = 0; b < sizeof(T); ++b) { out[(i * sizeof(T)) + b] = static_cast<u8>(bits >> (8 * b)); }
                }
            }
        }

        // 16 RGBA8 pixels from a palette of words: pixel i is palette[(indices >> (i * bits)) & mask], row y at
        // out + y * pitch. Two palettes (BC2 / BC3 / BC5) are ORed together.
        template<u32 Bits, usize N>
        SLOP_INLINE void store_indexed(u8* out, usize pitch, const u32 (&palette)[N], u64 indices) {
            for(u32 y = 0; y < 4; ++y) {
                for(u32 x = 0; x < 4; ++x) {
                    store_u32(out + (y * pitch) + (x * 4), palette[indices & ((1u << Bits) - 1u)]);
                    indices >>= Bits;
                }
            }
        }

        template<u32 BitsA, usize NA, u32 BitsB, usize NB>
        SLOP_INLINE void store_indexed(u8* out, usize pitch, const u32 (&a)[NA], u64 ia, const u32 (&b)[NB], u64 ib) {
            for(u32 y = 0; y < 4; ++y) {
                SLOP_DECODE_NO_GATHER
                for(u32 x = 0; x < 4; ++x) {
                    store_u32(out + (y * pitch) + (x * 4), a[ia & ((1u << BitsA) - 1u)] | b[ib & ((1u << BitsB) - 1u)]);
                    ia >>= BitsA;
                    ib >>= BitsB;
                }
            }
        }

        // A channel palette as bytes at a shift, for packing into RGBA words.
        SLOP_INLINE void channel_words(const i32 (&values)[8], u32 shift, u32 fill, u32 (&words)[8]) {
            for(u32 k = 0; k < 8; ++k) { words[k] = ((static_cast<u32>(values[k]) & 0xFFu) << shift) | fill; }
        }

        // One block into its 4 x 4 pixels of the type (which the format decodes to): row y at out + y * pitch.
        template<Format F>
        SLOP_INLINE void decode_one(const u8* block, PixelType type, u8* out, usize pitch) {
            if constexpr(F == Format::BC1) {
                u32 colors[4];
                const u32 indices = decode::color_palette(block, false, colors);
                store_indexed<2>(out, pitch, colors, indices);
            } else if constexpr(F == Format::BC2 || F == Format::BC3) {
                u32 colors[4];
                const u32 indices = decode::color_palette(block + 8, true, colors);
                for(u32& c : colors) { c &= 0x00FFFFFFu; }
                if constexpr(F == Format::BC2) {
                    u32 alphas[16];
                    for(u32 k = 0; k < 16; ++k) { alphas[k] = (k * 17u) << 24; }
                    store_indexed<2, 4, 4, 16>(out, pitch, colors, indices, alphas, decode::load_u64(block));
                } else {
                    i32 values[8];
                    const u64 alpha_indices = decode::channel_palette(block, false, values);
                    u32 alphas[8];
                    channel_words(values, 24, 0, alphas);
                    store_indexed<2, 4, 3, 8>(out, pitch, colors, indices, alphas, alpha_indices);
                }
            } else if constexpr(F == Format::BC4_UNORM || F == Format::BC4_SNORM || F == Format::BC5_UNORM || F == Format::BC5_SNORM) {
                constexpr bool is_signed = F == Format::BC4_SNORM || F == Format::BC5_SNORM;
                constexpr u32 one = (is_signed ? 127u : 255u) << 24;  // G and B are 0, A is 1
                i32 values[8];
                const u64 r_indices = decode::channel_palette(block, is_signed, values);
                u32 reds[8];
                channel_words(values, 0, one, reds);
                if constexpr(F == Format::BC4_UNORM || F == Format::BC4_SNORM) {
                    store_indexed<3>(out, pitch, reds, r_indices);
                } else {
                    const u64 g_indices = decode::channel_palette(block + 8, is_signed, values);
                    u32 greens[8];
                    channel_words(values, 8, 0, greens);
                    store_indexed<3, 8, 3, 8>(out, pitch, reds, r_indices, greens, g_indices);
                }
            } else if constexpr(F == Format::BC6H_UF16 || F == Format::BC6H_SF16) {
                u16 halves[48] = {};
                decode::bc6h_block(block, F == Format::BC6H_SF16, halves);
                if(type == PixelType::RGBA16_FLOAT) {
                    u16 px[64] = {};
                    for(u32 i = 0; i < 16; ++i) {
                        px[(i * 4) + 0] = halves[(i * 3) + 0];
                        px[(i * 4) + 1] = halves[(i * 3) + 1];
                        px[(i * 4) + 2] = halves[(i * 3) + 2];
                        px[(i * 4) + 3] = 0x3C00;
                    }
                    for(u32 y = 0; y < 4; ++y) { store_row(out + (y * pitch), px + (y * 16), 16); }
                } else {
                    f32 px[64] = {};
                    for(u32 i = 0; i < 16; ++i) {
                        px[(i * 4) + 0] = half_to_float(halves[(i * 3) + 0]);
                        px[(i * 4) + 1] = half_to_float(halves[(i * 3) + 1]);
                        px[(i * 4) + 2] = half_to_float(halves[(i * 3) + 2]);
                        px[(i * 4) + 3] = 1.0f;
                    }
                    for(u32 y = 0; y < 4; ++y) { store_row(out + (y * pitch), px + (y * 16), 16); }
                }
            } else {
                static_assert(F == Format::BC7);
                u32 words[16];
                decode::bc7_block(block, words);
                for(u32 y = 0; y < 4; ++y) { store_row(out + (y * pitch), words + (y * 4), 4); }
            }
        }

        // Calls fn.template operator()<F>() with the format as a constant, so each format gets its own loop.
        template<typename Fn>
        auto with_format(Format format, Fn&& fn) {
            switch(format) {
            case Format::BC1: return fn.template operator()<Format::BC1>();
            case Format::BC2: return fn.template operator()<Format::BC2>();
            case Format::BC3: return fn.template operator()<Format::BC3>();
            case Format::BC4_UNORM: return fn.template operator()<Format::BC4_UNORM>();
            case Format::BC4_SNORM: return fn.template operator()<Format::BC4_SNORM>();
            case Format::BC5_UNORM: return fn.template operator()<Format::BC5_UNORM>();
            case Format::BC5_SNORM: return fn.template operator()<Format::BC5_SNORM>();
            case Format::BC6H_UF16: return fn.template operator()<Format::BC6H_UF16>();
            case Format::BC6H_SF16: return fn.template operator()<Format::BC6H_SF16>();
            case Format::BC7: break;
            }
            return fn.template operator()<Format::BC7>();
        }

        // The kernel of isa on count whole blocks (decode_kernel_available(isa) and kernel_decodes(format)).
        void decode_blocks_with(Isa isa, Format format, PixelType type, const u8* blocks, u32 count, u8* out, usize pitch) {
            switch(isa) {
#if SLOP_KERNEL_SSE42
            case Isa::Sse42: decode::decode_blocks_sse42(format, type, blocks, count, out, pitch); return;
#endif
#if SLOP_KERNEL_AVX2
            case Isa::Avx2:
            case Isa::AvxVnni: decode::decode_blocks_avx2(format, type, blocks, count, out, pitch); return;  // (no kernel of its own)
#endif
#if SLOP_KERNEL_AVX512
            case Isa::Avx512:
            case Isa::Avx512Vnni: decode::decode_blocks_avx512(format, type, blocks, count, out, pitch); return;  // (no kernel of its own)
#endif
            default: return;
            }
        }

        // Every block of the image: whole blocks straight into it, edge blocks through a 4 x 4 buffer. With a kernel,
        // each block row's whole blocks are one call.
        template<Format F>
        void decode_image(DecodePath path, const u8* block, const MutableImageView& out, usize pitch) {
            constexpr u32 block_bytes = (F == Format::BC1 || F == Format::BC4_UNORM || F == Format::BC4_SNORM) ? 8 : 16;
            const bool kernel = !path.scalar && kernel_decodes(F);
            const u32 px = pixel_bytes(out.type);
            const u32 columns = blocks_for(out.width);
            const u32 rows = blocks_for(out.height);
            const u32 whole_columns = out.width / 4;
            const auto one = [&](const u8* b, u8* dst, usize dst_pitch) {
                if(kernel) {
                    decode_blocks_with(path.isa, F, out.type, b, 1, dst, dst_pitch);
                } else {
                    decode_one<F>(b, out.type, dst, dst_pitch);
                }
            };
            for(u32 by = 0; by < rows; ++by) {
                const u32 y0 = by * 4;
                const u32 h = out.height - y0 < 4 ? out.height - y0 : 4;
                u8* row = static_cast<u8*>(out.pixels) + (static_cast<usize>(y0) * pitch);
                u32 bx = 0;
                if(h == 4 && kernel && whole_columns != 0) {
                    decode_blocks_with(path.isa, F, out.type, block, whole_columns, row, pitch);
                    bx = whole_columns;
                    block += static_cast<usize>(whole_columns) * block_bytes;
                }
                for(; bx < columns; ++bx, block += block_bytes) {
                    const u32 x0 = bx * 4;
                    const u32 w = out.width - x0 < 4 ? out.width - x0 : 4;
                    u8* dst = row + (static_cast<usize>(x0) * px);
                    if(w == 4 && h == 4) {
                        one(block, dst, pitch);
                        continue;
                    }
                    alignas(16) u8 decoded[16 * 16];  // 16 pixels of up to 16 bytes
                    one(block, decoded, 4 * static_cast<usize>(px));
                    for(u32 y = 0; y < h; ++y) { std::memcpy(dst + (static_cast<usize>(y) * pitch), decoded + (y * 4 * px), static_cast<usize>(w) * px); }
                }
            }
        }
    }

    namespace detail {
        auto kernel_decodes(Format format) -> bool {
            switch(format) {
            case Format::BC1:
            case Format::BC2:
            case Format::BC3:
            case Format::BC4_UNORM:
            case Format::BC4_SNORM:
            case Format::BC5_UNORM:
            case Format::BC5_SNORM:
            case Format::BC6H_UF16:
            case Format::BC6H_SF16:
            case Format::BC7: return true;
            }
            return false;
        }

        auto decode_kernel_available(Isa isa) -> bool {
            switch(isa) {
            case Isa::Sse42: return SLOP_KERNEL_SSE42 != 0 && isa_available(isa);
            case Isa::Avx2:
            case Isa::AvxVnni: return SLOP_KERNEL_AVX2 != 0 && isa_available(isa);
            case Isa::Avx512:
            case Isa::Avx512Vnni: return SLOP_KERNEL_AVX512 != 0 && isa_available(isa);
            case Isa::Default: return false;
            }
            return false;
        }

        auto default_decode_path() -> DecodePath {
            static const DecodePath path = [] {
                const Isa isa = best_isa();
                return decode_kernel_available(isa) ? DecodePath{.scalar = false, .isa = isa} : DecodePath{};
            }();
            return path;
        }

        auto decode_with(DecodePath path, Format format, span<const u8> blocks, const MutableImageView& out) -> Status {
            if(!valid_format(format)) { return Status::InvalidFormat; }
            if(static_cast<u32>(out.type) > static_cast<u32>(PixelType::RGBA32_FLOAT)) { return Status::UnsupportedPixelType; }
            const usize pitch = effective_pitch(out.width, out.row_pitch, out.type);
            if(out.pixels == nullptr || out.width == 0 || out.height == 0 || pitch == 0) { return Status::InvalidImage; }
            if(!decodes_to(format, out.type)) { return Status::UnsupportedPixelType; }
            if(blocks.size() < compressed_size(format, out.width, out.height)) { return Status::InputTooSmall; }
            if(!path.scalar && !decode_kernel_available(path.isa)) { path = DecodePath{}; }
            with_format(format, [&]<Format F>() { decode_image<F>(path, blocks.data(), out, pitch); });
            return Status::Ok;
        }
    }

    auto decodes_to(Format format, PixelType type) noexcept -> bool {
        switch(format) {
        case Format::BC1:
        case Format::BC2:
        case Format::BC3:
        case Format::BC4_UNORM:
        case Format::BC5_UNORM:
        case Format::BC7: return type == PixelType::RGBA8_UNORM;
        case Format::BC4_SNORM:
        case Format::BC5_SNORM: return type == PixelType::RGBA8_SNORM;
        case Format::BC6H_UF16:
        case Format::BC6H_SF16: return type == PixelType::RGBA16_FLOAT || type == PixelType::RGBA32_FLOAT;
        }
        return false;
    }

    auto decode_block(Format format, const u8* block, PixelType type, void* out16) noexcept -> Status {
        if(!valid_format(format)) { return Status::InvalidFormat; }
        if(!decodes_to(format, type)) { return Status::UnsupportedPixelType; }
        if(block == nullptr) { return Status::InputTooSmall; }
        if(out16 == nullptr) { return Status::InvalidImage; }
        const usize pitch = 4 * static_cast<usize>(pixel_bytes(type));
        const DecodePath path = default_decode_path();
        if(!path.scalar && kernel_decodes(format)) {
            decode_blocks_with(path.isa, format, type, block, 1, static_cast<u8*>(out16), pitch);
        } else {
            with_format(format, [&]<Format F>() { decode_one<F>(block, type, static_cast<u8*>(out16), pitch); });
        }
        return Status::Ok;
    }

    auto decode(Format format, span<const u8> blocks, const MutableImageView& out) noexcept -> Status {
        return detail::decode_with(detail::default_decode_path(), format, blocks, out);
    }
}
