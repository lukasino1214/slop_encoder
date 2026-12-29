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
    }

    void color_block(const u8* block, bool four_only, u32 (&out)[16]) {
        const u32 c0 = load_u16(block);
        const u32 c1 = load_u16(block + 2);
        const u32 r0 = (c0 >> 11) & 31u;
        const u32 g0 = (c0 >> 5) & 63u;
        const u32 b0 = c0 & 31u;
        const u32 r1 = (c1 >> 11) & 31u;
        const u32 g1 = (c1 >> 5) & 63u;
        const u32 b1 = c1 & 31u;
        u32 palette[4] = {};
        palette[0] = rgba(expand5(r0), expand6(g0), expand5(b0), 255);
        palette[1] = rgba(expand5(r1), expand6(g1), expand5(b1), 255);
        if(c0 > c1 || four_only) {
            palette[2] = rgba(third5((2 * r0) + r1), third6((2 * g0) + g1), third5((2 * b0) + b1), 255);
            palette[3] = rgba(third5(r0 + (2 * r1)), third6(g0 + (2 * g1)), third5(b0 + (2 * b1)), 255);
        } else {
            palette[2] = rgba(half5(r0 + r1), half6(g0 + g1), half5(b0 + b1), 255);
            palette[3] = 0;
        }
        u32 indices = static_cast<u32>(load_u16(block + 4)) | (static_cast<u32>(load_u16(block + 6)) << 16);
        for(u32& pixel : out) {
            pixel = palette[indices & 3u];
            indices >>= 2;
        }
    }

    void explicit_alpha_block(const u8* block, u8 (&alpha)[16]) {
        for(u32 i = 0; i < 16; ++i) { alpha[i] = static_cast<u8>(((block[i / 2] >> (4 * (i % 2))) & 15u) * 17u); }
    }

    void channel_block(const u8* block, bool is_signed, i32 (&values)[16]) {
        i32 palette[8] = {};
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
        u64 indices = load_u64(block) >> 16;
        for(i32& v : values) {
            v = palette[indices & 7u];
            indices >>= 3;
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

        // A row of 4 pixels of 16 bytes or less to out.
        template<typename T>
        void store_row(u8* out, const T* values, usize count) {
            if constexpr(std::endian::native == std::endian::little || sizeof(T) == 1) {
                std::memcpy(out, values, count * sizeof(T));
            } else {
                for(usize i = 0; i < count; ++i) {
                    const auto bits = std::bit_cast<std::conditional_t<sizeof(T) == 2, u16, u32>>(values[i]);
                    for(usize b = 0; b < sizeof(T); ++b) { out[(i * sizeof(T)) + b] = static_cast<u8>(bits >> (8 * b)); }
                }
            }
        }

        // One block into its 4 x 4 pixels of the type (which the format decodes to): row y at out + y * pitch.
        void decode_one(Format format, const u8* block, PixelType type, u8* out, usize pitch) {
            u32 words[16] = {};
            switch(format) {
            case Format::BC1: decode::color_block(block, false, words); break;
            case Format::BC2: {
                decode::color_block(block + 8, true, words);
                u8 alpha[16] = {};
                decode::explicit_alpha_block(block, alpha);
                for(u32 i = 0; i < 16; ++i) { words[i] = (words[i] & 0x00FFFFFFu) | (static_cast<u32>(alpha[i]) << 24); }
                break;
            }
            case Format::BC3: {
                decode::color_block(block + 8, true, words);
                i32 alpha[16] = {};
                decode::channel_block(block, false, alpha);
                for(u32 i = 0; i < 16; ++i) { words[i] = (words[i] & 0x00FFFFFFu) | (static_cast<u32>(alpha[i]) << 24); }
                break;
            }
            case Format::BC4_UNORM:
            case Format::BC4_SNORM:
            case Format::BC5_UNORM:
            case Format::BC5_SNORM: {
                const bool is_signed = format == Format::BC4_SNORM || format == Format::BC5_SNORM;
                const bool two = format == Format::BC5_UNORM || format == Format::BC5_SNORM;
                i32 r[16] = {};
                i32 g[16] = {};
                decode::channel_block(block, is_signed, r);
                if(two) { decode::channel_block(block + 8, is_signed, g); }
                const u32 one = is_signed ? 127u : 255u;
                for(u32 i = 0; i < 16; ++i) { words[i] = (static_cast<u32>(r[i]) & 0xFFu) | ((static_cast<u32>(g[i]) & 0xFFu) << 8) | (one << 24); }
                break;
            }
            case Format::BC6H_UF16:
            case Format::BC6H_SF16: {
                u16 halves[48] = {};
                decode::bc6h_block(block, format == Format::BC6H_SF16, halves);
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
                return;
            }
            case Format::BC7: decode::bc7_block(block, words); break;
            }
            for(u32 y = 0; y < 4; ++y) { store_row(out + (y * pitch), words + (y * 4), 4); }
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
        decode_one(format, block, type, static_cast<u8*>(out16), 4 * static_cast<usize>(pixel_bytes(type)));
        return Status::Ok;
    }

    auto decode(Format format, span<const u8> blocks, const MutableImageView& out) noexcept -> Status {
        if(!valid_format(format)) { return Status::InvalidFormat; }
        if(static_cast<u32>(out.type) > static_cast<u32>(PixelType::RGBA32_FLOAT)) { return Status::UnsupportedPixelType; }
        const usize pitch = effective_pitch(out.width, out.row_pitch, out.type);
        if(out.pixels == nullptr || out.width == 0 || out.height == 0 || pitch == 0) { return Status::InvalidImage; }
        if(!decodes_to(format, out.type)) { return Status::UnsupportedPixelType; }
        if(blocks.size() < compressed_size(format, out.width, out.height)) { return Status::InputTooSmall; }

        const u32 block_bytes = format_info(format).block_bytes;
        const u32 px = pixel_bytes(out.type);
        const u32 columns = blocks_for(out.width);
        const u32 rows = blocks_for(out.height);
        const u8* block = blocks.data();
        alignas(16) u8 decoded[16 * 16] = {};  // 16 pixels of up to 16 bytes
        for(u32 by = 0; by < rows; ++by) {
            const u32 y0 = by * 4;
            const u32 h = out.height - y0 < 4 ? out.height - y0 : 4;
            u8* row = static_cast<u8*>(out.pixels) + (static_cast<usize>(y0) * pitch);
            for(u32 bx = 0; bx < columns; ++bx, block += block_bytes) {
                const u32 x0 = bx * 4;
                const u32 w = out.width - x0 < 4 ? out.width - x0 : 4;
                u8* dst = row + (static_cast<usize>(x0) * px);
                if(w == 4 && h == 4) {
                    decode_one(format, block, out.type, dst, pitch);  // a whole block: straight to the image
                    continue;
                }
                decode_one(format, block, out.type, decoded, 4 * static_cast<usize>(px));
                for(u32 y = 0; y < h; ++y) { std::memcpy(dst + (static_cast<usize>(y) * pitch), decoded + (y * 4 * px), static_cast<usize>(w) * px); }
            }
        }
        return Status::Ok;
    }
}
