#pragma once

// The decoder behind slop::decode (src/decode.cpp): the scalar decoder, and the SIMD kernels (src/decode_kernel.hpp,
// compiled once per instruction set: SSE4.2, AVX2, AVX-512). The values are bcdec's (bcdec.h, BC4 / BC5 on its precise
// path) bit for bit, except BC3's alpha, which is rounded like BC4 (the D3D rule) where bcdec truncates.
// tests/decode_tests.cpp checks the scalar decoder against bcdec and every kernel against the scalar decoder.
//
// The scalar block decoders run on the baseline instruction set and share no inline function with the kernels (only
// the constant tables), as tests/check_kernel_objects.cmake requires.

#include "common.hpp"
#include "kernel_isa.hpp"

namespace slop::detail {
    namespace decode {
        // BC6H (16 bytes): 48 halves, pixel-major RGB. A reserved mode gives zeros.
        void bc6h_block(const u8* block, bool is_signed, u16 (&halves)[48]);

        // BC7 (16 bytes): 16 RGBA words, R in the low byte. A block without a mode bit (first byte 0) gives zeros.
        void bc7_block(const u8* block, u32 (&rgba)[16]);

        // The kernels: count whole blocks of one block row, block k to out + 16 k * pixel size, rows pitch apart. Only
        // for the formats kernel_decodes() names; type is the pixel type the format decodes to.
        void decode_blocks_sse42(Format format, PixelType type, const u8* blocks, u32 count, u8* out, usize pitch);
        void decode_blocks_avx2(Format format, PixelType type, const u8* blocks, u32 count, u8* out, usize pitch);
        void decode_blocks_avx512(Format format, PixelType type, const u8* blocks, u32 count, u8* out, usize pitch);
    }

    // The decoder a decode runs: the scalar one, or the kernel of an instruction set.
    struct DecodePath {
        bool scalar = true;
        Isa isa = Isa::Default;
    };

    // The path slop::decode takes: the widest kernel the CPU runs, or the scalar decoder without one (off x86-64, or an
    // x86-64 CPU without SSE4.2).
    [[nodiscard]] auto default_decode_path() -> DecodePath;

    // Whether the kernels decode format (the others run the scalar decoder whatever the path).
    [[nodiscard]] auto kernel_decodes(Format format) -> bool;

    // Whether this build has a decode kernel for isa and the CPU runs it.
    [[nodiscard]] auto decode_kernel_available(Isa isa) -> bool;

    // slop::decode on a given path (the same checks and Status), for the tests and slopbench.
    [[nodiscard]] auto decode_with(DecodePath path, Format format, span<const u8> blocks, const MutableImageView& out) -> Status;
}
