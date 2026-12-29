#pragma once

// What the CUDA encoders share (bc1_cuda.cu, bc23_cuda.cu, bc4_cuda.cu, bc6h_cuda.cu, bc7_cuda.cu): the blocks of a surface,
// lists of blocks between the passes, and the checks and sizes of an encode. A surface is encoded in runs of up to run_blocks
// blocks, which bounds the working memory.

#include "context.hpp"

#include "../common.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#define SLOP_GPU __device__ __forceinline__

namespace slop::detail::gpu {
    // ---- Pixels and blocks ----

    // The blocks of one launch: a run of blocks of the surface, in raster order.
    struct Source {
        const u8* pixels;  // from the block row of the first block on
        std::size_t pitch;
        u32 width;
        u32 height;
        u32 columns;    // blocks per block row
        u32 first;      // the column of the first block
        u32 blocks;
        u32 alignment;    // of every pixel row: 16, 4 or 1 bytes
        u32 pixel_bytes;  // 4 (8 bits per channel), 8 (halves) or 16 (floats)
        u32 alpha_or;     // ORed into every pixel load_block reads: 0xFF000000 for AlphaMode::Opaque, else 0
    };

    // Block b of the run, edge-clamped, R in the low byte of each pixel (of 4 bytes).
    SLOP_GPU void load_block(const Source& s, u32 b, u32 (&out)[16]) {
        const u32 x = (s.first + b) % s.columns * 4;
        const u32 y = (s.first + b) / s.columns * 4;
#pragma unroll
        for(u32 i = 0; i < 4; ++i) {
            const u8* row = s.pixels + static_cast<std::size_t>(min(y + i, s.height - 1)) * s.pitch;
            if(s.alignment == 16 && s.width - x >= 4) {
                const uint4 v = *reinterpret_cast<const uint4*>(row + static_cast<std::size_t>(x) * 4);
                out[i * 4] = v.x;
                out[i * 4 + 1] = v.y;
                out[i * 4 + 2] = v.z;
                out[i * 4 + 3] = v.w;
                continue;
            }
#pragma unroll
            for(u32 c = 0; c < 4; ++c) {
                const u8* q = row + static_cast<std::size_t>(min(x + c, s.width - 1)) * 4;
                if(s.alignment >= 4) {
                    out[i * 4 + c] = *reinterpret_cast<const u32*>(q);
                } else {
                    out[i * 4 + c] = static_cast<u32>(q[0]) | (static_cast<u32>(q[1]) << 8) | (static_cast<u32>(q[2]) << 16) | (static_cast<u32>(q[3]) << 24);
                }
            }
        }
#pragma unroll
        for(u32 i = 0; i < 16; ++i) { out[i] |= s.alpha_or; }
    }

    // Block b of the run, edge-clamped, as raw halves (pixels of 8 or 16 bytes): R in the low and G in the high half of
    // rg[i], B in the low half of ba[i]. A float becomes the nearest half, ties to even (half.hpp's float_to_half, but perhaps
    // for the payload of a NaN).
    SLOP_GPU void load_block_half(const Source& s, u32 b, u32 (&rg)[16], u32 (&ba)[16]) {
        const u32 x = (s.first + b) % s.columns * 4;
        const u32 y = (s.first + b) / s.columns * 4;
        const bool full = s.pixel_bytes == 16;
        if(!full && s.alignment == 16 && s.width - x >= 4) {
#pragma unroll
            for(u32 i = 0; i < 4; ++i) {
                const u8* row = s.pixels + static_cast<std::size_t>(min(y + i, s.height - 1)) * s.pitch;
                const uint4* q = reinterpret_cast<const uint4*>(row + static_cast<std::size_t>(x) * 8);
                const uint4 v = q[0];
                const uint4 w = q[1];
                rg[i * 4] = v.x;
                ba[i * 4] = v.y;
                rg[i * 4 + 1] = v.z;
                ba[i * 4 + 1] = v.w;
                rg[i * 4 + 2] = w.x;
                ba[i * 4 + 2] = w.y;
                rg[i * 4 + 3] = w.z;
                ba[i * 4 + 3] = w.w;
            }
            return;
        }
        const auto word = [&s](const u8* q) -> u32 {
            if(s.alignment >= 4) { return *reinterpret_cast<const u32*>(q); }
            return static_cast<u32>(q[0]) | (static_cast<u32>(q[1]) << 8) | (static_cast<u32>(q[2]) << 16) | (static_cast<u32>(q[3]) << 24);
        };
        const auto to_half = [](u32 bits) -> u32 {
            unsigned short h;
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(__uint_as_float(bits)));
            return h;
        };
#pragma unroll
        for(u32 i = 0; i < 16; ++i) {
            const u8* row = s.pixels + static_cast<std::size_t>(min(y + i / 4, s.height - 1)) * s.pitch;
            const u8* q = row + static_cast<std::size_t>(min(x + i % 4, s.width - 1)) * s.pixel_bytes;
            const u32 first = word(q);
            const u32 second = word(q + 4);
            if(full) {
                rg[i] = to_half(first) | (to_half(second) << 16);
                ba[i] = to_half(word(q + 8));
            } else {
                rg[i] = first;
                ba[i] = second;
            }
        }
    }

    // 8-byte block n of the output.
    SLOP_GPU void store_block(u8* out, u32 n, uint2 words) {
        if((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0) {
            reinterpret_cast<uint2*>(out)[n] = words;
            return;
        }
        for(u32 k = 0; k < 4; ++k) {
            out[static_cast<std::size_t>(n) * 8 + k] = static_cast<u8>(words.x >> (8 * k));
            out[static_cast<std::size_t>(n) * 8 + 4 + k] = static_cast<u8>(words.y >> (8 * k));
        }
    }

    // 16-byte block n of the output.
    SLOP_GPU void store_block(u8* out, u32 n, uint4 words) {
        if((reinterpret_cast<std::uintptr_t>(out) & 15u) == 0) {
            reinterpret_cast<uint4*>(out)[n] = words;
            return;
        }
        u8* block = out + static_cast<std::size_t>(n) * 16;
        store_block(block, 0, make_uint2(words.x, words.y));
        store_block(block, 1, make_uint2(words.z, words.w));
    }

    // ---- Lists between the passes, their lengths on the device ----

    // Room in a list for the calling lanes that want it, with one atomic per warp.
    SLOP_GPU auto append(u32* count, bool wanted) -> u32 {
        const u32 active = __activemask();
        const u32 mask = __ballot_sync(active, wanted);
        const u32 lane = threadIdx.x & 31u;
        const auto first = static_cast<u32>(__ffs(static_cast<int>(active)) - 1);
        u32 base = 0;
        if(lane == first && mask != 0) { base = atomicAdd(count, __popc(mask)); }
        base = __shfl_sync(active, base, first);
        return base + __popc(mask & ((1u << lane) - 1u));
    }
    // Takes the next `items` entries of a list for the calling warp (all 32 lanes).
    SLOP_GPU auto take(u32* next, u32 items) -> u32 {
        u32 base = 0;
        if((threadIdx.x & 31u) == 0) { base = atomicAdd(next, items); }
        return __shfl_sync(0xFFFFFFFFu, base, 0);
    }

    // ---- An encode, on the host ----

    // The groups of thread_group threads for kernels with a block, or an entry of a list, per thread.
    inline constexpr u32 thread_group = 128;
    [[nodiscard]] inline auto thread_groups(std::size_t threads) -> dim3 { return dim3{static_cast<u32>((threads + thread_group - 1) / thread_group)}; }
    // For kernels whose warps take entries until a list is empty: as many warps as the processors have slots for. (How many run at
    // once depends on their registers and shared memory; the others find what is left.)
    [[nodiscard]] inline auto warp_slots(int processors) -> u32 { return static_cast<u32>(processors) * 48; }

    // Larger surfaces are encoded in runs of this many blocks (16 Mpix).
    inline constexpr u32 run_blocks = 1u << 20;

    // The blocks of a surface, and the longest run of them.
    [[nodiscard]] inline auto block_count(u32 width, u32 height) -> u64 { return static_cast<u64>(blocks_for(width)) * blocks_for(height); }
    [[nodiscard]] inline auto run_length(u64 blocks) -> std::size_t { return static_cast<std::size_t>(std::min<u64>(blocks, run_blocks)); }

    // The run of up to `run` blocks from block `first` of a surface on.
    [[nodiscard]] inline auto source_of(const ImageView& surface, u64 first, std::size_t run, bool force_opaque = false) -> Source {
        const u32 bytes = pixel_bytes(surface.type);
        const std::size_t pitch = surface.row_pitch != 0 ? surface.row_pitch : static_cast<std::size_t>(surface.width) * bytes;
        const std::uintptr_t alignment = reinterpret_cast<std::uintptr_t>(surface.pixels) | pitch;
        const u32 columns = blocks_for(surface.width);
        const auto row = static_cast<u32>(first / columns);
        return {.pixels = static_cast<const u8*>(surface.pixels) + static_cast<std::size_t>(row) * 4 * pitch,
            .pitch = pitch,
            .width = surface.width,
            .height = surface.height - row * 4,
            .columns = columns,
            .first = static_cast<u32>(first % columns),
            .blocks = static_cast<u32>(std::min<u64>(run, block_count(surface.width, surface.height) - first)),
            .alignment = (alignment & 15u) == 0 ? 16u : ((alignment & 3u) == 0 ? 4u : 1u),
            .pixel_bytes = bytes,
            .alpha_or = force_opaque ? 0xFF000000u : 0u};
    }

    // What slop::encode returns for these arguments, short of encoding, for a valid format.
    [[nodiscard]] inline auto check(Format format, const ImageView& surface, std::size_t out_bytes) -> Status {
        if(static_cast<u32>(surface.type) > static_cast<u32>(PixelType::RGBA32_FLOAT)) { return Status::UnsupportedPixelType; }
        const std::size_t row = static_cast<std::size_t>(surface.width) * pixel_bytes(surface.type);
        if(surface.pixels == nullptr || row == 0 || surface.height == 0 || (surface.row_pitch != 0 && surface.row_pitch < row)) { return Status::InvalidImage; }
        if(!accepts(format, surface.type)) { return Status::UnsupportedPixelType; }
        return out_bytes < compressed_size(format, surface.width, surface.height) ? Status::OutputTooSmall : Status::Ok;
    }

    // Working memory: arrays one after the other from `base`, or only their size where that is null.
    struct Arena {
        u8* base = nullptr;
        std::size_t bytes = 0;

        template<typename T>
        void place(T*& array, std::size_t count) {
            if(base != nullptr) { array = reinterpret_cast<T*>(base + bytes); }
            bytes += (count * sizeof(T) + 255) / 256 * 256;
        }
    };
}
