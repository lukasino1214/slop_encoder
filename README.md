# slop_coder

A BCn (BC1–BC7) texture encoder library in C++, plus `slopbench`, a benchmark harness that measures its speed and
quality against a few fast reference encoders. This is an experiment in how good an encoder an AI can build: the
library starts deliberately simple, and every later improvement is measured with the harness.

```
include/slop/bc.hpp   the whole public interface (C++20, no dependencies)
include/slop/bc1_cuda.hpp, bc23_cuda.hpp, bc45_cuda.hpp, bc6h_cuda.hpp, bc7_cuda.hpp   the optional encoders for NVIDIA GPUs, BC1 to BC7 (target slop::cuda)
src/                  the library (C++26 inside, no allocation, no threads; one private header-only dependency, xsimd)
bench/                slopbench: corpus scanning, timing, metrics, reports, reference-encoder adapters
tests/                library unit tests (doctest) and a C++20-only header check
corpus/manifest.json  where the test images come from
tools/                fetch_assets.py, make_synthetic.py, summarize.py, compare_results.py
cmake/                toolchains, dependencies, one file per reference encoder (cmake/references/)
```

## The interface

```cpp
#include <slop/bc.hpp>

std::vector<std::uint8_t> out(slop::compressed_size(slop::Format::BC7, width, height));
const slop::Surface surface{.pixels = rgba8, .width = width, .height = height};  // row_pitch 0 = packed
const slop::Status status = slop::encode(slop::Format::BC7, surface, out, {.tier = slop::Tier::Production});
```

- Formats: BC1, BC2, BC3, BC4 and BC5 (UNORM and SNORM), BC6H (UF16 and SF16) and BC7.
- Pixel types: RGBA8 UNORM, RGBA8 SNORM, RGBA16 float and RGBA32 float. `accepts(format, type)` gives which ones each
  format takes.
- Sizes: any width and height of at least 1. Partial edge blocks repeat the last column and row.
- `EncodeOptions`:
  - `tier` picks speed against quality: `Realtime` (maximum speed), `Fast`, `Balanced` (the default), `High`,
    `Production` (maximum quality). `tier_name()` gives each one's name.
  - `metric` is uniform or perceptual.
  - `channel_weights` multiply the squared error per channel.
  - BC1 punch-through: `bc1_alpha_threshold`, and `bc1_allow_three_color`.
  - BC7: `bc7_mode_mask`.
- Every function is `noexcept`. Errors come back as a `Status`, which `status_text()` turns into words.
- On x86-64, BC1 to BC5 need a CPU with SSE4.2: Intel Core i or AMD Bulldozer and newer, and every x86-64 CPU made
  since about 2013 (Windows 11 24H2 needs it too). On an older one they return `Status::UnsupportedCpu`; BC6H and BC7
  still work, on their scalar encoders, with the same bytes.
- The library never starts threads. For several threads, call `encode_rows()` on bands of block rows. Its output is
  byte-identical to the same part of `encode()`.
- The library allocates nothing. An encode uses up to about 310 KB of stack: BC7 with the AVX-512 kernels (about
  270 KB with AVX2), BC6H up to about 131 KB (about 88 KB with AVX2), BC1–BC3 up to about 90 KB, the other formats
  less.
- The same input, options and build always give the same bytes. Every format also gives the same bytes on every
  instruction set the library picks at run time (see below), so the output does not depend on the CPU.

## What the encoders do now (version 0.7.0)

Every format uses all five tiers (BC2's alpha is rounded to 4 bits at each). Each tier runs the stages of the one below
it, then its own, and keeps a candidate only when it lowers the exact decoded error, so no block gets worse from one
tier to the next:

| Tier | BC1 (and the colour of BC2/BC3) |
|---|---|
| Realtime | solid blocks from exact single-colour tables; otherwise indices from the principal axis, two least-squares passes |
| Fast | least squares with an exact per-channel search of the quantized endpoints, iterated |
| Balanced | 3-colour mode (opaque BC1), the mean for near-flat blocks, a cluster fit near the current clusters |
| High | cluster fit over every ordered split of the block's colours, with quantized endpoints |
| Production | iterated cluster fit (several splits refined, re-sorted), then a hill climb on the endpoints |

| Tier | BC4, both channels of BC5, and the alpha of BC3 |
|---|---|
| Realtime | the bounding box in the 8-value mode, and the box pulled in by a 24th of the range at both ends; for blocks with a 0 or max value, also the 6-value mode on the range of the other values (its palette has 0 and max exactly) |
| Fast | one least-squares pass from the best pair of each mode |
| Balanced | every endpoint pair in a region around the value range in the 8-value mode; for blocks with a 0 or max value, the same in the 6-value mode, also around the range left when the smallest or largest other value goes to the fixed 0 / max entry (for the other blocks, only the 6-value pair of the range); least squares |
| High | larger regions, a 6-value region for every block; least squares, then a hill climb of ±1 steps |
| Production | larger regions again; least squares and the hill climb |

- The errors are exact: the decoder's palette (the D3D rounding bcdec's precise path uses), integers only. Pairs with
  the same span share one table of each pixel's error by its distance from the base endpoint (all spans: about
  560 KB, built once), so a search costs a few operations per pair.
- SNORM is the UNORM search on `v + 127` (the D3D weights of each pair sum to 65536, so the palette shifts with the
  endpoints), and never writes −128.
- On the real masks and normal maps, Production comes within 0.002 dB of the best any endpoint pair gives, High within
  0.01 dB and Balanced within 0.05 dB. BC5 codes X and Y separately.
- BC3 alpha uses the D3D rounding too, while slopbench decodes BC3 alpha with bcdec's truncating BC3 path, so its alpha
  scores can be up to one level off.

| Tier | BC6H (UF16 and SF16) |
|---|---|
| Realtime | a flat block exactly (mode 14); otherwise one region: the principal axis in the most precise mode whose deltas reach its ends, then least squares |
| Fast | two regions, unless one region is near exact: the 32 shapes ranked by how well two lines fit them, the best one in the most precise mode that reaches its ends, then least squares |
| Balanced | every one-region mode; the best 4 shapes; the best of them also on lines widened by an index step at either or both ends (cvtt's tweaks), each refined by least squares |
| High | a hill climb of the endpoint fields (one or both ends of a channel by one step) on the best one-region candidate and the 2 best shapes |
| Production | 12 shapes (6 in all ten two-region modes), one- and two-step tweaks for one region and the 3 best shapes, least squares on the 4 best, the hill climb again |

- All 14 modes. The error is exact, in the half-float bits as integers (for SF16 the sign-magnitude value as a signed
  integer): the domain the decoder interpolates in, so an image scaled by a power of two encodes the same. Every
  candidate goes through one judge that decodes it as bcdec / D3D do (unquantize, interpolation, ×31/64 or ×31/32),
  puts each pixel on its nearest entry and fixes the anchors. The channel weights apply; nothing is tuned to mPSNR.
- The weighted squares are summed in f32 in a fixed order without fused multiply-adds, so the bytes do not depend on
  the instruction set (see How BC6H runs, below).
- Flat blocks are lossless at every tier (mode 14 reaches every half). `slop_bc6h_tests` checks the writer and the
  decoder model against bcdec in every mode, and that the error the encoder judged each block by is bcdec's.

On the 9 HDR images (`slopbench run -j 0`: one pinned thread per physical core, Ryzen 9 7950X), with texbench's results
for the encoders slopbench does not build. slop's speed before the kernels (0.5.0, the same bytes) is in brackets:

| Encoder | Mpix/s | mPSNR | log-RMSE | block p1 | HDR-FLIP |
|---|---|---|---|---|---|
| slop Realtime | 88.3 (30.5) | 48.31 | 0.0108 | 38.39 | 0.0206 |
| slop Fast | 36.7 (13.1) | 50.18 | 0.0078 | 40.24 | 0.0171 |
| slop Balanced | 11.1 (3.27) | 50.49 | 0.0075 | 40.67 | 0.0162 |
| slop High | 3.05 (1.69) | 50.60 | 0.0074 | 40.79 | 0.0155 |
| slop Production | 1.28 (0.55) | 50.71 | 0.0073 | 40.93 | 0.0153 |
| ispc_tc veryfast | 123 | 48.18 | 0.0110 | 38.21 | 0.0213 |
| ispc_tc basic | 6.21 | 50.12 | 0.0078 | 40.25 | 0.0176 |
| ispc_tc veryslow (texbench) | 0.59 | 50.23 | 0.0077 | | |
| zap default (texbench) | 9.96 | 48.01 | 0.0109 | | |
| cvtt fast (texbench) | 0.13 | 50.69 | 0.0073 | | |
| cvtt default (texbench) | 0.07 | 49.66 | 0.0070 | | |

- Every slop tier is on the merged speed/mPSNR front; ispc_tc veryfast is the only other encoder on it. Production
  scores above cvtt fast, the best of texbench's survey, at about 10× its speed. Alone on a pinned core (`--core 30`),
  Realtime runs at 119 Mpix/s.
- On each `synthetic_hdr` image, Realtime beats ispc_tc veryfast and Balanced and up beat ispc_tc basic; every tier
  codes `hdr_steps` losslessly. The category means there are not comparable: `summarize.py` leaves lossless images
  (inf) out of the mean.

| Tier | BC7 |
|---|---|
| Realtime | a solid block exactly (mode 5); mode 6 on the block's principal axis; for opaque blocks, mode 4 with the channel straying furthest from that axis rotated out and mode 1 on its best of 16 partitions, each only while the error is high enough; for blocks with alpha, modes 5 and 7; least squares on the best |
| Fast | unless the error is already small: for opaque blocks, modes 1 and 3 on their best of 32 partitions, mode 0 when the error is high, mode 5 with the stray channel rotated out; for blocks with alpha, modes 6, 7 and 4; least squares with every p-bit choice on the best |
| Balanced | the two best partitions of modes 1 and 3 (blocks with alpha: mode 7 and every rotation of modes 4 and 5), mode 6 with every p-bit choice, least squares on the two best modes, then a hill climb of the best candidate's endpoint fields (one step of one end of a channel, or a p-bit flip) |
| High | more partitions of every partitioned mode, every rotation and index selection; the hill climb on the three best candidates of different modes |
| Production | still more partitions, each with every p-bit choice; least squares on more modes; the hill climb with paired moves on the four best |

- All 8 modes; `bc7_mode_mask` picks which may be used (0: all). Every candidate goes through one judge that decodes it
  as bcdec / D3D do (endpoint expansion with p-bits, 6-bit interpolation weights, rotation), puts each pixel on its
  nearest palette entry and fixes the anchors. The weighted squares are summed in f32 in a fixed order without fused
  multiply-adds, so the bytes do not depend on the instruction set.
- Partitions are ranked by an estimate of their error: the scatter left off each subset's principal axis plus the error
  of snapping each pixel to the mode's index levels over its subset's range. Only the best are fitted, and none whose
  estimate is over the best error so far (from Balanced up, 1.5× it).
- A solid block is lossless at every tier (mode 5 reaches every RGBA colour exactly). A subset of one colour is packed
  from single-colour tables built at compile time (bc7e's idea).
- `channel_weights[3] = 0` is for textures whose alpha is unused: alpha leaves the error, so the alpha of opaque blocks
  may decode to 254 while the p-bits serve the colour. slopbench sets it for BC7 when a source has no alpha (its alpha
  is not measured then), as ispc_tc gets its opaque profile.
- It runs on SIMD kernels, one block per lane, with the bytes of 0.6.0's scalar encoder (see "How BC7 runs" below).
  `slop_bc7_tests` checks the writer and the decoder model against bcdec in every mode, that the error the encoder
  judged each block by is bcdec's, the single-colour tables, the mode mask, and every kernel's bytes against 0.6.0's.

On the 18 albedo images (`slopbench run -j 0`: one pinned thread per physical core, Ryzen 9 7950X), with texbench's
results for the encoders slopbench does not build:

| Encoder | Mpix/s | PSNR | block p1 | FLIP |
|---|---|---|---|---|
| slop Realtime | 71.3 | 48.93 | 41.61 | 0.0146 |
| slop Fast | 26.4 | 49.48 | 42.23 | 0.0140 |
| slop Balanced | 9.51 | 49.90 | 42.43 | 0.0128 |
| slop High | 3.38 | 50.08 | 42.64 | 0.0126 |
| slop Production | 1.61 | 50.15 | 42.70 | 0.0125 |
| bc7e ultrafast | 93.2 | 47.67 | 39.00 | 0.0161 |
| basisu bc7f partial | 51.5 | 47.97 | 40.38 | 0.0164 |
| bc7e veryfast | 11.3 | 49.38 | 42.03 | 0.0141 |
| ispc_tc fast | 4.67 | 49.33 | 41.96 | 0.0138 |
| bc7e basic | 2.96 | 49.81 | 42.35 | 0.0132 |
| bc7e slow (texbench) | 4.00 | 49.77 | | |
| cvtt best (texbench) | 0.04 | 50.00 | | |
| nvtt3 production (texbench) | 0.004 | 50.01 | | |

The other categories, PSNR (dB) at Mpix/s:

| Encoder | photo | albedo_alpha | normal | orm |
|---|---|---|---|---|
| slop Realtime | 44.90 at 58.2 | 47.12 at 74.6 | 41.67 at 60.3 | 46.04 at 58.5 |
| slop Fast | 45.53 at 20.2 | 47.99 at 27.7 | 42.46 at 23.6 | 46.64 at 24.1 |
| slop Balanced | 45.75 at 8.12 | 48.42 at 8.36 | 42.85 at 9.52 | 47.19 at 9.53 |
| slop High | 45.89 at 2.89 | 48.51 at 3.54 | 43.16 at 3.45 | 47.57 at 3.47 |
| slop Production | 45.94 at 1.40 | 48.57 at 1.60 | 43.21 at 1.77 | 47.62 at 1.77 |
| basisu bc7f partial | 44.19 at 37.1 | 46.29 at 70.0 | 41.35 at 30.7 | 45.53 at 28.1 |
| bc7e veryfast | 45.35 at 10.9 | 47.55 at 7.70 | 40.68 at 11.1 | 44.89 at 11.3 |
| bc7e basic | 45.63 at 2.86 | 48.01 at 2.79 | 42.46 at 2.91 | 47.17 at 2.98 |
| cvtt best (texbench) | 46.04 at 0.04 | 48.51 at 0.06 | 43.02 at 0.04 | 47.52 at 0.04 |
| nvtt3 production (texbench) | 45.95 | 48.41 | 43.33 | 47.75 |

- Every slop tier is on the merged speed/PSNR front in all five categories. 0.7.0's kernels give 0.6.0's bytes, so
  only the speeds changed: Realtime is 1.9× as fast, the other tiers 1.5–1.6× (medians over the images).
- Realtime scores above basisu bc7f partial in all five categories, and runs faster in four; on albedo_alpha it is 3%
  slower (0.83 dB above).
- Fast scores above bc7e veryfast everywhere, at 1.4–2.8× its speed (normal: 1.8 dB above).
- Balanced is faster than bc7e slow and basic and scores above them everywhere.
- Production scores above cvtt best everywhere but photo (0.10 dB below), at 23–38× its speed; nvtt3 production
  stays ahead on normal and orm.
- The 0.5.0 encoder (mode 6 only) scored 46.33 dB at 8.2 Mpix/s on albedo.
- Alpha of albedo_alpha: Fast 51.4 dB, Balanced 53.0 dB, against bc7e veryfast 48.9 dB and basic 49.4 dB.
- Perceptual (Rec. 709 weights on RGB): on PSNR-Y, Realtime matches or beats bc7e veryfast's perceptual mode at 3×
  its speed or more. bc7e slow's perceptual mode, which measures in YCbCr, stays 0.05 dB ahead of Balanced on albedo;
  Balanced runs at 1.2× its speed.
- `synthetic`: on the 11 images every encoder codes with a loss, Fast and up are ahead of bc7e at their speeds;
  Realtime trails bc7f partial there, almost all of it on `lines_1px` (35.5 against 43.7 dB). The category means are
  not comparable: `summarize.py` leaves lossless images out, and Balanced and up (and bc7e basic) code 7 of the 18
  losslessly, Realtime and Fast 5.

How BC1–BC3 colour runs:
- On SIMD vectors (xsimd), one block per lane: 16 blocks per vector with AVX-512, 8 with AVX2, 4 with SSE4.2 or NEON.
  On x86-64 the library has a kernel for each of these, plus AVX-512 with VNNI, and picks the widest one the CPU and
  OS support, at run time. There is no SSE2 kernel: SSE2 lacks the 32-bit multiplies, blends, integer min/max and
  floor the kernel uses everywhere.
- With integer channel weights of at most 16 in all (the uniform metric is 1, 1, 1), index selection computes the
  error with 16-bit integer multiply-adds: `pmaddwd`, `vpdpwssd` with VNNI, `smull` pairs on NEON. Every value is an
  integer below 2^24, so the result equals the float error exactly. The other weights use the float path.
- With cl.exe, AVX2 is built only with `SLOP_NATIVE`, and AVX-512 (with or without VNNI) and AVX-VNNI never. A kernel
  compiled for a newer CPU than the rest of the library is safe only if the standard library functions its file emits
  are not (the linker keeps one copy of each for the whole program). Clang can compile those for the baseline
  (src/bc1_kernel.hpp); cl.exe cannot. The SSE4.2 kernel needs no flags with cl.exe. The test `slop_kernel_objects`
  checks the kernel objects.
- Balanced and above run as passes over runs of 256 blocks. Each stage packs just the blocks that need it into full
  vectors.
- Every kernel gives the bytes of a block-at-a-time encoder: no fused multiply-add, exact division, and no
  arithmetic across lanes. The output is that of 0.2.0's scalar encoder built without floating-point contraction.
  0.2.0 builds let the compiler fuse multiply-adds, which changes a few blocks.

Speed of the BC1 kernels, in Mpix/s, with 0.3.0 in brackets (the same bytes):
- Measured with `slopbench kernels` on the BC1 blocks of `assets_quick` (15.3 Mpix).
- One thread on a Ryzen 9 7950X (Zen 4), best of two runs. The uniform metric is the default.

| Tier | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|
| Realtime | 202 (157) | 387 (259) | 424 (304) | 425 |
| Fast | 115 (86) | 217 (149) | 255 (185) | 260 |
| Balanced | 21.6 (18.4) | 36.7 (30.3) | 49.5 (39.8) | 50.1 |
| High | 5.34 (5.12) | 8.46 (7.76) | 13.9 (12.7) | 14.1 |
| Production | 2.28 (2.15) | 3.35 (3.11) | 5.61 (4.94) | 5.71 |
| Realtime, perceptual | 168 (154) | 325 (258) | 364 (308) | 359 |
| Production, perceptual | 2.12 (2.09) | 3.33 (3.00) | 5.63 (5.02) | 5.61 |

The perceptual metric keeps the float error, so it gains less.

BC1 on NVIDIA GPUs (`slop::cuda`, optional; see `SLOP_CUDA` under Building):

```cpp
#include <slop/bc1_cuda.hpp>

slop::gpu::Bc1Encoder encoder;                                      // owns its working memory; reuse it
encoder.encode(surface, out, {.tier = slop::Tier::High});           // host to host: upload, encode, read back
encoder.encode_device(gpu_surface, gpu_out, {.tier = slop::Tier::High}, stream);  // in GPU memory, asynchronous
```

- It gives the bytes of `slop::encode(Format::BC1, ...)` at every tier, with every option, size and pitch (channel
  weights up to 1e30). So the quality is that of the CPU tiers, and a texture can be encoded on either.
- The header needs no CUDA headers. Errors are a `Status` here too: a failed CUDA call is `Status::GpuError`, and
  `last_error_text()` says which. `reserve()` allocates ahead. The working memory is at most 151 MB (Production, from
  16 Mpix on); Realtime and Fast need none.

How it runs:
- One block per thread, with the CPU kernel's stages in the same order (`src/cuda/`). The compiler may not fuse
  multiply-adds, and division, square root and denormals are IEEE, so the floats round as on the CPU.
- Realtime and Fast are one kernel. The slower tiers are a kernel per stage, each over a list of just the blocks that
  need it. The lengths of the lists stay on the GPU, so no stage waits for the host.
- The cluster fit has up to 969 splits per block to score, which is where the time goes. The least squares endpoints
  before quantization give each split a lower bound on its error, in a few operations. Only the splits whose bound is
  below the best error so far are scored exactly: 25 to 440 per scan, depending on the image. The best split stays the
  same, as the bound has a margin for rounding.
- The number of splits left differs from block to block, which would leave most lanes of a warp idle. So a warp takes 32
  blocks, tests their bounds in step, and puts the splits that pass in a pool in shared memory. Every lane then scores
  from the pool, whichever block a split is of.

On the 74 BC1 images (photo, albedo, normal, orm; 323 Mpix), uniform metric, on a GeForce RTX 4080 SUPER, with texbench's
results for NVTT 3 and Compressonator:

| Encoder | GPU Mpix/s | host to host | PSNR | PSNR-Y | SSIM |
|---|---|---|---|---|---|
| slop_cuda Realtime | 81,345 | 3,921 | 36.93 | 38.66 | 0.9621 |
| slop_cuda Fast | 47,554 | 3,833 | 37.13 | 38.81 | 0.9625 |
| slop_cuda Balanced | 8,731 | 2,844 | 37.39 | 38.99 | 0.9629 |
| slop_cuda High | 2,559 | 1,589 | 37.52 | 39.06 | 0.9632 |
| slop_cuda Production | 792 | 666 | 37.53 | 39.06 | 0.9633 |
| nvtt3 fastest | 3,150 | 907 | 36.77 | 38.45 | 0.9593 |
| nvtt3 normal | 444 | 330 | 37.43 | 38.97 | 0.9629 |
| nvtt3 production | 356 | 279 | 37.44 | 38.96 | 0.9628 |
| cmp_ocl q0.1 | 111,793 (kernels only) | 982 | 33.09 | 34.86 | 0.9289 |
| cmp_ocl q1.0 | 2,682 (kernels only) | 718 | 36.47 | 38.00 | 0.9588 |

- Every slop tier is on the speed/PSNR front, with cmp_ocl q0.1, which is faster than Realtime but 3.8 dB below it.
  Realtime beats NVTT's fastest by 0.16 dB at 26× its speed, and High its production by 0.08 dB at 7×. Balanced is
  0.05 dB below NVTT's normal, at 20× its speed.
- By category it is closer in places: on albedo, Realtime is 0.07 dB below NVTT's fastest; on photos they are equal.
- The rivals' numbers are from texbench's run of 24 December 2026, not the same session: the same GPU, driver
  (621.40), images and timing method. The GPU was idle at the start of that run, and 5% busy at the start of this one.
- cmp_ocl's GPU times are its kernels' own timestamps. The others include the launch and the wait for the GPU,
  which weigh on small images: on the 0.4 Mpix photos Realtime runs at 28,957 Mpix/s, not 81,345.
- From host to host the PCIe copies limit Realtime and Fast.
- With the perceptual metric (42 images) High runs at 2,467 Mpix/s with a PSNR-Y of 40.01 dB, NVTT's normal at 435 with
  39.71.

BC2 and BC3 on NVIDIA GPUs (`slop::cuda`, like the BC1 encoder above):

```cpp
#include <slop/bc23_cuda.hpp>

slop::gpu::Bc23Encoder encoder;
encoder.encode(slop::Format::BC3, surface, out, {.tier = slop::Tier::High});                       // host to host
encoder.encode_device(slop::Format::BC2, gpu_surface, gpu_out, {.tier = slop::Tier::High}, stream);  // in GPU memory
```

- It gives the bytes of `slop::encode` for BC2 and BC3 at every tier, metric, size and pitch. `Status`,
  `last_error_text()` and `reserve()` are as for BC1. The working memory is at most 143 MB (Production, from 16 Mpix
  on); Realtime and Fast need none.

How it runs:
- A block is 8 bytes of alpha and 8 bytes of colour, coded each by itself. The colour takes the passes of the GPU BC1
  encoder, compiled for blocks that always have four colours. BC3's alpha takes those of BC4 (below), on the fourth
  channel. BC2's alpha is a rounding to 4 bits, done in the first kernel.
- That first kernel is shared: it loads the pixels once and codes both halves. At Realtime and Fast it is the only one
  and stores whole blocks. A kernel for each half, which loads the pixels twice, was up to 23% slower at Realtime and
  gained nothing at Fast and Balanced.
- For the slower tiers it stores the halves that are finished and lists the others, each half on its own list: opaque
  alpha needs no search, whatever the colours are. The passes for the alphas run next, then those for the colours. So
  both can have their lists in the same memory.

On the 9 images with alpha (66 Mpix), uniform metric, on a GeForce RTX 4080 SUPER, with texbench's results for the other
encoders. PSNR and SSIM are those of the colours:

| BC3 | GPU Mpix/s | host to host | PSNR | PSNR-Y | SSIM | PSNR of alpha |
|---|---|---|---|---|---|---|
| slop_cuda Realtime | 75,429 | 3,597 | 40.09 | 42.35 | 0.9879 | 51.26 |
| slop_cuda Fast | 43,398 | 3,473 | 40.33 | 42.50 | 0.9879 | 52.30 |
| slop_cuda Balanced | 9,356 | 2,665 | 40.94 | 42.81 | 0.9883 | 53.76 |
| slop_cuda High | 2,902 | 1,640 | 41.15 | 42.88 | 0.9884 | 53.80 |
| slop_cuda Production | 1,119 | 863 | 41.18 | 42.89 | 0.9884 | 53.81 |
| nvtt3 fastest | 3,277 | 907 | 40.32 | 42.28 | 0.9869 | 52.54 |
| nvtt3 normal | 485 | 351 | 41.00 | 42.71 | 0.9880 | 52.54 |
| nvtt3 production | 394 | 301 | 41.07 | 42.76 | 0.9881 | 52.54 |
| cmp_ocl q0.1 | 103,559 (kernels only) | 999 | 36.76 | 38.37 | 0.9708 | 50.20 |
| cmp_ocl q1.0 | 2,215 (kernels only) | 692 | 39.41 | 41.17 | 0.9844 | 51.43 |

| BC2 | GPU Mpix/s | host to host | PSNR | PSNR-Y | SSIM | PSNR of alpha |
|---|---|---|---|---|---|---|
| slop_cuda Realtime | 87,998 | 3,604 | 40.09 | 42.35 | 0.9879 | 46.04 |
| slop_cuda Fast | 53,073 | 3,468 | 40.33 | 42.50 | 0.9879 | 46.04 |
| slop_cuda Balanced | 12,771 | 2,858 | 40.94 | 42.81 | 0.9883 | 46.04 |
| slop_cuda High | 3,436 | 1,791 | 41.15 | 42.88 | 0.9884 | 46.04 |
| slop_cuda Production | 1,230 | 922 | 41.18 | 42.89 | 0.9884 | 46.04 |

- The alpha's PSNR is over 6 of the 9 images. On the other three slop and NVTT have no error in BC3.
- Every slop tier of BC3 is on the speed/PSNR front, with cmp_ocl q0.1, which is faster than Realtime but 3.3 dB below it.
- High and Production beat every level of NVTT on each of the 9 images, in colours and in alpha. High runs at 7× the
  speed of NVTT's production, Production at 2.8×.
- Balanced is 0.06 dB below NVTT's normal in the colours, which are better on 1 of 9 images only. It runs at 19× its
  speed, and its alpha is never worse.
- Fast is level with NVTT's fastest (colours better on 5 of 9 images, alpha 0.24 dB lower on average) at 13× its speed.
  Realtime wins on speed only: it is 0.23 dB below in the colours and 1.3 dB in alpha.
- With the perceptual metric High runs at 3,043 Mpix/s with a PSNR-Y of 43.85 dB, NVTT's normal at 485 with 43.40.
- BC2 has no rival here: texbench does not run it. On these images its 4 bits of alpha lose more than BC3's at any tier.
- 9 images are few, and these averages can move with others. As for BC1, the rivals' numbers are from texbench's run of
  24 December 2026 (same GPU, driver, images and timing method), cmp_ocl's GPU times are its kernels' own timestamps, and
  small images take longer per pixel: the 1024×1024 ones run at 38,551 Mpix/s at Realtime and 670 at Production.

How BC4, BC5 and BC3 alpha run:
- The same way as BC1–BC3: a kernel for each instruction set (SSE4.2, AVX2, AVX-512 and AVX-512 VNNI on x86-64, and
  AVX-VNNI; the compiler's default elsewhere), picked at run time. Every kernel gives the bytes of 0.4.0's scalar
  encoder.
- Realtime, Fast and the final indices run one block per 32-bit lane. `pshufb` takes each block's channel bytes
  straight from its pixels (`vld4q_u8` on NEON). For the palette a lane holds two pixels, pixel i and pixel i + 8 in
  its 16-bit halves, so a palette entry is one 16-bit multiply-add. For the error it holds four, as bytes: |x − p| is
  two saturating subtracts, and the squares are `pmaddubsw` and `pmaddwd` (`vpdpbusd` with VNNI, `umull` on NEON).
  That is exact while every distance is below 128, as nearly always; otherwise the 16-bit error runs.
- BC5 runs both channels in one pass and stores each block's 16 bytes together.
- The region search of Balanced and above runs one block at a time. The base endpoints of a row of pairs with the
  same span fill vector lanes, and each pixel adds its error from the span table, read at an offset. The table comes
  twice, in 16-bit entries and in 8-bit entries capped at 255 (about 830 KB in all, filled on first use). While a
  mode's best error is above 255 a row runs on 16-bit lanes, 16 to a vector. From then on it runs on bytes, 16 to a
  128-bit vector: saturating byte sums are exact below a best of at most 255.
- A region queues its rows' chunks, sums four of them in each pass over the pixels, and judges them in order. It skips
  the rows whose span leaves the pixels at the range's ends too far from both endpoints to beat the best pair (an
  exact bound).
- Balanced's least squares then run one block per lane, on just the blocks that still have an error. High and
  Production run every stage one block at a time instead, since their stages read nearby rows of the span table,
  which then stay in the cache. The least-squares and hill-climb candidates of a block are evaluated together, one per
  lane, and judged in order.
- The AVX-512 kernels run the AVX2 kernel's per-block search: its rows and candidate sets are short, and on Zen 4 a
  512-bit vector that is half used costs as much as a full one. In the native build the AVX2 kernel gets AVX-512VL's
  instructions anyway. Without `SLOP_NATIVE` it does not, and Balanced and up run 2–5% slower there.
- A block whose error reaches 0 skips the later stages.
- The AVX-VNNI kernel (Intel's cores from Alder Lake on, which lack AVX-512) is AVX2 with the VEX `vpdpwssd` and
  `vpdpbusd`, and runs its own search. The Ryzen below has no AVX-VNNI, so that kernel is not measured. It is tested
  there with both instructions replaced by exact AVX2 sequences.
- BC2's explicit alpha runs in the same kernels: (a + 8) / 17 as `pmulhuw` by 3856 (the same quotient for every
  byte), and the nibble pairs by `pmaddubsw`.

Speed of the channel kernels, in Mpix/s (for BC5, both channels of a pixel), with 0.7.0 in brackets (the same bytes):
- Measured with `slopbench kernels --modes bc4,bc5,bc3a` on `assets_quick`: 8.4 Mpix of BC4 blocks and 1.1 Mpix of
  BC5 blocks.
- One thread on the same Ryzen 9 7950X, best of two runs.

| BC4 | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|
| Realtime | 1270 (1143) | 2073 (1896) | 2273 (1971) | 2309 (1967) |
| Fast | 537 (496) | 893 (816) | 973 (887) | 994 (862) |
| Balanced | 129 (92.5) | 165 (128) | 169 (131) | 171 (129) |
| High | 53.0 (36.5) | 57.5 (44.9) | 57.7 (45.2) | 57.9 (45.0) |
| Production | 30.2 (19.8) | 32.2 (24.0) | 32.1 (23.8) | 32.2 (23.7) |

| BC5 | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|
| Realtime | 648 (558) | 1158 (959) | 1278 (1019) | 1281 (1027) |
| Fast | 244 (225) | 427 (386) | 470 (408) | 481 (399) |
| Balanced | 44.1 (31.8) | 56.3 (43.6) | 59.1 (45.7) | 59.2 (45.2) |
| High | 16.7 (11.7) | 18.3 (14.6) | 18.4 (14.6) | 18.4 (14.6) |
| Production | 8.94 (6.21) | 9.66 (7.57) | 9.71 (7.54) | 9.70 (7.57) |

BC3's alpha runs at about BC4's speed. Through `slop::encode` (`slopbench run` on `assets_quick`, one run each), in
Mpix/s with 0.7.0 in brackets. Every quality column is the same:

| Tier | BC4 | BC5 | BC3 | BC2 |
|---|---|---|---|---|
| Realtime | 2057 (1687) | 1213 (952) | 319 (311) | 362 (321) |
| Fast | 881 (772) | 472 (408) | 202 (199) | 254 (231) |
| Balanced | 168 (131) | 57.9 (45.4) | 49.7 (46.0) | 75.6 (74.4) |
| High | 56.7 (44.9) | 17.9 (14.6) | 22.3 (20.3) | 41.5 (41.6) |
| Production | 31.1 (23.7) | 9.30 (7.30) | 11.6 (10.6) | 22.5 (23.0) |

BC2's and BC3's colour runs on the BC1 kernel, which is unchanged, so they gain only where their alpha took much of
the time.

BC4 and BC5 on NVIDIA GPUs (`slop::cuda`, like the BC1 encoder above):

```cpp
#include <slop/bc45_cuda.hpp>

slop::gpu::Bc45Encoder encoder;
encoder.encode(slop::Format::BC5_UNORM, surface, out, {.tier = slop::Tier::Fast});           // host to host
encoder.encode_device(slop::Format::BC4_UNORM, gpu_surface, gpu_out, {.tier = slop::Tier::Fast}, stream);  // in GPU memory
```

- It gives the bytes of `slop::encode` for BC4 and BC5, UNORM and SNORM, at every tier, size and pitch. `Status`,
  `last_error_text()` and `reserve()` are as for BC1. The working memory is at most 117 MB for BC5 and half of that for
  BC4 (Production, from 16 Mpix on); Realtime and Fast need none.

How it runs:
- BC5 is two channels coded each by itself, so everything after loading the pixels works on channels of blocks.
- Realtime and Fast are one kernel, one block per thread. A value's nearest palette entry comes from its position
  between the endpoints, rounded, not from a comparison with all entries. It is float arithmetic on small integers:
  exact, except for the reciprocal, whose error the rounding absorbs. The build checks that for every span.
- For the slower tiers the first kernel stores the channels that have no error left and lists the others for the region
  search. On the normal maps more than a third drop out there: values that span at most 7 are always exact.
- The CPU's search reads each pair's error from a table. On the GPU it is faster to try few pairs and to compute their
  errors directly. A region is cut into cells of 8×8 neighbouring pairs. A lower bound for the errors of a whole cell
  costs as much as the error of one pair, and a cell whose bound is not below the best error so far is out. The others
  are split into 4×4, 2×2 and then single pairs. Before that, the region loses the ends where the values outside alone
  cost too much. The best pair stays the same, as a bound is never above the least error in its cell. (An exhaustive
  check of every span, value and cell size, with the reciprocal off by up to two units in the last place, found no
  exception.)
- As for BC1, a warp takes 32 regions and its lanes share the cells of all of them, in a pool in shared memory.
- High and Production skip the cells that the stage before has searched.
- The 6-value mode's search depends on what the previous region found when 0 or max values matter. A warp then
  searches one block at a time. That is rare: of the blocks with an error, 0.1% have such values on the normal maps and
  0.3% on the masks.

On the 20 normal maps (147 Mpix) for BC5 and the 13 masks (55 Mpix) for BC4, on a GeForce RTX 4080 SUPER, with
texbench's results for the other encoders:

| BC5 | GPU Mpix/s | host to host | PSNR | SSIM | angle error |
|---|---|---|---|---|---|
| slop_cuda Realtime | 134,504 | 3,507 | 46.14 | 0.9961 | 0.86° |
| slop_cuda Fast | 99,345 | 3,526 | 46.85 | 0.9966 | 0.79° |
| slop_cuda Balanced | 9,436 | 2,606 | 47.41 | 0.9970 | 0.74° |
| slop_cuda High | 3,368 | 1,739 | 47.42 | 0.9970 | 0.74° |
| slop_cuda Production | 1,907 | 1,231 | 47.43 | 0.9970 | 0.74° |
| anbc r2 | 18,447 | 202 | 46.44 | 0.9962 | 0.82° |
| anbc r8 | 17,009 | 201 | 46.48 | 0.9962 | 0.82° |
| nvtt3 (one level) | 3,080 | 912 | 46.61 | 0.9964 | 0.81° |
| cmp_ocl q0.1 | 187,820 (kernels only) | 997 | 45.59 | 0.9956 | 0.90° |
| cmp_ocl q1.0 | 3,828 (kernels only) | 792 | 46.97 | 0.9966 | 0.78° |

| BC4 | GPU Mpix/s | host to host | PSNR | SSIM |
|---|---|---|---|---|
| slop_cuda Realtime | 211,669 | 4,259 | 48.15 | 0.9973 |
| slop_cuda Fast | 140,098 | 4,163 | 49.04 | 0.9977 |
| slop_cuda Balanced | 14,321 | 3,300 | 49.82 | 0.9979 |
| slop_cuda High | 5,724 | 2,442 | 49.84 | 0.9979 |
| slop_cuda Production | 3,406 | 1,882 | 49.84 | 0.9979 |
| nvtt3 (one level) | 2,996 | 836 | 48.83 | 0.9975 |
| cmp_ocl q0.1 | 423,010 (kernels only) | 953 | 47.38 | 0.9969 |
| cmp_ocl q1.0 | 7,998 (kernels only) | 849 | 48.57 | 0.9976 |

- Every slop tier is on the speed/PSNR front, with cmp_ocl q0.1, which is faster than Realtime but 0.55 dB (BC5) and
  0.77 dB (BC4) below it.
- BC5 Fast is 5× as fast as ANBC and 32× as fast as NVTT, with 0.37 and 0.24 dB more; BC4 Fast is 47× as fast as NVTT,
  with 0.21 dB more. BC5 Balanced has 0.44 dB more than cmp_ocl q1.0 at 2.5× its speed.
- BC5 Realtime wins on speed only: it is 0.30 dB below ANBC r2 and 0.47 dB below NVTT.
- High and Production gain 0.03 dB at most over Balanced here, at a third and a fifth of its speed or a little more.
- The rivals' numbers are from texbench's runs of 24 and 25 December 2026 (ANBC), not the same session: the same GPU,
  driver, images and timing method. ANBC's run was timed for 0.25 s per image instead of 1 s, and other programs kept
  the GPU 19% busy at its start (11% at the start of this one), so its real speed may be somewhat higher.
- As for BC1, cmp_ocl's GPU times are its kernels' own timestamps, and small images take longer per pixel: a 256×256
  normal map runs at 5,958 Mpix/s at Realtime and 617 at Balanced.

How BC6H runs:
- A kernel for each instruction set, as for BC1–BC5 (SSE4.2, AVX2, AVX-512 and AVX-512 VNNI on x86-64, the
  compiler's default elsewhere), picked at run time. On an x86-64 CPU without SSE4.2, the scalar encoder
  (src/bc6h.cpp) runs instead. Every kernel gives the scalar encoder's bytes, and the tests compare them block by
  block.
- BC6H also has an AVX-VNNI kernel: AVX2 with the VEX `vpdpwssd` of Intel's cores from Alder Lake on, which lack
  AVX-512. BC4/BC5 and BC7 have one too; BC1–BC3 colour runs its AVX2 kernel there. The Ryzen below has no AVX-VNNI,
  so that kernel is not measured. It is tested there with `vpdpwssd` replaced by `vpmaddwd` and an add.
- One block per lane for the fitting, the quantization, the shape ranking and every candidate's error: 16 blocks per
  vector with AVX-512, 8 with AVX2, 4 with SSE4.2. Shapes are tried in the order of their ranks only, so a block's
  state per shape lives in 12 rank slots. The stages' gates, the modes tried and the ladders of modes that reach a
  line's ends are per-lane masks, and a step runs when some lane needs it.
- A vector loads each block's 48 halves as rows (`vpmovzxwd`) and transposes them. The per-lane table reads (a mode's
  precision, a shape's pixels and anchor) are permutes (`vpermd`, `vpermt2d`), not gathers; SSE4.2 keeps the
  gathers.
- The quantizer divides each endpoint by 31 once. Every mode's step is 31 times a power of two, so each precision's
  first estimate is that quotient times an exact power of two: the scalar encoder's division, bit for bit.
- The shape ranking sums each shape's pixels along a prefix tree of the 32 pixel lists (158 additions per sum instead
  of 226), and finds a rank only when a stage first tries it.
- The work comes in passes over runs of 256 blocks: Realtime for every block, then the blocks that go on (error not
  0, or above Fast's gate), packed into full vectors.
- The hill climbs of High and Production run one block at a time, its 16 pixels in the lanes (one AVX-512 vector, two
  AVX2, four SSE4.2). A move is first screened on the channel it changes, against each pixel's error in the other two;
  only moves that pass are judged in full.
- When every channel weight is 1 (the uniform metric) and a block's pixels and palette entries lie within 2047 of each
  other in each channel (in the half's integer, as for nearly every block of the HDR images), the error is computed with
  16-bit multiply-adds (`pmaddwd`, `vpdpwssd` with VNNI, `smull` pairs on NEON): every term is an integer below 2^24,
  so it equals the float error exactly. Each vector checks the bound and otherwise uses the float path; the passes
  order the blocks by their span so that the narrow ones share vectors. Other weights use the float path.
- A pixel's nearest entry is the least of one unsigned key per entry: 256 e + k^2 (k from a square root), or with
  VNNI 256 e + k, two `vpdpwssd` onto k. A candidate's total is the integer sum when it is at most 2^24, where every
  float sum of the scalar encoder is exact too.
- Channel weights that are not finite go to the scalar encoder.

Speed of the BC6H kernels and of the scalar encoder, in Mpix/s (all give the same bytes), with 0.6.0's in brackets:
- Measured with `slopbench kernels --modes bc6h,bc6hs` on the HDR blocks of `assets_quick` (4.2 Mpix).
- One thread pinned to one core of the same Ryzen 9 7950X, best of two runs of each build taken in turn, the uniform
  metric.
- The scalar column is the scalar encoder of the same build, which `-march=native` lets the compiler vectorise for
  AVX-512; of its code only the block writer changed. Built for baseline x86-64 (`SLOP_NATIVE=OFF`), as it runs on
  the CPUs it serves (those without SSE4.2), it reaches 27.3, 8.21, 1.92, 0.83 and 0.28 Mpix/s on UF16, Realtime to
  Production, and that build's SSE4.2 kernel 72.5, 18.8, 4.91, 1.68 and 0.66.

| UF16 | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 45.5 (44.0) | 83.9 (64.2) | 141 (92.9) | 167 (105) | 168 (105) |
| Fast | 15.0 (14.6) | 20.8 (16.6) | 37.3 (28.6) | 44.5 (36.5) | 45.2 (35.6) |
| Balanced | 3.62 (3.56) | 5.67 (4.83) | 10.7 (8.35) | 12.4 (10.7) | 12.8 (10.7) |
| High | 1.77 (1.74) | 1.90 (1.71) | 2.83 (2.50) | 3.13 (2.84) | 3.23 (2.96) |
| Production | 0.56 (0.58) | 0.76 (0.66) | 1.27 (1.06) | 1.40 (1.28) | 1.45 (1.28) |

| SF16 | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 44.2 (44.2) | 77.7 (65.1) | 133 (103) | 156 (120) | 158 (119) |
| Fast | 14.6 (14.8) | 20.0 (16.8) | 35.7 (29.4) | 41.8 (37.6) | 43.6 (37.6) |
| Balanced | 3.55 (3.55) | 5.38 (4.61) | 9.91 (8.25) | 11.7 (10.3) | 12.1 (10.1) |
| High | 1.66 (1.66) | 1.61 (1.55) | 2.40 (2.34) | 2.80 (2.59) | 2.92 (2.65) |
| Production | 0.56 (0.56) | 0.70 (0.61) | 1.16 (1.02) | 1.33 (1.18) | 1.37 (1.19) |

- The hill climbs (High and Production) gain the least: they run one block at a time, so a vector holds only one
  block's 16 pixels, and the scalar encoder already had those in its vectors. They take about 70% of High's time with
  AVX-512.

BC6H on NVIDIA GPUs (`slop::cuda`, like the BC1 encoder above):

```cpp
#include <slop/bc6h_cuda.hpp>

slop::gpu::Bc6hEncoder encoder;
encoder.encode(slop::Format::BC6H_UF16, surface, out, {.tier = slop::Tier::Fast});           // host to host
encoder.encode_device(slop::Format::BC6H_UF16, gpu_surface, gpu_out, {.tier = slop::Tier::Fast}, stream);  // in GPU memory
```

- It gives the bytes of `slop::encode` for UF16 and SF16, from RGBA16 and RGBA32 float pixels, at every tier, size and
  pitch, with either metric and channel weights up to 1e25. `Status`, `last_error_text()` and `reserve()` are as for
  BC1. The working memory is at most 128 MB (Production, from 4 Mpix on); Realtime and Fast need none.

How it runs:
- Realtime and Fast are one kernel, one block per thread. The slower tiers are a kernel per stage. Nearly every block of
  the HDR images goes through all of its tier's stages, so what counts is the cost of a candidate, not which blocks to
  skip.
- The pixels are kept relative to the middle of their block. Without channel weights and with palette entries near
  enough, every squared distance is an integer below 2^24. Then fused multiply-adds and any order of summing give the
  CPU's floats, and |p|² / 2 − x · p replaces the three differences. Where a sum could round, the CPU's operations run in
  the CPU's order.
- A field comes from one multiply-add that finds it or the one before, and a second that decides. A palette entry is one
  multiply-add per channel (two for SF16). Both were compared with the CPU's formulas over their whole range: every
  float in every mode's precision, and every pair of 16-bit ends with every index weight.
- The pixels of a two-region candidate are sorted by region, the larger one from the front and the other from the back,
  so 21 pixels meet 8 entries each, instead of 16 pixels both palettes.
- Production tries its shapes with one thread for each block and shape. A candidate is stored with the place at which
  the CPU encoder would have found it, so that ties fall the same way.
- The hill climbs come from a list: a thread takes the next one when its own has ended. A channel's 8 moves are judged in
  step across the warp, and what the other two channels add to the errors is worked out once for all of them.

On the 9 HDR images (44 Mpix), on a GeForce RTX 4080 SUPER, with texbench's results for ANBC and NVTT 3 (its
Compressonator has no BC6H that works on the GPU):

| Encoder | GPU Mpix/s | host to host | mPSNR | log-RMSE |
|---|---|---|---|---|
| slop_cuda Realtime | 38,984 | 1,836 | 48.31 | 0.0108 |
| slop_cuda Fast | 9,623 | 1,610 | 50.18 | 0.0078 |
| slop_cuda Balanced | 1,992 | 974 | 50.49 | 0.0075 |
| slop_cuda High | 1,024 | 667 | 50.60 | 0.0074 |
| slop_cuda Production | 362 | 306 | 50.71 | 0.0073 |
| anbc r0 | 16,494 | 158 | 45.78 | 0.0150 |
| anbc r2 | 15,037 | 162 | 47.87 | 0.0110 |
| anbc r8 | 10,469 | 159 | 47.92 | 0.0109 |
| nvtt3 (one level) | 478 | 279 | 48.16 | 0.0088 |

- Every slop tier is on the speed/mPSNR front, and no other encoder is. Realtime is 2.4× as fast as ANBC's fastest, with
  2.5 dB more, and 3.7× as fast as its best, with 0.39 dB more.
- Fast has a better mPSNR than ANBC and NVTT on each of the 9 images. It is 20× as fast as NVTT, with 2.0 dB more.
  Balanced and High are 4.2× and 2.1× as fast as NVTT, with 2.3 and 2.4 dB more. Production is slower than NVTT (0.76×).
- Realtime does not beat NVTT everywhere: its mean mPSNR is 0.15 dB higher, but NVTT's is higher on 5 of the 9 images (by
  0.1 to 1.3 dB), and so is NVTT's log-RMSE.
- The rivals' numbers are from texbench's runs of 24 and 25 December 2026 (ANBC), as for BC5 above, with the same
  caveats: ANBC's run was timed for less long, with the GPU 19% busy at its start, and its time includes a readback, so
  its real speed may be somewhat higher. The GPU was 1–2% busy at the start of this one.
- With channel weights (the perceptual metric) the errors round, so the CPU's order of operations costs speed: on a mix
  of blocks of these images 76%, 69%, 78%, 38% and 51% of the speed is left, Realtime to Production.
- From host to host the PCIe copies limit Realtime and Fast: these pixels take 8 bytes. Small images take longer per
  pixel here too: a 1024×64 one runs at 5,160 Mpix/s at Realtime and 453 at Balanced.

How BC7 runs:
- A kernel for each instruction set, as for BC1–BC5 (SSE4.2, AVX2, AVX-512 and AVX-512 VNNI on x86-64, the
  compiler's default elsewhere), picked at run time. As BC6H, BC7 also has an AVX-VNNI kernel. The Ryzen below has no
  AVX-VNNI, so that kernel is not measured. It is tested there in a build that gives the same code EVEX encodings
  (AVX-512 VL). On an x86-64 CPU without SSE4.2, the scalar encoder (src/bc7.cpp) runs instead. Every kernel gives the bytes of 0.6.0's scalar encoder: the tests compare them with it block by block,
  and with 0.6.0's output.
- One block per lane for every stage, the hill climbs included: 16 blocks per vector with AVX-512, 8 with AVX2, 4 with
  SSE4.2. The work comes in chunks of 128 blocks. Each step lists the blocks that take it, and runs them W at a time.
  So the vectors stay full however the blocks branch: the stages' gates, opaque or with alpha, the partitions and
  rotations already tried.
- A step whose mode differs from block to block runs one list per mode, with that mode's constants compiled in. The
  hill climbs sort a chunk's blocks into a queue per mode, and a lane whose climb ends takes the queue's next block.
- With integer channel weights of at most 16 in all, the judge uses 16-bit integer multiply-adds (`pmaddwd`,
  `vpdpwssd` with VNNI). That covers the uniform metric, also with alpha weight 0. Every value is an integer below
  2^24, so the result equals the float error exactly. Other weights use the float path.
- The judge builds its palettes two channels at a time, in 16-bit pairs. With integer weights it sums the errors as
  integers. It flips a subset's indices by one XOR of the packed nibbles.
- The partition rankings walk each subset's pixel list. With AVX-512, per-lane table reads are `vpermt2d` permutes,
  and gathers elsewhere.
- Weights above 2^96 are read as 2^96. With a weight above about 1e31, 0.6.0 could write uninitialised bytes.
- [docs/bc7_simd.md](docs/bc7_simd.md) has the design, what came from the other kernels and what each idea was worth,
  and what the port found in the scalar encoder.

Speed of the BC7 kernels and of the scalar encoder, in Mpix/s (all give the same bytes):
- Measured with `slopbench kernels --modes bc7,bc7a --weighting uniform,perceptual` on `assets_quick`: 15.2 Mpix of
  BC7 blocks from the images without alpha (alpha weight 0) and 1.1 Mpix from those with alpha.
- One thread pinned to a core of the same Ryzen 9 7950X, best of two passes.
- The scalar column is the scalar encoder of the same build, which `-march=native` lets the compiler vectorise for
  AVX-512. Built for baseline x86-64 (`SLOP_NATIVE=OFF`), as it runs on the CPUs it serves (those without SSE4.2), it
  reaches 21.8, 6.18, 2.77, 0.92 and 0.49 Mpix/s without alpha, Realtime to Production, and that build's SSE4.2 kernel
  51.1, 17.6, 6.87, 2.45 and 1.21.

| Without alpha | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 41.9 | 58.1 | 85.4 | 83.1 | 83.2 |
| Fast | 15.4 | 19.7 | 30.4 | 31.3 | 31.5 |
| Balanced | 6.10 | 7.51 | 11.8 | 11.9 | 11.7 |
| High | 2.26 | 2.66 | 4.24 | 4.23 | 4.25 |
| Production | 1.08 | 1.32 | 2.15 | 2.07 | 2.13 |
| Realtime, perceptual | 42.4 | 51.7 | 80.1 | 82.8 | 82.2 |
| Production, perceptual | 1.05 | 1.13 | 1.84 | 1.77 | 1.72 |

| With alpha | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 42.8 | 64.3 | 96.3 | 92.2 | 92.0 |
| Fast | 20.6 | 27.4 | 41.9 | 41.8 | 41.9 |
| Balanced | 4.88 | 5.60 | 8.91 | 9.00 | 8.99 |
| High | 3.16 | 3.81 | 5.91 | 5.66 | 5.68 |
| Production | 1.18 | 1.44 | 2.28 | 2.19 | 2.14 |
| Realtime, perceptual | 42.9 | 52.5 | 81.2 | 84.5 | 85.5 |
| Production, perceptual | 1.14 | 1.13 | 1.79 | 1.68 | 1.69 |

- The AVX2 and AVX-512 kernels run 1.4–2.25× as fast as the native scalar encoder, about 2× with the uniform metric at
  every tier. In a baseline build, where 0.6.0 ran the scalar encoder as SSE2 code on every CPU, they run 2.75–4.9× as
  fast as it.
- These kernels run at 1.07–1.42× the speed of 0.7.0's first ones. docs/bc7_simd.md lists what each change gained.
- `-march=native` lets every kernel of the native build use the CPU's whole instruction set: on this CPU its AVX2
  kernel uses AVX-512's 32 registers and mask registers on 256-bit vectors. 512-bit vectors are within about 7% of
  that either way (Zen 4 runs a 512-bit operation as two 256-bit halves). In the baseline build the AVX2 kernel uses
  AVX2 alone. There AVX-512 is 7–12% faster from Fast up without alpha: 28.4, 10.2, 3.73 and 1.85 Mpix/s against
  30.5, 11.5, 4.14 and 2.00.
- The perceptual metric keeps the float judge, so it gains less.

BC7 on NVIDIA GPUs (`slop::cuda`, like the BC1 encoder above):

```cpp
#include <slop/bc7_cuda.hpp>

slop::gpu::Bc7Encoder encoder;
encoder.encode(surface, out, {.tier = slop::Tier::Fast});           // host to host: upload, encode, read back
encoder.encode_device(gpu_surface, gpu_out, {.tier = slop::Tier::Fast}, stream);  // in GPU memory, asynchronous
```

- It gives the bytes of `slop::encode(Format::BC7, ...)` at every tier, size and pitch, with every metric, channel weights
  and `bc7_mode_mask`. (Only extreme weights can lead to another, valid encoding of a few blocks: bc7_cuda.hpp says which.)
  `Status`, `last_error_text()` and `reserve()` are as for BC1. The working memory is at most 147 MB for Realtime (from
  16 Mpix on) and 155 MB for High and Production (from 4 Mpix on).

How it runs:
- Unlike BC6H, most blocks need few of a tier's steps. So the first kernel encodes every block with mode 6 (or mode 5, for
  one colour) and writes those that are done. Every later step works on a list of the blocks that take it. Opaque blocks
  and blocks with alpha have lists of their own, and an opaque block's alpha costs nothing.
- The steps that look for candidates, the least squares and the hill climbs are one kernel each, which goes through its
  lists (modes, opaque or not) one after the other. A thread that is done with a block takes the next, and a warp whose
  list is empty goes on to the next list, not to the end of the kernel. That took Production from 245 launches to 53,
  which counts most on small images.
- With channel weights of only 0 and 1 (the uniform metric) every error is an integer below 2^24. Then fused
  multiply-adds and any order of summing give the CPU's floats, and one minimum over 16 · error + index finds the error and
  the index at once. Other weights have kernels of their own, with the CPU's operations in the CPU's order.
- In the modes with subsets a hill climb accepts a move by the error of its own subset. So the subsets of a block climb
  independently, one per thread, and a last judge puts them together. In modes 4 and 5 a thread judges four moves of a
  channel at once, and keeps the error of the channels that do not move.
- The best candidate of each mode is kept apart. Ties fall as on the CPU: the first in its order counts.

On the 83 BC7 images (photo, albedo, albedo_alpha, normal, orm; 389 Mpix), uniform metric, on a GeForce RTX 4080 SUPER,
with texbench's results for ANBC, NVTT 3 and Compressonator:

| Encoder | GPU Mpix/s | host to host | PSNR | PSNR-Y | SSIM |
|---|---|---|---|---|---|
| slop_cuda Realtime | 9,993 | 2,661 | 45.40 | 47.65 | 0.9935 |
| slop_cuda Fast | 2,543 | 1,482 | 46.08 | 48.27 | 0.9942 |
| slop_cuda Balanced | 1,190 | 898 | 46.45 | 48.61 | 0.9946 |
| slop_cuda High | 500 | 437 | 46.67 | 48.82 | 0.9950 |
| slop_cuda Production | 280 | 259 | 46.73 | 48.87 | 0.9950 |
| anbc r0 | 500 | 142 | 35.48 | 38.57 | 0.9581 |
| anbc r2 | 495 | 141 | 40.78 | 43.10 | 0.9767 |
| anbc r8 | 489 | 142 | 41.28 | 43.59 | 0.9771 |
| nvtt3 (one level) | 54 | 52 | 45.89 | 48.00 | 0.9945 |
| cmp_ocl q0.1 | 66 (kernels only) | 61 | 44.85 | 46.75 | 0.9914 |
| cmp_ocl q0.5 | 17 (kernels only) | 16 | 46.00 | 48.15 | 0.9945 |
| cmp_ocl q1.0 | 6 (kernels only) | 6 | 46.39 | 48.46 | 0.9948 |
| cmp_dxc q0.1 | 11 (kernels only) | 10 | 44.45 | 46.81 | 0.9925 |
| cmp_dxc q1.0 | 7 (kernels only) | 7 | 44.61 | 47.07 | 0.9926 |

- Every slop tier is on the speed/PSNR front, and no other encoder is. Realtime is 20× as fast as ANBC, with 4.1 dB more
  than its best. High is as fast as ANBC's fastest, with 11 dB more.
- Fast is 47× as fast as NVTT, with 0.19 dB more, and Production 5.2×, with 0.84 dB more. Balanced is 190× as fast as
  cmp_ocl q1.0, the best of the others, with 0.06 dB more; High is 80× as fast, with 0.28 dB more.
- The faster tiers do not win everywhere. Realtime is 0.49 dB below NVTT, and ahead on 15 of the 83 images only. Fast is
  ahead on 61, but behind on the average of the normal maps (by 0.10 dB) and the orm maps (0.33 dB); its mean SSIM is also
  a little lower. Balanced has a higher PSNR than cmp_ocl q1.0 on 25 images only, and is 0.12 dB behind on the photos.
- High beats NVTT on every image and cmp_ocl q1.0 on 72; Production on every image and on 80.
- The rivals' numbers are from texbench's runs of 24 and 25 December 2026 (ANBC), as for BC5 above, with the same
  caveats: ANBC's run was timed for less long, with the GPU 19% busy at its start, so its real speed may be somewhat
  higher. The GPU was 1% busy at the start of this one.
- Compressonator's GPU times are its kernels' own timestamps. The others include the launch and the wait for the GPU. That
  weighs on small images, as a slower tier is many launches: on the 26 smallest (24 photos of 0.4 Mpix, 2 normal maps of
  256×256) the tiers run at 2,286, 765, 405, 206 and 127 Mpix/s, NVTT at 34 and cmp_ocl q0.1 at 43. ANBC runs at 350 to
  359 there, faster than High.
- With the perceptual metric the CPU's order of operations costs speed: on the 51 photos and albedo textures the tiers run
  at 9,124, 2,376, 737, 315 and 150 Mpix/s (90%, 93%, 63%, 63% and 55% of the uniform metric's), with a PSNR-Y of 51.6 to
  52.8 dB instead of 49.3 to 50.3. No other encoder here has perceptual results to compare with.
- From host to host the PCIe copies limit Realtime and Fast.

The rules for every format:
- Index selection always minimises the weighted error against the decoder's exact rounding (bcdec / D3D).
- Opaque BC1 blocks never use index 3 (black), even where it would lower the error.
- Not done yet: RDO.

## Building

Requires CMake ≥ 4.0, Ninja, and Clang (clang-cl on Windows), MSVC or GCC. ISPC is needed only for two references
(`ispc_tc` and `bc7e`).

```powershell
cmake --preset clang-x86_64-windows-msvc
cmake --build --preset clang-x86_64-windows-msvc-release
ctest --preset clang-x86_64-windows-msvc-release   # slop_tests, slop_kernel_tests, slop_cuda_tests_<format>, slop_bc6h_tests, slop_bc7_tests, slop_kernel_objects, api_cxx20, slopbench selftest
```

Dependencies are fetched with CPM into `.cache/CPM` and pinned to tags or commits.

| Option | Default | Effect |
|---|---|---|
| `SLOP_NATIVE` | ON | `-march=native` for everything (ISPC: SSE4/AVX2/AVX-512 with runtime dispatch). OFF: baseline x86-64, and the BC1–BC7 kernels still use AVX2 / AVX-512 where the CPU has them (not with cl.exe) |
| `SLOP_BUILD_BENCH` | ON | build slopbench and the references |
| `SLOP_BUILD_TESTS` | ON | build the unit tests |
| `SLOP_WITH_<NAME>` | ON | build one reference: `ETCPAK`, `ISPC_TC`, `RGBCX`, `ZAP`, `BASISU_BC7F`, `BC7E` |
| `SLOP_ISPC_TARGETS` | see deps.cmake | ISPC instruction sets |
| `SLOP_CUDA` | ON where nvcc works (OFF with the clang-cxx26 preset) | build the CUDA encoders, BC1 to BC7 (`slop_cuda`), their tests and `slopbench gpu`. Needs the CUDA toolkit; on Windows also Visual Studio, whose cl.exe nvcc uses for the host code |
| `CMAKE_CUDA_ARCHITECTURES` | native | the GPUs to compile for: those in this machine. Name them for a binary that runs elsewhere, e.g. `75;80;86;89` |
| `SLOP_KERNEL_PROFILE` | OFF | count time-stamp cycles per stage of the BC1–BC7 kernels, printed by `slopbench kernels` (slower) |

The library target is `slop_coder`, with the alias `slop::coder`. The CUDA encoders are `slop_cuda`, alias `slop::cuda`;
it links `slop::coder`, which never needs CUDA itself. As a subproject, slop_coder builds it only with `SLOP_CUDA=ON`.

## Test images

```powershell
python tools/fetch_assets.py                       # 105 files (about 1 GB) into assets/<category>/
python tools/fetch_assets.py --copy-from <dir>     # reuse files another corpus folder already has
python tools/fetch_assets.py --tags quick --assets assets_quick   # 14-image corpus for fast loops
python tools/make_synthetic.py                     # edge cases into assets/synthetic and assets/synthetic_hdr
```

| Category | Formats | Content |
|---|---|---|
| photo | BC1, BC7 | Kodak suite |
| albedo | BC1, BC7 | Poly Haven, glTF sample models, SpecularAA, forest |
| albedo_alpha | BC2, BC3, BC7 | foliage, decals |
| normal | BC5, BC7, BC1 | tangent-space normals |
| mask | BC4 | roughness, AO, height |
| orm | BC1, BC7 | packed occlusion / roughness / metallic |
| hdr | BC6H | Poly Haven, RTXDI, Carrot HDRIs |
| synthetic | BC1–BC5, BC7 | ramps, solid 565-exact and other colours, checkerboards, 1-px lines, noise, hue wheel, alpha ramps and cut-outs, normal bumps, odd sizes |
| synthetic_hdr | BC6H | 2⁻¹⁴…2¹⁵ ramp, a tiny sun on a dark sky, power-of-two steps |

`assets/LICENSES.md` lists the source and licence of every downloaded file.

## Running the benchmark

```powershell
$sb = "build/clang-x86_64-windows-msvc/Release/slopbench.exe"
& $sb list                                   # formats, encoders, presets, corpus
& $sb run -j 0                               # everything, one pinned worker per physical core
& $sb run -j 0 --encoders slop,ispc_tc --formats bc1,bc7 --categories photo
& $sb run --assets assets_quick --skip-metrics flip,msssim     # quick iteration
python tools/summarize.py                    # newest results/*.csv as a table, with the Pareto front marked
python tools/summarize.py results/<run>.csv ../benchmark_texture/result.csv   # with texbench's results, one front
& $sb kernels --assets assets_quick          # BC1-BC3 colour kernels: Mpix/s per instruction set and tier
& $sb kernels --assets assets_quick --modes bc4,bc5,bc3a   # the BC4/BC5 channel kernels (and BC3's alpha)
& $sb kernels --assets assets_quick --modes bc6h,bc6hs     # the BC6H kernels (UF16, SF16) and the scalar encoder
& $sb kernels --assets assets_quick --modes bc7,bc7a       # the BC7 kernels (sources without alpha, with alpha) and the scalar encoder
& $sb gpu                                    # the CUDA encoders (BC1 to BC7), into results/gpu-<timestamp>.csv
& $sb gpu --formats bc5                      # one of them
python tools/summarize.py results/gpu-<run>.csv ../benchmark_texture/results/gpu-<run>.csv   # with texbench's GPU results
```

- Every encode runs on one pinned thread and is timed for at least 1 s and 5 runs. The median is reported.
- `summarize.py` merges several CSVs on image, format, encoder, preset and weighting (the first file wins). texbench's
  `result.csv` (in the sibling `benchmark_texture` checkout) has every encoder of the wider survey on the same corpus,
  the slow high-quality ones (nvtt3, cvtt, cmp) too, with the same quality columns. Rows that miss some images of
  their group (texbench's dxtex ran on one image) are marked `-` and left out of the front.
- `gpu` times as texbench does for its GPU encoders: 3 warm-ups, then at least 20 runs and 1 s (at most 1000 runs),
  medians. GPU time is from GPU memory to GPU memory, by the host clock between two syncs. Wall time is from host memory
  to host memory. It also compares every result with the CPU encoder's bytes, outside the timers, and fails when they
  differ. `summarize.py` does not mix CPU and GPU files.
- Results whose encoder used other threads are flagged `[MT]`.
- `-j N` runs N single-threaded worker processes, each on its own physical core.
- `--resume latest` continues an interrupted run.
- `--dump-dir` writes each result's `.dds`, the decoded `.png` and a FLIP error map.
- Every encoder's output is decoded by bcdec, so no encoder grades itself.
- `kernels` times only the kernels, for every instruction set the CPU has: the BC1–BC3 colour kernels on the blocks of
  the corpus's LDR images, or with `--modes bc4,bc5,bc3a` the channel kernels on the images of the BC4 categories (R),
  the BC5 ones (R and G) and the BC2/BC3 ones (A), or with `--modes bc6h,bc6hs` the BC6H kernels and the scalar BC6H
  encoder on the HDR images, or with `--modes bc7,bc7a` the BC7 kernels and the scalar BC7 encoder on the BC7 images
  without alpha (alpha weight 0, as `run` gives them) and with alpha. It prints a hash of each output and fails if two
  instruction sets (or the scalar encoder) give different bytes.

Metrics, per result, in `results/<timestamp>.csv`:
- **Speed**:
  - Mpix/s (median, min and mean ms);
  - other-thread CPU share.
- **PSNR**:
  - per channel, plus luma PSNR-Y, MSE and RMSE;
  - for BC6H: mPSNR, log-RMSE and RMSE.
- **SSIM and MS-SSIM**:
  - SSIM uses an 11×11 Gaussian window;
  - MS-SSIM uses 5 scales, with the Wang 2003 weights.
- **Worst blocks**:
  - `block_psnr_p1`: the PSNR of the worst 1% of 4×4 blocks;
  - `block_psnr_min`;
  - `bad_block_share`: the share of blocks below `--bad-block-db` (default 30 dB).
- **FLIP** (NVIDIA, LDR-FLIP or HDR-FLIP):
  - columns `flip_mean` and `flip_p99`;
  - sRGB colour textures and BC6H only;
  - `--flip-ppd` sets the viewing distance.
- **CIEDE2000**:
  - columns `de00_mean` and `de00_p99`;
  - sRGB colour textures in RGB formats only.
- **Normal maps**: angular error, as mean, RMS, p99 and max.
- **Size**: deflate size of the blocks, as a rough measure of how well they compress.

## Reference encoders

They were picked from a wider survey for being on the speed/quality front. Nothing slower than about 2 Mpix/s is
included.

| Reference | Formats: presets | Role |
|---|---|---|
| etcpak 2.1 | BC1/3/4/5: default | speed ceiling (SIMD) |
| ispc_tc (Intel ISPC Texture Compressor) | BC1/3/4/5: default · BC6H: veryfast, basic · BC7: fast | SIMD sweet spot; the fast BC6H |
| rgbcx 1.13 | BC1/3: l0, l5 · BC4/5: fast | scalar quality ladder |
| zap 1.3.0 | BC1/3/4/5: rdo0 | best moderate-speed BC1–5 quality |
| basisu bc7f 2.50 | BC7: fast, default, partial | fastest BC7 |
| bc7e | BC7: ultrafast, veryfast, basic (+p) | BC7 quality ladder |

None of the references encodes BC2, so `slop` has no BC2 competitor yet.

## Licences of third-party code

All third-party code is fetched at configure time and none of it is vendored:
- **Library**: xsimd (BSD-3). It is header-only and private: programs that use `<slop/bc.hpp>` do not need it.
- **Harness**:
  - fmt, cxxopts, libassert (MIT);
  - wuffs (Apache-2.0);
  - tinyexr (BSD-3), stb (MIT / public domain);
  - bcdec (MIT / Unlicense);
  - FLIP (BSD-3).
- **Tests**: doctest (MIT).
- **References**:
  - etcpak (BSD-3);
  - ISPC Texture Compressor (MIT);
  - bc7enc_rdo, which provides rgbcx and bc7e (MIT / public domain);
  - zap (MIT);
  - Basis Universal (Apache-2.0).

Check each licence before redistributing anything.
