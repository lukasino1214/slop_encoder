# How the encoders work

What each quality level does for each format, and how the CPU kernels and the CUDA encoders run. For using the library,
see the [README](../README.md); for speed and quality against other encoders, [performance.md](performance.md).

The quality levels (`slop::Quality`) are called tiers below: Realtime, Fast, Balanced, High and Production.

## What each tier does (version 0.7.0)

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
- BC3 alpha uses the D3D rounding too, and so does `slop::decode`, which slopbench decodes with: the encoder is graded
  on the palette it optimises for.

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
  the instruction set (see "The CPU kernels: BC6H", below).
- Flat blocks are lossless at every tier (mode 14 reaches every half). `slop_bc6h_tests` checks the writer and the
  decoder model against bcdec in every mode, and that the error the encoder judged each block by is bcdec's.

| Tier | BC7 |
|---|---|
| Realtime | a solid block exactly (mode 5); mode 6 on the block's principal axis; for opaque blocks, mode 4 with the channel straying furthest from that axis rotated out and mode 1 on its best of 16 partitions, each only while the error is high enough; for blocks with alpha, modes 5 and 7; least squares on the best |
| Fast | unless the error is already small: for opaque blocks, modes 1 and 3 on their best of 32 partitions, mode 0 when the error is high, mode 5 with the stray channel rotated out; for blocks with alpha, modes 6, 7 and 4; least squares with every p-bit choice on the best |
| Balanced | the two best partitions of modes 1 and 3 (blocks with alpha: mode 7 and every rotation of modes 4 and 5), mode 6 with every p-bit choice, least squares on the two best modes, then a hill climb of the best candidate's endpoint fields (one step of one end of a channel, or a p-bit flip) |
| High | more partitions of every partitioned mode, every rotation and index selection; the hill climb on the three best candidates of different modes |
| Production | still more partitions, each with every p-bit choice; least squares on more modes; the hill climb with paired moves on the four best |

- All 8 modes; `bc7.mode_mask` picks which may be used (0: all). Every candidate goes through one judge that decodes it
  as bcdec / D3D do (endpoint expansion with p-bits, 6-bit interpolation weights, rotation), puts each pixel on its
  nearest palette entry and fixes the anchors. The weighted squares are summed in f32 in a fixed order without fused
  multiply-adds, so the bytes do not depend on the instruction set.
- Partitions are ranked by an estimate of their error: the scatter left off each subset's principal axis plus the error
  of snapping each pixel to the mode's index levels over its subset's range. Only the best are fitted, and none whose
  estimate is over the best error so far (from Balanced up, 1.5× it).
- A solid block is lossless at every tier (mode 5 reaches every RGBA colour exactly). A subset of one colour is packed
  from single-colour tables built at compile time (bc7e's idea).
- `AlphaMode::Opaque` is for textures whose alpha is unused: as the pixels are read, every alpha byte is set to 255
  (`force_opaque_alpha`, src/block_io.hpp; `Source::alpha_or` on the GPU) and the alpha weight is 0. Every block is then
  opaque to the search (modes 0-3, the rotations of modes 4 and 5, alpha held at 255 in modes 6 and 7), whatever the
  source's alpha held, and a p-bit may still decode alpha to 254 where it serves the colour. slopbench sets it for BC7
  when a source has no alpha (its alpha is not measured then), as ispc_tc gets its opaque profile.
- It runs on SIMD kernels, one block per lane, with the bytes of 0.6.0's scalar encoder (see "The CPU kernels: BC7", below).
  `slop_bc7_tests` checks the writer and the decoder model against bcdec in every mode, that the error the encoder
  judged each block by is bcdec's, the single-colour tables, the mode mask, and every kernel's bytes against 0.6.0's.

The rules for every format:
- Index selection always minimises the weighted error against the decoder's exact rounding (bcdec / D3D).
- Opaque BC1 blocks never use index 3 (black), even where it would lower the error.
- Not done yet: RDO.

## The CPU kernels

### BC1–BC3 colour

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

### BC4, BC5 and BC3 alpha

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

### BC6H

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

### BC7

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
- [bc7_simd.md](bc7_simd.md) has the design, what came from the other kernels and what each idea was worth,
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

## The CUDA encoders

`slop::gpu::Encoder` (include/slop/gpu.hpp) runs one encoder per family of formats, each the CPU encoder's stages in the
CPU encoder's order, so it gives the bytes of `slop::encode`. Its working memory, shared by all formats, is at most:

| Format | Working memory |
|---|---|
| BC1 | 151 MB (Production, from 16 Mpix on); none at Realtime and Fast |
| BC2, BC3 | 143 MB (Production, from 16 Mpix on); none at Realtime and Fast |
| BC4, BC5 | 117 MB for BC5 and half of that for BC4 (Production, from 16 Mpix on); none at Realtime and Fast |
| BC6H | 128 MB (Production, from 4 Mpix on); none at Realtime and Fast |
| BC7 | 147 MB at Realtime (from 16 Mpix on), 155 MB at High and Production (from 4 Mpix on) |

### BC1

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

### BC2 and BC3

- A block is 8 bytes of alpha and 8 bytes of colour, coded each by itself. The colour takes the passes of the GPU BC1
  encoder, compiled for blocks that always have four colours. BC3's alpha takes those of BC4 (below), on the fourth
  channel. BC2's alpha is a rounding to 4 bits, done in the first kernel.
- That first kernel is shared: it loads the pixels once and codes both halves. At Realtime and Fast it is the only one
  and stores whole blocks. A kernel for each half, which loads the pixels twice, was up to 23% slower at Realtime and
  gained nothing at Fast and Balanced.
- For the slower tiers it stores the halves that are finished and lists the others, each half on its own list: opaque
  alpha needs no search, whatever the colours are. The passes for the alphas run next, then those for the colours. So
  both can have their lists in the same memory.

### BC4 and BC5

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

### BC6H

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

### BC7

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

## The decoder

`slop::decode` (`src/decode.cpp`) runs a SIMD kernel (`src/decode_kernel.hpp`) when the CPU has one, and otherwise
its scalar code, which is also the reference the kernels are tested against. Both give bcdec's bytes.

The scalar decoder: BC1–BC5 build the block's palettes (colour, alpha, channels as RGBA words) and write each pixel
straight into the image. BC6H and BC7 have block functions in `src/decode.hpp`.

- Arithmetic: bcdec's exact integer formulas, so the output is bcdec's byte for byte. BC1–BC3 colour expands 565 with
  `(q*527+23)>>6` / `(q*259+33)>>6`, and the thirds and halves are bcdec's multiply-shift forms. BC4, BC5 and BC3
  alpha use the D3D weights of bcdec's precise path (`{9363 … 56173}` / `{13107 … 52429}`, `+32768 >> 16`). SNORM −128
  reads as −127.
- BC3 alpha is the only difference from bcdec: bcdec's BC3 truncates (`/7`, `/5`), where the decoder uses the D3D
  rounding the encoder optimises for. The values are at most one level apart.
- BC6H follows bcdec's order: the mode code (2 bits, 3 more if above 1), sign extension, the inverse transform, then
  unquantize, interpolate and scale by 31/64 (unsigned) or 31/32 of the magnitude (signed). The 4 reserved mode codes
  give black.
- BC7: the mode is the lowest set bit, and a first byte of 0 gives transparent black.
- The decoder shares only constant tables with the encoder kernels. Its helpers are its own, in an anonymous namespace:
  `tests/check_kernel_objects.cmake` forbids inline functions shared between the kernels' objects (each built for its
  own instruction set) and baseline code.
- `decode` picks the format once per image, so each format has its own loop with the block code inlined. Whole blocks
  go straight into the image; only the edge blocks go through a 4×4 buffer.
- Clang turns the lookups of two palettes (BC2, BC3, BC5) into gathers from the stack, slower than plain loads, so
  that loop is kept from vectorising and unrolling.
- `tests/decode_tests.cpp` checks it against bcdec on a million random blocks per format, with every BC6H mode code,
  every BC7 mode and the edge cases forced. slopbench's selftest checks it on the round-trip blocks.

The kernels, one block at a time with its 16 pixels in vector lanes (a row per xmm on SSE4.2, two rows per ymm on AVX2,
the block in one zmm on AVX-512):

- Built like the encoder's: `src/decode_kernel.hpp` compiled once per instruction set (`src/decode_kernel_<isa>.cpp`),
  and `decode` uses the one `best_isa()` picks. AVX-VNNI CPUs run the AVX2 kernel and AVX-512 VNNI ones the AVX-512
  kernel. There is no default kernel: off x86-64, and on x86-64 CPUs without SSE4.2, `decode` runs the scalar code. A
  block row's whole blocks are one kernel call; an edge block goes through the same kernel into the 4×4 buffer.
- BC1–BC5: each pixel's index goes to its 32-bit lane (the index bits broadcast, then shifted per lane: `vpsrlvd`, or
  on SSE4.2 a multiply by a power of two). The palette lookup is `vpermd` on AVX2 and AVX-512, `pshufb` on SSE4.2. The
  channel palettes (BC4, BC5, BC3 alpha) are worked out 8 entries at once, from the D3D weights.
- BC7: one function per mode, so every field is at a constant bit position. The index bits are widened to a fixed
  width per pixel (a 0 bit put back above each anchor's index) and read like BC1's. Each pixel's endpoints come from
  its subset by a palette lookup, and the interpolation is `pmaddubsw` on the endpoint bytes interleaved with
  `(64 − w, w)` weight pairs. Rotation is one `pshufb`.
- BC6H: one function per mode. The header and the endpoints (sign extension, transform, unquantize) are worked out as
  in the scalar decoder, then each channel runs as 16 lanes of 32 bits (xsimd batches): interpolation, the 31/64 or
  31/32 scaling, and for RGBA32F the half to float conversion. That conversion is exact and does not depend on the
  CPU's denormal modes: subnormal halves go through an integer to float conversion.
- The kernels share no code with the library, only constant tables, which they copy into plain arrays at compile
  time (they call no `std::array` function at run time). `slop_kernel_objects` checks their objects.
- `tests/decode_tests.cpp` checks every kernel the CPU has against the scalar decoder, byte for byte, on 65,536 blocks
  per format and pixel type (the forced cases among them), over an image with partial edge blocks and padded rows.
