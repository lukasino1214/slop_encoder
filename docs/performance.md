# Performance

Speed and quality of slop_encoder against other encoders, measured with `slopbench`, the benchmark harness in `bench/`.
`slop` rows are the CPU encoder, `slop_cuda` rows the CUDA encoder (`slop::gpu::Encoder`); their presets are the quality
levels. How each level works is in [internals.md](internals.md).

## CPU: Megascans 1K corpus

The BC1, BC3, BC4 and BC5 tables, and the second BC7 table, are from texbench (the sibling `benchmark_texture`
checkout), not slopbench: 240 Megascans textures at 1024×1024 (59 albedo, 60 normal maps, 60 ORM, 60 masks, 1 albedo
with alpha), against every CPU encoder texbench builds. `texbench run --cpus 0,2,4,6,8,10,12,14,16,18`: 10
single-threaded workers, one per physical core, on a Ryzen 9 7950X; Clang 23.1.0, `-march=native`; every encode timed
for at least 1 s and 5 runs, the median kept. Mpix/s is the geometric mean over the images, PSNR the mean of the
images' PSNR (of the colours only, uniform metric unless marked).

The other encoders are from texbench's run of 28 December 2026. slop 0.8.0 (6fb2877) was rerun on 30 December on the
same cores: its bytes are those of 0.7.0 on every one of the 3,000 results, and texbench's `baseline` encoder, run again
with it, was 1–3% faster than on the 28th, so slop's speeds may read up to that much high against the others.

The mask set is the green channel (roughness) of each ORM map, as the 1K exports have no height maps.

## CPU: BC1

On the 59 albedo, 60 normal and 60 ORM textures, PSNR (dB) at Mpix/s:

| Encoder | albedo | normal | orm |
|---|---|---|---|
| slop Realtime | 39.35 at 418 | 30.96 at 418 | 38.21 at 427 |
| slop Fast | 39.60 at 246 | 31.02 at 247 | 38.32 at 253 |
| slop Balanced | 39.87 at 46.2 | 31.11 at 48.0 | 38.51 at 47.4 |
| slop High | 40.04 at 12.7 | 31.15 at 10.8 | 38.60 at 11.9 |
| slop Production | 40.06 at 4.98 | 31.15 at 3.81 | 38.61 at 4.36 |
| etcpak default | 36.24 at 5,135 | 26.57 at 5,090 | 34.42 at 5,066 |
| ispc_tc default | 39.04 at 907 | 30.82 at 906 | 37.99 at 905 |
| rgbcx l0 | 39.17 at 129 | 30.48 at 125 | 37.59 at 124 |
| stb_dxt highqual | 39.23 at 101 | 30.88 at 98.5 | 38.11 at 102 |
| basisu higher | 39.27 at 63.5 | 30.91 at 64.7 | 38.15 at 62.3 |
| rgbcx l5 | 39.35 at 51.7 | 30.95 at 47.8 | 38.22 at 52.3 |
| cvtt default | 39.43 at 36.3 | 30.95 at 36.5 | 38.18 at 36.6 |
| nvtt3 fastest | 39.25 at 34.7 | 30.50 at 34.4 | 37.65 at 35.3 |
| zap rdo0 | 39.78 at 15.2 | 31.08 at 15.2 | 38.48 at 17.8 |
| rgbcx l10 | 39.71 at 6.02 | 31.08 at 5.84 | 38.48 at 6.01 |
| squish cluster | 39.95 at 2.77 | 31.11 at 2.18 | 38.55 at 2.47 |
| nvtt3 production | 39.95 at 1.74 | 31.14 at 1.49 | 38.55 at 1.61 |

- Production has the best PSNR in all three sets. Only etcpak and ispc_tc are faster than Realtime; Realtime is 0.31,
  0.13 and 0.22 dB above ispc_tc (albedo, normal, orm) at 0.46–0.47× its speed.
- Fast scores above rgbcx l5 everywhere, at 4.8–5.2× its speed.
- Balanced scores above zap rdo0 everywhere (by 0.03–0.09 dB), at 2.7–3.2× its speed.
- High scores above squish cluster and nvtt3 production everywhere, at 4.6–5.0× and 7.3–7.4× their speed.
  Production adds 0.02 dB at most over High, at 0.35–0.39× its speed.
- Perceptual (+p, PSNR-Y) on albedo: Realtime has 41.93 dB at 350 Mpix/s, above nvtt3 production's 41.86 at 1.58.
  Balanced has 42.26 at 41.7, level with the best of the others (squish iterative, 42.25 at 1.98), and Production 42.39.

## CPU: BC3

On the corpus's one albedo texture with alpha (1024×1024), PSNR of the colours, and of the alpha:

| Encoder | Mpix/s | PSNR | PSNR-Y | SSIM | PSNR of alpha |
|---|---|---|---|---|---|
| slop Realtime | 381 | 41.00 | 43.26 | 0.9844 | 65.58 |
| slop Fast | 236 | 41.31 | 43.44 | 0.9845 | 68.77 |
| slop Balanced | 47.6 | 41.61 | 43.58 | 0.9845 | 74.13 |
| slop High | 12.7 | 41.86 | 43.70 | 0.9846 | 74.17 |
| slop Production | 5.42 | 41.88 | 43.70 | 0.9845 | 74.22 |
| etcpak default | 2,799 | 38.11 | 41.06 | 0.9795 | 56.48 |
| ispc_tc default | 751 | 40.30 | 42.78 | 0.9828 | 57.44 |
| rgbcx l5 | 94.7 | 40.96 | 43.15 | 0.9837 | 57.45 |
| zap rdo0 | 13.8 | 41.55 | 43.45 | 0.9841 | 58.53 |
| cvtt default | 9.86 | 40.81 | 43.10 | 0.9831 | 72.69 |
| rgbcx l10 | 8.47 | 41.55 | 43.47 | 0.9842 | 59.75 |
| squish cluster | 3.01 | 41.72 | 43.56 | 0.9842 | 65.50 |
| nvtt3 normal | 2.30 | 41.74 | 43.58 | 0.9843 | 70.08 |
| nvtt3 production | 1.78 | 41.77 | 43.61 | 0.9844 | 70.08 |
| cvtt best | 0.56 | 41.64 | 43.51 | 0.9841 | 72.69 |

- One image only: these numbers show where slop stands, not by how much.
- High and Production have the best colours (0.09 and 0.11 dB above nvtt3 production) and the best alpha. From
  Balanced up, slop's alpha is above every other encoder's (1.4 dB above cvtt's).
- Realtime is 0.70 dB above ispc_tc in the colours, and 8.1 dB in alpha, at half its speed.
- BC2 has no rival here either: texbench does not run it.

## CPU: BC4 and BC5

On the 60 masks (ORM roughness) for BC4 and the 60 normal maps for BC5:

| BC4 | Mpix/s | PSNR | SSIM |
|---|---|---|---|
| slop Realtime | 1,996 | 49.52 | 0.9967 |
| slop Fast | 862 | 50.19 | 0.9971 |
| slop Balanced | 108 | 50.68 | 0.9974 |
| slop High | 36.9 | 50.69 | 0.9974 |
| slop Production | 20.3 | 50.70 | 0.9974 |
| etcpak default | 2,961 | 44.52 | 0.9931 |
| ispc_tc default | 1,551 | 48.96 | 0.9961 |
| rgbcx fast | 449 | 48.43 | 0.9959 |
| stb_dxt default | 364 | 48.50 | 0.9959 |
| zap rdo0 | 136 | 50.04 | 0.9971 |
| squish default | 98.9 | 48.64 | 0.9959 |
| nvtt3 fastest | 28.0 | 49.89 | 0.9969 |
| cvtt default | 20.0 | 50.16 | 0.9970 |
| cmp default | 16.1 | 50.20 | 0.9971 |
| rgbcx hq | 5.47 | 48.70 | 0.9961 |
| nvtt3 production | 0.94 | 50.61 | 0.9974 |

| BC5 | Mpix/s | PSNR | SSIM | angle error |
|---|---|---|---|---|
| slop Realtime | 1,026 | 41.68 | 0.9950 | 1.09° |
| slop Fast | 368 | 42.39 | 0.9957 | 1.00° |
| slop Balanced | 17.3 | 43.08 | 0.9962 | 0.92° |
| slop High | 6.05 | 43.12 | 0.9962 | 0.92° |
| slop Production | 3.16 | 43.13 | 0.9962 | 0.92° |
| etcpak default | 1,497 | 38.74 | 0.9917 | 1.52° |
| ispc_tc default | 843 | 41.04 | 0.9943 | 1.13° |
| rgbcx fast | 230 | 40.97 | 0.9942 | 1.16° |
| stb_dxt default | 202 | 40.97 | 0.9942 | 1.15° |
| zap rdo0 | 69.5 | 41.81 | 0.9954 | 1.04° |
| squish default | 50.9 | 41.09 | 0.9942 | 1.14° |
| nvtt3 fastest | 14.3 | 42.27 | 0.9954 | 1.02° |
| cvtt default | 8.53 | 42.63 | 0.9957 | 0.97° |
| cmp default | 4.69 | 42.63 | 0.9957 | 0.98° |
| rgbcx hq | 2.11 | 41.77 | 0.9949 | 1.09° |
| nvtt3 production | 0.09 | 43.01 | 0.9962 | 0.93° |

- Production has the best PSNR in both. Only etcpak is faster than Realtime, and it is 5.0 dB (BC4) and 2.9 dB (BC5)
  below it.
- Realtime is 0.55 dB (BC4) and 0.64 dB (BC5) above ispc_tc, at 1.3× and 1.2× its speed.
- Fast is 0.16 and 0.59 dB above zap rdo0, at 6.4× and 5.3× its speed. BC5 Fast is also 0.13 dB above nvtt3 fastest
  at 26× its speed.
- Balanced is 0.08 dB above nvtt3 production in both, at 114× (BC4) and 194× (BC5) its speed, and BC5 Balanced 0.45 dB
  above cvtt default and cmp default, at 2.0× and 3.7× their speed.
- High and Production add 0.05 dB at most over Balanced, at about a third and a fifth of its speed.
- BC4's speed depends on the image: per image, Production runs from 2.8 to 667 Mpix/s, slowest on detailed blocks
  (38.3 dB) and fastest on near-flat ones (74.4 dB). It does not depend on the size: a 1024² crop of a 4K mask runs at
  about the speed of the whole image, while a 4K mask scaled down to 1K, more detailed per block, runs slower.

## CPU: BC6H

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

## CPU: BC7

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

On the Megascans 1K corpus (texbench, see [above](#cpu-megascans-1k-corpus)), PSNR (dB) at Mpix/s:

| Encoder | albedo | normal | orm |
|---|---|---|---|
| slop Realtime | 47.70 at 71.8 | 37.47 at 48.5 | 46.43 at 66.5 |
| slop Fast | 48.20 at 25.5 | 38.42 at 19.6 | 46.85 at 24.8 |
| slop Balanced | 48.49 at 9.37 | 38.64 at 8.85 | 47.36 at 9.70 |
| slop High | 48.61 at 3.37 | 38.96 at 3.24 | 47.74 at 3.47 |
| slop Production | 48.66 at 1.62 | 38.99 at 1.68 | 47.79 at 1.81 |
| basisu bc7f fast | 45.66 at 136 | 34.13 at 71.7 | 42.28 at 105 |
| bc7e ultrafast | 46.09 at 91.2 | 32.12 at 92.1 | 41.71 at 95.4 |
| basisu bc7f partial | 46.80 at 51.8 | 37.48 at 21.8 | 45.98 at 34.4 |
| bc7e veryfast | 47.98 at 11.2 | 36.58 at 10.4 | 44.91 at 11.1 |
| ispc_tc fast | 48.10 at 4.73 | 36.77 at 4.64 | 45.48 at 4.69 |
| bc7e slow | 48.31 at 4.09 | 38.29 at 3.85 | 47.03 at 4.01 |
| bc7e basic | 48.30 at 2.92 | 38.29 at 2.87 | 47.44 at 2.99 |
| ispc_tc slow | 48.27 at 0.50 | 38.79 at 0.50 | 47.44 at 0.50 |
| cvtt best | 48.64 at 0.044 | 38.96 at 0.044 | 47.68 at 0.044 |
| cmp q1.0 | 48.49 at 0.038 | 38.93 at 0.040 | 47.59 at 0.042 |
| nvtt3 production | 48.58 at 0.004 | 39.11 at 0.004 | 47.91 at 0.005 |

- Production has the best PSNR on albedo. nvtt3 production is ahead on normal and orm, by 0.12 dB, but Production is
  about 420× and 380× as fast (nvtt3 takes about 4 minutes per texture). Production scores above cvtt best everywhere, at 37–41× its speed.
- The encoders faster than Realtime (basisu bc7f fast, bc7e ultrafast, ispc_tc ultrafast, and bc7f default on albedo)
  are 1.1–5.4 dB below it. Realtime is 0.91 and 0.46 dB
  above basisu bc7f partial on albedo and orm at 1.4× and 1.9× its speed, and level with it on normal maps at 2.2×.
- Fast scores above bc7e veryfast everywhere (normal and orm: 1.8 and 1.9 dB above), at 1.9–2.3× its speed.
- Balanced scores above bc7e slow everywhere, at 2.3–2.4× its speed. On orm bc7e basic and ispc_tc slow are 0.08 dB
  above it, and on normal ispc_tc slow 0.15 dB. High is behind only nvtt3 production and cvtt best (by 0.04 dB on
  albedo and normal).
- Perceptual (+p, PSNR-Y) on albedo: Realtime is 0.16 dB above bc7e veryfast at 4.0× its speed. bc7e slow is 0.05 dB
  above Balanced (which is 1.35× as fast) and level with High at 2.0× its speed. cvtt best leads, 0.28 dB above
  Production, at 0.04 Mpix/s.

## GPU: BC1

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

## GPU: BC2 and BC3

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

## GPU: BC4 and BC5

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

## GPU: BC6H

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

## GPU: BC7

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

## Decoding

`slop::decode` against bcdec, one thread, by `slopbench decode`: every image encoded once by slop Realtime, then each
decoder timed into the same RGBA buffer (BC6H to RGBA32F), medians. The columns are slop's scalar decoder, its kernel of
each instruction set, and bcdec; `slop::decode` runs the AVX-512 kernel on this CPU. Every decoder gives the same bytes
on every block (bcdec's BC3 alpha taken from its precise BC4 path). Measured on the synthetic images only
(`tools/make_synthetic.py`), on a Ryzen 9 7950X, in Mpix/s:

| Format | scalar | SSE4.2 | AVX2 | AVX-512 | bcdec | slop::decode / bcdec |
|---|---:|---:|---:|---:|---:|---:|
| BC1 | 1,963 | 3,767 | 4,226 | 4,432 | 2,064 | 2.15× |
| BC2 | 1,473 | 2,629 | 3,745 | 3,613 | 1,317 | 2.74× |
| BC3 | 1,364 | 2,242 | 2,934 | 2,996 | 1,184 | 2.53× |
| BC4 | 2,645 | 5,700 | 9,167 | 8,173 | 1,941 | 4.20× |
| BC5 | 1,462 | 2,920 | 5,363 | 4,731 | 1,285 | 3.68× |
| BC6H | 112 | 594 | 757 | 714 | 170 | 4.22× |
| BC7 | 232 | 2,131 | 2,866 | 2,829 | 357 | 7.93× |

- On this Zen 4 CPU the AVX-512 kernel is about 10% slower than the AVX2 one on BC4 and BC5, its 512-bit permutes and
  the four 128-bit stores per block costing more than they save.
- The blocks are slop Realtime's, so the mix of BC6H and BC7 modes is that encoder's; other encoders' blocks may decode
  at other speeds.
- `--isas scalar,sse4.2` (or any of `scalar`, `sse4.2`, `avx2`, `avx512`) picks the columns.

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
& $sb decode --min-time 0.5                  # slop's decoders (scalar and each kernel) against bcdec: Mpix/s per format, fails if they differ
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
- Every encoder's output is decoded by `slop::decode`, which is checked byte for byte against bcdec (BC3 alpha against
  its precise path), so no encoder grades itself.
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
