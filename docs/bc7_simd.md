# BC7 on SIMD vectors (0.7.0)

Version 0.7.0 runs the BC7 encoder on SIMD kernels, one for each instruction set, as BC1–BC6H already did: SSE4.2,
AVX2, AVX-512 and AVX-512 VNNI (with AVX-VNNI it runs the AVX2 kernel, as BC1–BC5 do). Every kernel gives exactly the
bytes of 0.6.0's scalar encoder, for every block, tier, weighting and mode mask. The scalar encoder (src/bc7.cpp)
stays: it is the oracle the tests compare against, and it runs on x86-64 CPUs without SSE4.2.

This note covers four things:
- how the kernel is built;
- what it borrows from the other kernels, and what each idea was worth;
- what porting the scalar encoder turned up;
- what is left.

## Files

| File | What it holds |
|---|---|
| `src/bc7_kernel.hpp` | the kernel: `Simd`, `Group` (W blocks in the lanes), `Encoder` (a chunk's control flow), the writer |
| `src/bc7_kernel_{sse42,avx2,avx512,avx512vnni,default}.cpp` | one entry point each, compiled with that instruction set's flags |
| `src/bc7_tuning.hpp` | the tier constants, moved out of bc7.cpp so that both encoders read them |
| `src/bc7.hpp`, `src/bc7.cpp` | `KernelParams`, `encode_blocks_scalar`, `encode_blocks_with(Isa, …)`, the profile stages, the weight clamp |
| `tests/bc7_tests.cpp` | 0.6.0's golden hashes for every encoder, kernel against scalar block by block, block independence, weights out of range |
| `bench/run/kernels.cpp` | `slopbench kernels --modes bc7,bc7a`: Mpix/s of the scalar encoder and of every kernel, with a byte check |

## How it runs

### Block lanes, and a list per step

One block per vector lane: 4 blocks with SSE4.2, 8 with AVX2, 16 with AVX-512. A kernel call takes a chunk of up to
128 blocks.
- `Encoder` keeps each block's state between steps (`BlockState`, about 1.5 KB): its best candidate, its best per
  mode, the partitions and rotations it has tried, its rankings and its hill-climb summits.
- Each step of a stage first builds a `List` of the blocks that take it, in plain per-block code that copies the
  scalar encoder's gates: the error so far, opaque or alpha, solid, the mode mask, the partitions already tried.
- The list then runs W blocks at a time in a `Group`, one block per lane.

The lanes of a step all do the same work, so the vectors stay full however the blocks branch.

A step whose mode differs from block to block (least squares on each block's best candidate, the hill climbs) runs one
list per mode. Each list goes through a `template<u32 M, u32 X>` call (X: the index selection of mode 4), so the
mode's constants (subsets, index bits, p-bits, channel widths) are compile-time constants.

The order of the steps is the scalar encoder's, block by block. A lane only ever does its own block's work, in the
scalar order, so its candidates are judged in that order too. A block's bytes therefore depend neither on the vector
width nor on the other blocks of the call.

### Rankings in eight slots

The scalar encoder ranks the partitions of each kind (two subsets with 3-bit or 2-bit indices, three subsets with
3-bit or 2-bit) by an estimate of their error. It grows each ranking as stages ask for more. The kernel keeps only the
8 lowest keys of each ranking (`Partial`, `Ranked`): no stage fits more than 8 partitions per mode, which
`bc7_kernel.hpp` checks at compile time. It never stores the scalar encoder's 64-entry estimates. The idea comes from
BC6H's kernel, which keeps a block's state per shape in 12 rank slots.

A partition's estimate, and the principal lines of its subsets, depend only on the block and the partition. So the
kernel recomputes a partition's lines when it fits that partition, instead of caching them.

### Hill climbs in block lanes, refilled

The climbs also run one block per lane. For each climb rank, the blocks are sorted into 11 queues, and each queue runs
in one `Group`:
- modes 0 to 7;
- mode 4 with index selection 1;
- modes 6 and 7 on blocks with alpha, whose climbs also move the alpha field.

A lane whose climb has ended takes the queue's next block at the end of a cycle of steps (a sweep: each field's moves,
then the p-bit flips). A climb ends when a full cycle keeps nothing, or after 16 sweeps (`hill_climb_sweeps`). Climbs
end after different numbers of sweeps, and refilling at the sweep boundaries keeps the lanes busy. `refill()` stores the finished lane's state, loads the new block's
pixels, and starts its climb from its best candidate of that mode.

BC6H's kernel climbs differently, one block at a time with its 16 pixels in the lanes (`Climber`). The plan was to do
the same. It was dropped, for two reasons:
- **The scalar encoder already climbs on 16-pixel vectors.** 0.6.0's encoder was written for the compiler to
  vectorise over the 16 pixels. A pixel-lane climber would only have matched it, as the BC6H README notes for BC6H's
  climbs.
- **Lane use was much better than estimated.** The plan estimated about 10% of lanes in use, with the lanes of one
  W-block group spread over about 5 modes. A queue spans the whole chunk, though, not one group, so each mode's queue
  has enough blocks. Measured before refill, 55% of the climb lanes were in use with AVX2 and 40% with AVX-512. The
  other groups were 80–90% full.

### The judge with integer weights

If every channel weight is an integer and they sum to at most 16, every squared error is an integer below 2^24
(`KernelParams::integer_weights`). That holds for the uniform metric (1, 1, 1, 1), and also for (1, 1, 1, 0), the
weights slopbench gives BC7 for a source without alpha. A float holds such an integer exactly, so integer arithmetic
gives the float judge's bits.

For a palette entry p and a pixel x, the error is e = Σ w p² − 2 Σ w p x + Σ w x². The last term is the same for every
entry, so the judge adds it once, after the minimum. The rest is computed per entry:
- Each entry starts from a constant, 16 Σ w p² + k: the sum shifted up 4 bits, with the entry's index k below it.
- Two `madd16` (`pmaddwd`; `vpdpwssd` with VNNI) add the pairs (16p) · (−2 w x): R and G in one, B and A in the other.
- That gives 16 (e − Σ w x²) + k for each entry. One signed minimum over the entries picks both the least error and,
  on ties, the lowest index, as the scalar encoder does.

The kernel uses this in `evaluate_joint` (modes 0–3, 6 and 7) and `evaluate_split` (modes 4 and 5, both index sets).
With it, the float palette is not built at all. Other weights, perceptual among them, use the float judge. Both
judges give the same bytes.

### The writer

The kernel packs each block's bits itself (`write_block<M>`, `Bits128`, `index_stream<b>`), with the same layout as
bc7.cpp's writer. 0.7.0's first kernel copied each block out to the scalar writer's structure (`write_raw`) instead.

### The weights

Both encoders now read each weight through `bc7::usable_weight`:
- 0 for NaN and for negative weights;
- 2^96 for weights above 2^96, which keeps every error of a block finite;
- every other weight as it is.

See "Found while porting" for why.

## Ideas from the other kernels

The table gives each idea, where it came from, how BC7 uses it, and what it was worth:
- Numbers are for the alpha set of `assets_quick` (bc7a, 1.11 Mpix) with the uniform metric, on one thread of a
  Ryzen 9 7950X.
- Cycles are per block, from a `SLOP_KERNEL_PROFILE` build. That build is slower, and its timings vary by about 10%
  from run to run.
- Pairs are AVX2 / AVX-512 unless the row says otherwise.

| Idea | From | In BC7 | Measured |
|---|---|---|---|
| One block per lane, and lists that pack only the blocks that take a step | BC1–BC3 (passes over runs of blocks), BC6H (per-lane masks) | every stage, and the climbs | groups 80–90% full |
| A kernel per instruction set, one header compiled several times, `kernel_prelude.hpp`'s rules, `slop_kernel_objects` | BC1–BC6H | five entry files; the object check now covers `bc7_kernel_*` | — |
| Twins of the scalar functions, with the same arithmetic in the same order | BC6H | every function the kernel runs | the bytes of 0.6.0 |
| A masked sum from +0 has the bits of the scalar encoder's 0 · v products | BC6H (`rank_shapes`) | the estimates' moment sums, the subset sums | selects and masks, not multiplies |
| Rank slots, not full rankings | BC6H (12 shape slots) | 8 keys per ranking; lines recomputed, not cached | no line cache, which would take about 98 KB with AVX-512 |
| Exact integer judge with `pmaddwd` / `vpdpwssd` | BC1 (index selection), BC6H | `evaluate_joint`, `evaluate_split` | Realtime's judge, AVX2 / AVX-512 VNNI: 155 / 147 cycles uniform (integer), 329 / 263 perceptual (float). Production's judge, AVX2: 18.7k → 12.3k cycles |
| Row loads and a transpose for the pixels | BC1 | `load_pixels` | — |
| Climb one block at a time, its pixels in the lanes | BC6H (`Climber`) | not used: the climbs run in block lanes | the first block-lane climbs (chunk 64): Production 1.35 / 1.20 Mpix/s, against the scalar's 1.17 |
| A lane takes new work when its climb ends | (new) | the climbs | Production 1.46 / 1.46 → 1.55 / 1.53 Mpix/s (profile build) |
| A chunk large enough that each mode's queue fills its vectors | BC1 / BC6H (runs of 256 blocks) | 128 blocks | Production, release: chunk 64 1.40 / 1.27 Mpix/s, chunk 128 1.54 / 1.55 |
| Write the block's bits in the kernel | (new) | `write_block<M>` | store 230 → 32 cycles |
| AVX2 inside the AVX-512 kernels | BC4/BC5 | not used: in the baseline build, AVX-512 is 4–21% faster than AVX2 from Fast up | see the speed tables |
| Sort the blocks so that a vector's lanes branch alike | BC6H (`order_by_span`) | not needed: the step lists already pack blocks by branch | — |

## Found while porting

- **`alpha255_sum` is never set.** `Block::alpha255_sum` (src/bc7.cpp) is meant to hold the error of forcing alpha to
  255, and `useful(m)` was meant to skip modes 0–3 (which have no alpha) when that error alone is over the best. The
  field is never assigned, so `useful()` for modes 0–3 is just `best.error > 0`. On blocks with alpha, the encoder
  tries modes 0–3 even when they cannot win. That costs time and never makes the output worse: a candidate replaces
  the best only when its error is lower. The kernel mirrors this, because fixing it would change bytes. Fewer modes
  reach `mode_best`, and that changes which modes the climbs and least squares start from.
- **Dead code.** `lines_of()` always took the estimate path: every partition the encoder fits comes from a ranking,
  and so it has been estimated. The `principal_axis` branch, its caches (`lines2`, `lines3`, `have2`, `have3`, about
  10 KB of stack) and `refine_modes()` could not run. They are gone. The golden hashes did not change.
- **Huge or infinite weights.** 0.6.0 used the weights as given. With a weight above about 1e31 (or infinite, or NaN),
  a block could have no candidate with a finite error. It then got uninitialised bytes, or the encoder crashed.
  - Through `slop::encode`, NaN and infinite weights already became 0, but a finite weight above about 1e31 got
    through.
  - A probe gave every weight `FLT_MAX`: 200 blocks of 200 had no finite error. At 1e30 none did.
  - Weights are now clamped as `usable_weight` says. Below 2^96 the bytes are those of 0.6.0, and the tests check
    every encoder at the edges.
- **A stale comment.** One line in bc7.cpp ended with half of a removed comment (`// two subsets, by the scatter off
  the subsets' axes alone`). It is gone.

## Speed

Mpix/s, measured as follows:
- `slopbench kernels --modes bc7,bc7a --weighting uniform,perceptual --min-runs 2 --core 4` on `assets_quick`;
- 15.2 Mpix of BC7 blocks from the images without alpha (alpha weight 0), and 1.1 Mpix from the images with alpha;
- one thread on a Ryzen 9 7950X, best of two passes;
- every column gives the same bytes, those of 0.6.0, and `kernels` checks it.

The runs vary by about 10% from pass to pass: other programs run on the machine.

### The native build (`SLOP_NATIVE=ON`)

The scalar column is 0.6.0's encoder, which `-march=native` lets the compiler vectorise for AVX-512. The same flag
applies to the kernels: on this CPU the AVX2 kernel of this build uses AVX-512's 32 vector registers and its mask
registers on 256-bit vectors. Its object has about 6,000 instructions that name a mask register; the baseline build's
has none.

| without alpha, uniform | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 42.1 | 48.6 | 76.2 | 77.5 | 77.2 |
| Fast | 14.3 | 13.0 | 22.6 | 23.8 | 24.8 |
| Balanced | 6.09 | 5.98 | 9.95 | 10.4 | 10.4 |
| High | 2.25 | 1.83 | 3.13 | 3.40 | 3.44 |
| Production | 1.05 | 1.00 | 1.70 | 1.78 | 1.78 |

| without alpha, perceptual | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 38.1 | 44.8 | 71.4 | 72.1 | 75.9 |
| Fast | 16.2 | 13.9 | 23.3 | 25.7 | 25.8 |
| Balanced | 5.63 | 5.15 | 8.23 | 8.68 | 8.95 |
| High | 2.19 | 1.70 | 2.87 | 3.10 | 3.12 |
| Production | 1.07 | 0.94 | 1.58 | 1.58 | 1.57 |

| with alpha, uniform | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 43.4 | 54.6 | 85.1 | 85.7 | 86.1 |
| Fast | 20.6 | 19.9 | 32.6 | 35.1 | 35.0 |
| Balanced | 5.01 | 4.24 | 7.05 | 7.64 | 7.56 |
| High | 3.16 | 3.04 | 4.98 | 4.94 | 4.98 |
| Production | 1.18 | 1.12 | 1.79 | 1.88 | 1.82 |

| with alpha, perceptual | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 42.6 | 47.4 | 75.3 | 79.8 | 79.9 |
| Fast | 22.1 | 19.7 | 32.1 | 34.5 | 34.3 |
| Balanced | 4.83 | 3.66 | 6.07 | 6.69 | 6.68 |
| High | 3.06 | 2.50 | 4.10 | 4.05 | 3.88 |
| Production | 1.16 | 0.96 | 1.60 | 1.56 | 1.55 |

### The baseline build (`SLOP_NATIVE=OFF`)

The scalar encoder is built for baseline x86-64 (SSE2), as it runs on the CPUs it serves. Each kernel is compiled for
its own instruction set alone, so these columns compare the instruction sets themselves.

| without alpha, uniform | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 20.9 | 39.9 | 67.3 | 64.7 | 72.6 |
| Fast | 5.80 | 11.8 | 20.4 | 23.4 | 23.9 |
| Balanced | 2.70 | 4.99 | 7.97 | 9.67 | 9.67 |
| High | 0.90 | 1.66 | 2.83 | 3.33 | 3.41 |
| Production | 0.47 | 0.92 | 1.50 | 1.70 | 1.71 |

| without alpha, perceptual | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 22.6 | 38.6 | 63.5 | 75.5 | 74.3 |
| Fast | 6.54 | 12.3 | 21.6 | 25.0 | 25.2 |
| Balanced | 2.69 | 4.57 | 7.42 | 8.86 | 8.96 |
| High | 0.90 | 1.57 | 2.68 | 3.12 | 3.15 |
| Production | 0.47 | 0.84 | 1.37 | 1.53 | 1.40 |

| with alpha, uniform | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 23.6 | 45.8 | 78.3 | 82.0 | 84.0 |
| Fast | 9.21 | 17.3 | 30.1 | 33.9 | 33.9 |
| Balanced | 2.12 | 3.55 | 6.42 | 7.19 | 7.34 |
| High | 1.48 | 2.64 | 4.32 | 4.79 | 4.89 |
| Production | 0.56 | 1.03 | 1.70 | 1.77 | 1.84 |

| with alpha, perceptual | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 23.5 | 41.5 | 70.0 | 79.3 | 79.6 |
| Fast | 10.1 | 17.3 | 30.4 | 34.2 | 34.0 |
| Balanced | 2.09 | 3.30 | 5.60 | 6.64 | 6.64 |
| High | 1.41 | 2.25 | 3.64 | 4.04 | 4.03 |
| Production | 0.53 | 0.86 | 1.44 | 1.53 | 1.54 |

### Through `slop::encode`

`slopbench run -j 0 --encoders slop --formats bc7` runs the whole corpus (photo, albedo, albedo_alpha, normal, orm and
synthetic) with one pinned worker per physical core. Compared with 0.6.0's run by `tools/compare_results.py`:
- all 760 results match, with 0 differences in any quality column;
- the speed ratio, new over old, is 1.89 at Realtime, 1.62 at Fast, 1.63 at Balanced, 1.50 at High and 1.59 at
  Production (the median over the 152 images of each tier).

The README has the speeds per category.

### What the tables show

- **The kernels gain most at Realtime.** There the AVX2 and AVX-512 kernels run 1.8–2× as fast as the native scalar
  encoder. From Fast up the gain is 1.3–1.7×. At Production the hill climbs take about half of the time (in the
  profile build), and the scalar encoder already ran those on 16-pixel vectors.
- **The baseline build gains the most.** There 0.6.0 ran the scalar encoder as SSE2 code on every CPU. Its kernels
  are 3–4× as fast as that.
- **SSE4.2 about matches the native scalar encoder.** The SSE4.2 kernel runs at 0.8–1.25× the speed of the native
  scalar encoder, which the compiler vectorised for AVX-512 on this CPU. Against the baseline scalar encoder, which is
  what a CPU with SSE4.2 alone ran before, it is 1.7–2× as fast.
- **What AVX-512 adds is mostly its registers and masks, not its width.**
  - In the baseline build, AVX-512 is 4–21% faster than AVX2 from Fast up (13–21% on the blocks without alpha).
  - In the native build, where the AVX2 kernel already uses AVX-512's registers and masks on 256-bit vectors, the
    512-bit kernels gain at most about 10%.
  - Zen 4 runs a 512-bit operation as two 256-bit halves, so the width saves instructions but little time.
  - At Realtime the baseline build's AVX-512 kernel ranges from 4% slower than AVX2 to 19% faster.
- **VNNI gains nothing measurable over AVX-512.** The integer judge is only part of each stage, and `vpdpwssd` saves
  just two adds per palette entry and pixel.
- **The perceptual metric gains less.** It keeps the float judge.

## Stack

The library allocates nothing, so a call's working state is on the stack:
- The kernels keep a chunk's 128 `BlockState`s, about 190 KB, plus their lists and groups.
- A kernel call peaks at about 225 KB with SSE4.2, 250 KB with AVX2 and 290 KB with AVX-512 (both weightings, every
  tier). Through `slop::encode`, which stages the pixels of 256 blocks, an encode peaks at about 306 KB with AVX-512.
- The scalar encoder needs up to 104 KB.
- A chunk of 64 would save roughly 100 KB (half of the blocks' state and lists), but Production is then 9–18% slower
  (AVX2, AVX-512): the mode queues of the climbs are shorter.

This is now the largest stack use of any format: a thread that encodes BC7 needs about 310 KB of stack for it.

## What is left

These ideas keep the bytes:
- An integer `FieldScreen` in the climbs, which still screen moves with floats.
- Smaller `BlockState`s, or the rankings recomputed instead of kept, to cut the stack, or to allow a larger chunk.

These would change the bytes:
- Fixing `useful()` (`alpha255_sum`), which would save time on blocks with alpha.
- Rankings built over all 64 partitions at once, instead of growing as the stages ask.
- An integer judge for weights that are not integers (perceptual), by rounding them to integers.
- RDO.

## Checking it

```powershell
ctest --preset clang-x86_64-windows-msvc-release        # slop_bc7_tests: golden hashes of every encoder, and the rest
& $sb kernels --assets assets_quick --modes bc7,bc7a --weighting uniform,perceptual   # no "!" (bytes differ)
& $sb run -j 0 --encoders slop --formats bc7
python tools/compare_results.py <0.6.0 csv> <0.7.0 csv>  # every quality column the same
```

A build with `-DSLOP_NATIVE=OFF` passes the same golden hashes.
