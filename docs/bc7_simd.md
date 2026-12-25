# BC7 on SIMD vectors (0.7.0)

Version 0.7.0 runs the BC7 encoder on SIMD kernels, one for each instruction set, as BC1–BC6H already did: SSE4.2,
AVX2, AVX-VNNI, AVX-512 and AVX-512 VNNI (BC1–BC3 colour runs its AVX2 kernel with AVX-VNNI). Every kernel gives exactly the
bytes of 0.6.0's scalar encoder, for every block, tier, weighting and mode mask. The scalar encoder (src/bc7.cpp)
stays: it is the oracle the tests compare against, and it runs on x86-64 CPUs without SSE4.2.

After the first 0.7.0 kernel, a second pass took what the BC1 and BC6H kernels had and BC7's did not:
- the judge on 16-bit pairs, with integer totals and an XOR index flip;
- `vpermt2d` table reads in place of gathers;
- a partition ranking over each subset's pixel list;
- an AVX-VNNI kernel.

The bytes did not change. "Ideas from the other kernels" gives what each piece was worth.

This note covers four things:
- how the kernel is built;
- what it borrows from the other kernels, and what each idea was worth;
- what porting the scalar encoder turned up;
- what is left.

## Files

| File | What it holds |
|---|---|
| `src/bc7_kernel.hpp` | the kernel: `Simd`, `Group` (W blocks in the lanes), `Encoder` (a chunk's control flow), the writer |
| `src/bc7_kernel_{sse42,avx2,avxvnni,avx512,avx512vnni,default}.cpp` | one entry point each, compiled with that instruction set's flags |
| `src/bc7_tuning.hpp` | the tier constants, moved out of bc7.cpp so that both encoders read them |
| `src/bc7.hpp`, `src/bc7.cpp` | `KernelParams`, `encode_blocks_scalar`, `encode_blocks_with(Isa, …)`, the profile stages, the weight clamp |
| `tests/bc7_tests.cpp` | 0.6.0's golden hashes for every encoder, kernel against scalar block by block, the integer judge's bounds (weights summing to 16, blocks of 0 and 255), block independence, weights out of range |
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

A ranking estimates partition s for every lane at once, so the partition is the same in all lanes. `estimate_uniform`
uses that, and walks each subset's pixel list (`partition_lists`) instead of masking all 16 pixels per subset:
- A subset's moment sums add only its own pixels. Subset 0's sums are the block's totals minus the others'.
- The projections, and each subset's range, run over the subset's pixels in ascending order.
- The snapping error reads each pixel's subset from the table, instead of selecting per pixel.

The estimates keep their bits: a masked sum from +0 equals the sum that leaves the +0 terms out, and min and max over a
subset's pixels in ascending order make the same choices. The 8 lowest keys go in by a min and a max per slot. The keys
all differ (the partition is in their low bits), so this keeps the same keys as the scalar encoder's insertion. Each
estimate is kept by partition, and read back for the keys that stay.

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
- Two `madd16` (`pmaddwd`; `vpdpwssd` with VNNI) add the pairs (16p) · (−2 w x): R and B in one, G and A in the other.
- That gives 16 (e − Σ w x²) + k for each entry. One signed minimum over the entries picks both the least error and,
  on ties, the lowest index, as the scalar encoder does.

The kernel uses this in `evaluate_joint` (modes 0–3, 6 and 7) and `evaluate_split` (modes 4 and 5, both index sets).
With it, the float palette is not built at all. Other weights, perceptual among them, use the float judge. Both
judges give the same bytes.

The palette and the pixels come as the same 16-bit pairs:
- The endpoints are decoded as pairs (R, B) and (G, A), straight from a candidate's packed fields: a mask takes bytes
  0 and 2, and a shift and a mask take bytes 1 and 3. The p-bit and the widening shifts then act on both halves.
- Each entry is a + ((w (b − a) + 32) >> 6), on both halves at once (`vpmullw`, `vpaddw`, `vpsraw`). That equals the
  decoder's ((64 − w) a + w b + 32) >> 6, because 64 a is a multiple of 64 (BC6H's kernel uses the same identity).
  Every half stays below 2^15.
- The constant is two more `madd16` onto k: (16p) · (w p) for each pair.
- A pixel's pairs of −2 w x take one `vpmullw` per pair, and Σ w x² takes a `pmaddwd` of each pair with its weighted
  copy.
- The float judge converts the same integer pairs into its palette.

The tail of the judge works on integers and packed indices:
- With integer weights, each pixel's error stays an integer, alpha's term included. The block's total and the
  subsets' sums are integer sums, converted once. Every partial sum is below 2^24, so the float sums had these values.
- The indices are packed into nibbles first. A subset whose ends swap is flipped by one XOR with a nibble of `top` at
  each of its pixels, because top − k = top ^ k. The per-partition nibble masks come from a table.
- The index at a subset's anchor is read with one select per distinct anchor position. The 2-subset anchors take 4
  positions, and the 3-subset ones take 8 and 6, where a select per pixel took 15.
- A partition's lanes (its subset masks, anchors and nibble masks) are kept while the lanes' partitions stay
  (`lanes_of`). A fit judges several candidates of one partition, as do a refine and a climb.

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
- The second pass's rows (from "The palette as 16-bit pairs" on) were measured on the set without alpha (bc7,
  15.2 Mpix) instead. Each is the best of three runs (six for the lane cache), alternated with the build before it. The
  triples are Realtime / Fast / High.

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
| The palette as 16-bit pairs, a + ((w (b − a) + 32) >> 6) for two channels at once, its constant by `madd16` | BC6H (`evaluate_as`), BC1 (16-bit pairs) | `decoded_pairs`, `entry16`; both judges' palettes | the judge, uniform: 159 → 137, 391 → 351, 3415 → 3085 cycles (AVX2); 154 → 138, 368 → 336, 3496 → 3210 (AVX-512). Perceptual within 4% |
| The pixels as the same pairs: −2 w x by one `vpmullw` per pair, Σ w x² by `pmaddwd` | BC6H (`pack16`) | `load_pixels` | the load, uniform: 134 → 108, 231 → 191, 1099 → 929 (AVX2); AVX-512 unchanged (147 → 146) |
| Integer totals, the index flip as an XOR of packed nibbles, anchors read at their few positions | BC1 (packed indices), BC6H (XOR flip, integer totals) | both judges' tails | the judge, uniform: 136 → 129, 347 → 311, 3088 → 2714 (AVX2); 139 → 130, 344 → 310, 3224 → 2922 (AVX-512). Perceptual within 2% |
| `vpermt2d` table reads in place of gathers, and a partition's lanes kept while the partitions stay | BC6H (`lookup32`) | `lookup64` (AVX-512; gathers elsewhere), `PartLanes`, `lanes_of` | the judge, uniform High: 2803 → 2737 (AVX2), 2967 → 2842 (AVX-512). The cache gains only with AVX-512 |
| The ranking over each subset's pixel list, the 8 lowest keys by min and max | BC6H (`rank_shapes`) | `estimate_uniform`, `estimate_step` | the ranking (estimate partitions): 205 → 113, 1673 → 913, 10071 → 4861 (AVX2); 195 → 114, 1384 → 795, 7622 → 4096 (AVX-512) |
| A prefix tree over the pixel lists, each shared prefix summed once | BC6H (`ShapeWalk`) | not used: over the 64 two-subset partitions it takes 369 adds per moment against 466, about 2% of the ranking | — |
| An AVX-VNNI kernel (AVX2 with the VEX `vpdpwssd`) | BC6H | `bc7_kernel_avxvnni.cpp` | not measured: this Ryzen has no AVX-VNNI. Tested on it with the same code in EVEX encodings |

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

The runs vary by about 10% from pass to pass: other programs run on the machine. The tables are those of the second
pass. Each kernel ran alternately with 0.7.0's first kernel, and the scalar encoder (unchanged) in the same session.

Against 0.7.0's first kernels, the second pass runs 1.07–1.42× as fast, in both builds:
- the most at Fast and High with the uniform metric (1.25–1.42× without alpha), where the ranking and the integer judge
  take most of the time;
- the least with the perceptual metric at Realtime (1.07–1.11×), whose float judge gained only the shared parts;
- AVX2 and SSE4.2 more than AVX-512 (uniform, Fast: 1.38 and 1.42 against 1.28 in the native build).

### The native build (`SLOP_NATIVE=ON`)

The scalar column is 0.6.0's encoder, which `-march=native` lets the compiler vectorise for AVX-512. The same flag
applies to the kernels: on this CPU the AVX2 kernel of this build uses AVX-512's 32 vector registers and its mask
registers on 256-bit vectors. Its object has about 3,700 instructions that name a mask register (0.7.0's had about
6,000); the baseline build's has none.

| without alpha, uniform | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 41.9 | 58.1 | 85.4 | 83.1 | 83.2 |
| Fast | 15.4 | 19.7 | 30.4 | 31.3 | 31.5 |
| Balanced | 6.10 | 7.51 | 11.8 | 11.9 | 11.7 |
| High | 2.26 | 2.66 | 4.24 | 4.23 | 4.25 |
| Production | 1.08 | 1.32 | 2.15 | 2.07 | 2.13 |

| without alpha, perceptual | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 42.4 | 51.7 | 80.1 | 82.8 | 82.2 |
| Fast | 15.7 | 19.1 | 30.4 | 32.4 | 32.0 |
| Balanced | 5.81 | 6.11 | 9.96 | 9.97 | 9.66 |
| High | 2.13 | 2.32 | 3.76 | 3.74 | 3.75 |
| Production | 1.05 | 1.13 | 1.84 | 1.77 | 1.72 |

| with alpha, uniform | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 42.8 | 64.3 | 96.3 | 92.2 | 92.0 |
| Fast | 20.6 | 27.4 | 41.9 | 41.8 | 41.9 |
| Balanced | 4.88 | 5.60 | 8.91 | 9.00 | 8.99 |
| High | 3.16 | 3.81 | 5.91 | 5.66 | 5.68 |
| Production | 1.18 | 1.44 | 2.28 | 2.19 | 2.14 |

| with alpha, perceptual | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 42.9 | 52.5 | 81.2 | 84.5 | 85.5 |
| Fast | 22.2 | 24.9 | 38.9 | 39.8 | 40.2 |
| Balanced | 4.80 | 4.54 | 7.25 | 7.61 | 7.45 |
| High | 3.08 | 2.91 | 4.57 | 4.39 | 4.31 |
| Production | 1.14 | 1.13 | 1.79 | 1.68 | 1.69 |

### The baseline build (`SLOP_NATIVE=OFF`)

The scalar encoder is built for baseline x86-64 (SSE2), as it runs on the CPUs it serves. Each kernel is compiled for
its own instruction set alone, so these columns compare the instruction sets themselves.

| without alpha, uniform | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 21.8 | 51.1 | 79.3 | 80.1 | 80.8 |
| Fast | 6.18 | 17.6 | 28.4 | 30.5 | 30.9 |
| Balanced | 2.77 | 6.87 | 10.2 | 11.5 | 11.7 |
| High | 0.92 | 2.45 | 3.73 | 4.14 | 4.20 |
| Production | 0.49 | 1.21 | 1.85 | 2.00 | 2.03 |

| without alpha, perceptual | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 22.9 | 45.8 | 72.7 | 80.4 | 80.6 |
| Fast | 6.67 | 17.1 | 28.0 | 31.4 | 31.5 |
| Balanced | 2.66 | 5.55 | 8.50 | 9.92 | 9.94 |
| High | 0.89 | 2.13 | 3.27 | 3.66 | 3.68 |
| Production | 0.50 | 1.04 | 1.59 | 1.74 | 1.73 |

| with alpha, uniform | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 24.4 | 57.0 | 88.3 | 89.5 | 90.5 |
| Fast | 9.45 | 24.5 | 39.6 | 40.7 | 41.0 |
| Balanced | 2.23 | 5.12 | 8.03 | 8.65 | 8.79 |
| High | 1.54 | 3.42 | 5.17 | 5.30 | 5.39 |
| Production | 0.58 | 1.31 | 2.03 | 2.06 | 2.10 |

| with alpha, perceptual | scalar | SSE4.2 | AVX2 | AVX-512 | AVX-512 VNNI |
|---|---|---|---|---|---|
| Realtime | 23.8 | 46.9 | 75.2 | 84.1 | 84.4 |
| Fast | 10.3 | 22.5 | 36.8 | 39.9 | 39.8 |
| Balanced | 2.16 | 4.18 | 6.59 | 7.49 | 7.53 |
| High | 1.48 | 2.69 | 4.07 | 4.32 | 4.32 |
| Production | 0.56 | 1.05 | 1.62 | 1.67 | 1.67 |

### Through `slop::encode`

`slopbench run -j 0 --encoders slop --formats bc7` runs the whole corpus (photo, albedo, albedo_alpha, normal, orm and
synthetic) with one pinned worker per physical core. Compared with 0.6.0's run by `tools/compare_results.py`:
- all 760 results match, with 0 differences in any quality column;
- the speed ratio, new over old, is 1.89 at Realtime, 1.62 at Fast, 1.63 at Balanced, 1.50 at High and 1.59 at
  Production (the median over the 152 images of each tier).

The second pass, against 0.7.0's run in the same session:
- all 760 results match again, with 0 differences in any quality column;
- the speed ratio is 1.12 at Realtime, 1.28 at Fast, 1.16 at Balanced, 1.21 at High and 1.14 at Production.

The README has the speeds per category.

### What the tables show

- **With the uniform metric the kernels run about twice as fast as the native scalar encoder.** The AVX2 and AVX-512
  kernels reach 1.8–2.25× at every tier. With the perceptual metric they reach 1.4–2.1×. 0.7.0's first kernels gained
  most at Realtime (1.8–2×) and 1.3–1.7× from Fast up.
- **The baseline build gains the most.** There 0.6.0 ran the scalar encoder as SSE2 code on every CPU. Its kernels
  are 2.75–4.9× as fast as that (AVX2 and AVX-512).
- **SSE4.2 now mostly beats the native scalar encoder.** The SSE4.2 kernel runs at 0.94–1.5× the speed of the native
  scalar encoder, which the compiler vectorised for AVX-512 on this CPU. It is behind only with the perceptual metric
  on blocks with alpha, from Balanced up. Against the baseline scalar encoder, which is what a CPU with SSE4.2 alone
  ran before, it is 1.8–2.85× as fast.
- **What AVX-512 adds is mostly its registers and masks, not its width.**
  - In the baseline build, AVX-512 is 1–17% faster than AVX2 from Fast up (7–17% on the blocks without alpha), and
    1–12% at Realtime.
  - In the native build, where the AVX2 kernel already uses AVX-512's registers and masks on 256-bit vectors, the two
    are within about 7% either way. AVX2 is ahead with the uniform metric at Realtime and Production.
  - Zen 4 runs a 512-bit operation as two 256-bit halves, so the width saves instructions but little time.
- **VNNI gains nothing measurable over AVX-512.** The integer judge is only part of each stage, and `vpdpwssd` saves
  just two adds per palette entry and pixel.
- **The perceptual metric gains less.** It keeps the float judge.

## Stack

The library allocates nothing, so a call's working state is on the stack:
- The kernels keep a chunk's 128 `BlockState`s, about 190 KB, plus their lists and groups.
- A kernel call peaks at about 226 KB with SSE4.2, 251 KB with AVX2 and 293 KB with AVX-512 (both weightings, every
  tier). Through `slop::encode`, which stages the pixels of 256 blocks, an encode peaks at about 310 KB with AVX-512.
- The second pass added 1–4 KB of that: the ranking keeps each partition's two estimates per lane while it merges
  the keys (64 partitions, 8 KB with AVX-512), and drops a few smaller arrays. 0.7.0 peaked at 225, 249 and 290 KB,
  measured the same way (a painted stack, then the deepest byte written).
- The scalar encoder needs up to 104 KB.
- A chunk of 64 would save roughly 100 KB (half of the blocks' state and lists), but Production is then 9–18% slower
  (AVX2, AVX-512): the mode queues of the climbs are shorter.

This is now the largest stack use of any format: a thread that encodes BC7 needs about 310 KB of stack for it.

## What is left

These ideas keep the bytes:
- An integer `FieldScreen` in the climbs, which still screen moves with floats. Per pixel and entry it would take as
  many instructions as the float screen, so it needs a prototype first.
- Smaller `BlockState`s, or the rankings recomputed instead of kept, to cut the stack, or to allow a larger chunk.
- AVX-512's `load` stage, which costs more per block than AVX2's (146 against 108 cycles, uniform Realtime) and did
  not move with the 16-bit pairs.
- Small gains, measured or estimated, that were left out:
  - `vpermd` table reads with AVX2: its gathers cost little next to the pixel loops (the kept partition lanes gained
    nothing there).
  - The prefix walk over the pixel lists: about 2% of the ranking.
- The AVX-VNNI kernel, measured on a CPU that has it.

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
python tools/compare_results.py <new csv> <old csv>     # every quality column the same; speed is new / old
```

A build with `-DSLOP_NATIVE=OFF` passes the same golden hashes.
