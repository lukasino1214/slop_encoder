# slop_encoder

A fast, high-quality BCn texture encoder for C++20: BC1 to BC7 on the CPU, and the same bytes on NVIDIA GPUs.

- **Every BCn format**: BC1, BC2, BC3, BC4 and BC5 (UNORM and SNORM), BC6H (UF16 and SF16) and BC7.
- **Five quality levels**, from Realtime to Production. In the benchmarks so far every level is on the speed/quality
  front against the other encoders ([performance](docs/performance.md)).
- **Mipmaps**: `downsample()` makes each level (Kaiser, Box or Mitchell; sRGB, normal maps, alpha coverage).
- **One function call.** No context to create, no allocation, no threads started, no exceptions.
- **The same bytes everywhere**: for the same input and options, on every CPU (SSE4.2, AVX2, AVX-512, picked at run
  time) and on the GPU.
- **No dependencies.** The headers need C++20 only, and of the standard library just `<cstddef>` and `<cstdint>`: the interface has its own `slop::span` and `slop::array`, and short type names (`slop::u8`, `u32`, `f32`, `usize`, ...).

```cpp
#include <slop/slop.hpp>

const slop::ImageView image{.pixels = rgba8, .width = width, .height = height};
std::vector<slop::u8> blocks(slop::compressed_size(slop::Format::BC7, width, height));
if(const slop::Status s = slop::encode(slop::Format::BC7, image, blocks, {.quality = slop::Quality::High}); s != slop::Status::Ok) {
    std::fprintf(stderr, "slop: %s\n", slop::to_string(s));
}
```

## Adding it to a project

With CMake (4.0 or newer), by any of these:

```cmake
# FetchContent
include(FetchContent)
FetchContent_Declare(slop_encoder GIT_REPOSITORY https://github.com/lukasino1214/slop_encoder.git GIT_TAG v0.8.0)
FetchContent_MakeAvailable(slop_encoder)

# CPM
CPMAddPackage("gh:lukasino1214/slop_encoder@0.8.0")

# An installed copy (cmake --install)
find_package(slop_encoder 0.8 REQUIRED)               # COMPONENTS cuda for slop::encoder_cuda

target_link_libraries(my_app PRIVATE slop::encoder)   # slop::encoder_cuda for the GPU encoder
```

Used as a subproject, it builds only the library, for the baseline of the target: no `-march=native`, benchmark or
tests unless you turn them on (see [Building](#building)). The one build dependency, the header-only xsimd, is fetched
at configure time and stays private.

## Encoding

`slop::encode(format, image, out, options)` encodes the whole image into `out`, which needs
`compressed_size(format, width, height)` bytes. Blocks are written in row-major order.

| Format | Pixel types it takes | Bytes per 4x4 block |
|---|---|---|
| `BC1` | `RGBA8_UNORM` | 8 |
| `BC2`, `BC3`, `BC7` | `RGBA8_UNORM` | 16 |
| `BC4_UNORM` (reads R), `BC5_UNORM` (R, G) | `RGBA8_UNORM` | 8, 16 |
| `BC4_SNORM`, `BC5_SNORM` | `RGBA8_SNORM` | 8, 16 |
| `BC6H_UF16`, `BC6H_SF16` | `RGBA16_FLOAT`, `RGBA32_FLOAT` | 16 |

- Pixels are always four interleaved channels, RGBA. `ImageView::row_pitch` is the bytes from one row to the next
  (0: packed). `accepts(format, type)` says whether a format takes a pixel type.
- Any width and height of at least 1. Edge blocks that reach past the image repeat its last column and row.
- sRGB or linear: the encoder works on the stored values. Pick the `_SRGB` format when you upload the blocks.

`EncodeOptions`:

| Field | Default | Meaning |
|---|---|---|
| `quality` | `Balanced` | `Realtime`, `Fast`, `Balanced`, `High` or `Production`. A higher level never spends less effort, and no block comes out worse. |
| `metric` | `Uniform` | `Uniform`: squared error per channel. `Perceptual`: luma-weighted, for colour textures. |
| `channel_weights` | `{1, 1, 1, 1}` | RGBA multipliers on the squared error. |
| `alpha` | `Blend` | What the alpha channel holds: `Opaque`, `Blend` or `Cutout` (below). |
| `alpha_cutoff` | `128` | `Cutout`: BC1 pixels with alpha below it become transparent black. |
| `bc1.allow_three_color` | `true` | Opaque BC1 blocks may use the 3-colour mode (endpoints and midpoint) where that lowers the error. Blocks with cut-out pixels always use it. |
| `bc7.mode_mask` | `0xFF` | The BC7 modes that may be used (bit m: mode m). |

`alpha`, per format:

| | `Opaque` (alpha unused) | `Blend` (alpha is data) | `Cutout` (alpha is a mask) |
|---|---|---|---|
| BC1 | opaque | opaque (BC1 has no partial alpha) | transparent black below `alpha_cutoff` |
| BC2, BC3 | alpha stored as 255 | alpha encoded | alpha encoded |
| BC7 | alpha read as 255: every bit serves colour (alpha may decode to 254) | alpha encoded, weighted by `channel_weights[3]` | alpha encoded |
| BC4, BC5, BC6H | no effect | no effect | no effect |

`Opaque` is for RGBX textures and those whose alpha is junk: the alpha bytes are replaced by 255 as the pixels are
read, so they never steer the search.

Errors come back as a `slop::Status` (`InvalidFormat`, `InvalidImage`, `UnsupportedPixelType`, `OutputTooSmall`,
`UnsupportedCpu`); `to_string()` turns one into words. `format_info()` gives a format's block size and channels.

### On several threads

The library never starts threads. To use several, encode bands of the image: views of the same pixels whose first row is
a multiple of 4. Each band gives exactly its slice of the whole image's blocks, so they join with no seams.

```cpp
const slop::u32 band = 64;                                          // pixel rows per band: a multiple of 4
const slop::usize row_bytes = slop::compressed_size(format, width, 4);  // one row of blocks
std::vector<std::jthread> threads;
for(slop::u32 y = 0; y < height; y += band) {
    threads.emplace_back([&, y] {
        const slop::u32 rows = std::min(band, height - y);
        const slop::ImageView part{.pixels = pixels + y * pitch, .width = width, .height = rows, .row_pitch = pitch};
        (void)slop::encode(format, part, slop::span<slop::u8>(blocks).subspan(y / 4 * row_bytes, slop::compressed_size(format, width, rows)), options);
    });
}
```

[examples/encode_image.cpp](examples/encode_image.cpp) is a whole program: it reads an image with stb_image, encodes
it to BC7 on every core and writes a .dds file. Build it with `-DSLOP_BUILD_EXAMPLES=ON`, then run
`slop_encode_image photo.png photo.dds high`.

## Mipmaps

`slop::downsample(image, out, options)` writes the next mip level of an image (4096 x 4096 to 2048 x 2048); `encode()`
then compresses each level. `out` is `mip_extent(width, 1)` x `mip_extent(height, 1)` pixels of the same type, and
`mip_count(width, height)` is the number of levels down to 1 x 1.

```cpp
const slop::MutableImageView next{.pixels = half_size.data(), .width = slop::mip_extent(width, 1), .height = slop::mip_extent(height, 1)};
slop::downsample(image, next, {.srgb = true});  // a colour texture: filtered in linear light, with Kaiser
```

| Field | Default | Meaning |
|---|---|---|
| `filter` | `Kaiser` | `Kaiser` (windowed sinc, width 3, alpha 4: the sharpest), `Box` (the average: no ringing, softer), `Mitchell` (a cubic between the two) |
| `edge` | `Clamp` | `Clamp` repeats the edge pixels; `Wrap` reads the other side, for tiling textures |
| `srgb` | `false` | RGBA8_UNORM colour in sRGB: filtered in linear light, or the levels come out too dark |
| `premultiply_alpha` | `false` | the colour is filtered weighted by alpha, so transparent pixels do not bleed into visible ones (input and output keep straight alpha) |
| `normal_map` | `false` | RGB is a vector (XYZ): filtered, then made unit length again |
| `alpha_cutoff`, `coverage` | `0`, `-1` | alpha-tested textures: the output's alpha is scaled so that the share of pixels with alpha at or above the cutoff stays `coverage`. Pass `alpha_coverage(level0, cutoff)` for every level of a chain. |

Which filter: `Kaiser` for colour (albedo), `Box` for masks, roughness and normal maps, `Mitchell` for HDR or where
Kaiser's slight ringing shows. Odd sizes are filtered at their true ratio (5 to 2 pixels), so no row or column is
dropped. Like `encode()`, it allocates nothing (about 160 KB of stack) and gives the same bytes on every CPU: the
SSE4.2, AVX2 and AVX-512 kernels do each value's float operations in the scalar order, and a NaN float output is
written as the positive quiet NaN. A level runs on one thread: a filter reads neighbouring rows, so bands cannot be
filtered apart. Run different images or textures on different threads instead. A 4096 x 4096 RGBA8 image takes about
80 ms with Kaiser, 55 ms with Mitchell and 45 ms with Box on one core of a Ryzen 9 7950X (sRGB adds under 10%).

## Decoding

`<slop/decode.hpp>` (included by `slop.hpp`) decodes every format back to RGBA pixels, on the CPU:

```cpp
std::vector<slop::u8> rgba(slop::usize{width} * height * 4);
const slop::MutableImageView out{.pixels = rgba.data(), .width = width, .height = height};
const slop::Status s = slop::decode(slop::Format::BC7, blocks, out);
```

| Format | Decodes to | Channels it does not store |
|---|---|---|
| `BC1`, `BC2`, `BC3`, `BC7` | `RGBA8_UNORM` | |
| `BC4_UNORM`, `BC5_UNORM` | `RGBA8_UNORM` | BC4 gives (R, 0, 0, 255), BC5 (R, G, 0, 255) |
| `BC4_SNORM`, `BC5_SNORM` | `RGBA8_SNORM` | as above, with A = 127 |
| `BC6H_UF16`, `BC6H_SF16` | `RGBA16_FLOAT`, `RGBA32_FLOAT` | A = 1.0 |

- The output is bit for bit what [bcdec](https://github.com/iOrange/bcdec) gives (BC4/BC5 with its precise path),
  except BC3 alpha: it uses the D3D rounding of BC4, the palette the encoder optimises for, where bcdec's BC3 truncates
  (at most one level apart).
- Only pixels inside `width × height` are written; row padding is left alone. `decodes_to(format, type)` says which
  pixel types a format decodes to. `decode_block()` decodes one block to 16 packed pixels.
- Invalid blocks decode as D3D says: BC7 with a mode byte of 0 to transparent black, the reserved BC6H modes to black.
- Threads: decode bands whose first row is a multiple of 4, as for `encode` (the header shows how).
- `blocks` shorter than `compressed_size(format, width, height)` is `Status::InputTooSmall`.
- It runs SIMD kernels (SSE4.2, AVX2 or AVX-512, picked at run time, the same bytes on each) and is 2–8× as fast as
  bcdec ([docs/performance.md](docs/performance.md#decoding)). Off x86-64, or without SSE4.2, it runs its scalar code.

## On NVIDIA GPUs

`<slop/gpu.hpp>` (target `slop::encoder_cuda`, built when CMake finds nvcc) has one encoder for every format. It gives
exactly the bytes of `slop::encode` for the same arguments, so a texture can be encoded on either.

```cpp
#include <slop/gpu.hpp>

slop::gpu::Encoder encoder;  // owns its device memory; keep it and reuse it
encoder.encode(slop::Format::BC7, image, blocks, {.quality = slop::Quality::High});  // host to host, blocking

const slop::gpu::DeviceImageView device_image{.pixels = device_pixels, .width = width, .height = height, .row_pitch = pitch};
encoder.encode_async(slop::Format::BC7, device_image, {device_blocks, size}, {.quality = slop::Quality::High}, stream);  // device to device
```

- An encoder runs on the CUDA device that is current when it is first used, and does one encode at a time: one encoder
  per thread or stream.
- `reserve()` allocates ahead, so that later encodes allocate nothing. `release()` frees the device memory.
- A failed CUDA call is `Status::GpuError`, and `last_error()` / `last_error_text()` say which.
- [examples/gpu_encode.cpp](examples/gpu_encode.cpp) encodes an image with both encoders and compares the bytes.

## What the library promises

- Every function is `noexcept`, and runs on the calling thread only.
- The CPU encoder allocates nothing. An encode uses up to about 310 KB of stack (BC7 with the AVX-512 kernels), so give
  threads with small stacks enough.
- The same input, options and version give the same bytes, on every CPU and on the GPU. (On the GPU, channel weights
  far out of the ordinary can give a few blocks another, valid encoding: `<slop/gpu.hpp>` says which.)
- On x86-64, BC1 to BC5 need SSE4.2 (every CPU made since about 2013). On an older CPU they return
  `Status::UnsupportedCpu`; BC6H and BC7 still work, with the same bytes. `cpu_kernel()` says which instruction set
  the encoders run on.
- The decoder allocates nothing either, and needs no particular CPU.
- Not done yet: rate-distortion optimisation (RDO), SIMD decoding off x86-64 (NEON) and file formats (DDS, KTX2).

## Performance

Measured with `slopbench` on a Ryzen 9 7950X and a GeForce RTX 4080 SUPER, against the encoders of a wider survey:

- **CPU, BC7**: Realtime runs at 71 Mpix/s per core on albedo textures, scoring above basisu bc7f; Fast scores above
  bc7e veryfast at 1.4–2.8× its speed; Production scores above cvtt best in four of five categories, at 23–38× its
  speed.
- **CPU, BC6H**: every level is on the speed/mPSNR front; Production scores above cvtt fast at about 10× its speed.
- **GPU**: for BC1, BC3, BC4, BC5, BC6H and BC7, every level is on the speed/PSNR front against NVTT 3, Compressonator
  and ANBC. BC7 Fast runs at 2,500 Mpix/s, 47× as fast as NVTT 3, with a higher PSNR.

[docs/performance.md](docs/performance.md) has the tables, the test images and how to run the benchmark.
[docs/internals.md](docs/internals.md) says what each quality level does and how the kernels run.

## Building

Requires CMake 4.0 or newer, Ninja, and Clang (clang-cl on Windows), MSVC or GCC. The CUDA encoder needs the CUDA
toolkit (and on Windows Visual Studio, whose cl.exe nvcc uses for the host code). ISPC is needed only for two of the
benchmark's reference encoders.

```powershell
cmake --preset clang-x86_64-windows-msvc -DSLOP_BUILD_TESTS=ON
cmake --build --preset clang-x86_64-windows-msvc-release
ctest --preset clang-x86_64-windows-msvc-release
cmake --install build/clang-x86_64-windows-msvc --config Release --prefix <dir>
```

A plain configure builds only the library. The tests, the benchmark and the CUDA encoders are opt-in: add
`-DSLOP_BUILD_TESTS=ON`, `-DSLOP_BUILD_BENCH=ON` and `-DSLOP_CUDA=ON` as needed.

Dependencies are fetched with CPM into `.cache/CPM` and pinned to tags or commits.

| Option | Default | Effect |
|---|---|---|
| `SLOP_NATIVE` | ON at top level | `-march=native` for everything. OFF: the target's baseline, and the kernels still use AVX2 / AVX-512 where the CPU has them (not with cl.exe) |
| `SLOP_BUILD_TESTS` | OFF | the unit tests |
| `SLOP_BUILD_BENCH` | OFF | slopbench and the reference encoders |
| `SLOP_BUILD_EXAMPLES` | OFF | the programs in `examples/` |
| `SLOP_INSTALL` | ON | the install rules and the CMake package `slop_encoder` |
| `SLOP_CUDA` | OFF | `slop::encoder_cuda`, its tests and `slopbench gpu` |
| `CMAKE_CUDA_ARCHITECTURES` | native | the GPUs to compile for. Name them for a binary that runs elsewhere, e.g. `75;80;86;89` |
| `BUILD_SHARED_LIBS` | OFF | build `slop::encoder` (and `slop::encoder_cuda`) as shared libraries |
| `SLOP_WITH_<NAME>` | ON | with `SLOP_BUILD_BENCH`, build one reference encoder of the benchmark: `ETCPAK`, `ISPC_TC`, `RGBCX`, `ZAP`, `BASISU_BC7F`, `BC7E` |
| `SLOP_KERNEL_PROFILE` | OFF | count cycles per stage of the kernels, printed by `slopbench kernels` (slower) |

```
include/slop/     the public headers: slop.hpp (types.hpp, encode.hpp, mip.hpp, decode.hpp) and gpu.hpp
src/              the library (C++26 inside); src/cuda/ the CUDA encoder
tests/            unit tests (doctest) and a C++20-only header check, with their CMakeLists.txt
examples/         example programs, and a find_package consumer
bench/            slopbench: corpus, timing, metrics, reports, reference-encoder adapters, and its CMake
                  (bench/CMakeLists.txt, bench/cmake/: dependencies and reference-encoder recipes)
tools/            fetch_assets.py, make_synthetic.py, summarize.py, compare_results.py
docs/             performance.md, internals.md, bc7_simd.md
```

## Licences of third-party code

All third-party code is fetched at configure time and none of it is vendored:
- **Library**: xsimd (BSD-3). It is header-only and private: programs that use `<slop/slop.hpp>` do not need it.
- **Benchmark harness**:
  - fmt, cxxopts, libassert (MIT);
  - wuffs (Apache-2.0);
  - tinyexr (BSD-3), stb (MIT / public domain);
  - bcdec (MIT / Unlicense);
  - FLIP (BSD-3).
- **Tests**: doctest (MIT), and bcdec to check the decoder.
- **Examples**: stb_image (MIT / public domain).
- **Reference encoders**:
  - etcpak (BSD-3);
  - ISPC Texture Compressor (MIT);
  - bc7enc_rdo, which provides rgbcx and bc7e (MIT / public domain);
  - zap (MIT);
  - Basis Universal (Apache-2.0).

Check each licence before redistributing anything.

## License

MIT, see [LICENSE](LICENSE). Third-party code keeps its own licence.
