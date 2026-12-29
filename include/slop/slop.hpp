#pragma once

// slop_encoder: a BC1-BC7 texture encoder and decoder. This header is the whole CPU interface (C++20, no dependencies).
//
//   #include <slop/slop.hpp>
//
//   const slop::ImageView image{.pixels = rgba8, .width = width, .height = height};
//   std::vector<slop::u8> blocks(slop::compressed_size(slop::Format::BC7, width, height));
//   if(const slop::Status s = slop::encode(slop::Format::BC7, image, blocks, {.quality = slop::Quality::High}); s != slop::Status::Ok) {
//       std::puts(slop::to_string(s));
//   }
//
//   // And back (<slop/decode.hpp>):
//   std::vector<slop::u8> decoded(width * height * 4);
//   slop::decode(slop::Format::BC7, blocks, {.pixels = decoded.data(), .width = width, .height = height});
//
// <slop/mip.hpp> (included here) makes the mip levels to encode: downsample().
//
// The encoders for NVIDIA GPUs are in <slop/gpu.hpp> (CMake target slop::encoder_cuda).

#include <slop/base.hpp>
#include <slop/decode.hpp>
#include <slop/encode.hpp>
#include <slop/mip.hpp>
#include <slop/types.hpp>
