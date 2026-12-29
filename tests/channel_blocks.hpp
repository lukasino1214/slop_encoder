#pragma once

// Test data shared by the tests of the BC4/BC5 channel kernels (kernel_tests.cpp) and of the CUDA encoders
// (cuda_bc45_tests.cpp, cuda_bc23_tests.cpp): blocks of many kinds, the option sets, and the golden hashes both must reproduce.

#include "color_blocks.hpp"

namespace slop_test {
    // Blocks of many kinds for the channel kernels, each channel of a block its own kind: noise, gradients with
    // noise, two values, solid, mid values with some 0 and 255 (the 6-value mode's fixed entries), values around 128
    // (SNORM -128, -127 and 0), near-flat, and gradients with zeros.
    inline auto make_channel_blocks(u32 count, u32 seed) -> std::vector<u32> {
        std::vector<u32> pixels(static_cast<std::size_t>(count) * 16, 0);
        Lcg rng{seed};
        for(u32 b = 0; b < count; ++b) {
            u32* p = &pixels[static_cast<std::size_t>(b) * 16];
            for(u32 c = 0; c < 4; ++c) {
                const u32 kind = rng.next() % 8;
                const int v0 = rng.range(0, 255);
                const int v1 = rng.range(0, 255);
                const int dv = rng.range(-20, 20);
                for(u32 i = 0; i < 16; ++i) {
                    const int t = static_cast<int>(i % 4 + i / 4);
                    int v = 0;
                    switch(kind) {
                    case 0: v = rng.range(0, 255); break;
                    case 1: v = v0 + dv * t + rng.range(-3, 3); break;
                    case 2: v = rng.next() % 2 == 0 ? v0 : v1; break;
                    case 3: v = v0; break;
                    case 4: v = rng.next() % 4 == 0 ? (rng.next() % 2 == 0 ? 0 : 255) : v0 + rng.range(-10, 10); break;
                    case 5: v = 128 + rng.range(-2, 2); break;
                    case 6: v = v0 + rng.range(-1, 1); break;
                    default: v = rng.next() % 5 == 0 ? 0 : v0 + dv * t; break;
                    }
                    p[i] |= static_cast<u32>(v < 0 ? 0 : (v > 255 ? 255 : v)) << (8 * c);
                }
            }
        }
        return pixels;
    }

    struct ChannelConfig {
        Quality tier;
        bool snorm;
        u32 channel;
    };

    inline auto describe(const ChannelConfig& c) -> std::string {
        return std::string{slop::to_string(c.tier)} + (c.snorm ? " snorm" : " unorm") + " channel " + std::to_string(c.channel);
    }

    // R (BC4, BC5's first half) and A (BC3's alpha); G takes R's path.
    inline auto all_channel_configs() -> std::vector<ChannelConfig> {
        std::vector<ChannelConfig> configs;
        for(const Quality tier : all_qualities) {
            for(const bool snorm : {false, true}) {
                for(const u32 channel : {0u, 3u}) { configs.push_back({tier, snorm, channel}); }
            }
        }
        return configs;
    }

    // The channel kernels' hashes on make_channel_blocks(700, 7). The kernels write the bytes of version 0.4.0's scalar
    // encoder (tests/slop_tests.cpp checks that through the API); every change to them must keep these.
    inline constexpr Golden channel_golden[] = {
        {"realtime unorm channel 0", 0x254e664b33eb5625ull},
        {"realtime unorm channel 3", 0xae00c25553f95f52ull},
        {"realtime snorm channel 0", 0xa0f577a432c63a02ull},
        {"realtime snorm channel 3", 0x2dbcfb867dd0ed36ull},
        {"fast unorm channel 0", 0x88b2a5fea5c27307ull},
        {"fast unorm channel 3", 0xcfcf88852141e624ull},
        {"fast snorm channel 0", 0x15f92b64ce538af8ull},
        {"fast snorm channel 3", 0xa99b8e1185d19caaull},
        {"balanced unorm channel 0", 0xa5c0e42daa95fb51ull},
        {"balanced unorm channel 3", 0x529aebc137a72c28ull},
        {"balanced snorm channel 0", 0x4182b014749a780aull},
        {"balanced snorm channel 3", 0xc74ca50ed4191739ull},
        {"high unorm channel 0", 0x006a41eb8f6a4d29ull},
        {"high unorm channel 3", 0xd0d5987cf1ab3f0eull},
        {"high snorm channel 0", 0x9320f0ee7d5e1e90ull},
        {"high snorm channel 3", 0x4c0bea228ab3db7aull},
        {"production unorm channel 0", 0x55fef0cb10aeec31ull},
        {"production unorm channel 3", 0xd0d5987cf1ab3f0eull},
        {"production snorm channel 0", 0x4894dedb6a343d4aull},
        {"production snorm channel 3", 0x8b34dd4c7afda1e5ull},
    };
}
