// Built with CXX_STANDARD 20 and no extensions: proves <slop/bc.hpp> needs nothing newer than C++20, and that a
// minimal program using it links and runs.

#include <slop/bc.hpp>

#include <cstdio>
#include <cstring>
#include <vector>

static_assert(slop::blocks_for(1) == 1 && slop::blocks_for(4) == 1 && slop::blocks_for(5) == 2 && slop::blocks_for(0xFFFFFFFFu) == 0x40000000u);
static_assert(slop::all_formats.size() == 10);
static_assert(slop::all_tiers.size() == 5 && slop::all_tiers.front() == slop::Tier::Realtime && slop::all_tiers.back() == slop::Tier::Production);
static_assert(slop::default_tier == slop::Tier::Balanced);

int main() {
    std::vector<std::uint8_t> pixels(8 * 8 * 4);
    for(std::size_t i = 0; i < pixels.size(); ++i) { pixels[i] = static_cast<std::uint8_t>(i * 7); }
    const slop::Surface surface{.pixels = pixels.data(), .width = 8, .height = 8};
    std::vector<std::uint8_t> out(slop::compressed_size(slop::Format::BC7, 8, 8));
    const slop::Status status = slop::encode(slop::Format::BC7, surface, out, {.tier = slop::Tier::Realtime});
    if(status != slop::Status::Ok || std::strcmp(slop::version(), "0.1.0") != 0) {
        std::printf("FAIL: %s\n", slop::status_text(status));
        return 1;
    }
    std::printf("slop %s: C++20 header OK\n", slop::version());
    return 0;
}
