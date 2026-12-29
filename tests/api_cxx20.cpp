// Built with CXX_STANDARD 20 and no extensions: proves <slop/slop.hpp> needs nothing newer than C++20, and that a
// minimal program using it links and runs.

#include <slop/slop.hpp>

#include <cstdio>
#include <cstring>
#include <vector>

static_assert(slop::blocks_for(1) == 1 && slop::blocks_for(4) == 1 && slop::blocks_for(5) == 2 && slop::blocks_for(0xFFFFFFFFu) == 0x40000000u);
static_assert(slop::all_formats.size() == 10);
static_assert(slop::all_qualities.size() == 5 && slop::all_qualities.front() == slop::Quality::Realtime && slop::all_qualities.back() == slop::Quality::Production);
static_assert(slop::EncodeOptions{}.quality == slop::Quality::Balanced);

int main() {
    std::vector<std::uint8_t> pixels(8 * 8 * 4);
    for(std::size_t i = 0; i < pixels.size(); ++i) { pixels[i] = static_cast<std::uint8_t>(i * 7); }
    const slop::ImageView image{.pixels = pixels.data(), .width = 8, .height = 8};
    std::vector<std::uint8_t> out(slop::compressed_size(slop::Format::BC7, 8, 8));
    const slop::Status status = slop::encode(slop::Format::BC7, image, out, {.quality = slop::Quality::Realtime});
    if(status != slop::Status::Ok || std::strcmp(slop::version(), SLOP_VERSION_STRING) != 0) {
        std::printf("FAIL: %s\n", slop::to_string(status));
        return 1;
    }
    std::printf("slop_encoder %s (%s kernels): C++20 headers OK\n", slop::version(), slop::cpu_kernel());
    return 0;
}
