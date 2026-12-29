// Built with CXX_STANDARD 20 and no extensions: proves <slop/slop.hpp> needs nothing newer than C++20, and that a
// minimal program using it links and runs.

#include <slop/slop.hpp>

#include <array>
#include <cstdio>
#include <cstring>
#include <span>
#include <type_traits>
#include <vector>

static_assert(slop::blocks_for(1) == 1 && slop::blocks_for(4) == 1 && slop::blocks_for(5) == 2 && slop::blocks_for(0xFFFFFFFFu) == 0x40000000u);
static_assert(slop::all_formats.size() == 10);
static_assert(slop::all_qualities.size() == 5 && slop::all_qualities.front() == slop::Quality::Realtime && slop::all_qualities.back() == slop::Quality::Production);
static_assert(slop::EncodeOptions{}.quality == slop::Quality::Balanced);
static_assert(slop::EncodeOptions{.channel_weights = {1, 2, 1, 1}}.channel_weights[1] == 2.0f);

// slop::span takes what std::span would, and only that: no const container into a mutable span.
static_assert(std::is_convertible_v<std::vector<slop::u8>&, slop::span<slop::u8>>);
static_assert(std::is_convertible_v<std::span<slop::u8>, slop::span<slop::u8>>);
static_assert(std::is_convertible_v<std::array<slop::u8, 4>&, slop::span<slop::u8>>);
static_assert(std::is_convertible_v<slop::u8 (&)[16], slop::span<slop::u8>>);
static_assert(std::is_convertible_v<slop::span<slop::u8>, slop::span<const slop::u8>>);
static_assert(std::is_convertible_v<const std::vector<slop::u8>&, slop::span<const slop::u8>>);
static_assert(!std::is_constructible_v<slop::span<slop::u8>, const std::vector<slop::u8>&>);
static_assert(!std::is_constructible_v<slop::span<slop::u8>, slop::span<const slop::u8>>);
static_assert(!std::is_constructible_v<slop::span<slop::u32>, std::vector<slop::u8>&>);
// And std::span takes a slop::span variable (not a temporary: that needs std::ranges::enable_borrowed_range, from <ranges>).
static_assert(std::is_convertible_v<slop::span<slop::u8>&, std::span<slop::u8>>);

constexpr auto span_works() -> bool {
    slop::array<slop::u32, 6> values = {1, 2, 3, 4, 5, 6};
    const slop::span<slop::u32> all = values;
    const slop::span<slop::u32> middle = all.subspan(1, 4);
    slop::u32 sum = 0;
    for(const slop::u32 v : middle) { sum += v; }
    return all.size() == 6 && middle.size() == 4 && middle[0] == 2 && sum == 14 && all.first(2)[1] == 2 && all.last(1)[0] == 6 && all.subspan(5).size() == 1 && !all.empty();
}
static_assert(span_works());
static_assert(slop::all_qualities.size() == 5);
static_assert(slop::mip_count(4096, 2048) == 13 && slop::mip_extent(4096, 1) == 2048);
static_assert(slop::MipOptions{}.filter == slop::MipFilter::Kaiser);
static_assert(slop::MutableImageView{}.row_pitch == 0 && slop::MutableImageView{}.type == slop::PixelType::RGBA8_UNORM);
static_assert(std::is_aggregate_v<slop::MutableImageView>);

int main() {
    std::vector<std::uint8_t> pixels(8 * 8 * 4);
    for(std::size_t i = 0; i < pixels.size(); ++i) { pixels[i] = static_cast<std::uint8_t>(i * 7); }
    const slop::ImageView image{.pixels = pixels.data(), .width = 8, .height = 8};
    std::vector<std::uint8_t> out(slop::compressed_size(slop::Format::BC7, 8, 8));
    const slop::Status status = slop::encode(slop::Format::BC7, image, out, {.quality = slop::Quality::Realtime});
    std::vector<std::uint8_t> half_size(4 * 4 * 4);
    const slop::MutableImageView next{.pixels = half_size.data(), .width = 4, .height = 4};
    const slop::Status mip = slop::downsample(image, next, {.srgb = true});
    if(status != slop::Status::Ok || mip != slop::Status::Ok || std::strcmp(slop::version(), SLOP_VERSION_STRING) != 0) {
        std::printf("FAIL: %s, %s\n", slop::to_string(status), slop::to_string(mip));
        return 1;
    }
    // And back (<slop/decode.hpp>, through <slop/slop.hpp>).
    std::vector<std::uint8_t> decoded(8 * 8 * 4);
    const slop::Status back = slop::decode(slop::Format::BC7, out, {.pixels = decoded.data(), .width = 8, .height = 8});
    if(back != slop::Status::Ok || !slop::decodes_to(slop::Format::BC7, slop::PixelType::RGBA8_UNORM)) {
        std::printf("FAIL: %s\n", slop::to_string(back));
        return 1;
    }
    std::printf("slop_encoder %s (%s kernels): C++20 headers OK\n", slop::version(), slop::cpu_kernel());
    return 0;
}
