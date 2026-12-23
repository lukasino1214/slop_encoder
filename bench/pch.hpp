#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/format.h>
#include <libassert/assert.hpp>

#define s_cast static_cast
#define d_cast dynamic_cast
#define r_cast reinterpret_cast

namespace slopbench {
    inline namespace types {
        using u8 = std::uint8_t;
        using u16 = std::uint16_t;
        using u32 = std::uint32_t;
        using u64 = std::uint64_t;
        using usize = std::size_t;
        using b32 = u32;

        using i8 = std::int8_t;
        using i16 = std::int16_t;
        using i32 = std::int32_t;
        using i64 = std::int64_t;
        using isize = std::ptrdiff_t;

        using f32 = float;
        using f64 = double;
    }

    // Paths as UTF-8 text (for CSV, logs and messages) and back.
    inline auto path_to_utf8(const std::filesystem::path& path) -> std::string {
        const auto text = path.u8string();
        return {r_cast<const char*>(text.data()), text.size()};
    }

    inline auto utf8_to_path(std::string_view text) -> std::filesystem::path {
        return std::filesystem::path{std::u8string{r_cast<const char8_t*>(text.data()), text.size()}};
    }
}
