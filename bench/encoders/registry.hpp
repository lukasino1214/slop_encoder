#pragma once

#include <encoders/encoder.hpp>

namespace slopbench {
    // Every encoder compiled into this binary, in a fixed order.
    auto all_encoders() -> std::span<Encoder* const>;
    auto find_encoder(std::string_view name) -> Encoder*;
}
