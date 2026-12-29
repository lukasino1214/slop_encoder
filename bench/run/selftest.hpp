#pragma once

namespace slopbench {
    // Checks the metrics against known values and the baseline encoder + bcdec round trip, slop::decode against bcdec, BC7/BC6H decoding of
    // hand-built blocks, padding and the DDS writer. Prints one line per check; returns the number of failures.
    auto run_selftest() -> u32;
}
