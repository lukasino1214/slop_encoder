// The first passes and least squares of the BC7 encoder on CUDA, with channel weights of 0 and 1 (bc7_passes.cuh).

#include "bc7_passes.cuh"

namespace slop::detail::bc7::gpu {
    SLOP_BC7_REFINE(, true)
}
