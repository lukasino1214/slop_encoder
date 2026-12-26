// The passes for BC6H_SF16 with channel weights (bc6h_passes.cuh).

#include "bc6h_passes.cuh"

namespace slop::detail::bc6h::gpu {
    template void launch<true, true>(const Source&, const KernelParams&, const Work&, u8*, int, cudaStream_t);
}
