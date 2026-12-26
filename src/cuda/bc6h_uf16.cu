// The passes for BC6H_UF16 (bc6h_passes.cuh).

#include "bc6h_passes.cuh"

namespace slop::detail::bc6h::gpu {
    template void launch<false, false>(const Source&, const KernelParams&, const Work&, u8*, int, cudaStream_t);
}
