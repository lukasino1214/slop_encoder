// bcdec: reference decoder for every BCn format. BC4/BC5 use the precise path (exact 8-bit rounding of the
// interpolated values, as the D3D spec describes), so encoders are not penalised by decoder approximations.
#define BCDEC_IMPLEMENTATION
#define BCDEC_BC4BC5_PRECISE
#include <bcdec.h>
