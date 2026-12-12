#pragma once

#include <math.h>

// Windows vendored TUs force-include fused_override.h first; keep fma as hx_vendor_fma.
#if !defined(_WIN32)
#undef fma
#undef fmaf
#define fma(x, y, z) __builtin_fma((x), (y), (z))
#define fmaf(x, y, z) __builtin_fmaf((x), (y), (z))
#endif
