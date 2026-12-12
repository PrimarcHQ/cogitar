#pragma once

// Source properties force this header into every build; the FMA build must keep the instruction.
#if defined(COGITAR_HARDWARE_FMA_COPY)
#include "hardware_fma.h"
#else
#include "musl/fused.h"

#include <math.h>

// Include the CRT declarations first, then redirect only the vendored translation units.
#undef fma
#undef fmaf
#define fma hx_vendor_fma
#define fmaf hx_vendor_fmaf
#endif
