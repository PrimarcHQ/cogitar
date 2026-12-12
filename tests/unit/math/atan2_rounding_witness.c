#include <math.h>
#include <stdint.h>

typedef union { double f; uint64_t u; } d64u64;

#include "vendor/core-math/f64/tint.h"

void cogitar_ambiguous_atan2_rounding(void) {
    // An interval around 1 straddles an f64 midpoint with the low bit below it still uncertain.
    // Use a synthetic interval because a real atan2 input is not known to exhaust the table.
    const tint_t midpoint = {.h = UINT64_C(0x8000000000000400), .ex = 1};
    (void)tint_tod(&midpoint, 1, 1.0, 1.0);
}
