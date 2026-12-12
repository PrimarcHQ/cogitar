#pragma once

#include <stdint.h>

// Evaluate the exceptional expression for its floating-point flags, but never
// return its platform-dependent sign or payload. Normal results need no check.
static inline float cogitar_nan32(float exceptional) {
    volatile float raised = exceptional;
    (void)raised;
    const union { uint32_t u; float f; } nan = {0x7fc00000u};
    return nan.f;
}

static inline double cogitar_nan64(double exceptional) {
    volatile double raised = exceptional;
    (void)raised;
    const union { uint64_t u; double f; } nan = {0x7ff8000000000000ull};
    return nan.f;
}
