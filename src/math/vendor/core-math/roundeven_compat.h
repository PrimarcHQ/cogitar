#pragma once

#if defined(_WIN32)
#include <math.h>

// Clang may lower its builtin to roundeven, which the Windows CRT does not export.
static inline double roundeven_finite(double x) {
    double magnitude = fabs(x);
    double lower = floor(magnitude);
    double fraction = magnitude - lower;
    if (fraction > 0.5 || (fraction == 0.5 && fmod(lower, 2.0) != 0.0)) {
        lower += 1.0;
    }
    return copysign(lower, x);
}
#else
#define roundeven_finite(x) __builtin_roundeven(x)
#endif
