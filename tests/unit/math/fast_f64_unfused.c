// Separate C linkage keeps the two builds' inline definitions from being merged.
#include "cogitar/math/detail/fast_f64_scalar.h"
#define HX_FAST_WIDTH 1
#define HX_FAST_F64_INLINE static inline
#include "cogitar/math/detail/fast_f64_polynomials.inc"

double unfused_leading(double r) {
    return exp_pade_start(r).leading;
}

double unfused_exp(double x) {
    return eval_exp(x);
}

double unfused_log(double x) {
    return eval_log(x);
}

double unfused_pow(double x, double y) {
    return eval_pow(x, y);
}
