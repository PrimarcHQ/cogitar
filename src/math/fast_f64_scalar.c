#include <math.h>
#include <stdint.h>
#include <string.h>

#define HX_FAST_WIDTH 1
typedef double ff;
typedef uint64_t fu;
typedef int fm;

static inline ff f_splat(double x) { return x; }
static inline fu u_splat(uint64_t x) { return x; }
static inline ff f_add(ff a, ff b) { return a + b; }
static inline ff f_sub(ff a, ff b) { return a - b; }
static inline ff f_mul(ff a, ff b) { return a * b; }
static inline ff f_div(ff a, ff b) { return a / b; }
static inline ff f_madd(ff a, ff b, ff c) { return a * b + c; }
static inline ff f_sqrt(ff x) { return sqrt(x); }
static inline fm f_le(ff a, ff b) { return a <= b; }
static inline fm m_and(fm a, fm b) { return a && b; }
static inline fm u_eq(fu a, fu b) { return a == b; }
static inline ff f_select(fm m, ff yes, ff no) { return m ? yes : no; }
static inline fu u_and(fu a, fu b) { return a & b; }
static inline fu u_xor(fu a, fu b) { return a ^ b; }
static inline fu u_add(fu a, fu b) { return a + b; }
static inline fu u_shl52(fu value) { return value << 52; }
static inline fu u_shr52(fu value) { return value >> 52; }

static inline fu f_bits(ff value) {
    fu out;
    memcpy(&out, &value, sizeof out);
    return out;
}

static inline ff f_from_bits(fu bits) {
    ff out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

#include "fast_f64_body.h"
