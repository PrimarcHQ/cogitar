#pragma once

#include "cogitar/base/compiler.h"
#include "fast_f64_kernels.h"

#include <float.h>

#define HX_FAST_F64_INLINE static inline
#include "cogitar/math/detail/fast_f64_polynomials.inc"
#undef HX_FAST_F64_INLINE

#if HX_FAST_WIDTH == 1
#define HX_FAST_SCALAR(prefix, name) \
    double prefix##name(double x) { \
        return valid_##name(x) ? eval_##name(x) : cogitar_scalar_##name##_f64(x); \
    }
#define HX_FAST_PAIR(prefix, name) \
    double prefix##name(double a, double b) { \
        return valid_##name(a, b) ? eval_##name(a, b) : cogitar_scalar_##name##_f64(a, b); \
    }
HX_FAST64_UNARY(HX_FAST_SCALAR, cogitar_fast64_scalar_)
HX_FAST64_BINARY(HX_FAST_PAIR, cogitar_fast64_scalar_)
#undef HX_FAST_SCALAR
#undef HX_FAST_PAIR
#else
// Mixed blocks use scalar fast calls, so fallback remains per input under exact aliasing.
// Keeping the fallback out of line turns the main vector loop into a leaf function so
// constants stay in vector registers without spilling across iterations.
#define HX_FAST_VECTOR_IMPL(prefix, name) \
    static HX_NOINLINE void prefix##name##_tail(const double* in, double* out, size_t count) { \
        size_t i = 0; \
        for (; count - i >= HX_FAST_WIDTH; i += HX_FAST_WIDTH) { \
            const ff x = f_load(in + i); \
            if (m_all(valid_##name(x))) { \
                f_store(out + i, eval_##name(x)); \
            } else { \
                for (size_t lane = 0; lane < HX_FAST_WIDTH; ++lane) { \
                    out[i + lane] = cogitar_fast64_scalar_##name(in[i + lane]); \
                } \
            } \
        } \
        for (; i < count; ++i) out[i] = cogitar_fast64_scalar_##name(in[i]); \
    } \
    void prefix##name(const double* in, double* out, size_t count) { \
        size_t i = 0; \
        for (; count - i >= HX_FAST_WIDTH; i += HX_FAST_WIDTH) { \
            const ff x = f_load(in + i); \
            if (HX_EXPECT(!m_all(valid_##name(x)), 0)) { \
                prefix##name##_tail(in + i, out + i, count - i); \
                return; \
            } \
            f_store(out + i, eval_##name(x)); \
        } \
        if (HX_EXPECT(i < count, 0)) { \
            prefix##name##_tail(in + i, out + i, count - i); \
        } \
    }
#define HX_FAST_VECTOR(prefix, name) HX_FAST_VECTOR_IMPL(prefix, name)

#define HX_FAST_VECTOR_BRANCHLESS_NAN_IMPL(prefix, name, guard_expr) \
    static HX_NOINLINE void prefix##name##_tail(const double* in, double* out, size_t count) { \
        for (size_t i = 0; i < count; ++i) out[i] = cogitar_fast64_scalar_##name(in[i]); \
    } \
    void prefix##name(const double* in, double* out, size_t count) { \
        size_t i = 0; \
        const ff nan_v = f_from_bits(u_splat(UINT64_C(0x7ff8000000000000))); \
        for (; count - i >= HX_FAST_WIDTH; i += HX_FAST_WIDTH) { \
            const ff x = f_load(in + i); \
            f_store(out + i, f_select((guard_expr), eval_##name(x), nan_v)); \
        } \
        if (HX_EXPECT(i < count, 0)) { \
            prefix##name##_tail(in + i, out + i, count - i); \
        } \
    }
#define HX_FAST_VECTOR_BRANCHLESS_NAN(prefix, name, guard_expr) \
    HX_FAST_VECTOR_BRANCHLESS_NAN_IMPL(prefix, name, guard_expr)

#define HX_FAST_VECTOR_PAIR(prefix, name) \
    static HX_NOINLINE void prefix##name##_tail(const double* a, const double* b, double* out, \
                                                size_t count) { \
        size_t i = 0; \
        for (; count - i >= HX_FAST_WIDTH; i += HX_FAST_WIDTH) { \
            const ff x = f_load(a + i); \
            const ff y = f_load(b + i); \
            if (m_all(valid_##name(x, y))) { \
                f_store(out + i, eval_##name(x, y)); \
            } else { \
                for (size_t lane = 0; lane < HX_FAST_WIDTH; ++lane) { \
                    out[i + lane] = cogitar_fast64_scalar_##name(a[i + lane], b[i + lane]); \
                } \
            } \
        } \
        for (; i < count; ++i) out[i] = cogitar_fast64_scalar_##name(a[i], b[i]); \
    } \
    void prefix##name(const double* a, const double* b, double* out, size_t count) { \
        size_t i = 0; \
        for (; count - i >= HX_FAST_WIDTH; i += HX_FAST_WIDTH) { \
            const ff x = f_load(a + i); \
            const ff y = f_load(b + i); \
            if (HX_EXPECT(!m_all(valid_##name(x, y)), 0)) { \
                prefix##name##_tail(a + i, b + i, out + i, count - i); \
                return; \
            } \
            f_store(out + i, eval_##name(x, y)); \
        } \
        if (HX_EXPECT(i < count, 0)) { \
            prefix##name##_tail(a + i, b + i, out + i, count - i); \
        } \
    }

HX_FAST_VECTOR(HX_FAST_PREFIX, sin)
HX_FAST_VECTOR(HX_FAST_PREFIX, cos)
HX_FAST_VECTOR(HX_FAST_PREFIX, tan)
HX_FAST_VECTOR_BRANCHLESS_NAN(HX_FAST_PREFIX, asin, valid_asin(x))
HX_FAST_VECTOR_BRANCHLESS_NAN(HX_FAST_PREFIX, acos, valid_acos(x))
HX_FAST_VECTOR_BRANCHLESS_NAN(HX_FAST_PREFIX, atan, f_eq(x, x))
#define HX_FAST_VECTOR_EXP_IMPL(prefix) \
    static HX_NOINLINE void prefix##exp_tail(const double* in, double* out, size_t count) { \
        size_t i = 0; \
        for (; count - i >= HX_FAST_WIDTH; i += HX_FAST_WIDTH) { \
            const ff x = f_load(in + i); \
            if (m_all(valid_exp(x))) { \
                f_store(out + i, eval_exp(x)); \
            } else { \
                for (size_t lane = 0; lane < HX_FAST_WIDTH; ++lane) { \
                    out[i + lane] = cogitar_fast64_scalar_exp(in[i + lane]); \
                } \
            } \
        } \
        for (; i < count; ++i) out[i] = cogitar_fast64_scalar_exp(in[i]); \
    } \
    void prefix##exp(const double* in, double* out, size_t count) { \
        size_t i = 0; \
        for (; count - i >= HX_FAST_WIDTH; i += HX_FAST_WIDTH) { \
            const ff x = f_load(in + i); \
            if (HX_EXPECT(!m_all(valid_exp_fast(x)), 0)) { \
                prefix##exp_tail(in + i, out + i, count - i); \
                return; \
            } \
            f_store(out + i, eval_exp_fast(x)); \
        } \
        if (HX_EXPECT(i < count, 0)) { \
            prefix##exp_tail(in + i, out + i, count - i); \
        } \
    }
#define HX_FAST_VECTOR_EXP(prefix) HX_FAST_VECTOR_EXP_IMPL(prefix)
HX_FAST_VECTOR_EXP(HX_FAST_PREFIX)
#undef HX_FAST_VECTOR_EXP
#undef HX_FAST_VECTOR_EXP_IMPL
HX_FAST_VECTOR(HX_FAST_PREFIX, log)
HX_FAST64_BINARY(HX_FAST_VECTOR_PAIR, HX_FAST_PREFIX)
#undef HX_FAST_VECTOR_IMPL
#undef HX_FAST_VECTOR
#undef HX_FAST_VECTOR_BRANCHLESS_NAN_IMPL
#undef HX_FAST_VECTOR_BRANCHLESS_NAN
#undef HX_FAST_VECTOR_PAIR
#endif
