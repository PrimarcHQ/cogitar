#pragma once

#include "cogitar/base/compiler.h"
#include "fast_f32_kernels.h"

#include <float.h>

#define HX_FAST_F32_INLINE static inline
#include "cogitar/math/detail/fast_f32_polynomials.inc"
#undef HX_FAST_F32_INLINE

#if HX_FAST_WIDTH == 1
#define HX_FAST_SCALAR(prefix, name) \
    float prefix##name(float x) { \
        return valid_##name(x) ? eval_##name(x) : cogitar_scalar_##name##_f32(x); \
    }
#define HX_FAST_PAIR(prefix, name) \
    float prefix##name(float a, float b) { \
        return valid_##name(a, b) ? eval_##name(a, b) : cogitar_scalar_##name##_f32(a, b); \
    }
HX_FAST_UNARY(HX_FAST_SCALAR, cogitar_fast_scalar_)
HX_FAST_BINARY(HX_FAST_PAIR, cogitar_fast_scalar_)
#undef HX_FAST_SCALAR
#undef HX_FAST_PAIR
#else
// A mixed block uses the scalar fast entry points before any aliased input is overwritten.
// Keeping the fallback out of line turns the main vector loop into a leaf function so
// constants stay in vector registers across iterations.
#define HX_FAST_VECTOR(prefix, name) \
    static HX_NOINLINE void prefix##name##_tail(const float* in, float* out, size_t count) { \
        size_t i = 0; \
        for (; count - i >= HX_FAST_WIDTH; i += HX_FAST_WIDTH) { \
            const ff x = f_load(in + i); \
            if (m_all(valid_##name(x))) { \
                f_store(out + i, eval_##name(x)); \
            } else { \
                for (size_t lane = 0; lane < HX_FAST_WIDTH; ++lane) { \
                    out[i + lane] = cogitar_fast_scalar_##name(in[i + lane]); \
                } \
            } \
        } \
        for (; i < count; ++i) out[i] = cogitar_fast_scalar_##name(in[i]); \
    } \
    void prefix##name(const float* in, float* out, size_t count) { \
        size_t i = 0; \
        for (; count - i >= 2 * HX_FAST_WIDTH; i += 2 * HX_FAST_WIDTH) { \
            const ff x0 = f_load(in + i); \
            const ff x1 = f_load(in + i + HX_FAST_WIDTH); \
            if (HX_EXPECT(!m_all(m_and(valid_##name(x0), valid_##name(x1))), 0)) { \
                prefix##name##_tail(in + i, out + i, count - i); \
                return; \
            } \
            const ff y0 = eval_##name(x0); \
            const ff y1 = eval_##name(x1); \
            f_store(out + i, y0); \
            f_store(out + i + HX_FAST_WIDTH, y1); \
        } \
        if (HX_EXPECT(i < count, 0)) { \
            prefix##name##_tail(in + i, out + i, count - i); \
        } \
    }
#define HX_FAST_VECTOR_PAIR(prefix, name) \
    static HX_NOINLINE void prefix##name##_tail(const float* a, const float* b, float* out, \
                                                size_t count) { \
        size_t i = 0; \
        for (; count - i >= HX_FAST_WIDTH; i += HX_FAST_WIDTH) { \
            const ff x = f_load(a + i); \
            const ff y = f_load(b + i); \
            if (m_all(valid_##name(x, y))) { \
                f_store(out + i, eval_##name(x, y)); \
            } else { \
                for (size_t lane = 0; lane < HX_FAST_WIDTH; ++lane) { \
                    out[i + lane] = cogitar_fast_scalar_##name(a[i + lane], b[i + lane]); \
                } \
            } \
        } \
        for (; i < count; ++i) out[i] = cogitar_fast_scalar_##name(a[i], b[i]); \
    } \
    void prefix##name(const float* a, const float* b, float* out, size_t count) { \
        size_t i = 0; \
        for (; count - i >= 2 * HX_FAST_WIDTH; i += 2 * HX_FAST_WIDTH) { \
            const ff x0 = f_load(a + i); \
            const ff y0 = f_load(b + i); \
            const ff x1 = f_load(a + i + HX_FAST_WIDTH); \
            const ff y1 = f_load(b + i + HX_FAST_WIDTH); \
            if (HX_EXPECT(!m_all(m_and(valid_##name(x0, y0), valid_##name(x1, y1))), 0)) { \
                prefix##name##_tail(a + i, b + i, out + i, count - i); \
                return; \
            } \
            const ff r0 = eval_##name(x0, y0); \
            const ff r1 = eval_##name(x1, y1); \
            f_store(out + i, r0); \
            f_store(out + i + HX_FAST_WIDTH, r1); \
        } \
        if (HX_EXPECT(i < count, 0)) { \
            prefix##name##_tail(a + i, b + i, out + i, count - i); \
        } \
    }
HX_FAST_UNARY(HX_FAST_VECTOR, HX_FAST_PREFIX)
HX_FAST_BINARY(HX_FAST_VECTOR_PAIR, HX_FAST_PREFIX)
#undef HX_FAST_VECTOR
#undef HX_FAST_VECTOR_PAIR
#endif
