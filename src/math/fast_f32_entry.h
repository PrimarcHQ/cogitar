#pragma once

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
#define HX_FAST_VECTOR(prefix, name) \
    void prefix##name(const float* in, float* out, size_t count) { \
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
    }
#define HX_FAST_VECTOR_PAIR(prefix, name) \
    void prefix##name(const float* a, const float* b, float* out, size_t count) { \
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
    }
HX_FAST_UNARY(HX_FAST_VECTOR, HX_FAST_PREFIX)
HX_FAST_BINARY(HX_FAST_VECTOR_PAIR, HX_FAST_PREFIX)
#undef HX_FAST_VECTOR
#undef HX_FAST_VECTOR_PAIR
#endif
