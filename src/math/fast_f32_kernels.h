#pragma once

#include "batch_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HX_FAST_UNARY(APPLY, prefix) \
    APPLY(prefix, sin) APPLY(prefix, cos) APPLY(prefix, tan) APPLY(prefix, asin) \
    APPLY(prefix, acos) APPLY(prefix, atan) APPLY(prefix, exp) APPLY(prefix, log)
#define HX_FAST_BINARY(APPLY, prefix) APPLY(prefix, atan2) APPLY(prefix, pow)

#ifdef __cplusplus
#define HX_FAST_F32_NOEXCEPT noexcept
#else
#define HX_FAST_F32_NOEXCEPT
#endif
#define HX_FAST_SCALAR_DECL(prefix, name) float prefix##name(float) HX_FAST_F32_NOEXCEPT;
#define HX_FAST_SCALAR_PAIR_DECL(prefix, name) float prefix##name(float, float) HX_FAST_F32_NOEXCEPT;
HX_FAST_UNARY(HX_FAST_SCALAR_DECL, cogitar_fast_scalar_)
HX_FAST_BINARY(HX_FAST_SCALAR_PAIR_DECL, cogitar_fast_scalar_)
#undef HX_FAST_SCALAR_DECL
#undef HX_FAST_SCALAR_PAIR_DECL
#undef HX_FAST_F32_NOEXCEPT

#define HX_FAST_BATCH_DECL(prefix, name) CogitarBatchF32 prefix##name;
#define HX_FAST_BATCH_PAIR_DECL(prefix, name) CogitarBatch2F32 prefix##name;
#define HX_FAST_DECLARE(prefix) \
    HX_FAST_UNARY(HX_FAST_BATCH_DECL, prefix) HX_FAST_BINARY(HX_FAST_BATCH_PAIR_DECL, prefix)
HX_FAST_DECLARE(cogitar_fast_v2_)
HX_FAST_DECLARE(cogitar_fast_v3_)
HX_FAST_DECLARE(cogitar_fast_v4_)
HX_FAST_DECLARE(cogitar_fast_neon_)
#undef HX_FAST_DECLARE
#undef HX_FAST_BATCH_DECL
#undef HX_FAST_BATCH_PAIR_DECL

#ifdef __cplusplus
}
#endif
