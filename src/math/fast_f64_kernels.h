#pragma once

#include "batch_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HX_FAST64_UNARY(APPLY, prefix) \
    APPLY(prefix, sin) APPLY(prefix, cos) APPLY(prefix, tan) APPLY(prefix, asin) \
    APPLY(prefix, acos) APPLY(prefix, atan) APPLY(prefix, exp) APPLY(prefix, log)
#define HX_FAST64_BINARY(APPLY, prefix) APPLY(prefix, atan2) APPLY(prefix, pow)

#define HX_FAST64_SCALAR_DECL(prefix, name) double prefix##name(double);
#define HX_FAST64_SCALAR_PAIR_DECL(prefix, name) double prefix##name(double, double);
HX_FAST64_UNARY(HX_FAST64_SCALAR_DECL, cogitar_fast64_scalar_)
HX_FAST64_BINARY(HX_FAST64_SCALAR_PAIR_DECL, cogitar_fast64_scalar_)
#undef HX_FAST64_SCALAR_DECL
#undef HX_FAST64_SCALAR_PAIR_DECL

#define HX_FAST64_BATCH_DECL(prefix, name) CogitarBatchF64 prefix##name;
#define HX_FAST64_BATCH_PAIR_DECL(prefix, name) CogitarBatch2F64 prefix##name;
#define HX_FAST64_DECLARE(prefix) \
    HX_FAST64_UNARY(HX_FAST64_BATCH_DECL, prefix) \
    HX_FAST64_BINARY(HX_FAST64_BATCH_PAIR_DECL, prefix)
HX_FAST64_DECLARE(cogitar_fast64_v2_)
HX_FAST64_DECLARE(cogitar_fast64_v3_)
HX_FAST64_DECLARE(cogitar_fast64_v4_)
HX_FAST64_DECLARE(cogitar_fast64_neon_)
#undef HX_FAST64_DECLARE
#undef HX_FAST64_BATCH_DECL
#undef HX_FAST64_BATCH_PAIR_DECL

#ifdef __cplusplus
}
#endif
