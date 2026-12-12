#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void CogitarBatchF32(const float *in, float *out, size_t count);
typedef void CogitarBatchF64(const double *in, double *out, size_t count);
typedef void CogitarBatch2F32(const float *a, const float *b, float *out, size_t count);
typedef void CogitarBatch2F64(const double *a, const double *b, double *out, size_t count);

// planes: six planes as nx, ny, nz, distance. in: the input arrays, four for a sphere (x, y, z,
// radius) and six for a box (min or centre x, y, z, then max or extent x, y, z).
// A kernel returns non-zero when a box it rebuilt from centre and extent has a corner that is not
// finite and ordered, which the scalar classify rejects; the other forms always return zero.
// Relations are 0 outside, 1 intersecting, 2 inside. Mask words hold bit i for object 64w + i,
// set when the object is not outside; the unused bits of the last word are zero.
typedef int CogitarCullRelations(const float *planes, const float *const *in, uint8_t *out,
                                  size_t count);
typedef int CogitarCullMask(const float *planes, const float *const *in, uint64_t *out,
                             size_t count);

// Lanes the SIMD path cannot prove exact fall back to these, which are the public scalar functions.
float cogitar_scalar_sin_f32(float x);
float cogitar_scalar_cos_f32(float x);
float cogitar_scalar_tan_f32(float x);
float cogitar_scalar_exp_f32(float x);
float cogitar_scalar_log_f32(float x);
double cogitar_scalar_sin_f64(double x);
double cogitar_scalar_cos_f64(double x);
double cogitar_scalar_tan_f64(double x);
double cogitar_scalar_exp_f64(double x);
double cogitar_scalar_log_f64(double x);
float cogitar_scalar_asin_f32(float x);
float cogitar_scalar_acos_f32(float x);
float cogitar_scalar_atan_f32(float x);
float cogitar_scalar_atan2_f32(float y, float x);
float cogitar_scalar_pow_f32(float x, float y);
double cogitar_scalar_asin_f64(double x);
double cogitar_scalar_acos_f64(double x);
double cogitar_scalar_atan_f64(double x);
double cogitar_scalar_atan2_f64(double y, double x);
double cogitar_scalar_pow_f64(double x, double y);

#define COGITAR_BATCH_DECLARE(prefix)       \
    CogitarBatchF32 prefix##sin_f32;        \
    CogitarBatchF32 prefix##cos_f32;        \
    CogitarBatchF32 prefix##tan_f32;        \
    CogitarBatchF32 prefix##exp_f32;        \
    CogitarBatchF32 prefix##log_f32;        \
    CogitarBatchF64 prefix##sin_f64;        \
    CogitarBatchF64 prefix##cos_f64;        \
    CogitarBatchF64 prefix##tan_f64;        \
    CogitarBatchF64 prefix##exp_f64;        \
    CogitarBatchF64 prefix##log_f64;        \
    CogitarBatchF32 prefix##asin_f32;       \
    CogitarBatchF32 prefix##acos_f32;       \
    CogitarBatchF32 prefix##atan_f32;       \
    CogitarBatch2F32 prefix##atan2_f32;     \
    CogitarBatch2F32 prefix##pow_f32;       \
    CogitarBatchF64 prefix##asin_f64;       \
    CogitarBatchF64 prefix##acos_f64;       \
    CogitarBatchF64 prefix##atan_f64;       \
    CogitarBatch2F64 prefix##atan2_f64;     \
    CogitarBatch2F64 prefix##pow_f64;       \
    CogitarCullRelations prefix##cull_sphere_relations; \
    CogitarCullMask prefix##cull_sphere_mask;           \
    CogitarCullRelations prefix##cull_min_max_relations; \
    CogitarCullMask prefix##cull_min_max_mask;          \
    CogitarCullRelations prefix##cull_centre_relations; \
    CogitarCullMask prefix##cull_centre_mask;

COGITAR_BATCH_DECLARE(cogitar_batch_v2_)
COGITAR_BATCH_DECLARE(cogitar_batch_v3_)
COGITAR_BATCH_DECLARE(cogitar_batch_v4_)
COGITAR_BATCH_DECLARE(cogitar_batch_neon_)

// Tables shared with the vendored scalar functions.
extern const double cogitar_core_math_sinf_tb[32];
extern const double cogitar_core_math_cosf_tb[32];
extern const uint64_t cogitar_core_math_expf_tb[64];
extern const double cogitar_core_math_logf_tr[65];
extern const double cogitar_core_math_logf_tl[65];
extern const double cogitar_core_math_sin_u1[128][4];
extern const double cogitar_core_math_sin_u2[128][4];
extern const double cogitar_core_math_tan_ps_fast[5];
extern const double cogitar_core_math_tan_pc_fast[5];
extern const double cogitar_core_math_tan_sc[256][3];
extern const double cogitar_core_math_asin_cc[33][8];
extern const double cogitar_core_math_atan_a[129][2];
extern const uint16_t cogitar_core_math_atan_c[31][3];
extern const double cogitar_core_math_atan2_f2[65][2];
extern const double cogitar_core_math_pow_inverse[182];
extern const double cogitar_core_math_pow_log_inv[182][2];
extern const double cogitar_core_math_pow_t1[64][2];
extern const double cogitar_core_math_pow_t2[64][2];
extern const double cogitar_core_math_pow_p1[6];
extern const double cogitar_core_math_pow_q1[5];
extern const double cogitar_core_math_powf_ix[33];
extern const double cogitar_core_math_powf_lix[33][2];
extern const double cogitar_core_math_powf_tb[16];

#ifdef __cplusplus
}
#endif
