#pragma once

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void CogitarTransformSoa(const float matrix[12], bool point, const float* const in[3],
                                 float* const out[3], size_t count);
typedef void CogitarTransformAos(const float matrix[12], bool point, const void* in, void* out,
                                 size_t count);
typedef void CogitarCompose(const void* parent, const void* local, void* out, size_t count);
typedef void CogitarSkin(const void* palette, const void* influences, const void* positions,
                         void* out, const void* directions, void* out_directions, size_t count);

#define COGITAR_TRANSFORM_DECLARE(prefix)                                                          \
    CogitarTransformSoa prefix##transform_soa;                                                     \
    CogitarTransformAos prefix##transform_aos;                                                     \
    CogitarCompose prefix##compose_affine;                                                         \
    CogitarCompose prefix##compose_full;                                                           \
    CogitarSkin prefix##skin;                                                                     \
    CogitarSkin prefix##skin_dqs;

COGITAR_TRANSFORM_DECLARE(cogitar_scalar_)
COGITAR_TRANSFORM_DECLARE(cogitar_batch_v2_)
COGITAR_TRANSFORM_DECLARE(cogitar_batch_v3_)
COGITAR_TRANSFORM_DECLARE(cogitar_batch_v4_)
COGITAR_TRANSFORM_DECLARE(cogitar_batch_neon_)
#undef COGITAR_TRANSFORM_DECLARE

#ifdef __cplusplus
}
#endif
