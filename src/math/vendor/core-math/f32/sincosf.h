#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float sine;
    float cosine;
} CogitarSinCosF32;

#if defined(__cplusplus)
float cr_cosf(float x) noexcept;
#else
float cr_cosf(float x);
#endif

CogitarSinCosF32 hx_sincosf(float x);

#ifdef __cplusplus
}
#endif
