#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double first;
    double second;
} CogitarSinPairF64;

CogitarSinPairF64 hx_sin_pair(double x, double y);

#ifdef __cplusplus
}
#endif
