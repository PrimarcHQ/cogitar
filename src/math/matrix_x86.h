#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef void CogitarMatrixKernel(void *out, const void *lhs, const void *rhs);

CogitarMatrixKernel cogitar_matrix_v2;
CogitarMatrixKernel cogitar_matrix_v3_fused;
CogitarMatrixKernel cogitar_matrix_v4_fused;

#ifdef __cplusplus
}
#endif
