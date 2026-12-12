/* Correctly-rounded arc-cosine function for binary32 value.

Copyright (c) 2023 Alexei Sibidanov.

This file is part of the CORE-MATH project
(https://core-math.gitlabpages.inria.fr/).

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

// Modified: AVX2 evaluates independent polynomial branches in parallel without regrouping sums.
#include <stdint.h>
#if defined(__AVX2__) && !defined(HX_SIMD_FORCE_SCALAR)
#include <immintrin.h>
#endif
#ifdef CORE_MATH_SUPPORT_ERRNO
#include <errno.h>
#endif

// Warning: clang also defines __GNUC__
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif

#include "cogitar/base/compiler.h"
#include <math.h>

HX_FENV_ACCESS()

#include "../canonical_nan.h"

typedef union {float f; uint32_t u;} b32u32_u;
typedef union {double f; uint64_t u;} b64u64_u;

static HX_NOINLINE float as_special(float x){
  const float pih = 0x1.921fb6p+1f, pil = -0x1p-24f;
  b32u32_u t = {.f = x};
  if(t.u == (0x7fu<<23)) return 0.0f; // x=1
  if(t.u == (0x17fu<<23)) return pih + pil;  // x=-1
  uint32_t ax = t.u<<1;
  if(ax>(0xffu<<24)) return cogitar_nan32(x + x); // nan
#ifdef CORE_MATH_SUPPORT_ERRNO
  errno = EDOM;
#endif
  return cogitar_nan32(0.0f/0.0f); // to raise FE_INVALID
}

static double poly12(double z, const double *c){
  double z2 = z*z, z4 = z2*z2;
  double c0 = c[0] + z*c[1];
  double c2 = c[2] + z*c[3];
  double c4 = c[4] + z*c[5];
  double c6 = c[6] + z*c[7];
  double c8 = c[8] + z*c[9];
  double c10 = c[10] + z*c[11];
  c0 += c2*z2;
  c4 += c6*z2;
  c8 += z2*c10;
  c0 += z4*(c4 + z4*c8);
  return c0;
}

float cr_acosf(float x){
  static const double pi2 = 0x1.921fb54442d18p+0; // approximates pi/2
  static const double o[] = {0, 0x1.921fb54442d18p+1};
  double xs = x, r;
  b32u32_u t = {.f = x};
  uint32_t ax = t.u<<1;
  if(HX_EXPECT(ax>=0x7f<<24, 0)) return as_special(x);
  if(HX_EXPECT(ax<0x7ec2a1dcu, 1)){ // |x| < 0x1.c2a1dcp-1
    static const double b[] =
      {0x1.fffffffd9ccb8p-1, 0x1.5555c94838007p-3, 0x1.32ded4b7c20fap-4, 0x1.8566df703309ep-5,
       -0x1.980c959bec9a3p-6, 0x1.56fbb04998344p-1, -0x1.403d8e4c49f52p+2, 0x1.b06c3e9f311eap+4,
       -0x1.9ea97c4e2c21fp+6, 0x1.200b8261cc61bp+8, -0x1.2274c2799a5c7p+9, 0x1.a558a59cc19d3p+9,
       -0x1.aca4b6a529ffp+9, 0x1.228744703f813p+9, -0x1.d7dbb0b322228p+7, 0x1.5c2018c0c0105p+5};
    /* avoid spurious underflow */
    if (HX_EXPECT(ax < 0x40000000u, 0)) { // |x| < 2^-63
      static const float pi2h = 0x1.921fb6p+0f, pi2l = -0x1.777a5cp-25f;
      return pi2h + pi2l;
    }
    double z = xs, z2 = z*z, z4 = z2*z2, z8 = z4*z4, z16=z8*z8;
#if defined(__AVX2__) && !defined(HX_SIMD_FORCE_SCALAR)
    // Each lane keeps one independent subtree, including its original rounding points.
    __m256d square = _mm256_set1_pd(z2);
    __m256d lo = _mm256_add_pd(_mm256_setr_pd(b[0], b[4], b[8], b[12]),
        _mm256_mul_pd(square, _mm256_setr_pd(b[1], b[5], b[9], b[13])));
    __m256d hi = _mm256_add_pd(_mm256_setr_pd(b[2], b[6], b[10], b[14]),
        _mm256_mul_pd(square, _mm256_setr_pd(b[3], b[7], b[11], b[15])));
    __m256d p = _mm256_add_pd(lo, _mm256_mul_pd(_mm256_set1_pd(z4), hi));
    double terms[4];
    _mm256_storeu_pd(terms, p);
    r = z*((terms[0] + z8*terms[1]) + z16*(terms[2] + z8*terms[3]));
#else
    r = z*((((b[0] + z2*b[1]) + z4*(b[2] + z2*b[3])) + z8*((b[4] + z2*b[5]) + z4*(b[6] + z2*b[7]))) +
		  z16*(((b[8] + z2*b[9]) + z4*(b[10] + z2*b[11])) + z8*((b[12] + z2*b[13]) + z4*(b[14] + z2*b[15]))));
#endif
    float ub = 0x1.921fb54574191p+0 - r, lb = 0x1.921fb543118ap+0 - r;
    if(ub==lb) return ub;
  }
  // accurate path
  if(ax<(0x7eu<<24)){
    static const double c[] =
      {0x1.555555555529cp-3, 0x1.333333337e0ddp-4, 0x1.6db6db3b4465ep-5, 0x1.f1c72e13ac306p-6,
       0x1.6e89cebe06bc4p-6, 0x1.1c6dcf5289094p-6, 0x1.c6dbbcc7c6315p-7, 0x1.8f8dc2615e996p-7,
       0x1.a5833b7bf15e8p-8, 0x1.43f44ace1665cp-6, -0x1.0fb17df881c73p-6, 0x1.07520c026b2d6p-5};
    if(t.u == 0x328885a3u) return 0x1.921fb6p+0f + 0x1p-25f;
    if(t.u == 0x39826222u) return 0x1.920f6ap+0f + 0x1p-25f;
    double x2 = xs*xs;
    r = (pi2 - xs) - (xs*x2)*poly12(x2, c);
  } else {
    static const double c[] =
      {0x1.6a09e667f3bcbp+0, 0x1.e2b7dddff2db9p-4, 0x1.b27247ab42dbcp-6, 0x1.02995cc4e0744p-7,
       0x1.5ffb0276ec8eap-9, 0x1.033885a928decp-10, 0x1.911f2be23f8c7p-12, 0x1.4c3c55d2437fdp-13,
       0x1.af477e1d7b461p-15, 0x1.abd6bdff67dcbp-15, -0x1.1717e86d0fa28p-16, 0x1.6ff526de46023p-16};
    double bx = fabs(xs);
    double z = 1.0 - bx;
    double s = copysign(sqrt(z), xs);
    r = o[t.u>>31] + s*poly12(z, c);
  }
  return r;
}
