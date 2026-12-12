/* Correctly-rounded sine of binary32 value.

Copyright (c) 2022-2025 Alexei Sibidanov.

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

#include <stdint.h>
#ifdef CORE_MATH_SUPPORT_ERRNO
#include <errno.h>
#endif

#include "cogitar/base/compiler.h"
#include <math.h>

HX_FENV_ACCESS()

#include "../canonical_nan.h"

/* __builtin_roundeven was introduced in gcc 10:
   https://gcc.gnu.org/gcc-10/changes.html,
   and in clang 17 */
#include "../roundeven_compat.h"
#include "sincosf.h"

typedef union {float f; uint32_t u;} b32u32_u;
typedef union {double f; uint64_t u;} b64u64_u;
#include "../wide_uint.h"
typedef uint64_t u64;

static double HX_NOINLINE rbig(uint32_t u, int *q){
  static const u64 ipi[] = {0xfe5163abdebbc562, 0xdb6295993c439041, 0xfc2757d1f534ddc0, 0xa2f9836e4e441529};
  int e = (u>>23)&0xff, i;
  u64 m = (u&(~0u>>9))|1<<23;
  u128 p0 = wide_mul64(m, ipi[0]);
  u128 p1 = wide_add(wide_mul64(m, ipi[1]), wide_make(p0.hi, 0));
  u128 p2 = wide_add(wide_mul64(m, ipi[2]), wide_make(p1.hi, 0));
  u128 p3 = wide_add(wide_mul64(m, ipi[3]), wide_make(p2.hi, 0));
  u64 p3h = p3.hi, p3l = p3.lo, p2l = p2.lo, p1l = p1.lo;
  int64_t a;
  int k = e-124, s = k-23;
  /* in cr_sinf(), rbig() is called in the case 127+28 <= e < 0xff
     thus 155 <= e <= 254, which yields 28 <= k <= 127 and 5 <= s <= 104 */
  if (s<64) {
    i = p3h<<s|p3l>>(64-s);
    a = p3l<<s|p2l>>(64-s);
  } else if(s==64) {
    i = p3l;
    a = p2l;
  } else { /* s > 64 */
    i = p3l<<(s-64)|p2l>>(128-s);
    a = p2l<<(s-64)|p1l>>(128-s);
  }
  int sgn = u; sgn >>= 31;
  int64_t sm = a>>63;
  i -= sm;
  double z = (a^sgn)*0x1p-64;
  i = (i^sgn) - sgn;
  *q = i;
  return z;
}

static inline double rltl(float z, int *q){
  double x = z;
  double idl = -0x1.b1bbead603d8bp-29*x, idh = 0x1.45f306ep+2*x, id = roundeven_finite(idh);
  b64u64_u Q = {.f = 0x1.8p52 + id}; *q = Q.u;
  return (idh - id) + idl;
}

static inline double rltl0(double x, int *q){
  double idh = 0x1.45f306dc9c883p+2*x, id = roundeven_finite(idh);
  b64u64_u Q = {.f = 0x1.8p52 + id}; *q = Q.u;
  return idh - id;
}

static inline float add_sign(float x, float rh, float rl){
  float sgn = copysignf(1.0f, x);
  return sgn*rh + sgn*rl;
}

static float HX_NOINLINE as_sinf_database(float x, double r){
  static const struct {union{float arg; uint32_t uarg;}; float rh, rl;} st[] = {
    {{0x1.33333p+13}, -0x1.63f4bap-2, -0x1p-27},
    {{0x1.75b8a2p-1}, 0x1.55688ap-1, -0x1p-26},
    {{0x1.4f0654p+0}, 0x1.ee836cp-1, -0x1p-26},
    {{0x1.2d97c8p+3}, -0x1.99bc5ap-26, -0x1p-51},
  };
  b32u32_u t = {.f = x};
  uint32_t ax = t.u&(~0u>>1);
  for(unsigned i=0;i<sizeof(st)/sizeof(st[0]);i++)
    if(HX_EXPECT(st[i].uarg == ax, 0)) return add_sign(x, st[i].rh, st[i].rl);
  return r;
}

static const double b[] =
  {0x1.3bd3cc9be45dcp-6, -0x1.03c1f081b0833p-14, 0x1.55d3c6fc9ac1fp-24, -0x1.e1d3ff281b40dp-35};
static const double a[] =
  {0x1.921fb54442d17p-3, -0x1.4abbce6256a39p-10, 0x1.466bc5a518c16p-19, -0x1.32bdc61074ff6p-29};
// External linkage lets the batch kernels read the same table.
#define tb cogitar_core_math_sinf_tb
const double tb[32] =
  {0x0p+0, 0x1.8f8b83c69a60bp-3, 0x1.87de2a6aea963p-2, 0x1.1c73b39ae68c8p-1,
   0x1.6a09e667f3bcdp-1, 0x1.a9b66290ea1a3p-1, 0x1.d906bcf328d46p-1, 0x1.f6297cff75cbp-1,
   0x1p+0, 0x1.f6297cff75cbp-1, 0x1.d906bcf328d46p-1, 0x1.a9b66290ea1a3p-1,
   0x1.6a09e667f3bcdp-1, 0x1.1c73b39ae68c8p-1, 0x1.87de2a6aea963p-2, 0x1.8f8b83c69a60bp-3,
   0x0p+0, -0x1.8f8b83c69a60bp-3, -0x1.87de2a6aea963p-2, -0x1.1c73b39ae68c8p-1,
   -0x1.6a09e667f3bcdp-1, -0x1.a9b66290ea1a3p-1, -0x1.d906bcf328d46p-1, -0x1.f6297cff75cbp-1,
   -0x1p+0, -0x1.f6297cff75cbp-1, -0x1.d906bcf328d46p-1, -0x1.a9b66290ea1a3p-1,
   -0x1.6a09e667f3bcdp-1, -0x1.1c73b39ae68c8p-1, -0x1.87de2a6aea963p-2, -0x1.8f8b83c69a60bp-3};

static float HX_NOINLINE as_sinf_big(float x){
  b32u32_u t = {.f = x};
  uint32_t ax = t.u<<1;
  if(HX_EXPECT(ax>=0xffu<<24, 0)){ // nan or +-inf
    if(ax<<8) return cogitar_nan32(x + x); // nan
#ifdef CORE_MATH_SUPPORT_ERRNO
    errno = EDOM;
#endif
    return cogitar_nan32(0.0f/0.0f); // to raise FE_INVALID
  }
  int ia;
  double z = rbig(t.u, &ia);
  double z2 = z*z, z4 = z2*z2;
  double aa = (a[0] + z2*a[1]) + z4*(a[2] + z2*a[3]);
  double bb = (b[0] + z2*b[1]) + z4*(b[2] + z2*b[3]);
  double s0 = tb[ia&31], c0 = tb[(ia+8u)&31];
  double r = s0 + z*(aa*c0 - bb*(z*s0));
  return r;
}

float cr_sinf(float x){
  b32u32_u t = {.f = x};
  uint32_t ax = t.u<<1;
  int ia;
  double z0 = x, z;
  if (HX_EXPECT(ax>0x99000000u || ax<0x73000000u, 0)){
    // |x| > 0x1p+26 or |x| < 0x1p-12
    if (HX_EXPECT(ax<0x73000000u, 1)){ // |x| < 0x1p-12
      if (HX_EXPECT(ax<0x66000000u, 0)){ // |x| < 0x1p-25
	if (HX_EXPECT(ax==0u, 0))
	  return x;
        float res = fmaf(-x, fabsf(x), x);
#ifdef CORE_MATH_SUPPORT_ERRNO
        /* The Taylor expansion of sin(x) at x=0 is x - x^3/6 + o(x^3).
           For |x| > 2^-126 we have no underflow, whatever the rounding mode.
           For |x| < 2^-126, since |sin(x)| < |x|, we always have underflow.
           For |x| = 2^-126, we have underflow for rounding towards zero,
           i.e., when sin(x) rounds to nextbelow(2^-126).
           In summary, we have underflow whenever |x|<2^-126 or |res|<2^-126. */
        if (fabsf (x) < 0x1p-126f || fabsf (res) < 0x1p-126f)
          errno = ERANGE; // underflow
#endif
        return res;
      }
      return (-0x1.555556p-3f*x)*(x*x) + x;
    }
    return as_sinf_big(x);
  }
  if(HX_EXPECT(ax<0x822d97c8u, 1)){
    if (HX_EXPECT(ax==0x7e75b8a2u||ax==0x7f4f0654u, 0)) return as_sinf_database(x,0.0);
    z = rltl0(z0, &ia);
  } else {
    if (HX_EXPECT(ax==0x8c333330u, 0)) return as_sinf_database(x,0.0);
    z = rltl(z0, &ia);
  }
  double z2 = z*z, z4 = z2*z2;
  double aa = (a[0] + z2*a[1]) + z4*(a[2] + z2*a[3]);
  double bb = (b[0] + z2*b[1]) + z4*(b[2] + z2*b[3]);
  double s0 = tb[ia&31], c0 = tb[(ia+8)&31];
  double r = s0 + aa*(z*c0) - bb*(z2*s0);
  return r;
}

CogitarSinCosF32 hx_sincosf(float x) {
  const b32u32_u bits = {.f = x};
  const uint32_t ax = bits.u << 1;
  /* Share only the range where both functions use rltl0, excluding their
     database entries. The other paths also retain their exception behavior. */
  if (HX_EXPECT(ax - 0x74000000u >= 0x822d97c8u - 0x74000000u ||
                ax == 0x7e75b8a2u || ax == 0x7f4f0654u || ax == 0x812d97c8u, 0)) {
    const float sine = cr_sinf(x);
    const float cosine = cr_cosf(x);
    if (ax >= 0xffu << 24) {
      const b32u32_u nan = {.u = 0x7fc00000};
      const CogitarSinCosF32 result = {nan.f, nan.f};
      return result;
    }
    const CogitarSinCosF32 result = {sine, cosine};
    return result;
  }

  int index;
  const double z = rltl0(x, &index);
  const double z2 = z*z, z4 = z2*z2;
  const double aa = (a[0] + z2*a[1]) + z4*(a[2] + z2*a[3]);
  const double bb = (b[0] + z2*b[1]) + z4*(b[2] + z2*b[3]);
  const double s0 = tb[index & 31], c0 = tb[(index + 8) & 31];
  /* The cosine table is the sine table rotated by eight entries, including
     the positive zeros. Keep the separate functions' rounded operations. */
  const CogitarSinCosF32 result = {s0 + aa*(z*c0) - bb*(z2*s0),
                                  c0 + aa*(z*tb[(index + 16) & 31]) - bb*(z2*c0)};
  return result;
}

// The table aliases are file-local.
#undef tb
