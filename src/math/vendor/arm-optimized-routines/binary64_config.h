/*
 * Subset of Arm optimized-routines v24.01 math/math_config.h.
 * Copyright (c) 2017-2023, Arm Limited.
 * Modified for Cogitar: only the portable binary64 exp/log configuration is retained.
 * SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
 */

#pragma once

#include <stdint.h>
#include "cogitar/base/compiler.h"

#define unlikely(x) HX_EXPECT((x), 0)

static inline uint64_t asuint64(double f) {
  union {
    double f;
    uint64_t i;
  } u = {f};
  return u.i;
}

static inline double asdouble(uint64_t i) {
  union {
    uint64_t i;
    double f;
  } u = {i};
  return u.f;
}

static inline double opt_barrier_double(double x) {
  volatile double y = x;
  return y;
}

static inline void force_eval_double(double x) {
  volatile double y = x;
  (void)y;
}

static inline double eval_as_double(double x) {
  return x;
}

#define EXP_TABLE_BITS 7
#define EXP_POLY_ORDER 5

extern const struct exp_data {
  double invln2N;
  double shift;
  double negln2hiN;
  double negln2loN;
  double poly[4];
  uint64_t tab[2 * (1 << EXP_TABLE_BITS)];
} hx_arm_exp_data;

#define LOG_TABLE_BITS 7
#define LOG_POLY_ORDER 6
#define LOG_POLY1_ORDER 12

extern const struct log_data {
  double ln2hi;
  double ln2lo;
  double poly[LOG_POLY_ORDER - 1];
  double poly1[LOG_POLY1_ORDER - 1];
  struct { double invc, logc; } tab[1 << LOG_TABLE_BITS];
  struct { double chi, clo; } tab2[1 << LOG_TABLE_BITS];
} hx_arm_log_data;
