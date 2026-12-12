#pragma once

#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"
#include "cogitar/math/vecd.hpp"

#include <span>

namespace hx::math {

// Floating-point exception flags are unspecified for all Cogitar functions.

// A fixed NaN encoding keeps varying payloads out of replays.
// Binary32 and binary64 tan match MPFR on the oracle (correctly rounded).
[[nodiscard]] f32 sin(f32 x) noexcept;
[[nodiscard]] f64 sin(f64 x) noexcept;
[[nodiscard]] f32 cos(f32 x) noexcept;
[[nodiscard]] f64 cos(f64 x) noexcept;
[[nodiscard]] f32 tan(f32 x) noexcept;
[[nodiscard]] f64 tan(f64 x) noexcept;
[[nodiscard]] f32 exp(f32 x) noexcept;
[[nodiscard]] f64 exp(f64 x) noexcept;
[[nodiscard]] f32 log(f32 x) noexcept;
[[nodiscard]] f64 log(f64 x) noexcept;
// C23 F.10.4.5 special-case rows match CORE-MATH; exception flags are unspecified.
// Binary32 and binary64 pow match MPFR (correctly rounded). NaN results are canonical.
[[nodiscard]] f32 pow(f32 x, f32 y) noexcept;
[[nodiscard]] f64 pow(f64 x, f64 y) noexcept;

// Correctly rounded in radians with IEEE round-to-nearest and gradual underflow.
// asin/acos outside [-1, 1] return the canonical NaN. Signed zeros select the
// side of atan2's branch cut.
[[nodiscard]] f32 asin(f32 x) noexcept;
[[nodiscard]] f64 asin(f64 x) noexcept;
[[nodiscard]] f32 acos(f32 x) noexcept;
[[nodiscard]] f64 acos(f64 x) noexcept;
[[nodiscard]] f32 atan(f32 x) noexcept;
[[nodiscard]] f64 atan(f64 x) noexcept;
[[nodiscard]] f32 atan2(f32 y, f32 x) noexcept;
[[nodiscard]] f64 atan2(f64 y, f64 x) noexcept;

// Four-lane f32 and two-lane f64 batch forms match the scalar functions on every lane.
[[nodiscard]] Vec4 tan(Vec4 x) noexcept;
[[nodiscard]] Vec2d tan(Vec2d x) noexcept;

// Array forms use the widest SIMD tier the CPU has and match the scalar functions on every element.
// The lengths must match; out may be in exactly but must not partly overlap it.
void sin(std::span<const f32> in, std::span<f32> out) noexcept;
void sin(std::span<const f64> in, std::span<f64> out) noexcept;
void cos(std::span<const f32> in, std::span<f32> out) noexcept;
void cos(std::span<const f64> in, std::span<f64> out) noexcept;
void tan(std::span<const f32> in, std::span<f32> out) noexcept;
void tan(std::span<const f64> in, std::span<f64> out) noexcept;
void exp(std::span<const f32> in, std::span<f32> out) noexcept;
void exp(std::span<const f64> in, std::span<f64> out) noexcept;
void log(std::span<const f32> in, std::span<f32> out) noexcept;
void log(std::span<const f64> in, std::span<f64> out) noexcept;
void asin(std::span<const f32> in, std::span<f32> out) noexcept;
void asin(std::span<const f64> in, std::span<f64> out) noexcept;
void acos(std::span<const f32> in, std::span<f32> out) noexcept;
void acos(std::span<const f64> in, std::span<f64> out) noexcept;
void atan(std::span<const f32> in, std::span<f32> out) noexcept;
void atan(std::span<const f64> in, std::span<f64> out) noexcept;
// out may be y or x exactly. pow's array form is in pow_batch.hpp.
void atan2(std::span<const f32> y, std::span<const f32> x, std::span<f32> out) noexcept;
void atan2(std::span<const f64> y, std::span<const f64> x, std::span<f64> out) noexcept;

// COGITAR_FORCE_TIER can lower the tier, read once like the matrix dispatch.
[[nodiscard]] cpu::KernelTier batch_kernel_tier() noexcept;

}
