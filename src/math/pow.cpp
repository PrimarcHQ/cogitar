// Scalar and batch pow. CORE-MATH kernels at 50eb354, MIT, modified.

#include "cogitar/base/assert.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/pow_batch.hpp"
#include "cogitar/math/transcendental.hpp"
#include "cogitar/math/vec.hpp"
#include "batch.hpp"
#include "scalar_kernels.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <span>

namespace hx::math {
namespace {

constexpr f64 canonical_nan = std::bit_cast<f64>(u64{0x7ff8000000000000});
constexpr f32 canonical_nan_f32 = std::bit_cast<f32>(u32{0x7fc00000});

[[nodiscard]] f64 canonical_nan_f64(f64 value) noexcept {
    return std::isnan(value) ? canonical_nan : value;
}

[[nodiscard]] f32 canonical_nan_float(f32 value) noexcept {
    return std::isnan(value) ? canonical_nan_f32 : value;
}

template <class Float>
[[nodiscard]] bool is_exact_or_disjoint(std::span<const Float> input, std::span<Float> out) noexcept {
    const auto input_begin = std::bit_cast<std::uintptr_t>(input.data());
    const auto out_begin = std::bit_cast<std::uintptr_t>(out.data());
    const std::uintptr_t size_bytes = input.size() * sizeof(Float);
    if (input_begin == out_begin || size_bytes == 0) return true;
    return out_begin + size_bytes <= input_begin || input_begin + size_bytes <= out_begin;
}

// The batch dispatch runs the widest tier the CPU has; every lane still equals the scalar pow.
template <class Float, class Kernel>
void pow_spans(std::span<const Float> x, std::span<const Float> y, std::span<Float> out,
               Kernel kernel) noexcept {
    HX_CHECK(x.size() == y.size());
    HX_CHECK(out.size() == x.size());
    HX_CHECK(is_exact_or_disjoint(x, out));
    HX_CHECK(is_exact_or_disjoint(y, out));
    kernel(x.data(), y.data(), out.data(), x.size());
}

} // namespace

f64 pow(f64 x, f64 y) noexcept {
    return canonical_nan_f64(HX_SCALAR_KERNEL(pow_f64)(x, y));
}

f32 pow(f32 x, f32 y) noexcept {
    return canonical_nan_float(HX_SCALAR_KERNEL(pow_f32)(x, y));
}

void pow(std::span<const f64> x, std::span<const f64> y, std::span<f64> out) noexcept {
    pow_spans(x, y, out, detail::batch_dispatch().pow_f64);
}

void pow(std::span<const f32> x, std::span<const f32> y, std::span<f32> out) noexcept {
    pow_spans(x, y, out, detail::batch_dispatch().pow_f32);
}

Vec4 pow(Vec4 x, Vec4 y) noexcept {
    return {.x = pow(x.x, y.x), .y = pow(x.y, y.y), .z = pow(x.z, y.z), .w = pow(x.w, y.w)};
}

} // namespace hx::math
