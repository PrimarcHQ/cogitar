#pragma once

#include "cogitar/math/fast_transcendental.hpp"
#include "cogitar/math/pow_batch.hpp"
#include "cogitar/math/transcendental.hpp"
#include "sample_random.hpp"

#include <array>
#include <span>
#include <vector>

namespace hx::test::fast_f32 {

template <class Scalar, class Batch>
struct Function {
    const char* name;
    Scalar oracle, approximation;
    Batch ordinary_batch, fast_batch;
    f32 low, high, rhs_low = 0, rhs_high = 0;
};

using Input = std::span<const f32>;
using Output = std::span<f32>;
using Unary = Function<f32 (*)(f32), void (*)(Input, Output)>;
using Binary = Function<f32 (*)(f32, f32), void (*)(Input, Input, Output)>;

#define HX_FAST_CASE(F, fn, ...) \
    F{#fn, math::fn, math::fast::fn, math::fn, math::fast::fn, __VA_ARGS__}
inline constexpr std::array unary{
    HX_FAST_CASE(Unary, sin, -32, 32), HX_FAST_CASE(Unary, cos, -32, 32),
    HX_FAST_CASE(Unary, tan, -32, 32), HX_FAST_CASE(Unary, asin, -1, 1),
    HX_FAST_CASE(Unary, acos, -1, 1), HX_FAST_CASE(Unary, atan, -20, 20),
    HX_FAST_CASE(Unary, exp, -80, 80), HX_FAST_CASE(Unary, log, 0.001f, 1e6f),
};
inline constexpr std::array binary{
    HX_FAST_CASE(Binary, atan2, -10, 10, -10, 10),
    HX_FAST_CASE(Binary, pow, 0.4f, 2.5f, -2, 2),
};
#undef HX_FAST_CASE

inline std::vector<f32> samples(usize count, f32 low, f32 high, u32 seed) {
    MathRandom random(seed);
    std::vector<f32> result(count);
    const f64 start = static_cast<f64>(low);
    const f64 width = static_cast<f64>(high) - start;
    for (f32& x : result) {
        x = static_cast<f32>(start + width * static_cast<f64>(random.next_u32()) * 0x1p-32);
    }
    return result;
}

}
