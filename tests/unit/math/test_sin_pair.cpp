#include "cogitar/base/types.hpp"
#include "cogitar/math/transcendental.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"
#include "vendor/core-math/f64/sin_pair.h"

#include <bit>
#include <cmath>
#include <limits>

using namespace hx;
using namespace hx::math;

namespace {

void check_sin_pair_bits(f64 x, f64 y) {
    const CogitarSinPairF64 pair = hx_sin_pair(x, y);
    CAPTURE(x);
    CAPTURE(y);
    CHECK(std::bit_cast<u64>(pair.first) == std::bit_cast<u64>(hx::math::sin(x)));
    CHECK(std::bit_cast<u64>(pair.second) == std::bit_cast<u64>(hx::math::sin(y)));
}

}

TEST_CASE("hx_sin_pair_matches_scalar_sin_on_moderate_and_mixed_inputs") {
    check_sin_pair_bits(0.0, -0.0);
    check_sin_pair_bits(0x1p-26, -0x1p-26);
    check_sin_pair_bits(-0x1p-26, 0x1p-26);

    const f64 gate = std::ldexp(1.0, 31);
    check_sin_pair_bits(std::nextafter(-gate, 0.0), std::nextafter(gate, 0.0));
    check_sin_pair_bits(std::nextafter(gate, 0.0), std::nextafter(-gate, 0.0));

    constexpr f64 moderate = 0x1.23456789abcdp+5;
    constexpr f64 huge = 0x1p60;
    check_sin_pair_bits(moderate, huge);
    check_sin_pair_bits(huge, moderate);

    hx::test::MathRandom random(0x51e9a7f2u);
    for (u32 index = 0; index < 16'384; ++index) {
        const u64 ux = (static_cast<u64>(random.next_u32()) << 32) | random.next_u32();
        const u64 uy = (static_cast<u64>(random.next_u32()) << 32) | random.next_u32();
        const f64 x = std::bit_cast<f64>(ux);
        const f64 y = std::bit_cast<f64>(uy);
        if (!std::isfinite(x) || !std::isfinite(y)) {
            continue;
        }
        check_sin_pair_bits(x, y);
    }

    check_sin_pair_bits(gate, moderate);
    check_sin_pair_bits(moderate, gate);
    check_sin_pair_bits(std::ldexp(-1.0, 31), moderate);

    // y lands in the moderate kernel with lb != ub; x reduces to an exact interval.
    check_sin_pair_bits(0x1p-10, 0x1.c6a7a5b7cccp+18);
}
