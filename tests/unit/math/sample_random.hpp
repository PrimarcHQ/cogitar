#pragma once

#include "cogitar/base/types.hpp"

#include <random>

namespace hx::test {

// Take the top 24 bits for reproducible binary fractions without a library distribution.
struct MathRandom {
    explicit MathRandom(u32 seed) : engine(seed) {}

    u32 next_u32() {
        return static_cast<u32>(engine());
    }

    f32 next_f32_unit() {
        return static_cast<f32>(next_u32() >> 8u) * 0x1p-24f;
    }

    std::mt19937 engine;
};

}
