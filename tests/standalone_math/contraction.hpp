#pragma once

#include "cogitar/math/vec.hpp"

#include <cstdio>

namespace hx::test {

// P3: asymmetric contraction can break self-cancellation in the caller's inline cross.
inline bool parallel_cross() {
    using namespace math;
    volatile f32 one = 1;
    const Vec3 n = normalize(Vec3{-one, one, 0});
    const Vec3 result = cross(n, n);
    if (result == Vec3{}) return true;
    std::printf("expected zero cross: (%a, %a, %a)\n", result.x, result.y, result.z);
    return false;
}

}
