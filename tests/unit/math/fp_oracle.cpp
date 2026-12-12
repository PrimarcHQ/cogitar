#include "fp_oracle.hpp"

#include "cogitar/base/config.hpp"
#include "cogitar/math/vec.hpp"

#include <cmath>

namespace hx::test::fp {

Results scalar(Vec4 a, Vec4 b, Vec4 c) noexcept {
    return {a + b, a - b, a * b, a / b, math::min(a, b), math::max(a, b), a * b + c};
}

#if !defined(HX_PLATFORM_WINDOWS)
Vec4 scalar_fused(Vec4 a, Vec4 b, Vec4 c) noexcept {
    return {.x = std::fma(a.x, b.x, c.x),
            .y = std::fma(a.y, b.y, c.y),
            .z = std::fma(a.z, b.z, c.z),
            .w = std::fma(a.w, b.w, c.w)};
}
#endif

}
