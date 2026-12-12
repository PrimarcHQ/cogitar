#include "fp_dot.hpp"

#include "cogitar/base/assert.hpp"
#include "cogitar/base/types.hpp"

#include <cmath>

namespace hx::test::fp {

f32 dot_unfused(DotInput a, DotInput b) noexcept {
    HX_ASSERT(a.size() == b.size());
    f32 sum = 0.0f;
    for (usize index = 0; index < a.size(); ++index) {
        sum = a[index] * b[index] + sum;
    }
    return sum;
}

f32 dot_explicit_fma(DotInput a, DotInput b) noexcept {
    HX_ASSERT(a.size() == b.size());
    f32 sum = 0.0f;
    for (usize index = 0; index < a.size(); ++index) {
        sum = std::fma(a[index], b[index], sum);
    }
    return sum;
}

f32 dot_throughput_unfused(DotInput a, DotInput b, usize passes) noexcept {
    return dot_throughput(a, b, passes,
                          [](DotLane x, DotLane y, DotLane sum) { return x * y + sum; });
}

f32 dot_throughput_explicit_fma(DotInput a, DotInput b, usize passes) noexcept {
    return dot_throughput(a, b, passes, [](DotLane x, DotLane y, DotLane sum) {
        return __builtin_elementwise_fma(x, y, sum);
    });
}

}
