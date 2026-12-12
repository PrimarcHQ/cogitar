#include "fp_dot.hpp"
#include "cogitar/base/assert.hpp"
#include "cogitar/base/types.hpp"

namespace hx::test::fp {

// Keep the input order fixed so only contraction can change the result.
f32 dot_contracted(DotInput a, DotInput b) noexcept {
    HX_ASSERT(a.size() == b.size());
    f32 sum = 0.0f;
    for (usize index = 0; index < a.size(); ++index) {
        sum = a[index] * b[index] + sum;
    }
    return sum;
}

f32 dot_throughput_contracted(DotInput a, DotInput b, usize passes) noexcept {
    return dot_throughput(a, b, passes,
                          [](DotLane x, DotLane y, DotLane sum) { return x * y + sum; });
}

}
