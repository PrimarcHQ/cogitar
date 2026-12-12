#include "cogitar/base/types.hpp"
#include "cogitar/math/quat.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace {

using namespace hx;
using namespace hx::math;

constexpr usize count = 64;
constexpr usize repeat = 20000;
constexpr usize trials = 7;

f32 uniform(test::MathRandom& random, f32 low, f32 high) {
    return low + (high - low) * random.next_f32_unit();
}

Quat random_unit(test::MathRandom& random) {
    for (;;) {
        const Quat q{.x = uniform(random, -1.0f, 1.0f),
                     .y = uniform(random, -1.0f, 1.0f),
                     .z = uniform(random, -1.0f, 1.0f),
                     .w = uniform(random, -1.0f, 1.0f)};
        if (length(q) >= 0.1f) {
            return normalize(q);
        }
    }
}

}

int main() {
    test::MathRandom random(0x51e7a1);
    std::array<Quat, count> quats_a{};
    std::array<Quat, count> quats_b{};
    std::array<f32, count> fractions{};
    for (usize index = 0; index < count; ++index) {
        quats_a[index] = random_unit(random);
        quats_b[index] = random_unit(random);
        fractions[index] = uniform(random, 0.0f, 1.0f);
    }
    std::array<Quat, count> output{};
    using Clock = std::chrono::steady_clock;
    std::array<f64, trials> ns{};
    f64 checksum = 0.0;
    for (usize trial = 0; trial < trials; ++trial) {
        const auto start = Clock::now();
        for (usize pass = 0; pass < repeat; ++pass) {
            for (usize index = 0; index < count; ++index) {
                output[index] = slerp(quats_a[index], quats_b[index], fractions[index]);
            }
        }
        ns[trial] = std::chrono::duration<f64, std::nano>(Clock::now() - start).count() /
                    static_cast<f64>(repeat * count);
        for (const Quat& q : output) {
            checksum += static_cast<f64>(q.x) + static_cast<f64>(q.w);
        }
    }
    std::ranges::sort(ns);
    std::printf("slerp: %.2f ns/call (checksum %g)\n", ns[trials / 2], checksum);
    return 0;
}
