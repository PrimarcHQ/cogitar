#include "cogitar/base/types.hpp"
#include "cogitar/math/mat3x4.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/mat4x4d.hpp"
#include "inverse_oracle.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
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

// Diagonal dominance keeps every input invertible, so the asserts never fire inside the timer.
Mat4x4 random_dominant(test::MathRandom& random) {
    Mat4x4 m{};
    for (u32 column = 0; column < 4; ++column) {
        m.columns[column] = {.x = uniform(random, -1.0f, 1.0f),
                             .y = uniform(random, -1.0f, 1.0f),
                             .z = uniform(random, -1.0f, 1.0f),
                             .w = uniform(random, -1.0f, 1.0f)};
    }
    m.columns[0].x += 4.0f;
    m.columns[1].y -= 4.0f;
    m.columns[2].z += 4.0f;
    m.columns[3].w -= 4.0f;
    return m;
}

Mat3x4 affine_part(const Mat4x4& m) {
    return Mat3x4{{truncate(m.columns[0]), truncate(m.columns[1]), truncate(m.columns[2]),
                   truncate(m.columns[3])}};
}

template <class Matrix, Matrix (*op)(const Matrix&) noexcept>
void report(const char* name, const std::array<Matrix, count>& input) {
    using Clock = std::chrono::steady_clock;
    std::array<Matrix, count> output{};
    std::array<f64, trials> ns{};
    f64 checksum = 0;
    for (usize trial = 0; trial < trials; ++trial) {
        const auto start = Clock::now();
        for (usize pass = 0; pass < repeat; ++pass) {
            for (usize index = 0; index < count; ++index) {
                output[index] = op(input[index]);
            }
        }
        ns[trial] = std::chrono::duration<f64, std::nano>(Clock::now() - start).count() /
                    static_cast<f64>(repeat * count);
        for (const Matrix& m : output) {
            checksum += static_cast<f64>(m.columns[0].x);
        }
    }
    std::sort(ns.begin(), ns.end());
    std::printf("%-22s median %6.2f ns/op, min %6.2f (sum %.3f)\n", name, ns[trials / 2], ns[0],
                checksum);
}

}

int main() {
    test::MathRandom random(0x1a7e5e01);
    std::array<Mat4x4, count> general{};
    std::array<Mat3x4, count> affine{};
    for (usize index = 0; index < count; ++index) {
        general[index] = random_dominant(random);
        affine[index] = affine_part(general[index]);
    }
    std::array<Mat4x4d, count> general_f64{};
    for (usize index = 0; index < count; ++index) {
        general_f64[index] = to_f64(general[index]);
    }
    report<Mat4x4, inverse>("mat4x4 inverse", general);
    report<Mat4x4, detail::inverse_scalar>("mat4x4 inverse scalar", general);
    report<Mat3x4, inverse>("mat3x4 inverse", affine);
    report<Mat4x4d, inverse>("mat4x4d inverse", general_f64);
    report<Mat4x4d, detail::inverse_scalar>("mat4x4d inverse scalar", general_f64);
}
