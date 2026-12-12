#include "cogitar/base/types.hpp"
#include "cogitar/math/simd_vectors.hpp"
#include "cogitar/math/transcendental.hpp"
#include "cogitar/math/vec.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>

namespace {

using namespace hx;

template <class T>
using Kernel = T (*)(T, T) noexcept;

template <class T, T (*op)(T) noexcept>
T unary(T y, T) noexcept {
    return op(y);
}

template <class Vec>
void report(const char* name, Kernel<decltype(Vec::x)> scalar, Kernel<Vec> batch) {
    using Float = decltype(Vec::x);
    using Clock = std::chrono::steady_clock;
    constexpr usize lanes = sizeof(Vec) / sizeof(Float);
    constexpr usize count = 4096;
    constexpr usize repeat = 64;
    constexpr usize trials = 5;
    using Row = std::array<Float, lanes>;
    std::array<Row, count / lanes> y{}, x{}, output{};
    test::MathRandom random(0x00236f57);
    for (usize row = 0; row < y.size(); ++row) {
        for (usize lane = 0; lane < lanes; ++lane) {
            y[row][lane] = static_cast<Float>(static_cast<f64>(random.next_u32()) * 0x1p-31 - 1.0);
            x[row][lane] = static_cast<Float>(static_cast<f64>(random.next_u32()) * 0x1p-31 - 1.0);
        }
    }
    auto run = [&](bool packed) {
        const auto start = Clock::now();
        for (usize pass = 0; pass < repeat; ++pass) {
            for (usize row = 0; row < y.size(); ++row) {
                if (packed) {
                    output[row] = std::bit_cast<Row>(
                        batch(std::bit_cast<Vec>(y[row]), std::bit_cast<Vec>(x[row])));
                } else {
                    for (usize lane = 0; lane < lanes; ++lane) {
                        output[row][lane] = scalar(y[row][lane], x[row][lane]);
                    }
                }
            }
        }
        return std::chrono::duration<f64, std::nano>(Clock::now() - start).count() /
               static_cast<f64>(repeat * count);
    };

    std::array<f64, trials> scalar_ns{}, batch_ns{};
    f64 checksum = 0;
    for (usize trial = 0; trial < trials; ++trial) {
        if (trial % 2 == 0) {
            scalar_ns[trial] = run(false);
            batch_ns[trial] = run(true);
        } else {
            batch_ns[trial] = run(true);
            scalar_ns[trial] = run(false);
        }
        for (const Row& row : output) {
            for (Float value : row) {
                checksum += static_cast<f64>(value);
            }
        }
    }
    std::sort(scalar_ns.begin(), scalar_ns.end());
    std::sort(batch_ns.begin(), batch_ns.end());
    const f64 s = scalar_ns[trials / 2];
    const f64 b = batch_ns[trials / 2];
    std::printf("f%zu %-5s scalar %6.2f ns/lane, batch %6.2f ns/lane, %.2fx (sum %.3f)\n",
                sizeof(Float) * 8, name, s, b, s / b, checksum);
}

template <class Vec>
void report_all() {
    using Float = decltype(Vec::x);
    report<Vec>("asin", unary<Float, math::asin>, unary<Vec, simd::asin>);
    report<Vec>("acos", unary<Float, math::acos>, unary<Vec, simd::acos>);
    report<Vec>("atan", unary<Float, math::atan>, unary<Vec, simd::atan>);
    report<Vec>("atan2", math::atan2, simd::atan2);
}

}

int main() {
    report_all<hx::math::Vec4>();
    report_all<hx::simd::Vec2d>();
}
