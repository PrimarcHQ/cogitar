// Reports ns per call for each public scalar transcendental. It reports only: speed never fails a
// build. Run it under COGITAR_FORCE_TIER to time one kernel copy against another.

#include "cogitar/base/types.hpp"
#include "cogitar/math/transcendental.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using namespace hx;

constexpr usize element_count = 4096;
constexpr u32 repeat_count = 32;
constexpr u32 sample_count = 15;

struct Range {
    f64 low;
    f64 high;
    bool logarithmic;
};

// Typical caller ranges, so each kernel's common fast path is what gets timed.
template <class Float>
std::vector<Float> make_inputs(Range range, u32 seed) {
    std::mt19937_64 engine(seed);
    std::uniform_real_distribution<f64> unit(0.0, 1.0);
    std::vector<Float> values(element_count);
    for (Float& value : values) {
        const f64 t = range.low + (range.high - range.low) * unit(engine);
        value = static_cast<Float>(range.logarithmic ? std::exp2(t) : t);
    }
    return values;
}

template <class Fn>
f64 best_ns_per_call(Fn&& run) {
    f64 best = 1e30;
    for (u32 sample = 0; sample < sample_count; ++sample) {
        const auto begin = std::chrono::steady_clock::now();
        for (u32 repeat = 0; repeat < repeat_count; ++repeat) run();
        const auto end = std::chrono::steady_clock::now();
        const f64 ns = std::chrono::duration<f64, std::nano>(end - begin).count();
        best = std::min(best, ns / static_cast<f64>(repeat_count * element_count));
    }
    return best;
}

// The kernels live in the library, so the compiler cannot drop the calls; the printed checksum
// keeps the outputs live without inline assembly, which MSVC x64 lacks.
f64 checksum = 0.0;

template <class Float, class Fn>
void report_unary(const char* name, Range range, Fn fn) {
    const std::vector<Float> in = make_inputs<Float>(range, 0x51a7u);
    std::vector<Float> out(element_count);
    const f64 ns = best_ns_per_call([&] {
        for (usize index = 0; index < element_count; ++index) out[index] = fn(in[index]);
        checksum += static_cast<f64>(out[element_count / 2]);
    });
    std::printf("%-7s f%zu %7.2f ns/call\n", name, sizeof(Float) * 8, ns);
}

template <class Float, class Fn>
void report_binary(const char* name, Range first, Range second, Fn fn) {
    const std::vector<Float> a = make_inputs<Float>(first, 0x2b0du);
    const std::vector<Float> b = make_inputs<Float>(second, 0x7e11u);
    std::vector<Float> out(element_count);
    const f64 ns = best_ns_per_call([&] {
        for (usize index = 0; index < element_count; ++index) out[index] = fn(a[index], b[index]);
        checksum += static_cast<f64>(out[element_count / 2]);
    });
    std::printf("%-7s f%zu %7.2f ns/call\n", name, sizeof(Float) * 8, ns);
}

template <class Float>
void report_all() {
    constexpr bool narrow = sizeof(Float) == 4;
    const Range angle{-10.0, 10.0, false};
    const Range unit{-1.0, 1.0, false};
    const Range exponent{narrow ? -80.0 : -700.0, narrow ? 80.0 : 700.0, false};
    const Range positive{-60.0, 60.0, true};
    const Range power{-1.0, 1.0, false};
    report_unary<Float>("sin", angle, [](Float x) { return math::sin(x); });
    report_unary<Float>("cos", angle, [](Float x) { return math::cos(x); });
    report_unary<Float>("tan", angle, [](Float x) { return math::tan(x); });
    report_unary<Float>("exp", exponent, [](Float x) { return math::exp(x); });
    report_unary<Float>("log", positive, [](Float x) { return math::log(x); });
    report_unary<Float>("asin", unit, [](Float x) { return math::asin(x); });
    report_unary<Float>("acos", unit, [](Float x) { return math::acos(x); });
    report_unary<Float>("atan", positive, [](Float x) { return math::atan(x); });
    report_binary<Float>("atan2", angle, angle, [](Float y, Float x) { return math::atan2(y, x); });
    report_binary<Float>("pow", Range{-20.0, 20.0, true}, power,
                         [](Float x, Float y) { return math::pow(x, y); });
}

}

int main() {
    std::printf("kernel tier %d\n", static_cast<int>(math::batch_kernel_tier()));
    report_all<f32>();
    report_all<f64>();
    std::printf("checksum %g\n", checksum);
    return 0;
}
