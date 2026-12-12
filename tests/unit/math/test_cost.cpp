#include "cogitar/base/types.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/transcendental.hpp"
#include "cogitar/math/vec.hpp"
#include "cogitar/math/world_position.hpp"
#include "hx/test/reference_baseline.hpp"
#include "hx/test/test.hpp"

#include <nanobench.h>

#include <array>
#include <cmath>
#include <print>

#ifdef HX_TEST_MATH_MAC
#include "cogitar/base/assert.hpp"

#include <pthread/qos.h>
#endif

namespace {

using namespace hx;
using namespace hx::math;
using namespace ankerl::nanobench;

constexpr usize input_count = 64;
constexpr u64 iteration_count = 1'000'000;
constexpr u64 warmup_count = 10'000;
constexpr u64 epoch_count = 7;

template <class Function>
f64 measure(const char* name, Function function) {
#ifdef HX_TEST_MATH_MAC
    HX_CHECK(pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0);
#endif
    usize index = 0;
    Bench bench;
    bench.epochs(epoch_count).epochIterations(iteration_count).warmup(warmup_count).run(name, [&] {
        function(index);
        index = (index + 1) % input_count;
    });
    return bench.results().front().median(Result::Measure::elapsed) * 1e9;
}

constexpr bool is_mac =
#ifdef HX_TEST_MATH_MAC
    true;
#else
    false;
#endif

TEST_CASE("scalar_matrix_product_meets_l1_budget") {
    std::array<Mat4x4, input_count> inputs{};
    for (usize i = 0; i < input_count; ++i) {
        const f32 x = static_cast<f32>(i) * 0.0625f;
        inputs[i] = Mat4x4{{{x, 2, 3, 0.1f}, {2, x, 4, 0.2f}, {3, 4, x, 0.3f}, {4, 3, 2, x}}};
    }
    const f64 ns = measure("Mat4x4 product", [&](usize i) {
        const Mat4x4 value = inputs[i] * inputs[(i + 1) % input_count];
        doNotOptimizeAway(value);
    });
    CHECK(ns <= (is_mac ? 22 : 18));
}

TEST_CASE("scalar_quaternion_product_meets_l1_budget") {
    std::array<Quat, input_count> inputs{};
    for (usize i = 0; i < input_count; ++i) {
        const f32 x = static_cast<f32>(i) * 0.0625f;
        inputs[i] = {x, x + 0.3f, x - 0.6f, x - 0.7f};
    }
    const f64 ns = measure("Quat product", [&](usize i) {
        const Quat value = inputs[i] * inputs[(i + 1) % input_count];
        doNotOptimizeAway(value);
    });
    CHECK(ns <= (is_mac ? 8 : 6));
}

// A libm ratio is informational; the absolute limits catch regressions.
template <class Float>
using Unary = Float (*)(Float);

template <class Float>
void compare(const char* name, Unary<Float> oracle, Unary<Float> baseline, Float low, Float high,
             f64 budget_ns) {
    std::array<Float, input_count> inputs{};
    for (usize i = 0; i < input_count; ++i) {
        const auto fraction = static_cast<Float>((i * 45 + 23) % input_count);
        inputs[i] = low + (high - low) * (fraction + Float{0.5}) / static_cast<Float>(input_count);
    }
    const auto time_function = [&](const char* label, Unary<Float> function) {
        return measure(label, [&](usize i) { doNotOptimizeAway(function(inputs[i])); });
    };
    const f64 oracle_ns = time_function(name, oracle);
    const f64 libm_ns = time_function("same inputs, libm", baseline);
    const f64 ratio = oracle_ns / libm_ns;
    std::println("{}: {:.3f} ns / {:.3f} ns = {:.4f}x", name, oracle_ns, libm_ns, ratio);
    CAPTURE(name);
    CHECK(oracle_ns <= budget_ns);
    test::check_no_regress(name, oracle_ns);
}

TEST_CASE("scalar_binary32_transcendentals_meet_the_absolute_budget_without_regressing") {
    const f64 limit_ns = is_mac ? 25 : 20;
    compare<f32>("sin f32", math::sin, std::sin, -3.125f, 3.125f, limit_ns);
    compare<f32>("cos f32", math::cos, std::cos, -3.125f, 3.125f, limit_ns);
    compare<f32>("exp f32", math::exp, std::exp, -16.0f, 16.0f, limit_ns);
    compare<f32>("log f32", math::log, std::log, 0.125f, 8.0f, limit_ns);
}

TEST_CASE("scalar_binary64_transcendentals_meet_the_absolute_budget_without_regressing") {
    const f64 limit_ns = is_mac ? 35 : 30;
    compare<f64>("sin f64", math::sin, std::sin, -3.125, 3.125, limit_ns);
    compare<f64>("cos f64", math::cos, std::cos, -3.125, 3.125, limit_ns);
    compare<f64>("exp f64", math::exp, std::exp, -16.0, 16.0, limit_ns);
    compare<f64>("log f64", math::log, std::log, 0.125, 8.0, limit_ns);
}

TEST_CASE("scalar_world_conversion_pair_meets_l1_budget") {
    std::array<WorldPosition, input_count> positions{};
    const WorldPosition origin{0x1p24, -0x1p24, 1.0};
    for (usize i = 0; i < input_count; ++i) {
        const f64 offset_m = static_cast<f64>(i) * 0.0625;
        positions[i] = {origin.x_m + offset_m, origin.y_m - offset_m, 1.0 + offset_m};
    }
    const f64 ns = measure("to_relative + split_hi_lo", [&](usize i) {
        const WorldPosition& position = positions[i];
        const Vec3 relative = to_relative(position, origin);
        const HiLo split = split_hi_lo(position);
        doNotOptimizeAway(relative);
        doNotOptimizeAway(split);
    });
    CHECK(ns <= (is_mac ? 5 : 4));
}

}
