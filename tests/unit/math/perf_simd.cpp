#include "cogitar/base/config.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "hx/core/simd/dispatch.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/simd_half.hpp"
#include "cogitar/math/simd_vectors.hpp"
#include "cogitar/math/vec.hpp"
#include "hx/test/test.hpp"
#include "simd_rows.hpp"

#include <nanobench.h>

#include <array>
#include <print>

namespace {

using namespace hx;
using namespace hx::math;
using namespace hx::test::simd_values;
using namespace ankerl::nanobench;

constexpr usize block_size = 64;
constexpr u64 iterations = 1'000'000;
constexpr f64 value_floor = 1.5;
constexpr f64 matrix_floor = 2.0;
constexpr f64 matrix_avx2_over_sse_floor = 1.4;

template <class Work>
f64 measure(const char* name, usize work_per_call, Work work) {
    Bench bench;
    bench.epochs(7)
        .epochIterations((iterations + work_per_call - 1) / work_per_call)
        .warmup(10'000 / work_per_call)
        .batch(static_cast<f64>(work_per_call))
        .run(name, work);
    return bench.results().front().median(Result::Measure::elapsed) * 1e9 /
           static_cast<f64>(work_per_call);
}

template <class T, class L, class R>
f64 time_binary(const char* name, Binary<T, L, R> fn, const std::array<L, block_size>& a,
                const std::array<R, block_size>& b) {
    alignas(HX_CACHE_LINE_BYTES) std::array<T, block_size> out{};
    return measure(name, block_size, [&] {
        fn(out.data(), a.data(), b.data(), block_size);
        doNotOptimizeAway(out);
    });
}

template <class T, class S>
f64 time_unary(const char* name, Unary<T, S> fn, const std::array<S, block_size>& input) {
    alignas(HX_CACHE_LINE_BYTES) std::array<T, block_size> out{};
    return measure(name, block_size, [&] {
        fn(out.data(), input.data(), block_size);
        doNotOptimizeAway(out);
    });
}

template <class T, class L, class R>
void time_rows(const char* name, Binary<T, L, R> Functions::* member,
               const std::array<L, block_size>& a, const std::array<R, block_size>& b,
               f64 scalar_floor = value_floor, f64 sse_budget_ns = 0.0,
               f64 avx2_over_sse_floor = 0.0) {
    const auto& scalar = *force(cpu::KernelTier::scalar, simd::Fma::off);
    const auto& sse = *force(cpu::KernelTier::sse4_2, simd::Fma::off);
    const auto& avx = *force(cpu::KernelTier::avx2, simd::Fma::off);
    const f64 plain_ns = time_binary("scalar", scalar.*member, a, b);
    const f64 sse_ns = time_binary("SSE4.2", sse.*member, a, b);
    const f64 avx_ns = time_binary("AVX2", avx.*member, a, b);
    std::println("{}: scalar {:.3f} ns; SSE4.2 {:.3f} ns ({:.3f}x); AVX2 {:.3f} ns ({:.3f}x)", name,
                 plain_ns, sse_ns, plain_ns / sse_ns, avx_ns, plain_ns / avx_ns);
    CAPTURE(name);
    CHECK(plain_ns / sse_ns >= scalar_floor);
    CHECK(plain_ns / avx_ns >= scalar_floor);
    if (avx2_over_sse_floor != 0.0) CHECK(sse_ns / avx_ns >= avx2_over_sse_floor);
    if (sse_budget_ns != 0.0) CHECK(sse_ns <= sse_budget_ns);
}

TEST_CASE("native_value_type_throughput") {
    cpu::require_ieee_fp_environment();
    HX_REQUIRE(force(cpu::KernelTier::avx2, simd::Fma::off) != nullptr);
    std::array<Mat4x4, block_size> ma{}, mb{};
    std::array<Vec4, block_size> vec{}, other{};
    std::array<Quat, block_size> qa{}, qb{};
    std::array<simd::UVec4, block_size> ui{}, uj{};
    for (usize i = 0; i < block_size; ++i) {
        const auto x = static_cast<f32>(i) * 0.0625f;
        ma[i] = {{{.x = x, .y = 2, .z = 3, .w = 0.125f},
                  {.x = 2, .y = x, .z = 4, .w = 0.25f},
                  {.x = 3, .y = 4, .z = x, .w = 0.5f},
                  {.x = 4, .y = 3, .z = 2, .w = x}}};
        mb[block_size - i - 1] = ma[i];
        vec[i] = {.x = x, .y = x + 2, .z = x - 2, .w = 1};
        other[i] = {.x = x * 2, .y = x * 3, .z = x * 4, .w = -1};
        qa[i] = {.x = x, .y = x - 1, .z = x + 1, .w = x};
        qb[i] = {.x = x - 2, .y = x + 2, .z = x, .w = x};
        const auto j = static_cast<u32>(i);
        ui[i] = {.x = j, .y = j + 17, .z = j - 3, .w = j * 4};
        uj[i] = {.x = j * 4, .y = j - 3, .z = j + 17, .w = j};
    }
    time_rows("Mat44", &Functions::mat, ma, mb, matrix_floor, 5.5, matrix_avx2_over_sse_floor);
    time_rows("Vec4", &Functions::vec, ma, vec, value_floor, 2.0);
    time_rows("Quat", &Functions::quat, qa, qb, value_floor, 2.5);
    time_rows("Vec4 min", &Functions::min, vec, other);
    time_rows("Vec4 max", &Functions::max, vec, other);
    time_rows("UVec4 add", &Functions::add_u32, ui, uj);
}

TEST_CASE("native_half_conversion_throughput") {
    cpu::require_ieee_fp_environment();
    HX_REQUIRE(force(cpu::KernelTier::avx2, simd::Fma::off) != nullptr);
    const auto& scalar = *force(cpu::KernelTier::scalar, simd::Fma::off);
    const auto& avx = *force(cpu::KernelTier::avx2, simd::Fma::off);
    alignas(HX_CACHE_LINE_BYTES) std::array<simd::Float8, block_size> src{};
    alignas(HX_CACHE_LINE_BYTES) std::array<simd::Half8, block_size> half{};
    for (usize i = 0; i < src.size(); ++i) {
        for (usize j = 0; j < src[i].size(); ++j) {
            src[i][j] = static_cast<f32>(i * 16 + j) * 0x1p-14f;
        }
    }
    scalar.narrow(half.data(), src.data(), block_size);
    const f64 narrow_scalar = time_unary("scalar narrow", scalar.narrow, src);
    const f64 narrow_hw = time_unary("F16C narrow", avx.narrow, src);
    const f64 widen_scalar = time_unary("scalar widen", scalar.widen, half);
    const f64 widen_hw = time_unary("F16C widen", avx.widen, half);
    std::println("F16C narrow: {:.3f} ns ({:.3f}x scalar)", narrow_hw, narrow_scalar / narrow_hw);
    std::println("F16C widen: {:.3f} ns ({:.3f}x scalar)", widen_hw, widen_scalar / widen_hw);
    CHECK(narrow_scalar / narrow_hw >= 5.0);
    CHECK(widen_scalar / widen_hw >= 5.0);
    constexpr f64 half_budget_ns = 1.0;
    CHECK(narrow_hw <= half_budget_ns);
    CHECK(widen_hw <= half_budget_ns);
}

TEST_CASE("predicted_batch_indirect_call_meets_budget") {
    const auto fn = simd::detail::select(batch_tick_rows, cpu::best_kernel_tier(cpu::features()),
                                         simd::Determinism::simulation);
    u32 counter = 0;
    const f64 ns = measure("batch indirect call", 1, [&] {
        fn(&counter, 1);
        doNotOptimizeAway(counter);
    });
    std::println("Batch indirect call: {:.3f} ns", ns);
    CHECK(counter == 7 * iterations + 10'000);
    CHECK(ns <= 1.5);
}

}
