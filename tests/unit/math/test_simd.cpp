#include "cogitar/base/assert.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "hx/core/random.hpp"
#include "hx/core/simd/dispatch.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/simd_half.hpp"
#include "cogitar/math/simd_vectors.hpp"
#include "cogitar/math/vec.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "simd_rows.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace {

using namespace hx;
using namespace hx::math;
using namespace hx::test::simd_values;
using cpu::KernelTier;
using simd::Determinism;
using simd::Fma;

constexpr Vec4 vec4(f32 x, f32 y, f32 z, f32 w) noexcept {
    return {.x = x, .y = y, .z = z, .w = w};
}

bool same(f32 a, f32 b) noexcept {
    return std::isnan(a) ? std::isnan(b) : std::bit_cast<u32>(a) == std::bit_cast<u32>(b);
}

bool same_vec(Vec4 a, Vec4 b) noexcept {
    return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z) && same(a.w, b.w);
}

void check_fused(const Functions& f) {
    HX_REQUIRE(f.fma != nullptr);
    constexpr f32 inf = std::numeric_limits<f32>::infinity();
    // The rounded product in x is 1, but the exact product is 1 - 2^-26.
    const auto a = vec4(0x1.0008p0f, 0.0f, -0.0f, 0x1p-149f);
    const auto b = vec4(0x1.fffp-1f, inf, 1, 1);
    const auto c = vec4(-1, 1, -0.0f, 0x1p-149f);
    const auto edge = f.fma(a, b, c);
    CHECK(same(edge.x, -0x1p-26f));
    CHECK(std::isnan(edge.y));
    CHECK(same(edge.z, -0.0f));
    CHECK(same(edge.w, 0x1p-148f));
    core::Random random{0xf4a};
    const auto next = [&] { return std::bit_cast<f32>(random.next_u32()); };
    const auto vec = [&] { return vec4(next(), next(), next(), next()); };
    for (usize i = 0; i < 1024; ++i) {
        const auto x = vec();
        const auto y = vec();
        const auto z = vec();
        CHECK(same_vec(f.fma(x, y, z), vec4(std::fma(x.x, y.x, z.x), std::fma(x.y, y.y, z.y),
                                            std::fma(x.z, y.z, z.z), std::fma(x.w, y.w, z.w))));
    }
}

void check_values(const Functions& f, const Mat4x4& a, const Mat4x4& b) {
    Mat4x4 mat{};
    f.mat(&mat, &a, &b, 1);
    for (usize i = 0; i < 4; ++i) {
        CHECK(same_vec(a * b.columns[i], mat.columns[i]));
    }
    Vec4 v{};
    f.vec(&v, &a, &b.columns[0], 1);
    CHECK(same_vec(a * b.columns[0], v));

    const Vec4 x = a.columns[0];
    const Vec4 y = b.columns[0];
    const auto qa = std::bit_cast<Quat>(x);
    const auto qb = std::bit_cast<Quat>(y);
    Quat q{};
    f.quat(&q, &qa, &qb, 1);
    CHECK(same_vec(std::bit_cast<Vec4>(qa * qb), std::bit_cast<Vec4>(q)));
    f.min(&v, &x, &y, 1);
    CHECK(same_vec(math::min(x, y), v));
    f.max(&v, &x, &y, 1);
    CHECK(same_vec(math::max(x, y), v));
}

void check_half(const Functions& f, const simd::Float8& fp) {
    if (f.narrow == nullptr) return;
    HX_REQUIRE(f.widen != nullptr);
    simd::Half8 half{};
    f.narrow(&half, &fp, 1);
    simd::Float8 widened{};
    f.widen(&widened, &half, 1);
    for (usize i = 0; i < fp.size(); ++i) {
        const auto oracle = static_cast<_Float16>(fp[i]);
        if (!std::isnan(fp[i])) CHECK(half[i] == std::bit_cast<u16>(oracle));
        CHECK(same(static_cast<f32>(oracle), widened[i]));
    }
}

void differential(KernelTier tier, const Functions& f) {
    CAPTURE(static_cast<int>(tier));
    core::Random random{0xaaf4a};
    constexpr f32 nan = std::numeric_limits<f32>::quiet_NaN();
    constexpr f32 inf = std::numeric_limits<f32>::infinity();
    const Mat4x4 edge_a{{vec4(+0.0f, -0.0f, nan, 0x1p-149f), vec4(inf, -inf, 1.0f, -0.0f),
                         vec4(-0x1p-149f, 0x1p-126f, -2.0f, 1.0f), vec4(1.0f, nan, inf, -inf)}};
    const Mat4x4 edge_b{{vec4(-0.0f, +0.0f, 1.0f, nan), vec4(-inf, inf, -1.0f, -0.0f),
                         vec4(0x1p-149f, -0x1p-126f, -2.0f, 1.0f), vec4(1.0f, -nan, -inf, inf)}};
    check_values(f, edge_a, edge_b);
    check_values(f, edge_b, edge_a);

    // The rounded product is 1, but the exact product is 1 - 2^-26.
    Mat4x4 witness{};
    witness.columns[0].x = -1;
    witness.columns[1].x = 0x1.0008p0f;
    const auto weights = vec4(1, 0x1.fffp-1f, 0, 0);
    Vec4 actual{};
    f.vec(&actual, &witness, &weights, 1);
    CHECK(same(actual.x, 0.0f));

    const simd::Float8 half_edges{+0.0f, -0.0f, 0x1p-25f, 0x1.8p-24f, 65504, 65520, -inf, nan};
    const simd::Half8 half_expected{0x0000, 0x8000, 0x0000, 0x0002, 0x7bff, 0x7c00, 0xfc00, 0};
    simd::Half8 encoded{};
    if (f.narrow != nullptr) {
        f.narrow(&encoded, &half_edges, 1);
        for (usize i = 0; i + 1 < half_edges.size(); ++i) {
            CHECK(encoded[i] == half_expected[i]);
        }
    }
    check_half(f, half_edges);

    for (usize i = 0; i < 1024; ++i) {
        const auto next = [&] {
            return static_cast<f32>(static_cast<i32>(random.next_u32() % 65536) - 32768) * 0x1p-10f;
        };
        const auto column = [&] { return vec4(next(), next(), next(), next()); };
        check_values(f, {{column(), column(), column(), column()}},
                     {{column(), column(), column(), column()}});
        simd::Float8 fp{};
        for (auto& lane : fp) {
            lane = std::bit_cast<f32>(random.next_u32());
        }
        check_half(f, fp);
    }

    const simd::UVec4 u{.x = 0xffffffffu, .y = 16, .z = 1, .w = 0x80000000u};
    const simd::UVec4 v{.x = 4, .y = 12, .z = 0xffffffffu, .w = 0x80000000u};
    simd::UVec4 wrapped{};
    f.add_u32(&wrapped, &u, &v, 1);
    CHECK(wrapped == simd::UVec4{.x = 3, .y = 28, .z = 0, .w = 0});
}

TEST_CASE("each_runnable_x86_value_row_matches_its_fp_oracle") {
    cpu::require_ieee_fp_environment();
    const auto best = cpu::best_kernel_tier(cpu::features());
    // The test reads the launcher's value without changing the environment.
    if (std::getenv("HX_TEST_EXPECT_AVX512") != nullptr) {
        CHECK(best == KernelTier::avx512);
        CHECK(force(KernelTier::avx512, Fma::off) != nullptr);
        CHECK(force(KernelTier::avx512, Fma::on) != nullptr);
    }
    const auto built = rows();
    for (const auto tier :
         {KernelTier::scalar, KernelTier::sse4_2, KernelTier::avx2, KernelTier::avx512}) {
        for (const auto fma : {Fma::off, Fma::on}) {
            if (tier > best || simd::detail::row(built, tier, fma) == nullptr) continue;
            const auto* f = force(tier, fma);
            HX_REQUIRE(f != nullptr);
            if (fma == Fma::off) {
                differential(tier, *f);
            } else {
                check_fused(*f);
            }
        }
    }
}

unsigned scalar_marker() noexcept {
    return 1;
}

unsigned sse_marker() noexcept {
    return 2;
}

unsigned fused_marker() noexcept {
    return 3;
}

unsigned high_marker() noexcept {
    return 4;
}

TEST_CASE("simulation_skips_fused_rows_and_unsupported_tiers") {
    using Marker = unsigned (*)() noexcept;
    constexpr simd::KernelRows<Marker> fixture{{{scalar_marker, nullptr},
                                                {sse_marker, nullptr},
                                                {nullptr, fused_marker},
                                                {high_marker, nullptr},
                                                {high_marker, nullptr}}};
    const auto choose = [&](KernelTier tier, Determinism mode) {
        return simd::detail::select_in_order(fixture, simd::detail::x86_order, tier, mode)();
    };
    CHECK(choose(KernelTier::avx512, Determinism::simulation) == 4);
    CHECK(choose(KernelTier::avx512, Determinism::fast) == 4);
    CHECK(choose(KernelTier::avx2, Determinism::simulation) == 2);
    CHECK(choose(KernelTier::avx2, Determinism::fast) == 3);
    CHECK(choose(KernelTier::sse4_2, Determinism::fast) == 2);
    CHECK(choose(KernelTier::scalar, Determinism::fast) == 1);
    CHECK(simd::detail::select_in_order(fixture, simd::detail::arm_order, KernelTier::neon,
                                        Determinism::simulation)() == 4);
#if defined(HX_SIMD_FORCE_SCALAR)
    CHECK(simd::detail::select(fixture, KernelTier::avx2, Determinism::simulation)() == 1);
    CHECK(simd::detail::select(fixture, KernelTier::avx2, Determinism::fast)() == 1);
#elif defined(HX_DETERMINISTIC)
    CHECK(simd::detail::select(fixture, KernelTier::avx2, Determinism::fast)() == 2);
#else
    CHECK(simd::detail::select(fixture, KernelTier::avx2, Determinism::fast)() == 3);
#endif
}

TEST_CASE("startup_dispatch_is_callable_and_refuses_a_second_write") {
    const auto& table = simd::kernels(Determinism::simulation);
    std::array<u64, 2> first{0, 0xffffffffffffffffu};
    std::array<u64, 2> second{17, 2};
    const std::array slots{first.data(), second.data()};
    std::array<u64, 2> sum{};
    table.ledger_sum_u64(sum.data(), slots.data(), slots.size(), sum.size());
    CHECK(sum == std::array<u64, 2>{17, 1});
    table.trs_transform_batch(nullptr, 0);
    table.mat3x4_mul_batch(nullptr, 0);
    table.aabb_frustum_cull_batch(nullptr, 0);
    const auto attempted_write = test::run_in_child([] {
        core::set_assert_reporter(
            [](const core::AssertSite&, const char*) noexcept { std::_Exit(42); });
        simd::init_kernels();
    });
    CHECK(attempted_write.exit_code == 42);
}

}
