#include "cogitar/base/cpu.hpp"
#include "cogitar/math/dispatch.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/transcendental.hpp"
#include "cogitar/math/vec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>

int main() {
    using namespace hx::math;
    const Vec2 value{hx::math::sin(0.0f), hx::math::cos(0.0f)};
    const auto features = hx::cpu::features();
    const auto baseline = hx::cpu::build_baseline();
    const bool covers_baseline = (features.bits & baseline.bits) == baseline.bits;
    if (value != Vec2{0.0f, 1.0f} || !covers_baseline) return 1;

    // Independent loads keep the compiler from folding away a contraction residue.
    const volatile Vec3 n = normalize(Vec3{-1, 1, 0});
    const Vec3 a{n.x, n.y, n.z};
    const Vec3 b{n.x, n.y, n.z};
    const Vec3 result = cross(a, b);
    if (result != Vec3{}) {
        std::printf("expected zero cross: (%a, %a, %a)\n", result.x, result.y, result.z);
        return 7;
    }

    using enum hx::cpu::KernelTier;
    const auto tier = matrix_kernel_tier();
#if defined(HX_SIMD_FORCE_SCALAR)
    if (tier != scalar) return 2;
#else
    auto expected = hx::cpu::best_kernel_tier(features);
    if (const char* name = std::getenv("COGITAR_FORCE_TIER")) {
        const std::string_view forced{name};
        const bool sse = forced == "sse42" || forced == "sse4_2";
        if (forced == "scalar") expected = scalar;
#if defined(HX_CPU_X86)
        if (forced == "neon") expected = scalar;
        if (sse) expected = std::min(expected, sse4_2);
        if (forced == "avx2") expected = std::min(expected, avx2);
#else
        if (sse || forced == "avx2" || forced == "avx512") expected = scalar;
#endif
    }
    if (tier != expected) return 2;
#endif

    auto lhs = mat4x4_identity;
    auto rhs = mat4x4_identity;
    lhs.columns[0].x = -1.0f;
    lhs.columns[2].x = 0x1.0008p0f;
    rhs.columns[0].z = 0x1.fffp-1f;
    const Mat4x4 reference_product = lhs * rhs;
    const auto simulation = multiply_dispatched(lhs, rhs);
    const auto fast = multiply_dispatched(lhs, rhs, Determinism::fast);

    auto column_equal = [](const Vec4& left, const Vec4& right) {
        return left.x == right.x && left.y == right.y && left.z == right.z && left.w == right.w;
    };
    for (hx::u32 column = 0; column < 4; ++column) {
        if (!column_equal(simulation.columns[column], reference_product.columns[column])) return 3;
    }

    // FMA fuses one multiply-add; separate mul/add can differ by one ulp in cancellation witnesses.
    constexpr float kFmaElementSlack = 0x1p-26f;
    for (hx::u32 column = 0; column < 4; ++column) {
        const Vec4& reference = reference_product.columns[column];
        const Vec4& approx = fast.columns[column];
        const float deltas[] = {std::fabs(approx.x - reference.x), std::fabs(approx.y - reference.y),
                                std::fabs(approx.z - reference.z), std::fabs(approx.w - reference.w)};
        for (float delta : deltas) {
            if (delta > kFmaElementSlack) return 4;
        }
    }

    const float residual = tier == avx2 || tier == avx512 || tier == neon ? -0x1p-26f : 0;
    return fast.columns[0].x == residual ? 0 : 5;
}
