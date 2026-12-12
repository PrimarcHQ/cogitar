#include "base/cpu/tier.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/dispatch.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/vec.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <array>
#include <bit>
#include <cstdlib>
#include <limits>

namespace {

using namespace hx;
using namespace hx::math;

using Words = std::array<u32, 16>;

Mat4x4 make_sample(test::MathRandom& random) {
    const auto finite = [&] {
        const u32 word = random.next_u32();
        // Include both signs, zeros and subnormals, without overflow in the products.
        const u32 exponent = ((word >> 23u) & 0xffu) % 184u;
        return std::bit_cast<f32>((word & 0x807fffffu) | (exponent << 23u));
    };
    Mat4x4 m{};
    for (Vec4& col : m.columns) {
        col = {finite(), finite(), finite(), finite()};
    }
    return m;
}

// Changing evaluation order or contracting a multiply-add changes the replay bit pattern.
TEST_CASE("matrix_simulation_dispatch_matches_scalar_bits_on_random_finite_inputs") {
    test::MathRandom random(0x9fe3b10fu);
    constexpr u32 samples = 65'536;
    for (u32 index = 0; index < samples; ++index) {
        const Mat4x4 a = make_sample(random);
        const Mat4x4 b = make_sample(random);
        const Mat4x4 scalar_result{{a * b.columns[0], a * b.columns[1],
                                     a * b.columns[2], a * b.columns[3]}};
        const auto scalar = std::bit_cast<Words>(scalar_result);
        const auto sim = std::bit_cast<Words>(multiply_dispatched(a, b));
        CAPTURE(index);
        CHECK(std::bit_cast<Words>(a * b) == scalar);
        CHECK(sim == scalar);
    }
}

// Numeric equality alone cannot distinguish zero signs or preserve a subnormal result.
TEST_CASE("matrix_simulation_dispatch_keeps_signed_zero_and_subnormal_bits") {
    constexpr f32 tiny = std::numeric_limits<f32>::denorm_min();
    constexpr Mat4x4 a{{{tiny, -tiny, 0, -0.0f},
                        {0, -0.0f, -0.0f, tiny},
                        {-0.0f, 0, tiny, -tiny},
                        {0, tiny, -tiny, -0.0f}}}; 
    constexpr Mat4x4 b{{{1, 0, 0, 0}, {-1, -1, -1, -1}, {0, 0, 1, 0}, {0, 0, -1, 1}}};
    constexpr auto expected = std::bit_cast<Words>(a * b);
    CHECK(std::bit_cast<Words>(a * b) == expected);
    CHECK(std::bit_cast<Words>(multiply_dispatched(a, b)) == expected);
}

// An asymmetric integer product catches swapped columns, operands or lane indices.
// This is not the FMA contraction guard; see matrix_simulation_dispatch_matches_fixed_runtime_result_bits.
TEST_CASE("matrix_multiply_matches_exact_integer_product_bits") {
    constexpr Mat4x4 a{{{1, 0, 2, -1}, {2, -1, 1, 0}, {3, 2, 0, 1}, {4, 1, -2, 2}}};
    constexpr Mat4x4 b{{{1, 0, 2, -1}, {0, 2, -1, 1}, {2, -1, 1, 0}, {-1, 1, 0, 2}}};
    constexpr Mat4x4 product{{{3, 3, 4, -1}, {5, -3, 0, 1}, {3, 3, 3, -1}, {9, 1, -5, 5}}};
    constexpr auto expected = std::bit_cast<Words>(product);
    static_assert(std::bit_cast<Words>(a * b) == expected);
    CHECK(std::bit_cast<Words>(a * b) == expected);
    CHECK(std::bit_cast<Words>(multiply_dispatched(a, b)) == expected);
}

// f32 words from hand-derived scalar multiply of the asymmetric runtime inputs (f64 intermediates
// rounded once per multiply/add); not sampled from Cogitar.
TEST_CASE("matrix_simulation_dispatch_matches_fixed_runtime_result_bits") {
    Mat4x4 a = mat4x4_identity;
    Mat4x4 b = mat4x4_identity;
    a.columns[0].x = -1.0f;
    a.columns[2].x = 0x1.0008p0f;
    b.columns[0].z = 0x1.fffp-1f;
    constexpr Words expected{0x00000000u, 0x00000000u, 0x3f7ff800u, 0x00000000u,
                             0x00000000u, 0x3f800000u, 0x00000000u, 0x00000000u,
                             0x3f800400u, 0x00000000u, 0x3f800000u, 0x00000000u,
                             0x00000000u, 0x00000000u, 0x00000000u, 0x3f800000u};
    CHECK(std::bit_cast<Words>(a * b) == expected);
    CHECK(std::bit_cast<Words>(multiply_dispatched(a, b)) == expected);
}

TEST_CASE("matrix_fast_dispatch_matches_scalar_bits_when_kernel_tier_is_scalar") {
    const cpu::KernelTier tier = matrix_kernel_tier();
    const auto forced = cpu::parse_kernel_tier_name(std::getenv("COGITAR_FORCE_TIER"));
    if (forced == cpu::KernelTier::scalar) {
        REQUIRE(tier == cpu::KernelTier::scalar);
    }
    if (tier != cpu::KernelTier::scalar) {
        return;
    }
    Mat4x4 a = mat4x4_identity;
    Mat4x4 b = mat4x4_identity;
    a.columns[0].x = -1.0f;
    a.columns[2].x = 0x1.0008p0f;
    b.columns[0].z = 0x1.fffp-1f;
    const Words scalar = std::bit_cast<Words>(a * b);
    const Words fast = std::bit_cast<Words>(multiply_dispatched(a, b, Determinism::fast));
    CHECK(fast == scalar);
}

// A cached fused path must still respect a forced unfused tier, in both column pairs.
TEST_CASE("matrix fast products preserve the selected tier's rounding") {
    constexpr f32 plus = 1.0f + 0x1p-13f;
    constexpr f32 minus = 1.0f - 0x1p-13f;
    constexpr Mat4x4 a{{{-1, 0, 1, 0}, {0, -1, 0, 1}, {plus, 0, 0, 0}, {0, plus, 0, 0}}};
    constexpr Mat4x4 b{{{1, 0, minus, 0}, {0, 1, 0, minus},
                        {-1, 0, -minus, 0}, {0, -1, 0, -minus}}};
    const auto tier = matrix_kernel_tier();
    const bool fused = tier == cpu::KernelTier::avx2 || tier == cpu::KernelTier::avx512 ||
                       tier == cpu::KernelTier::neon;
    // (1 + 2^-13)(1 - 2^-13) rounds to 1; only a fused subtraction retains -2^-26.
    const f32 residue = fused ? -0x1p-26f : 0.0f;
    const Mat4x4 product = multiply_dispatched(a, b, Determinism::fast);
    CHECK(product.columns[0].x == residue);
    CHECK(product.columns[1].y == residue);
    CHECK(product.columns[2].x == -residue);
    CHECK(product.columns[3].y == -residue);
}

}
