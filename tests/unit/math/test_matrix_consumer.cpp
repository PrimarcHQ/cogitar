#include "../../standalone_math/contraction.hpp"
#include "cogitar/math/dispatch.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/vec.hpp"
#include "sample_random.hpp"

#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace hx;
using namespace hx::math;

// A volatile product cannot meet the addition, so contraction has nothing to fuse; compilers
// shrink an exact f64 detour back to f32 operations and then fuse those.
f32 product(f32 a, f32 b) {
    const volatile f32 rounded = a * b;
    return rounded;
}

f32 sum(f32 a, f32 b) {
    return a + b;
}

f32 lane(f32 a0, f32 a1, f32 a2, f32 a3, Vec4 b) {
    return sum(sum(sum(product(a0, b.x), product(a1, b.y)), product(a2, b.z)), product(a3, b.w));
}

Vec4 reference(const Mat4x4& m, Vec4 v) {
    const Vec4* c = m.columns;
    return {.x = lane(c[0].x, c[1].x, c[2].x, c[3].x, v),
            .y = lane(c[0].y, c[1].y, c[2].y, c[3].y, v),
            .z = lane(c[0].z, c[1].z, c[2].z, c[3].z, v),
            .w = lane(c[0].w, c[1].w, c[2].w, c[3].w, v)};
}

using Words = std::array<u32, 16>;

u32 mismatches(const Mat4x4& a, const Mat4x4& b) {
    Mat4x4 expected{};
    for (usize column = 0; column < 4; ++column) {
        expected.columns[column] = reference(a, b.columns[column]);
    }
    const Words want = std::bit_cast<Words>(expected);
    u32 different = std::bit_cast<Words>(a * b) != want;
    different += std::bit_cast<Words>(multiply_dispatched(a, b)) != want;
    for (usize column = 0; column < 4; ++column) {
        different += std::bit_cast<std::array<u32, 4>>(a * b.columns[column]) !=
                     std::bit_cast<std::array<u32, 4>>(expected.columns[column]);
    }
    return different;
}

// Either product of x's first lane fused into the sum leaves a 2^-24 residue; unfused it is +0.
constexpr f32 near_one = 0x1.001p0f;
constexpr Mat4x4 witness_a{{{.x = near_one, .y = 0, .z = 0, .w = 0},
                            {.x = -near_one, .y = 0, .z = 0, .w = 0},
                            {.x = 0, .y = 0, .z = 0, .w = 0},
                            {.x = 0, .y = 0, .z = 0, .w = 0}}};
constexpr Vec4 witness_b{.x = near_one, .y = near_one, .z = 0, .w = 0};
constexpr Mat4x4 witness_bs{{witness_b, witness_b, witness_b, witness_b}};
constexpr Mat4x4 constant_product = witness_a * witness_bs;

}

int main() {
    u32 different = 0;
    different += !test::parallel_cross();
    Mat4x4 a = witness_a;
    Mat4x4 b = witness_bs;
    const Mat4x4 runtime = a * b;
    for (const Vec4& column : runtime.columns) {
        different += std::bit_cast<u32>(column.x) != 0u;
    }
    different += std::bit_cast<Words>(constant_product) != std::bit_cast<Words>(runtime);
    different += mismatches(a, b);
    std::printf("witness: %u mismatches (first lane 0x%08x)\n", different,
                std::bit_cast<u32>(runtime.columns[0].x));

    test::MathRandom random(0x5eed4a7u);
    const auto value = [&] { return random.next_f32_unit() * 2.0f - 1.0f; };
    u32 sampled = 0;
    for (int i = 0; i < 20000; ++i) {
        for (Vec4& column : a.columns) {
            column = {value(), value(), value(), value()};
        }
        for (Vec4& column : b.columns) {
            column = {value(), value(), value(), value()};
        }
        sampled += mismatches(a, b);
    }
    std::printf("random: %u mismatches\n", sampled);
    return different + sampled == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
