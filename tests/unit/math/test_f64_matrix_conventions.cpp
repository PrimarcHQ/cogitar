#include "cogitar/math/mat4x4d.hpp"
#include "hx/test/test.hpp"

using namespace hx;
using namespace hx::math;

TEST_CASE("f64_mat4_preserves_f32_conventions_for_widened_input") {
    constexpr Mat4x4 a{{{-2, 0, 0, 0}, {1, 2, 0, 0}, {0, 1, 4, 0}, {3, -1, 2, 2}}};
    constexpr Mat4x4 b{{{1, 0, 0, 0}, {0, 0, 1, 0}, {0, 2, 0, 0}, {1, 2, -1, 1}}};
    const Mat4x4d wide_a = to_f64(a);
    const Mat4x4d wide_b = to_f64(b);
    const Mat4x4 product = a * b;
    const Mat4x4d wide_product = wide_a * wide_b;
    const Mat4x4 transposed = transpose(a);
    const Mat4x4d wide_transposed = transpose(wide_a);
    for (u32 column = 0; column < 4; ++column) {
        CAPTURE(column);
        CHECK(wide_product.columns[column] == to_f64(product.columns[column]));
        CHECK(wide_transposed.columns[column] == to_f64(transposed.columns[column]));
    }
    constexpr Vec3 point_m{1, -2, 0.5f};
    const Vec4 clip = a * extend(point_m, 1.0f);
    CHECK(clip == Vec4{-1, -4.5f, 4, 2});
    CHECK(wide_a * extend(to_f64(point_m), 1.0) == to_f64(clip));
    CHECK(transform_point(wide_a, to_f64(point_m)) == Vec3d{-1, -4.5, 4});
}

TEST_CASE("f64_inverse_retains_exact_small_determinants_through_cancellation") {
    // The leading block has determinant n*n - (n-1)*(n+1) = 1.
    constexpr f64 n = 0x1p26;
    constexpr Mat4x4d large_terms{
        {{n, n + 1, 0, 0}, {n - 1, n, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};
    CHECK(determinant(large_terms) == 1.0);
    const Mat4x4d inverse_large = inverse(large_terms);
    CHECK(inverse_large.columns[0] == Vec4d{n, -(n + 1), 0, 0});
    CHECK(inverse_large.columns[1] == Vec4d{-(n - 1), n, 0, 0});

    // Perturb the singular all-ones leading block by delta. Its adjugate is exact.
    constexpr f64 delta = 0x1p-50;
    constexpr Mat4x4d near_singular{
        {{1, 1, 0, 0}, {1, 1 + delta, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};
    CHECK(determinant(near_singular) == delta);
    const Mat4x4d inverse_near = inverse(near_singular);
    CHECK(inverse_near.columns[0] == Vec4d{0x1p50 + 1, -0x1p50, 0, 0});
    CHECK(inverse_near.columns[1] == Vec4d{-0x1p50, 0x1p50, 0, 0});
    CHECK(inverse_near.columns[2] == Vec4d{0, 0, 1, 0});
    CHECK(inverse_near.columns[3] == Vec4d{0, 0, 0, 1});
}
