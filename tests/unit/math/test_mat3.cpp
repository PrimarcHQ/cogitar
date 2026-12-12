#include "cogitar/math/mat3.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>

using namespace hx;
using namespace hx::math;

namespace {

template <class T>
constexpr auto bytes(T value) {
    return std::bit_cast<std::array<std::byte, sizeof(T)>>(value);
}

template <class M>
constexpr M diagonal(double x, double y, double z) {
    using S = decltype(M{}.columns[0].x);
    return {{{S(x), 0, 0}, {0, S(y), 0}, {0, 0, S(z)}}};
}

template <class M>
void check_columns(const M& actual, const M& expected) {
    for (int i = 0; i < 3; ++i) CHECK(actual.columns[i] == expected.columns[i]);
}

}

TEST_CASE_TEMPLATE("mat3 preserves the packed affine prefix and translation", M, Mat3, Mat3d) {
    static_assert(sizeof(Mat3) == 36 && sizeof(Mat3d) == 72);
    constexpr M m{{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}};
    constexpr auto affine = mat3x4_from(m, {10, 11, 12});
    static_assert(affine.columns[3].x == 10 && affine.columns[3].y == 11 && affine.columns[3].z == 12);
    static_assert(bytes(linear(affine)) == bytes(m));
    constexpr auto prefix = bytes(m);
    CHECK(std::equal(prefix.begin(), prefix.end(), bytes(affine).begin()));
}

TEST_CASE_TEMPLATE("mat3 shear distinguishes rows from columns", M, Mat3, Mat3d) {
    using V = decltype(M{}.columns[0].x);
    using Vector = std::remove_reference_t<decltype(M{}.columns[0])>;
    constexpr M m{{{2, 0, 0}, {1, 1, 0}, {0, 0, 1}}};
    static_assert(m * Vector{2, 3, 4} == Vector{7, 3, 4});
    static_assert(determinant(m) == 2);
    static_assert(transpose(m).columns[0] == Vector{2, 1, 0});
    static_assert((m * m).columns[1] == Vector{3, 1, 0});
    check_columns(inverse(m), M{{{V(0.5), 0, 0}, {V(-0.5), 1, 0}, {0, 0, 1}}});
    const auto normal = inverse_transpose(m) * Vector{1, 0, 0};
    CHECK(normal == Vector{V(0.5), V(-0.5), 0});
    CHECK(dot(normal, m * Vector{0, 1, 0}) == 0);
}

TEST_CASE_TEMPLATE("mat3 rejects singular and non-finite inverses", M, Mat3, Mat3d) {
    using S = decltype(M{}.columns[0].x);
    CHECK_FALSE(try_inverse(diagonal<M>(1, 0, 1)));
    CHECK_FALSE(try_inverse(diagonal<M>(1, std::numeric_limits<S>::infinity(), 1)));
    const auto result = try_inverse(diagonal<M>(1, 2, 4));
    REQUIRE(result.has_value());
    check_columns(*result, diagonal<M>(1, 0.5, 0.25));
#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
    CHECK(hx::test::child_rejects([] { (void)inverse(diagonal<M>(1, 0, 1)); }));
#endif
}

TEST_CASE("mat3 rejects reciprocal overflow even for a representable inverse") {
    CHECK_FALSE(try_inverse(diagonal<Mat3>(0x1p-45, 0x1p-45, 0x1p-45)));
    const auto result = try_inverse(diagonal<Mat3>(0x1p-30, 0x1p-30, 0x1p-30));
    REQUIRE(result.has_value());
    check_columns(*result, diagonal<Mat3>(0x1p30, 0x1p30, 0x1p30));
}

TEST_CASE("mat3 matches affine reduction order bit for bit") {
    hx::test::MathRandom random(0x5eed3004);
    auto sample = [&] { return 2 * random.next_f32_unit() - 1; };
    Mat3x4 b = mat3x4_identity;
    for (int i = 0; i < 100000; ++i) {
        const Quat q = normalize(Quat{sample(), sample(), sample(), sample()});
        const Vec3 scale{1.25f + 0.75f * sample(), 1.25f + 0.75f * sample(), 1.25f + 0.75f * sample()};
        const auto a = mat3x4_from_trs({}, q, scale);
        const auto m = linear(a);
        const Vec3 v{sample(), sample(), sample()};
        REQUIRE(bytes(inverse(m)) == bytes(linear(inverse(a))));
        REQUIRE(bytes(determinant(m)) == bytes(determinant(a)));
        REQUIRE(bytes(m * linear(b)) == bytes(linear(a * b)));
        REQUIRE(bytes(m * v) == bytes(transform_vector(a, v)));
        REQUIRE(bytes(mat3_from_rotation(q)) == bytes(linear(mat3x4_from_rotation(q))));
        b = a;
    }
}

TEST_CASE("mat3d preserves rotation precision beyond float") {
    const auto q = normalize(Quatd{0.125, -0.25, 0.5, 0.75});
    const auto m = mat3_from_rotation(q);
    CHECK(bytes(m) == bytes(linear(to_mat3x4(Transformd{.rotation = q}))));
    CHECK(std::abs(std::abs(dot(quat_from_mat3(m), q)) - 1) < 1e-14);
    CHECK(bytes(mat3d_identity) == bytes(diagonal<Mat3d>(1, 1, 1)));
    CHECK(bytes(mat3_identity) == bytes(diagonal<Mat3>(1, 1, 1)));
}
