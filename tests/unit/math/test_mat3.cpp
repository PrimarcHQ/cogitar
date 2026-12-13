#include "cogitar/math/mat3.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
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
    CHECK_FALSE(try_inverse(diagonal<M>(1, static_cast<double>(std::numeric_limits<S>::infinity()), 1)));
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

namespace {

template <class M>
void check_eigen(const M& a) {
    using T = decltype(a.columns[0].x);
    const auto [values, v] = eigen_symmetric(a);
    const T lambda[]{values.x, values.y, values.z};
    REQUIRE(values.x >= values.y);
    REQUIRE(values.y >= values.z);
    const auto& [x, y, z] = a.columns;
    const T scale = std::max({length(x), length(y), length(z)});
    constexpr T tol = 32 * std::numeric_limits<T>::epsilon();
    REQUIRE(std::abs(x.x + y.y + z.z - (values.x + values.y + values.z)) <= tol * scale);
    REQUIRE(std::abs(determinant(v) - 1) <= tol);
    const M gram = transpose(v) * v;
    const M identity = diagonal<M>(1, 1, 1);
    for (int i = 0; i < 3; ++i) {
        const auto axis = v.columns[i];
        REQUIRE(length(a * axis - axis * lambda[i]) <= tol * scale);
        REQUIRE(length(gram.columns[i] - identity.columns[i]) <= tol);
    }
}

}

TEST_CASE_TEMPLATE("eigen sorts diagonal axes without reflecting the frame", M, Mat3f, Mat3d) {
    const auto [values, v] = eigen_symmetric(diagonal<M>(2, 3, -1));
    CHECK(values.x == 3);
    CHECK(values.y == 2);
    CHECK(values.z == -1);
    check_columns(v, M{{{0, 1, 0}, {1, 0, 0}, {0, 0, -1}}});
}

TEST_CASE_TEMPLATE("eigen reads only the upper triangle and splits a coupled pair", M, Mat3f, Mat3d) {
    using T = decltype(M{}.columns[0].x);
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const M a{{{-1, 3, 0}, {3, -1, 0}, {0, 0, 5}}};
    const auto result = eigen_symmetric(M{{{-1, nan, nan}, {3, -1, nan}, {0, 0, 5}}});
    CHECK(result.values.x == 5);
    CHECK(result.values.y == 2);
    CHECK(result.values.z == -4);
    check_columns(result.vectors, eigen_symmetric(a).vectors);
    check_eigen(a);
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE_TEMPLATE("eigen rejects non-finite upper triangle entries", M, Mat3f, Mat3d) {
    using T = decltype(M{}.columns[0].x);
    CHECK(hx::test::child_rejects([] {
        M m = diagonal<M>(1, 2, 3);
        m.columns[2].y = std::numeric_limits<T>::quiet_NaN();
        (void)eigen_symmetric(m);
    }));
    CHECK(hx::test::child_rejects([] {
        M m = diagonal<M>(1, 2, 3);
        m.columns[1].y = std::numeric_limits<T>::infinity();
        (void)eigen_symmetric(m);
    }));
}
#endif

TEST_CASE_TEMPLATE("eigen keeps a basis for repeated moments", M, Mat3f, Mat3d) {
    check_eigen(M{});
    check_eigen(diagonal<M>(7, 7, 7));
    // I + uu^T for u = (1,1,1) has spectrum (4,1,1).
    const M a{{{2, 1, 1}, {1, 2, 1}, {1, 1, 2}}};
    check_eigen(a);
    const auto values = eigen_symmetric(a).values;
    CHECK(length(values - decltype(values){4, 1, 1}) <= 8 * std::numeric_limits<decltype(values.x)>::epsilon());
}

TEST_CASE_TEMPLATE("eigen residual, trace and orthogonality hold across scales", M, Mat3f, Mat3d) {
    using T = decltype(M{}.columns[0].x);
    hx::test::MathRandom random(0x35eeda);
    for (int i = 0; i < 2048; ++i) {
        const T scale = std::ldexp(T(1), i % 81 - 40);
        auto sample = [&] { return scale * (2 * static_cast<T>(random.next_f32_unit()) - 1); };
        const T xy = sample(), xz = sample(), yz = sample();
        check_eigen(M{{{sample(), xy, xz}, {xy, sample(), yz}, {xz, yz, sample()}}});
    }
}

TEST_CASE_TEMPLATE("eigen replays every value and column bit across tiers", M, Mat3f, Mat3d) {
    // FNV-1a of an independent dense rotation-matrix reference, in column order.
    const M cases[]{
        {{{4, 1, -2}, {1, 3, 2}, {-2, 2, 1}}},
        {{{-1, 3, 0}, {3, -1, 0}, {0, 0, 5}}},
        {{{2, 1, 1}, {1, 2, 1}, {1, 1, 2}}},
    };
    u64 hash = 14695981039346656037ull;
    for (const M& a : cases) {
        const auto [values, v] = eigen_symmetric(a);
        for (auto column : {values, v.columns[0], v.columns[1], v.columns[2]}) {
            for (std::byte b : bytes(column)) hash = (hash ^ std::to_integer<u64>(b)) * 1099511628211ull;
        }
    }
    CHECK(hash == (sizeof(M) == sizeof(Mat3f) ? 0x91a9eb685d6c97fcull : 0x9ca7971e60c1ac4dull));
}
