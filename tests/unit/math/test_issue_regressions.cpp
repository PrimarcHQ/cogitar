#include "cogitar/math/bvh.hpp"
#include "cogitar/math/geometry.hpp"
#include "cogitar/math/pow_batch.hpp"
#include "cogitar/math/transcendental.hpp"
#include "cogitar/math/transform.hpp"
#include "cogitar/math/transform_batch.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <type_traits>

namespace {
using namespace hx;
using namespace hx::math;

template <class S>
auto bits(S value) {
    return std::bit_cast<std::conditional_t<sizeof(S) == 4, u32, u64>>(value);
}

template <class S, usize N>
void check_unary(std::array<S, N> input, std::array<S, N> expected, S (*scalar)(S),
                 void (*batch)(std::span<const S>, std::span<S>)) {
    std::array<S, N> output{};
    batch(input, output);
    auto inplace = input;
    batch(inplace, inplace);
    for (usize i = 0; i < N; ++i) {
        CAPTURE(i);
        CHECK(bits(scalar(input[i])) == bits(expected[i]));
        CHECK(bits(output[i]) == bits(expected[i]));
        CHECK(bits(inplace[i]) == bits(expected[i]));
    }
}

template <class S, usize N>
void check_binary(std::array<S, N> a, std::array<S, N> b, std::array<S, N> expected,
                  S (*scalar)(S, S),
                  void (*batch)(std::span<const S>, std::span<const S>, std::span<S>)) {
    std::array<S, N> output{};
    batch(a, b, output);
    auto left = a;
    auto right = b;
    batch(left, b, left);
    batch(a, right, right);
    for (usize i = 0; i < N; ++i) {
        CAPTURE(i);
        CHECK(bits(scalar(a[i], b[i])) == bits(expected[i]));
        CHECK(bits(output[i]) == bits(expected[i]));
        CHECK(bits(left[i]) == bits(expected[i]));
        CHECK(bits(right[i]) == bits(expected[i]));
    }
}

// Exceptional neighbours must not change negative-base parity or reciprocal handling.
TEST_CASE("pow isolates zero and subnormal neighbours") {
    std::array<f32, 4> bases{-2, 0, -2, 0x1p-149f};
    std::array<f32, 4> powers{3, 2, -2, 1};
    std::array<f32, 4> expected{-8, 0, 0.25f, 0x1p-149f};
    for (usize offset = 0; offset < bases.size(); ++offset) {
        CAPTURE(offset);
        check_binary<f32, 4>(bases, powers, expected, math::pow, math::pow);
        for (auto* row : {&bases, &powers, &expected})
            std::ranges::rotate(*row, row->begin() + 1);
    }
}

// Discarding either zero sign loses the side of the branch cut at the origin.
TEST_CASE_TEMPLATE("atan2 preserves both zero signs across the cut", S, f32, f64) {
    constexpr S pi = std::numbers::pi_v<S>;
    constexpr std::array<S, 4> y{0, -0.0, 0, -0.0};
    constexpr std::array<S, 4> expected{0, -0.0, pi, -pi};
    for (S x : {S(1), S(0)}) {
        check_binary<S, 4>(y, {x, x, -x, -x}, expected, math::atan2, math::atan2);
    }
}

// Tiny-angle shortcuts must not flush or flip the least negative subnormal.
TEST_CASE("tan retains the signed minimum subnormals in either lane") {
    for (f64 x : {-0x1p-1074, 0x1p-1074}) {
        check_unary<f64, 2>({x, -x}, {x, -x}, math::tan, math::tan);
        const Vec2d pair = math::tan(Vec2d{x, -x});
        CHECK(bits(pair.x) == bits(x));
        CHECK(bits(pair.y) == bits(-x));
    }
}

// NaN payloads must not leak into replay or override the zero-exponent rule.
TEST_CASE("acos and pow canonicalize exceptional lanes without losing signed zeros") {
    constexpr f32 nan = std::bit_cast<f32>(0x7fc00000u);
    constexpr f32 inf = std::numeric_limits<f32>::infinity();
    check_unary<f32, 4>(
        {std::bit_cast<f32>(0x7fc01234u), std::bit_cast<f32>(0xffc05678u), inf, -inf},
        {nan, nan, nan, nan}, math::acos, math::acos);
    check_binary<f32, 4>({-1, -0.0f, -0.0f, nan}, {0.5f, 3, -3, 0}, {nan, -0.0f, -inf, 1},
                         math::pow, math::pow);
}

// Rounding intermediate integer powers can move the final result by an ulp.
TEST_CASE("pow rounds integer powers once even for a base one ulp above unity") {
    check_binary<f32, 2>({0xd.65874p-4f, -0xd.65874p-4f}, {4, 4}, {0x1.f74424p-2f, 0x1.f74424p-2f},
                         math::pow, math::pow);
    // With h = 2^-52, exp(log1p(h)/h) = e - e*h/2 + O(h²), still in e's rounding cell.
    check_binary<f64, 1>({1 + 0x1p-52}, {0x1p52}, {0x1.5bf0a8b145769p1}, math::pow, math::pow);
}

// A wrong quadrant in large-argument reduction reverses the cosine sign.
TEST_CASE("cos keeps the negative quadrant at two to the twenty-eighth") {
    check_unary<f32, 1>({0x1p28f}, {-0x1.5315d4p-3f}, math::cos, math::cos);
}

// Contracting just one product can leave a residue for parallel vectors.
TEST_CASE("a normalized vector crossed with itself vanishes") {
    const auto n = normalize(Vec3{-1, 1, 0});
    CHECK(cross(n, n) == Vec3{});
}

// Aligned loads or a full-width tail can corrupt an in-place subspan.
TEST_CASE("transform_points accepts a Vec3 offset and preserves both neighbours") {
    alignas(16) Vec3 points[19]{};
    for (usize i = 0; i < 19; ++i)
        points[i] = {static_cast<f32>(i), 2, 3};
    auto middle = std::span{points}.subspan(1, 17);
    const Mat3x4 shift{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 0}}};
    transform_points(shift, middle, middle);
    CHECK(points[0] == Vec3{0, 2, 3});
    for (usize i = 1; i <= 17; ++i)
        CHECK(points[i] == Vec3{static_cast<f32>(i + 1), 2, 3});
    CHECK(points[18] == Vec3{18, 2, 3});
}

// Reciprocal slab tests can turn exact parallel contact into zero times infinity.
TEST_CASE("parallel rays agree on closed slab contact in exact and BVH queries") {
    const Aabb box{{0, 0, 0}, {1, 1, 1}};
    Bvh tree({.margin_m = 0});
    const auto leaf = tree.insert(box);
    for (f32 dx : {-0.0f, 0.0f}) {
        for (f32 x : {0.0f, -0x1p-20f}) {
            const Ray ray{{x, 0.5f, -1}, {dx, 0, 1}};
            const auto hit = ray_hit_distance_m(ray, box);
            CHECK(hit.has_value() == (x == 0));
            if (hit) CHECK(*hit == 1);
            int visits = 0;
            tree.query_ray(ray, 2, [&](ProxyId id, u64, f32 distance_m) {
                ++visits;
                CHECK(id == leaf);
                CHECK(distance_m == 1);
                return 2.0f;
            });
            CHECK(visits == (x == 0 ? 1 : 0));
        }
    }
}

// Column lengths alone miss rank loss, and singularity must not mask non-finite input.
TEST_CASE("affine inversion rejects rank loss while decomposition reports the cause") {
    static constexpr Mat3x4 flat{{{1, 0, 0}, {}, {0, 0, 1}, {}}};
    static constexpr Mat3x4 dependent{{{1, 0, 0}, {1, 0, 0}, {0, 1, 0}, {}}};
    for (auto matrix : {flat, dependent}) {
        CHECK(decompose(matrix).status == TransformStatus::singular);
        matrix.columns[3].x = std::numeric_limits<f32>::infinity();
        CHECK(decompose(matrix).status == TransformStatus::non_finite);
    }
#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
    CHECK(test::child_rejects([] { (void)inverse(flat); }));
    CHECK(test::child_rejects([] { (void)inverse(dependent); }));
#endif
}

template <class V>
void check_axis(V actual, V expected, int scale = 1) {
    const auto tolerance = scale * (std::is_same_v<V, Vec3> ? 0x1p-16 : 0x1p-40);
    CHECK(std::abs(actual.x - expected.x) <= tolerance);
    CHECK(std::abs(actual.y - expected.y) <= tolerance);
    CHECK(std::abs(actual.z - expected.z) <= tolerance);
}

// Reflection extraction must neither conjugate the rotation nor absorb shear.
TEST_CASE_TEMPLATE("decomposition preserves a reflected quarter turn", M, Mat3x4, Mat3x4d) {
    M matrix{{{0, 0, -2}, {0, 3, 0}, {-4, 0, 0}, {7, 8, 9}}};
    const auto result = decompose(matrix);
    REQUIRE(result.status == TransformStatus::reflection);
    const auto& t = result.transform;
    using V = decltype(t.scale);
    CHECK(t.scale == V{-2, 3, 4});
    CHECK(t.translation_m == V{7, 8, 9});
    check_axis(rotate(t.rotation, V{1, 0, 0}), V{0, 0, 1});
    check_axis(rotate(t.rotation, V{0, 0, 1}), V{-1, 0, 0});
    const auto rebuilt = to_mat3x4(t);
    for (usize i = 0; i < 4; ++i)
        check_axis(rebuilt.columns[i], matrix.columns[i], 4);
    matrix.columns[1].x += static_cast<decltype(matrix.columns[1].x)>(0.25);
    CHECK(decompose(matrix).status == TransformStatus::shear);
}

// Treating a near half-turn as a tie can reverse the shortest arc under key negation.
TEST_CASE_TEMPLATE("slerp crosses the half-turn boundary on the short arc", T, Transform,
                   Transformd) {
    using Q = decltype(T::rotation);
    using V = decltype(T::translation_m);
    using S = decltype(V::x);
    constexpr S delta = 0x1p-20;
    for (S sign : {S(-1), S(1)}) {
        const Q b = normalize(Q{0, 1, 0, sign * delta});
        const V expected = V{delta, 0, -sign} / std::sqrt(1 + delta * delta);
        for (Q key : {b, Q{-b.x, -b.y, -b.z, -b.w}}) {
            check_axis(rotate(slerp(T{}.rotation, key, S(0.5)), V{1, 0, 0}), expected);
        }
    }
}

// Raw keys choose the tied arc by sign, whereas TRS keys represent the same rotation.
TEST_CASE_TEMPLATE("half-turn slerp distinguishes raw keys from transform keys", T, Transform,
                   Transformd) {
    using Q = decltype(T::rotation);
    using V = decltype(T::translation_m);
    using S = decltype(V::x);
    const V x{1, 0, 0};
    const Q positive{0, 1, 0, 0};
    const Q negative{0, -1, 0, 0};
    const T identity{};
    check_axis(rotate(slerp(identity.rotation, positive, S(0.5)), x), V{0, 0, -1});
    check_axis(rotate(slerp(identity.rotation, negative, S(0.5)), x), V{0, 0, 1});
    const S c = std::sqrt(S(0.5));
    check_axis(rotate(slerp(identity.rotation, positive, S(0.25)), x), V{c, 0, -c});
    const auto a = slerp(identity, T{{}, positive}, S(0.5));
    const auto b = slerp(identity, T{{}, negative}, S(0.5));
    for (V axis : {x, V{0, 1, 0}, V{0, 0, 1}}) {
        check_axis(rotate(a.rotation, axis), rotate(b.rotation, axis));
    }
}

// Composition drift can violate the unit precondition long before the final rotation.
TEST_CASE("normalized composition stays unit for cyclic and small rotations") {
    const auto compose = [](Quat step) {
        Quat q = quat_identity;
        for (int i = 0; i < 12000; ++i) {
            q = normalize(q * step);
            REQUIRE(std::abs(dot(q, q) - 1) <= unit_quat_tolerance);
        }
        return q;
    };
    const Quat cycle = compose({0.5f, 0.5f, 0.5f, 0.5f});
    const Vec3 x{1, 0, 0};
    for (Vec3 axis : {x, Vec3{0, 1, 0}, Vec3{0, 0, 1}})
        CHECK(rotate(cycle, axis) == axis);
    const Quat small = compose(normalize(Quat{0, 1, 0, 1024}));
    check_axis(rotate(small, x), transform_vector(mat3x4_from_rotation(small), x));
}

// Pin every hard-to-round exception patched in strict_f32.hpp (scalar, fallback, and span batch).
TEST_CASE("inline strict f32 exception inputs stay correctly rounded") {
    constexpr std::array<u32, 5> log_in{
        0x41178febu, 0x6f31a8ecu, 0x4c5d65a5u, 0x65d890d3u, 0x3c413d3au,
    };
    constexpr std::array<u32, 5> log_want{
        0x400fe5e7u, 0x42845a89u, 0x418f034bu, 0x4254d1f9u, 0xc08e158fu,
    };
    std::array<f32, 5> log_x{}, log_exp{};
    for (usize i = 0; i < log_in.size(); ++i) {
        log_x[i] = std::bit_cast<f32>(log_in[i]);
        log_exp[i] = std::bit_cast<f32>(log_want[i]);
        CHECK(bits(strict_fallback::log(log_x[i])) == log_want[i]);
    }
    check_unary<f32, 5>(log_x, log_exp, math::log, math::log);

    constexpr std::array<u32, 2> acos_in{0x39826222u, 0x328885a3u};
    constexpr std::array<u32, 2> acos_want{0x3fc907b5u, 0x3fc90fdbu};
    std::array<f32, 4> acos_x{}, acos_exp{};
    for (usize i = 0; i < 2; ++i) {
        acos_x[i] = std::bit_cast<f32>(acos_in[i]);
        acos_exp[i] = std::bit_cast<f32>(acos_want[i]);
        CHECK(bits(strict_fallback::acos(acos_x[i])) == acos_want[i]);
        acos_x[i + 2] = std::bit_cast<f32>(acos_in[i] | 0x80000000u);
        acos_exp[i + 2] = strict_fallback::acos(acos_x[i + 2]);
    }
    check_unary<f32, 4>(acos_x, acos_exp, math::acos, math::acos);

    constexpr std::array<f32, 2> atan_x{
        std::bit_cast<f32>(0x3d8d6b23u),
        std::bit_cast<f32>(0xbd8d6b23u),
    };
    constexpr std::array<f32, 2> atan_exp{
        std::bit_cast<f32>(0x3d8d31c3u),
        std::bit_cast<f32>(0xbd8d31c3u),
    };
    for (usize i = 0; i < 2; ++i) {
        CHECK(bits(strict_fallback::atan(atan_x[i])) == bits(atan_exp[i]));
    }
    check_unary<f32, 2>(atan_x, atan_exp, math::atan, math::atan);
}

}
