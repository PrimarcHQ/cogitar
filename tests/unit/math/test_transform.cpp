#include "cogitar/math/transform.hpp"
#include "hx/test/test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <vector>

using namespace hx;
using namespace hx::math;

namespace {

template <class T> using Vec = decltype(T::translation_m);
template <class T> using Scalar = decltype(Vec<T>::x);
template <class T> using Rotation = decltype(T::rotation);

template <class V>
void check_vector(const V& actual, const V& expected, decltype(V::x) tolerance) {
    CHECK(std::fabs(actual.x - expected.x) <= tolerance);
    CHECK(std::fabs(actual.y - expected.y) <= tolerance);
    CHECK(std::fabs(actual.z - expected.z) <= tolerance);
}

template <class M>
void check_identity(const M& actual) {
    using V = std::remove_cvref_t<decltype(actual.columns[0])>;
    using S = decltype(V::x);
    // At zero, use an absolute bound in ulps at one, not ulps at the subnormal boundary.
    const S tolerance = S(8) * std::numeric_limits<S>::epsilon();
    check_vector(actual.columns[0], V{1, 0, 0}, tolerance);
    check_vector(actual.columns[1], V{0, 1, 0}, tolerance);
    check_vector(actual.columns[2], V{0, 0, 1}, tolerance);
    check_vector(actual.columns[3], V{0, 0, 0}, tolerance);
}

class Digest {
public:
    template <class W, class V>
    void add(const V& value) noexcept {
        for (const W word : std::bit_cast<std::array<W, sizeof(V) / sizeof(W)>>(value)) {
            for (usize byte = 0; byte < sizeof(W); ++byte) {
                const u64 octet = (static_cast<u64>(word) >> (byte * 8)) & 0xffu;
                value_ = (value_ ^ octet) * 1099511628211ull;
            }
        }
    }

    template <class W, class T>
    void add_transform(const T& t) noexcept {
        add<W>(t.translation_m);
        add<W>(t.rotation);
        add<W>(t.scale);
    }

    [[nodiscard]] u64 value() const noexcept { return value_; }

private:
    u64 value_ = 14695981039346656037ull;
};

template <class T>
T replay_input(Scalar<T> t) {
    using S = Scalar<T>;
    return {{t + S(0.72), -t * S(1.3), S(0.9) - t},
            quat_from_axis_angle(Vec<T>{0, 0, 1}, t + S(0.61)),
            {S(1.19) + t, S(0.73) + t, S(1.37) - t}};
}

template <class T, class W>
u64 transform_digest() {
    using S = Scalar<T>;
    Digest digest;
    const T a = replay_input<T>(S(0.29));
    for (const S t : {S(0.13), S(0.29), S(0.43), S(0.71), S(0.89)}) {
        const T b = replay_input<T>(t);
        const auto m = to_mat3x4(b);
        const auto result = decompose(m);
        REQUIRE(result);
        digest.add_transform<W>(result.transform);
        digest.add<W>(compose(a, b));
        digest.add<W>(inverse(b));
        digest.add<W>(transform_point(b, Vec<T>{t, S(-0.41), S(0.69)}));
        digest.add_transform<W>(nlerp(a, b, t));
        digest.add_transform<W>(slerp(a, b, t));
        digest.add<W>(rotation_spline(a.rotation, b.rotation, Rotation<T>{0, 1, 0, 0},
                                      a.rotation, t));
        digest.add<W>(catmull_rom(a.translation_m, b.translation_m, a.scale, b.scale, t));
    }
    return digest.value();
}

}

TEST_CASE_TEMPLATE("transform applies scale then rotation and translates only points",
                   T, Transform, Transformd) {
    using S = Scalar<T>;
    const S root_half = std::sqrt(S(0.5));
    const T t{{10, -3, 1}, {0, 0, root_half, root_half}, {2, 3, 4}};
    const Vec<T> p{1, 2, -1};
    const S tol = S(8) * std::numeric_limits<S>::epsilon();
    check_vector(transform_point(t, p), Vec<T>{4, -1, -3}, tol);
    check_vector(transform_vector(t, p), Vec<T>{-6, 2, -4}, tol);
    check_vector(transform_point(to_mat3x4(t), p), Vec<T>{4, -1, -3}, tol);
    const auto homogeneous = to_mat4x4(t) * extend(p, S(1));
    check_vector(truncate(homogeneous), Vec<T>{4, -1, -3}, tol);
    CHECK(homogeneous.w == S(1));
}

TEST_CASE_TEMPLATE("transform composition keeps shear and its inverse undoes nonuniform scale",
                   T, Transform, Transformd) {
    using S = Scalar<T>;
    constexpr S angle_rad = S(0x1.921fb54442d18p-1);
    const T a{{10, -3, 1}, quat_from_axis_angle(Vec<T>{0, 0, 1}, S(2) * angle_rad), {2, 3, 4}};
    const T b{{1, 2, -1}, quat_from_axis_angle(Vec<T>{0, 0, 1}, angle_rad), {1, 1, 1}};
    const auto product = compose(a, b);
    const S root_half = std::sqrt(S(0.5));
    const S tol = S(8) * std::numeric_limits<S>::epsilon();
    check_vector(transform_point(product, Vec<T>{}), Vec<T>{4, -1, -3}, tol);
    check_vector(transform_vector(product, Vec<T>{1, 0, 0}),
                 Vec<T>{-S(3) * root_half, S(2) * root_half, 0}, tol);
    // Rz(90°) diag(2, 3, 4) Rz(45°) has skewed first and second basis columns.
    check_vector(transform_vector(product, Vec<T>{0, 1, 0}),
                 Vec<T>{-S(3) * root_half, -S(2) * root_half, 0}, tol);
    check_vector(transform_vector(product, Vec<T>{0, 0, 1}), Vec<T>{0, 0, 4}, tol);
    CHECK(decompose(product).status == TransformStatus::shear);

    const T skew_inverse{{1, 2, -1}, b.rotation, {2, 3, -4}};
    check_identity(to_mat3x4(skew_inverse) * inverse(skew_inverse));
    check_identity(inverse(skew_inverse) * to_mat3x4(skew_inverse));
    check_identity(compose(b, T{{-S(3) * root_half, -root_half, 1},
                                {0, 0, -b.rotation.z, b.rotation.w}, {1, 1, 1}}));
}

TEST_CASE_TEMPLATE("transform polar decomposition recovers translation scale and rotation",
                   T, Transform, Transformd) {
    using S = Scalar<T>;
    const S eps = std::numeric_limits<S>::epsilon();
    const S root_thirty = std::sqrt(S(30));
    const Rotation<T> general{S(1) / root_thirty, S(2) / root_thirty,
                              S(3) / root_thirty, S(4) / root_thirty};
    // All dominant-component extraction branches, including half turns with trace -1.
    for (const Rotation<T> q : {Rotation<T>{S(0.5), S(0.5), S(0.5), S(0.5)},
                                Rotation<T>{1, 0, 0, 0}, Rotation<T>{0, 1, 0, 0},
                                Rotation<T>{0, 0, 1, 0}, Rotation<T>{0, 0, 0, 1}, general}) {
        const T original{{2, 3, -1}, q, {2, 3, 5}};
        const auto a = decompose(to_mat3x4(original));
        const auto b = decompose(to_mat4x4(original));
        REQUIRE(a.status == TransformStatus::success);
        REQUIRE(b.status == TransformStatus::success);
        CHECK(a.transform.translation_m == original.translation_m);
        check_vector(a.transform.scale, original.scale, S(8) * eps);
        const auto actual = a.transform.rotation;
        const S sign = dot(actual, q) < 0 ? S(-1) : S(1);
        CHECK(std::fabs(actual.x - sign * q.x) <= S(4) * eps);
        CHECK(std::fabs(actual.y - sign * q.y) <= S(4) * eps);
        CHECK(std::fabs(actual.z - sign * q.z) <= S(4) * eps);
        CHECK(std::fabs(actual.w - sign * q.w) <= S(4) * eps);
        CHECK(b.transform == a.transform);
    }

    const S small = std::numeric_limits<S>::min();
    const S large = std::numeric_limits<S>::max() / S(2);
    const T wide{{}, {S(0.5), S(0.5), S(0.5), S(0.5)}, {small, large, 2}};
    const auto wide_result = decompose(to_mat3x4(wide));
    REQUIRE(wide_result);
    CHECK(wide_result.transform.scale == wide.scale);
}

TEST_CASE_TEMPLATE("transform decomposition distinguishes reflections from unrepresentable affine maps",
                   T, Transform, Transformd) {
    using S = Scalar<T>;
    const T mirror{{}, {0, 0, 0, 1}, {2, -3, 4}};
    const auto mirrored = decompose(to_mat4x4(mirror));
    REQUIRE(mirrored.status == TransformStatus::reflection);
    CHECK(static_cast<bool>(mirrored));
    CHECK(mirrored.transform.scale == Vec<T>{-2, 3, 4});
    CHECK(transform_point(mirrored.transform, Vec<T>{1, 1, 1}) == Vec<T>{2, -3, 4});
    const auto even_signs = decompose(to_mat3x4(T{{}, {0, 0, 0, 1}, {-2, -3, 4}}));
    REQUIRE(even_signs.status == TransformStatus::success);
    CHECK(transform_point(even_signs.transform, Vec<T>{1, 1, 1}) == Vec<T>{-2, -3, 4});
    T flattened{};
    flattened.scale.y = 0;
    CHECK(decompose(to_mat3x4(flattened)).status == TransformStatus::singular);
    auto shear = to_mat3x4(mirror);
    shear.columns[1].x = S(1);
    CHECK(decompose(shear).status == TransformStatus::shear);
    shear.columns[1] = shear.columns[0];
    CHECK(decompose(shear).status == TransformStatus::singular);
    const S biggest = std::numeric_limits<S>::max();
    auto oversized = to_mat3x4(T{});
    oversized.columns[0] = {biggest, biggest, 0};
    oversized.columns[1] = {-biggest, biggest, 0};
    CHECK(decompose(oversized).status == TransformStatus::out_of_range);
    auto perspective = to_mat4x4(T{});
    perspective.columns[2].w = S(0.01);
    CHECK(decompose(perspective).status == TransformStatus::not_affine);
    perspective.columns[3].x = std::numeric_limits<S>::infinity();
    CHECK(decompose(perspective).status == TransformStatus::non_finite);
}

TEST_CASE_TEMPLATE("transform decomposition preserves a rotated reflection with negative z scale",
                   T, Transform, Transformd) {
    using S = Scalar<T>;
    using M = decltype(to_mat3x4(T{}));
    const S tol = S(16) * std::numeric_limits<S>::epsilon();
    // The matrix of quaternion (1, 2, 2, 4)/5, with its columns scaled by (2, 3, -5).
    const M input{{Vec<T>{18, 40, -24} / S(25), Vec<T>{-36, 45, 48} / S(25),
                   Vec<T>{-100, 0, -75} / S(25), Vec<T>{2, -3, 5}}};
    const auto result = decompose(input);
    REQUIRE(result.status == TransformStatus::reflection);
    CHECK(result.transform.translation_m == Vec<T>{2, -3, 5});
    check_vector(result.transform.scale, Vec<T>{-2, 3, 5}, tol);
    const auto rebuilt = to_mat3x4(result.transform);
    for (usize i = 0; i < 3; ++i) check_vector(rebuilt.columns[i], input.columns[i], tol);
}

TEST_CASE_TEMPLATE("transform blending preserves endpoints and takes the shortest arc at constant speed",
                   T, Transform, Transformd) {
    using S = Scalar<T>;
    const S root_three_half = std::sqrt(S(3)) / S(2);
    const S tol = S(12) * std::numeric_limits<S>::epsilon();
    const T a{};
    const T b{{8, -4, 2}, {0, 0, -root_three_half, S(-0.5)}, {5, 3, 2}};
    CHECK(slerp(a, b, S(0)) == a);
    CHECK(slerp(a, b, S(1)) == b);
    CHECK(lerp(a, b, S(0)) == a);
    CHECK(lerp(a, b, S(1)) == b);
    CHECK(nlerp(a, b, S(0)) == a);
    CHECK(nlerp(a, b, S(1)) == b);
    const Vec<T> x{1, 0, 0};
    check_vector(transform_vector(T{{}, slerp(a, b, S(0.25)).rotation}, x),
                 Vec<T>{root_three_half, S(0.5), 0}, tol);
    check_vector(transform_vector(T{{}, slerp(a, b, S(0.5)).rotation}, x),
                 Vec<T>{S(0.5), root_three_half, 0}, tol);
    check_vector(transform_vector(T{{}, slerp(a, b, S(0.75)).rotation}, x), Vec<T>{0, 1, 0}, tol);
    const T close{{}, quat_from_axis_angle(Vec<T>{0, 0, 1}, S(0.02))};
    const S close_quarter_x = S(0.9999875000260416), close_quarter_y = S(0.004999979166692708);
    check_vector(transform_vector(slerp(a, close, S(0.25)), x),
                 Vec<T>{close_quarter_x, close_quarter_y, 0}, S(0.000000004));
    CHECK(lerp(a, b, S(0.25)) == nlerp(a, b, S(0.25)));
    const T fast = nlerp(a, b, S(0.25));
    CHECK(fast.rotation.z > 0);
    CHECK(std::fabs(dot(fast.rotation, fast.rotation) - S(1)) <= tol);
    CHECK(fast.translation_m == Vec<T>{2, -1, S(0.5)});
    CHECK(fast.scale == Vec<T>{2, S(1.5), S(1.25)});
    const T antipodal{{}, {0, 0, 0, -1}};
    CHECK(slerp(a, antipodal, S(0.5)).rotation == a.rotation);
    CHECK(nlerp(a, antipodal, S(0.5)).rotation == a.rotation);
    const T half_turn{{}, {0, 0, 1, 0}};
    const T negative_half_turn{{}, {0, 0, -1, 0}};
    CHECK(slerp(a, half_turn, S(0.5)).rotation == slerp(a, negative_half_turn, S(0.5)).rotation);
}

TEST_CASE_TEMPLATE("transform nlerp follows the normalized chord rather than constant angular speed",
                   T, Transform, Transformd) {
    using S = Scalar<T>;
    const S root_three = std::sqrt(S(3));
    const S tol = S(12) * std::numeric_limits<S>::epsilon();
    const T a{}, b{{}, {0, 0, -root_three / S(2), S(-0.5)}};
    const Vec<T> x{1, 0, 0};
    // The short chord at 1/4 has w:z = 7:sqrt(3); at 1/2 it bisects the 120° rotation.
    check_vector(transform_vector(nlerp(a, b, S(0.25)), x),
                 Vec<T>{S(23) / S(26), S(7) * root_three / S(26), 0}, tol);
    check_vector(transform_vector(nlerp(a, b, S(0.5)), x), Vec<T>{S(0.5), root_three / S(2), 0}, tol);
}

TEST_CASE_TEMPLATE("transform slerp breaks a half-turn tie independently of key sign",
                   T, Transform, Transformd) {
    using S = Scalar<T>;
    using Q = Rotation<T>;
    const S tol = S(8) * std::numeric_limits<S>::epsilon();
    const T a{};
    const Vec<T> x{1, 0, 0};
    // The midpoint on either shortest arc is a quarter turn about +z or -z.
    for (const S sign : {S(1), S(-1)}) {
        const Q key{0, 0, sign, 0};
        check_vector(transform_vector(slerp(a, T{{}, key}, S(0.5)), x), Vec<T>{0, 1, 0}, tol);
        check_vector(rotate(slerp(a.rotation, key, S(0.5)), x), Vec<T>{0, sign, 0}, tol);
    }
}

TEST_CASE_TEMPLATE("transform render blending uses elapsed fraction without extrapolation",
                   T, Transform, Transformd) {
    using S = Scalar<T>;
    const T previous{};
    const T current{{8, 4, -4}, {0, 0, 1, 0}};
    CHECK(render_blend(previous, current, S(0), S(0.125)) == previous);
    CHECK(render_blend(previous, current, S(0.125), S(0.125)) == current);
    CHECK(render_blend(previous, current, S(0.25), S(0.125)) == current);
    const auto midpoint = render_blend(previous, current, S(0.0625), S(0.125));
    CHECK(midpoint.translation_m == Vec<T>{4, 2, -2});
    check_vector(transform_vector(midpoint, Vec<T>{1, 0, 0}), Vec<T>{0, 1, 0},
                 S(8) * std::numeric_limits<S>::epsilon());
}

TEST_CASE_TEMPLATE("transform position cubics pass through their keys with the requested tangents",
                   T, Transform, Transformd) {
    using S = Scalar<T>;
    const Vec<T> a{}, b{2, 0, 0}, da{4, 0, 0}, db{};
    CHECK(hermite(a, b, da, db, S(0)) == a);
    CHECK(hermite(a, b, da, db, S(1)) == b);
    CHECK(hermite(a, b, da, db, S(0.5)) == Vec<T>{S(1.5), 0, 0});
    // Sampling x=t² at -1, 0, 1, 2 gives exact centred slopes at the central keys.
    const Vec<T> one{1, 0, 0}, four{4, 0, 0};
    CHECK(catmull_rom(one, a, one, four, S(0)) == a);
    CHECK(catmull_rom(one, a, one, four, S(1)) == one);
    CHECK(catmull_rom(one, a, one, four, S(0.5)) == Vec<T>{S(0.25), 0, 0});
}

TEST_CASE_TEMPLATE("transform rotation spline has a shared nonzero derivative across a signed key",
                   T, Transform, Transformd) {
    using S = Scalar<T>;
    using Q = Rotation<T>;
    const S root_three_half = std::sqrt(S(3)) / S(2);
    const Q a{0, 0, 0, 1}, b{0, 0, S(-0.5), -root_three_half};
    const Q c{0, 0, root_three_half, S(0.5)}, d{0, 0, 1, 0};
    CHECK(rotation_spline(a, a, b, c, S(0)) == a);
    CHECK(rotation_spline(a, a, b, c, S(1)) == b);
    CHECK(rotation_spline(a, b, c, d, S(0)) == b);
    const S h = S(0x1p-10);
    const Vec<T> x{1, 0, 0};
    const auto left = transform_vector(T{{}, rotation_spline(a, a, b, c, S(1) - h)}, x);
    const auto right = transform_vector(T{{}, rotation_spline(a, b, c, d, h)}, x);
    const auto key = transform_vector(T{{}, b}, x);
    // The projected centred quaternion tangent gives 2 sin(30°)=1 rad per segment.
    const Vec<T> expected{-root_three_half, S(0.5), 0};
    check_vector((key - left) / h, expected, S(0.002));
    check_vector((right - key) / h, expected, S(0.002));
    check_vector((key - left) / h, (right - key) / h, S(0.002));
}

TEST_CASE("transform replay digest retains cross-platform floating-point words") {
    // Replay words are checked separately from the independent numerical oracles.
    CHECK(transform_digest<Transform, u32>() == 0xe510914d7b880aa1ull);
    CHECK(transform_digest<Transformd, u64>() == 0x20ee5c58e994b639ull);
}

namespace {

template <class W, class Output, class Operation>
void profile(const char* name, std::vector<Output>& output, Operation operation) {
    using Clock = std::chrono::steady_clock;
    std::array<f64, 5> times{};
    Digest digest;
    for (f64& time_ns : times) {
        const auto start = Clock::now();
        for (usize i = 0; i < output.size(); ++i) output[i] = operation(i);
        const auto elapsed = Clock::now() - start;
        time_ns = std::chrono::duration<f64, std::nano>(elapsed).count() / f64(output.size());
        for (const Output& value : output) {
            if constexpr (std::is_same_v<Output, Transform> || std::is_same_v<Output, Transformd>) {
                digest.add_transform<W>(value);
            } else {
                digest.add<W>(value);
            }
        }
    }
    std::ranges::sort(times);
    std::printf("%s %.2f ns/op (digest %llx)\n", name, times[times.size() / 2],
                static_cast<unsigned long long>(digest.value()));
}

template <class T, class W>
void profile_transforms() {
    using S = Scalar<T>;
    using M = decltype(to_mat3x4(T{}));
    constexpr usize count = 256;
    constexpr usize sample_count = 65536;
    std::array<T, count> states{};
    std::array<M, count> matrices{};
    for (usize i = 0; i < count; ++i) {
        states[i] = replay_input<T>(S(i) / S(count));
        matrices[i] = to_mat3x4(states[i]);
    }
    std::vector<M> affine(sample_count);
    std::vector<Vec<T>> points(sample_count);
    std::vector<T> poses(sample_count);
    std::printf("%s transform medians:\n", sizeof(S) == 4 ? "f32" : "f64");
    profile<W>("compose", affine, [&](usize i) {
        return compose(states[i % count], states[(i / count) % count]);
    });
    profile<W>("apply", points, [&](usize i) {
        return transform_point(states[i % count], states[(i / count) % count].translation_m);
    });
    profile<W>("decompose", poses, [&](usize i) { return decompose(matrices[i % count]).transform; });
    profile<W>("slerp", poses, [&](usize i) {
        return slerp(states[i % count], states[(i / count) % count], S(0.37));
    });
}

}

TEST_CASE("transform profile" * doctest::skip()) {
    profile_transforms<Transform, u32>();
    profile_transforms<Transformd, u64>();
}
