#include "cogitar/math/euler.hpp"
#include "cogitar/math/transcendental.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <type_traits>
#include <utility>

using namespace hx;
using namespace hx::math;

namespace {
using O = EulerOrder;
struct Product {
    O order;
    int first, middle, last;
};
// Intrinsic products and reversed world-axis sequences must name the same map.
constexpr Product products[]{{O::xyz, 0, 1, 2}, {O::xzy, 0, 2, 1}, {O::yxz, 1, 0, 2},
                             {O::yzx, 1, 2, 0}, {O::zxy, 2, 0, 1}, {O::zyx, 2, 1, 0}};
template <class A> using Scalar = decltype(A{}.x_rad);
template <class A> using Matrix = std::conditional_t<std::is_same_v<A, EulerAngles>, Mat3, Mat3d>;
template <class A> constexpr auto tolerance = sizeof(Scalar<A>) == 4 ? 0x1p-16 : 0x1p-40;

template <class A> auto components(A a) { return std::array{a.x_rad, a.y_rad, a.z_rad}; }

template <class A> auto axis_matrices(A a, bool exact_quarter = false) {
    using T = Scalar<A>;
    using M = Matrix<A>;
    auto s = [=](T x) { return exact_quarter && x != 0 ? std::copysign(T(1), x) : math::sin(x); };
    auto c = [=](T x) { return exact_quarter && x != 0 ? T(0) : math::cos(x); };
    const auto [x, y, z] = a;
    return std::array{M{{{1, 0, 0}, {0, c(x), s(x)}, {0, -s(x), c(x)}}},
                      M{{{c(y), 0, -s(y)}, {0, 1, 0}, {s(y), 0, c(y)}}},
                      M{{{c(z), s(z), 0}, {-s(z), c(z), 0}, {0, 0, 1}}}};
}

template <class A> bool agrees(Matrix<A> a, Matrix<A> b) {
    for (int i = 0; i < 3; ++i)
        if (!(static_cast<f64>(length(a.columns[i] - b.columns[i])) <= tolerance<A>))
            return false;
    return true;
}

template <class T> bool close_element(T a, T b) {
    using U = std::conditional_t<sizeof(T) == 4, u32, u64>;
    const auto x = std::bit_cast<U>(a), y = std::bit_cast<U>(b);
    return a == b || (x > y ? x - y : y - x) <= 4;
}
} // namespace

TEST_CASE_TEMPLATE("euler product names pin axis signs and world-axis reversal", A, EulerAngles,
                   EulerAnglesd) {
    using T = Scalar<A>;
    for (auto [order, i, j, k] : products) {
        for (A a : {A{T(.1), 0, 0}, A{0, T(.2), 0}, A{0, 0, T(.3)}, A{T(.1), T(.2), T(.3)}}) {
            // Round the reference product to f32 only once: two terms nearly cancel in ZYX.
            auto r = axis_matrices(EulerAnglesd{static_cast<f64>(a.x_rad), static_cast<f64>(a.y_rad), static_cast<f64>(a.z_rad)});
            const auto expected = r[i] * r[j] * r[k];
            const auto actual = mat3_from_euler(a, order);
            for (int n = 0; n < 3; ++n) {
                const auto v = actual.columns[n];
                const auto w = expected.columns[n];
                CHECK(close_element(v.x, T(w.x)));
                CHECK(close_element(v.y, T(w.y)));
                CHECK(close_element(v.z, T(w.z)));
            }
        }
    }
    const A a{T(.1), T(.2), T(.3)};
    const auto [x, y, z] = axis_matrices(a);
    // World Z,Y,X; world X,Y,Z; and roll, pitch, yaw respectively.
    for (auto [order, expected] :
         {std::pair{O::xyz, x * (y * z)}, {O::zyx, z * (y * x)}, {O::yxz, y * (x * z)}})
        CHECK(agrees<A>(mat3_from_rotation(quat_from_euler(a, order)), expected));
    // Z-up, X-forward: roll about -X, pitch about -Y, yaw about Z.
    const A mapped{-a.z_rad, -a.x_rad, a.y_rad};
    const auto [roll, pitch, yaw] = axis_matrices(mapped);
    CHECK(agrees<A>(mat3_from_euler(mapped, O::zyx), yaw * pitch * roll));
    // Sequence storage needs a permutation before an intrinsic Z, Y', X'' product.
    constexpr T rad = std::numbers::pi_v<T> / 180;
    const T degrees[]{30, 20, 10};
    const A by_axis{degrees[2] * rad, degrees[1] * rad, degrees[0] * rad};
    const auto [rx, ry, rz] = axis_matrices(A{10 * rad, 20 * rad, 30 * rad});
    CHECK(agrees<A>(mat3_from_euler(by_axis, O::zyx), rz * ry * rx));
}

TEST_CASE_TEMPLATE("euler default yaw then local pitch", A, EulerAngles, EulerAnglesd) {
    using T = Scalar<A>;
    using V = std::remove_reference_t<decltype(Matrix<A>{}.columns[0])>;
    constexpr T h = std::numbers::pi_v<T> / 2;
    for (T x : {T(0), h}) {
        auto m = mat3_from_euler(A{x, h, 0}, euler_order_default);
        CHECK(length(m * (x == 0 ? V{0, 0, -1} : V{0, 1, 0}) - (x == 0 ? V{-1, 0, 0} : V{1, 0, 0})) <=
              tolerance<A>);
        CHECK(agrees<A>(m, mat3_from_euler(euler_from_mat3(m, euler_order_default), euler_order_default)));
    }
}

TEST_CASE_TEMPLATE("euler residual survives either side of lock and quaternion sign", A, EulerAngles,
                   EulerAnglesd) {
    using T = Scalar<A>;
    for (auto [order, i, j, k] : products)
        for (T sign : {T(-1), T(1)}) {
            const T h = sign * std::numbers::pi_v<T> / 2;
            for (T offset : {T(0), T(-0x1p-12), T(0x1p-12)}) {
                T v[3]{};
                v[i] = 2;
                v[j] = h + offset;
                v[k] = T(-.25);
                auto q = quat_from_euler(A{v[0], v[1], v[2]}, order);
                for (auto p : {q, decltype(q){-q.x, -q.y, -q.z, -q.w}}) {
                    auto a = euler_from_quat(p, order);
                    CHECK(agrees<A>(mat3_from_rotation(q), mat3_from_euler(a, order)));
                }
            }
            // Rounded half-angle products need not give a zero cosine. Supply exact columns too.
            T v[3]{};
            v[j] = h;
            v[k] = h;
            const auto r = axis_matrices(A{v[0], v[1], v[2]}, true);
            const auto m = r[i] * r[j] * r[k];
            const auto a = euler_from_mat3(m, order);
            CHECK(components(a)[k] == 0);
            CHECK_FALSE(std::signbit(components(a)[k]));
            CHECK(agrees<A>(m, mat3_from_euler(a, order)));
        }
}

TEST_CASE_TEMPLATE("euler nonzero cosine must not be thresholded to lock", A, EulerAngles, EulerAnglesd) {
    using T = Scalar<A>;
    // Ry(b) Rz(pi/2), where sin(b) rounds to one and cos(b)^2 underflows.
    constexpr T tiny = std::numeric_limits<T>::min();
    const Matrix<A> m{{{0, 1, 0}, {-tiny, 0, 1}, {1, 0, tiny}}};
    auto a = euler_from_mat3(m, O::xyz);
    CHECK(a.x_rad == 0);
    CHECK(a.z_rad == std::numbers::pi_v<T> / 2);
}

TEST_CASE_TEMPLATE("euler canonical ranges and seeded rotation replay", A, EulerAngles, EulerAnglesd) {
    using T = Scalar<A>;
    using Q = decltype(quat_from_euler(A{}, O::xyz));
    constexpr T pi = std::numbers::pi_v<T>;
    hx::test::MathRandom rng(0xe013);
    auto draw = [&] { return T(2) * static_cast<T>(rng.next_f32_unit()) - 1; };
    u64 hash = 14695981039346656037ULL;
    auto record = [&](auto value) {
        for (auto byte : std::bit_cast<std::array<u8, sizeof(value)>>(value))
            hash = (hash ^ byte) * 1099511628211ULL;
    };
    for (auto p : products)
        for (T x : components(euler_from_quat(Q{0, 0, 0, 1}, p.order))) {
            CHECK(x == 0);
            CHECK_FALSE(std::signbit(x));
        }
    for (int n = 0; n < 100000; ++n) {
        auto [order, i, j, k] = products[n % 6];
        const Q q = normalize(Q{draw(), draw(), draw(), draw()});
        auto a = euler_from_quat(q, order);
        auto v = components(a);
        REQUIRE(std::abs(v[i]) <= pi);
        REQUIRE(std::abs(v[j]) <= pi / 2);
        REQUIRE(std::abs(v[k]) <= pi);
        const auto rebuilt = quat_from_euler(a, order);
        REQUIRE(agrees<A>(mat3_from_rotation(q), mat3_from_rotation(rebuilt)));
        if (n < 1024) {
            record(a);
            record(rebuilt);
            record(mat3_from_euler(a, order));
            record(euler_from_mat3(mat3_from_rotation(q), order));
            record(euler_from_quat(q, order, A{7, -8, 9}));
        }
    }
    if (std::getenv("COGITAR_EULER_REPLAY"))
        std::printf("euler %zu: %llx\n", sizeof(T), static_cast<unsigned long long>(hash));
}

TEST_CASE_TEMPLATE("euler hint chooses the other solution and unwraps repeated turns", A, EulerAngles,
                   EulerAnglesd) {
    using T = Scalar<A>;
    constexpr T pi = std::numbers::pi_v<T>;
    A hint{0, 100 * pi / 180, 0};
    auto a = euler_from_quat(quat_from_euler(hint, O::zyx), O::zyx, hint);
    CHECK(std::abs(a.x_rad) <= tolerance<A>);
    CHECK(std::abs(a.y_rad - hint.y_rad) <= tolerance<A>);
    CHECK(std::abs(a.z_rad) <= tolerance<A>);
    constexpr T step = pi / 32;
    for (auto p : products)
        for (int axis = 0; axis < 3; ++axis) {
            A previous{};
            for (int n = 0; n <= 128; ++n) {
                T v[3]{};
                v[axis] = T(double(n) * std::numbers::pi / 32);
                auto q = quat_from_euler(A{v[0], v[1], v[2]}, p.order);
                auto next = euler_from_quat(q, p.order, previous);
                for (int d = 0; d < 3; ++d)
                    REQUIRE(static_cast<f64>(std::abs(components(next)[d] - components(previous)[d])) <=
                            static_cast<f64>(step) + 0x1p-20);
                REQUIRE(agrees<A>(mat3_from_rotation(q), mat3_from_euler(next, p.order)));
                previous = next;
            }
        }
}

#if defined(HX_POSIX)
TEST_CASE_TEMPLATE("euler rejects invalid rotations and nonfinite radians", A, EulerAngles, EulerAnglesd) {
    using Q = decltype(quat_from_euler(A{}, O::xyz));
    constexpr auto bad = std::numeric_limits<Scalar<A>>::infinity();
    CHECK(test::child_rejects([] { (void)quat_from_euler(A{bad, 0, 0}, O::xyz); }));
    CHECK(test::child_rejects([] { (void)euler_from_quat(Q{0, 0, 0, 2}, O::xyz); }));
    CHECK(test::child_rejects([] { (void)euler_from_quat(Q{0, bad, 0, 1}, O::xyz); }));
    CHECK(test::child_rejects([] { (void)euler_from_quat(Q{0, 0, 0, 1}, O::xyz, A{0, bad, 0}); }));
    CHECK(test::child_rejects(
        [] { (void)euler_from_mat3(Matrix<A>{{{1, 0, 0}, {0, 1, 0}, {0, 0, -1}}}, O::xyz); }));
    CHECK(test::child_rejects(
        [] { (void)euler_from_mat3(Matrix<A>{{{1, 0, 0}, {1, 1, 0}, {0, 0, 1}}}, O::xyz); }));
    CHECK(test::child_rejects(
        [] { (void)euler_from_mat3(Matrix<A>{{{1, 0, 0}, {0, 1, 0}, {bad, 0, 1}}}, O::xyz); }));
}
#endif
