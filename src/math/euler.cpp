#include "cogitar/math/euler.hpp"
#include "cogitar/math/transcendental.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace hx::math {
namespace {
struct Axes {
    int first, middle, last;
    int parity;
};

Axes axes(EulerOrder order) noexcept {
    constexpr Axes table[]{{0, 1, 2, 1}, {0, 2, 1, -1}, {1, 0, 2, -1},
                           {1, 2, 0, 1}, {2, 0, 1, 1}, {2, 1, 0, -1}};
    HX_CHECK(order <= EulerOrder::zyx);
    return table[static_cast<u8>(order)];
}

template<class Q, class A>
Q compose(A a, EulerOrder order) noexcept {
    using T = decltype(a.x_rad);
    HX_CHECK(std::isfinite(a.x_rad) && std::isfinite(a.y_rad) && std::isfinite(a.z_rad));
    const T x = a.x_rad * T(0.5), y = a.y_rad * T(0.5), z = a.z_rad * T(0.5);
    const Q q[]{{sin(x), 0, 0, cos(x)}, {0, sin(y), 0, cos(y)}, {0, 0, sin(z), cos(z)}};
    const auto p = axes(order);
    return q[p.first] * q[p.middle] * q[p.last];
}

template<class A, class M>
A extract(const M& m, EulerOrder order) noexcept {
    using T = decltype(A{}.x_rad);
    const auto [i, j, k, parity] = axes(order);
    const T p = T(parity);
    const auto& [x, y, z] = m.columns;
    const T col[][3]{{x.x, x.y, x.z}, {y.x, y.y, y.z}, {z.x, z.y, z.z}};
    const T u = col[k][j], v = col[k][k];
    // Scaling keeps a nonzero near-lock column from squaring to zero.
    const T scale = std::max(std::abs(u), std::abs(v));
    T a{}, b{}, c{};
    if (scale == 0) {
        a = atan2(p * col[j][k], col[j][j]);
        b = atan2(p * col[k][i], T(0));
    } else {
        const T su = u / scale, sv = v / scale;
        a = atan2(-p * u, v);
        b = atan2(p * col[k][i], scale * std::sqrt(su * su + sv * sv));
        // Undo the first rotation. The middle leaves row j untouched, so the residual
        // recovers the last angle without a second ill-conditioned division by cos(b).
        const T s = sin(a), d = cos(a);
        c = atan2(p * d * col[i][j] + s * col[i][k], d * col[j][j] + p * s * col[j][k]);
    }
    T out[3]{};
    out[i] = a;
    out[j] = b;
    out[k] = c;
    // Eliminate signed zeros introduced by parity at identity.
    return {out[0] + T(0), out[1] + T(0), out[2] + T(0)};
}

template<class M>
void check_rotation(const M& m) noexcept {
    using T = decltype(determinant(m));
    constexpr T slop = static_cast<T>(mat3x4_from_rotation_column_slop);
    for (int i = 0; i < 3; ++i) {
        const auto& v = m.columns[i];
        HX_CHECK(std::abs(length(v) - 1) <= slop);
        HX_CHECK(std::abs(dot(v, m.columns[(i + 1) % 3])) <= slop);
    }
    HX_CHECK(std::abs(determinant(m) - 1) <= slop);
}

template<class A>
A nearest(A angles, EulerOrder order, A hint) noexcept {
    using T = decltype(angles.x_rad);
    constexpr f64 pi = std::numbers::pi, turn = 2 * pi;
    const int middle = axes(order).middle;
    const f64 h[]{static_cast<f64>(hint.x_rad), static_cast<f64>(hint.y_rad),
                  static_cast<f64>(hint.z_rad)};
    f64 values[2][3]{{static_cast<f64>(angles.x_rad), static_cast<f64>(angles.y_rad),
                      static_cast<f64>(angles.z_rad)},
                     {}};
    f64 distance[2]{};
    for (int i = 0; i < 3; ++i) {
        HX_CHECK(std::isfinite(h[i]));
        values[1][i] = pi + (i == middle ? -values[0][i] : values[0][i]);
        for (int n = 0; n < 2; ++n) {
            auto& v = values[n][i];
            // Beyond this magnitude even half a turn is less than half an ulp.
            v = std::abs(h[i]) >= 0x1p55 ? h[i] : v + turn * std::round((h[i] - v) / turn);
            const f64 delta = v - h[i];
            distance[n] += delta * delta;
        }
    }
    const auto& best = values[distance[1] < distance[0] ? 1 : 0];
    return {T(best[0]), T(best[1]), T(best[2])};
}
}

Quat quat_from_euler(EulerAngles a, EulerOrder order) noexcept { return compose<Quat>(a, order); }
Quatd quat_from_euler(EulerAnglesd a, EulerOrder order) noexcept { return compose<Quatd>(a, order); }
Mat3 mat3_from_euler(EulerAngles a, EulerOrder order) noexcept {
    return mat3_from_rotation(quat_from_euler(a, order));
}
Mat3d mat3_from_euler(EulerAnglesd a, EulerOrder order) noexcept {
    return mat3_from_rotation(quat_from_euler(a, order));
}
EulerAngles euler_from_mat3(const Mat3& m, EulerOrder order) noexcept {
    check_rotation(m);
    return extract<EulerAngles>(m, order);
}
EulerAnglesd euler_from_mat3(const Mat3d& m, EulerOrder order) noexcept {
    check_rotation(m);
    return extract<EulerAnglesd>(m, order);
}
EulerAngles euler_from_quat(Quat q, EulerOrder order) noexcept {
    return extract<EulerAngles>(mat3_from_rotation(q), order);
}
EulerAnglesd euler_from_quat(Quatd q, EulerOrder order) noexcept {
    return extract<EulerAnglesd>(mat3_from_rotation(q), order);
}
EulerAngles euler_from_quat(Quat q, EulerOrder order, EulerAngles hint) noexcept {
    return nearest(euler_from_quat(q, order), order, hint);
}
EulerAnglesd euler_from_quat(Quatd q, EulerOrder order, EulerAnglesd hint) noexcept {
    return nearest(euler_from_quat(q, order), order, hint);
}
}
