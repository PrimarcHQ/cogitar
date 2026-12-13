#include "cogitar/base/assert.hpp"
#include "cogitar/math/mat3.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace hx::math {
namespace {

template <class Result, class Pair, class M>
Result decompose(const M& m, M basis) noexcept {
    using T = decltype(m.columns[0].x);
    const auto& [x, y, z] = m.columns;
    T d[]{x.x, y.y, z.z};
    // Each coupling is indexed by the axis outside its plane.
    T off[]{z.y, z.x, y.x};
    HX_ASSERT(std::isfinite(x.x) && std::isfinite(y.y) && std::isfinite(z.z));
    HX_ASSERT(std::isfinite(z.y) && std::isfinite(z.x) && std::isfinite(y.x));
    const T peak = std::max({std::abs(x.x), std::abs(y.y), std::abs(z.z),
                             std::abs(z.y), std::abs(z.x), std::abs(y.x)});
    // Power-of-two scaling protects both squared norms. Entries that round into
    // the subnormal range are already below the rotation tolerance.
    int exponent = 0;
    if (off[0] != 0 || off[1] != 0 || off[2] != 0) {
        std::frexp(peak, &exponent);
        for (T& a : d) a = std::ldexp(a, -exponent);
        for (T& a : off) a = std::ldexp(a, -exponent);
    }
    const T tolerance = std::ldexp(peak, -exponent) * std::numeric_limits<T>::epsilon();
    auto& v = basis.columns;
    auto rotate = [&](int p, int q, int r) {
        const T b = off[r];
        if (std::abs(b) <= tolerance) return;
        const T delta = (d[q] - d[p]) * T(0.5);
        // The larger denominator avoids cancellation and keeps |tan| <= 1.
        const T radius = length(Pair{delta, b});
        const T t = b / (delta < 0 ? delta - radius : delta + radius);
        const T c = 1 / length(Pair{1, t});
        const T s = t * c;
        d[p] -= t * b;
        d[q] += t * b;
        off[r] = 0;
        const T pr = off[q];
        off[q] = c * pr - s * off[p];
        off[p] = s * pr + c * off[p];
        const auto vp = v[p];
        v[p] = vp * c - v[q] * s;
        v[q] = vp * s + v[q] * c;
    };
    for (int sweep = 0; sweep < 8; ++sweep) {
        rotate(0, 1, 2);
        rotate(0, 2, 1);
        rotate(1, 2, 0);
    }

    bool reflected = false;
    auto order = [&](int i, int j) {
        if (d[i] < d[j]) {
            std::swap(d[i], d[j]);
            std::swap(v[i], v[j]);
            reflected = !reflected;
        }
    };
    order(0, 1);
    order(1, 2);
    order(0, 1);
    if (reflected) v[2] = -v[2];
    // Canonical zeros keep the sign adjustment out of hashes of unused components.
    for (auto& axis : v) {
        axis.x += T(0);
        axis.y += T(0);
        axis.z += T(0);
    }
    for (T& a : d) a = std::ldexp(a, exponent);
    return {{d[0], d[1], d[2]}, basis};
}

}

Eigen3 eigen_symmetric(const Mat3f& m) noexcept {
    return decompose<Eigen3, Vec2>(m, mat3_identity);
}

Eigen3d eigen_symmetric(const Mat3d& m) noexcept {
    return decompose<Eigen3d, Vec2d>(m, mat3d_identity);
}

}
