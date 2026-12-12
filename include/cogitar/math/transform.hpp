#pragma once

#include "cogitar/math/mat4x4d.hpp"
#include "cogitar/math/quatd.hpp"
#include "cogitar/math/transcendental.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace hx::math {

// Maps local coordinates by T * R * S. Rotation must be unit; scale may be signed or zero.
struct Transform {
    Vec3 translation_m{};
    Quat rotation = quat_identity;
    Vec3 scale{1, 1, 1};
    friend constexpr bool operator==(Transform, Transform) noexcept = default;
};

struct Transformd {
    Vec3d translation_m{};
    Quatd rotation = quatd_identity;
    Vec3d scale{1, 1, 1};
    friend constexpr bool operator==(const Transformd&, const Transformd&) noexcept = default;
};

struct Mat3x4d {
    Vec3d columns[4];
};

[[nodiscard]] constexpr Vec3d transform_vector(const Mat3x4d& m, Vec3d v) noexcept {
    return m.columns[0] * v.x + m.columns[1] * v.y + m.columns[2] * v.z;
}

[[nodiscard]] constexpr Vec3d transform_point(const Mat3x4d& m, Vec3d point_m) noexcept {
    return transform_vector(m, point_m) + m.columns[3];
}

[[nodiscard]] constexpr Mat3x4d operator*(const Mat3x4d& a, const Mat3x4d& b) noexcept {
    return {{transform_vector(a, b.columns[0]), transform_vector(a, b.columns[1]),
             transform_vector(a, b.columns[2]), transform_point(a, b.columns[3])}};
}

[[nodiscard]] constexpr Mat4x4d extend(const Mat3x4d& m) noexcept {
    return {{extend(m.columns[0], 0.0), extend(m.columns[1], 0.0),
             extend(m.columns[2], 0.0), extend(m.columns[3], 1.0)}};
}

enum class TransformStatus : u8 {
    success, reflection, shear, singular, not_affine, non_finite, out_of_range,
};

template <class T>
struct TransformDecomposition {
    TransformStatus status;
    T transform{};

    [[nodiscard]] constexpr explicit operator bool() const noexcept {
        return status == TransformStatus::success || status == TransformStatus::reflection;
    }
};

namespace detail {

template <class T>
concept TrsValue = std::is_same_v<T, Transform> || std::is_same_v<T, Transformd>;

template <TrsValue T> using TrsVec = decltype(T::translation_m);
template <TrsValue T> using TrsQuat = decltype(T::rotation);
template <TrsValue T> using TrsScalar = decltype(TrsVec<T>::x);
template <TrsValue T> using TrsAffine = std::conditional_t<std::is_same_v<T, Transform>, Mat3x4, Mat3x4d>;

template <class Q>
[[nodiscard]] inline auto checked_quat_norm_squared(Q q) noexcept {
    using S = decltype(q.x);
    const S norm_squared = dot(q, q);
    constexpr S tolerance = std::is_same_v<S, f32> ? S(unit_quat_tolerance) : S(unit_quatd_tolerance);
    HX_ASSERT(std::fabs(norm_squared - S(1)) <= tolerance);
    return norm_squared;
}

template <TrsValue T>
[[nodiscard]] inline TrsAffine<T> trs_rotation_basis(const T& t) noexcept {
    using S = TrsScalar<T>;
    const auto [x, y, z, w] = t.rotation;
    const S k = S(2) / checked_quat_norm_squared(t.rotation);
    const S xx = x * (x * k), yy = y * (y * k), zz = z * (z * k);
    const S xy = x * (y * k), xz = x * (z * k), yz = y * (z * k);
    const S xw = w * (x * k), yw = w * (y * k), zw = w * (z * k);
    return {{{S(1) - (yy + zz), xy + zw, xz - yw},
             {xy - zw, S(1) - (xx + zz), yz + xw},
             {xz + yw, yz - xw, S(1) - (xx + yy)}, {}}};
}

[[nodiscard]] inline f64 trs_max_abs(Vec3d v) noexcept {
    return std::max({std::fabs(v.x), std::fabs(v.y), std::fabs(v.z)});
}

// A dominant component keeps normalization well conditioned, even at a half turn.
[[nodiscard]] inline Quatd trs_basis_quat(const Vec3d (&r)[3]) noexcept {
    const f64 x = r[0].x, y = r[1].y, z = r[2].z;
    const f64 trace = x + y + z;
    if (trace > 0.0) {
        return normalize(Quatd{r[1].z - r[2].y, r[2].x - r[0].z, r[0].y - r[1].x, 1.0 + trace});
    }
    if (x >= y && x >= z) {
        return normalize(Quatd{1.0 + x - y - z, r[0].y + r[1].x, r[0].z + r[2].x, r[1].z - r[2].y});
    }
    if (y >= z) {
        return normalize(Quatd{r[0].y + r[1].x, 1.0 + y - x - z, r[1].z + r[2].y, r[2].x - r[0].z});
    }
    return normalize(Quatd{r[0].z + r[2].x, r[1].z + r[2].y, 1.0 + z - x - y, r[0].y - r[1].x});
}

template <class S>
[[nodiscard]] inline bool trs_polar(Vec3d (&r)[3]) noexcept {
    constexpr f64 singular_limit = 64.0 * std::numeric_limits<f64>::epsilon();
    constexpr f64 stop = 4.0 * f64(std::numeric_limits<S>::epsilon());
    for (int i = 0; i < 64; ++i) {
        const Vec3d cofactors[]{cross(r[1], r[2]), cross(r[2], r[0]), cross(r[0], r[1])};
        const f64 det = dot(r[0], cofactors[0]);
        if (std::fabs(det) <= singular_limit) return false;
        // Newton's polar iteration averages the basis and its inverse transpose.
        const f64 inv_det = 1.0 / det;
        f64 change = 0.0;
        for (int j = 0; j < 3; ++j) {
            const Vec3d next = (r[j] + cofactors[j] * inv_det) * 0.5;
            change = std::max(change, trs_max_abs(next - r[j]));
            r[j] = next;
        }
        if (change <= stop) return true;
    }
    return false;
}

template <TrsValue T>
[[nodiscard]] inline TransformDecomposition<T> trs_decompose(const TrsAffine<T>& m) noexcept {
    using S = TrsScalar<T>;
    const auto& c = m.columns;
    for (const auto& v : c) {
        if (!is_finite(v)) return {TransformStatus::non_finite};
    }
    Vec3d unit[3];
    f64 maxima[3], lengths[3];
    for (int i = 0; i < 3; ++i) {
        Vec3d column{f64(c[i].x), f64(c[i].y), f64(c[i].z)};
        maxima[i] = trs_max_abs(column);
        if (maxima[i] == 0.0) return {TransformStatus::singular};
        // Equilibration preserves the TRS rotation and avoids products of disparate scales.
        column = column / maxima[i];
        lengths[i] = length(column);
        unit[i] = column / lengths[i];
    }
    Vec3d r[]{unit[0], unit[1], unit[2]};
    if (!trs_polar<S>(r)) return {TransformStatus::singular};
    constexpr f64 shear_limit = 16.0 * f64(std::numeric_limits<S>::epsilon());
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (i != j && std::fabs(dot(r[i], unit[j])) > shear_limit) return {TransformStatus::shear};
        }
    }
    const bool reflected = dot(r[0], cross(r[1], r[2])) < 0.0;
    if (reflected) r[0] = -r[0];
    S scale[3];
    for (int i = 0; i < 3; ++i) {
        const f64 magnitude = (std::fabs(dot(r[i], unit[i])) * lengths[i]) * maxima[i];
        if (magnitude > f64(std::numeric_limits<S>::max())) return {TransformStatus::out_of_range};
        scale[i] = static_cast<S>(magnitude);
        HX_ASSERT(scale[i] > S(0));
    }
    const auto [x, y, z, w] = trs_basis_quat(r);
    return {reflected ? TransformStatus::reflection : TransformStatus::success,
            {c[3], {S(x), S(y), S(z), S(w)}, {reflected ? -scale[0] : scale[0], scale[1], scale[2]}}};
}

template <TrsValue T, class M>
[[nodiscard]] inline TransformDecomposition<T> trs_decompose_homogeneous(const M& m) noexcept {
    const auto& c = m.columns;
    for (const auto& v : c) {
        if (!is_finite(v)) return {TransformStatus::non_finite};
    }
    if (c[0].w != 0 || c[1].w != 0 || c[2].w != 0 || c[3].w != 1) return {TransformStatus::not_affine};
    return trs_decompose<T>({{truncate(c[0]), truncate(c[1]), truncate(c[2]), truncate(c[3])}});
}

}

template <detail::TrsValue T>
[[nodiscard]] inline auto to_mat3x4(const T& t) noexcept {
    HX_ASSERT(is_finite(t.translation_m) && is_finite(t.scale));
    auto r = detail::trs_rotation_basis(t);
    r.columns[0] = r.columns[0] * t.scale.x;
    r.columns[1] = r.columns[1] * t.scale.y;
    r.columns[2] = r.columns[2] * t.scale.z;
    r.columns[3] = t.translation_m;
    return r;
}

template <detail::TrsValue T>
[[nodiscard]] inline auto to_mat4x4(const T& t) noexcept {
    return extend(to_mat3x4(t));
}

template <detail::TrsValue T>
[[nodiscard]] inline auto transform_vector(const T& t, detail::TrsVec<T> direction) noexcept {
    using S = detail::TrsScalar<T>;
    const S norm_squared = detail::checked_quat_norm_squared(t.rotation);
    const auto v = direction * t.scale;
    const auto [x, y, z, w] = t.rotation;
    const detail::TrsVec<T> axis{x, y, z};
    const auto twice_cross = cross(axis, v) * (S(2) / norm_squared);
    return v + twice_cross * w + cross(axis, twice_cross);
}

template <detail::TrsValue T>
[[nodiscard]] inline auto transform_point(const T& t, detail::TrsVec<T> point_m) noexcept {
    return transform_vector(t, point_m) + t.translation_m;
}

// Nonuniform scale and rotation can introduce shear. Return affine matrices rather than
// silently dropping it, with the same order as matrix multiplication (b acts first).
template <detail::TrsValue T>
[[nodiscard]] inline auto compose(const T& a, const T& b) noexcept {
    return to_mat3x4(a) * to_mat3x4(b);
}

// Requires nonzero scale and a representable inverse.
template <detail::TrsValue T>
[[nodiscard]] inline auto inverse(const T& t) noexcept {
    const auto& s = t.scale;
    HX_CHECK(is_finite(s) && s.x != 0 && s.y != 0 && s.z != 0);
    auto r = detail::trs_rotation_basis(t);
    const auto [x, y, z, translation] = r.columns;
    r.columns[0] = {x.x / s.x, y.x / s.y, z.x / s.z};
    r.columns[1] = {x.y / s.x, y.y / s.y, z.y / s.z};
    r.columns[2] = {x.z / s.x, y.z / s.y, z.z / s.z};
    r.columns[3] = -transform_vector(r, t.translation_m);
    for (const auto& column : r.columns) HX_CHECK(is_finite(column));
    return r;
}

// Reflections put the single negative scale on X. Only success and reflection carry a TRS.
// The normalized polar stretch's off-diagonal tolerance is 16 scalar epsilons.
// Rank is tested after column equilibration; perspective and homogeneous rescaling are rejected.
[[nodiscard]] inline auto decompose(const Mat3x4& m) noexcept {
    return detail::trs_decompose<Transform>(m);
}
[[nodiscard]] inline auto decompose(const Mat3x4d& m) noexcept {
    return detail::trs_decompose<Transformd>(m);
}
[[nodiscard]] inline auto decompose(const Mat4x4& m) noexcept {
    return detail::trs_decompose_homogeneous<Transform>(m);
}
[[nodiscard]] inline auto decompose(const Mat4x4d& m) noexcept {
    return detail::trs_decompose_homogeneous<Transformd>(m);
}

namespace detail {

template <class S>
constexpr void trs_check_fraction(S t) noexcept {
    HX_ASSERT(t >= S(0));
    HX_ASSERT(t <= S(1));
}

template <class S>
[[nodiscard]] constexpr S trs_linear(S a, S b, S t) noexcept {
    // Opposite signs can overflow the difference even though the blend is in range.
    if ((a < S(0)) != (b < S(0))) return (S(1) - t) * a + t * b;
    return a + (b - a) * t;
}

template <class V, class S>
[[nodiscard]] constexpr V trs_linear3(const V& a, const V& b, S t) noexcept {
    return {trs_linear(a.x, b.x, t), trs_linear(a.y, b.y, t), trs_linear(a.z, b.z, t)};
}

template <class Q>
[[nodiscard]] constexpr auto trs_quat_vector(const Q& q) noexcept {
    using V = std::conditional_t<std::is_same_v<Q, Quat>, Vec4, Vec4d>;
    return V{q.x, q.y, q.z, q.w};
}

template <class V>
[[nodiscard]] constexpr bool trs_canonical_sign(const V& q) noexcept {
    if (q.w != 0) return q.w > 0;
    if (q.x != 0) return q.x > 0;
    if (q.y != 0) return q.y > 0;
    return q.z >= 0;
}

template <class V>
[[nodiscard]] constexpr bool trs_flip(const V& a, const V& b) noexcept {
    const auto cosine = dot(a, b);
    // At 180 degrees either arc is shortest. The tie must be invariant to key sign.
    return cosine < 0 || (cosine == 0 && trs_canonical_sign(a) != trs_canonical_sign(b));
}

template <class S>
[[nodiscard]] inline S trs_sinc(S x) noexcept {
    // This branch avoids division by a vanishing sine; the omitted term is below one ulp.
    if (x < S(0x1p-13)) return S(1) - (x * x) / S(6);
    return sin(x) / x;
}

template <bool spherical, TrsValue T>
[[nodiscard]] inline T trs_blend(const T& a, const T& b, TrsScalar<T> t) noexcept {
    using S = TrsScalar<T>;
    trs_check_fraction(t);
    const S na = checked_quat_norm_squared(a.rotation);
    const S nb = checked_quat_norm_squared(b.rotation);
    if (t == S(0)) return a;
    if (t == S(1)) return b;
    auto qa = trs_quat_vector(a.rotation);
    auto qb = trs_quat_vector(b.rotation);
    if (trs_flip(qa, qb)) qb = -qb;
    S left = S(1) - t, right = t;
    if constexpr (spherical) {
        qa = qa / std::sqrt(na);
        qb = qb / std::sqrt(nb);
        // Chord lengths retain the small angle even when dot(qa, qb) rounds to one.
        const S angle_rad = S(2) * atan2(length(qb - qa), length(qb + qa));
        const S inv_sinc = S(1) / trs_sinc(angle_rad);
        left = left * trs_sinc(left * angle_rad) * inv_sinc;
        right = right * trs_sinc(right * angle_rad) * inv_sinc;
    }
    const auto q = normalize(qa * left + qb * right);
    return {trs_linear3(a.translation_m, b.translation_m, t), {q.x, q.y, q.z, q.w},
            trs_linear3(a.scale, b.scale, t)};
}

template <class V, class S>
[[nodiscard]] constexpr V trs_hermite(const V& a, const V& b, const V& da, const V& db,
                                      S t) noexcept {
    const S u = S(1) - t;
    return (a * ((S(1) + S(2) * t) * u * u) + b * ((S(1) + S(2) * u) * t * t)) +
           (da * (t * u * u) - db * (u * t * t));
}

template <class V>
[[nodiscard]] inline V trs_rotation_tangent(const V& prev, const V& key, const V& next) noexcept {
    using S = decltype(V::x);
    const V delta = ((trs_flip(key, next) ? -next : next) -
                     (trs_flip(key, prev) ? -prev : prev)) * S(0.5);
    // Projection gives the same tangent before and after normalization at the key.
    return delta - key * dot(key, delta);
}

}

// Linear translation and scale, shortest-hemisphere normalized linear rotation.
// Both input rotations must be unit quaternions.
template <detail::TrsValue T>
[[nodiscard]] inline T nlerp(const T& a, const T& b, detail::TrsScalar<T> t) noexcept {
    return detail::trs_blend<false>(a, b, t);
}

// An unnormalized quaternion lerp would violate the transform's unit rotation invariant.
template <detail::TrsValue T>
[[nodiscard]] inline T lerp(const T& a, const T& b, detail::TrsScalar<T> t) noexcept {
    return nlerp(a, b, t);
}

// Uses chord lengths and sinc weights for constant angular speed even near parallel keys.
// At exactly 180 degrees, canonical key signs (first nonzero component in w, x, y, z order)
// select an arc independent of the stored signs. Quaternion slerp keeps the stored sign at a tie.
template <detail::TrsValue T>
[[nodiscard]] inline T slerp(const T& a, const T& b, detail::TrsScalar<T> t) noexcept {
    return detail::trs_blend<true>(a, b, t);
}

// Surplus elapsed time saturates at the current state instead of extrapolating.
template <detail::TrsValue T>
[[nodiscard]] inline T render_blend(const T& previous, const T& current,
                                    detail::TrsScalar<T> elapsed_s,
                                    detail::TrsScalar<T> step_s) noexcept {
    HX_CHECK(std::isfinite(step_s) && step_s > 0);
    HX_CHECK(std::isfinite(elapsed_s) && elapsed_s >= 0);
    return elapsed_s >= step_s ? current : slerp(previous, current, elapsed_s / step_s);
}

template <class V>
concept PositionVector = std::is_same_v<V, Vec3> || std::is_same_v<V, Vec3d>;

// Tangents are derivatives with respect to the unit segment parameter (velocity times duration).
template <PositionVector V>
[[nodiscard]] constexpr V hermite(const V& a_m, const V& b_m, const V& tangent_a_m,
                                  const V& tangent_b_m, decltype(V::x) t) noexcept {
    detail::trs_check_fraction(t);
    if (t == 0) return a_m;
    if (t == 1) return b_m;
    return detail::trs_hermite(a_m, b_m, tangent_a_m, tangent_b_m, t);
}

// Uniform key spacing; this segment runs from a to b.
template <PositionVector V>
[[nodiscard]] constexpr V catmull_rom(const V& prev_m, const V& a_m, const V& b_m,
                                      const V& next_m, decltype(V::x) t) noexcept {
    using S = decltype(V::x);
    if (t == S(0)) return a_m;
    if (t == S(1)) return b_m;
    return hermite(a_m, b_m, (b_m - prev_m) * S(0.5), (next_m - a_m) * S(0.5), t);
}

// Unit quaternions with uniform key spacing. The normalized cubic is C1 as a rotation
// across adjacent segments, even when the stored key signs differ. This segment runs from a to b.
template <class Q>
    requires (std::is_same_v<Q, Quat> || std::is_same_v<Q, Quatd>)
[[nodiscard]] inline Q rotation_spline(const Q& prev, const Q& a, const Q& b, const Q& next,
                                       decltype(Q::x) t) noexcept {
    detail::trs_check_fraction(t);
    const auto unit = [](const Q& q) {
        return detail::trs_quat_vector(q) / std::sqrt(detail::checked_quat_norm_squared(q));
    };
    if (t == 0) return a;
    if (t == 1) return b;
    const auto qa = unit(a), qb = unit(b);
    const auto da = detail::trs_rotation_tangent(unit(prev), qa, qb);
    const auto db = detail::trs_rotation_tangent(qa, qb, unit(next));
    const bool flip = detail::trs_flip(qa, qb);
    const auto cubic = detail::trs_hermite(qa, flip ? -qb : qb, da, flip ? -db : db, t);
    HX_ASSERT(length_squared(cubic) > 0);
    const auto q = normalize(cubic);
    return {q.x, q.y, q.z, q.w};
}

}
