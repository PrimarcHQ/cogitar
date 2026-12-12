#include "cogitar/math/obb.hpp"

#include "cogitar/math/mat3.hpp"

namespace hx::math {
namespace {

void check(const Aabb& a) noexcept {
    HX_CHECK(is_finite(a.min_m) && is_finite(a.max_m));
    HX_CHECK(min(a.min_m, a.max_m) == a.min_m);
}

Mat3d basis(const Obb& b) noexcept {
    HX_CHECK(is_finite(b.centre_m) && is_finite(b.half_extents_m));
    HX_CHECK(min(b.half_extents_m, Vec3{}) == Vec3{});
    const Quat q = b.rotation;
    HX_CHECK(std::fabs(dot(q, q) - 1) <= unit_quat_tolerance);
    // Widen before expanding so that parallel edges stay parallel even on thin boxes.
    return mat3_from_rotation(Quatd{q.x, q.y, q.z, q.w});
}

bool aligned(const Obb& b) noexcept {
    return b.rotation.x == 0 && b.rotation.y == 0 && b.rotation.z == 0;
}

Vec3d magnitude(Vec3d v) noexcept {
    return {std::fabs(v.x), std::fabs(v.y), std::fabs(v.z)};
}

f64 radius(const Mat3d& axes, Vec3 e, Vec3d n) noexcept {
    return dot(magnitude(transpose(axes) * n), widen(e));
}

// Each face is tried before any edge pair. Unnormalised cross products
// avoid amplifying cancellation where an edge pair is almost parallel.
template <class Separates>
bool sat(const Mat3d& a, const Mat3d& b, Separates separates) noexcept {
    for (Vec3d n : a.columns) if (separates(n)) return false;
    for (Vec3d n : b.columns) if (separates(n)) return false;
    for (Vec3d x : a.columns) {
        for (Vec3d y : b.columns) {
            const Vec3d n = cross(x, y);
            // Below one squared f32 half-ulp, rely on the face tests.
            if (length_squared(n) >= 0x1p-48 && separates(n)) return false;
        }
    }
    return true;
}

bool separated(Vec3d delta, Vec3d n, f64 span) noexcept {
    // Allow half an f32 ulp per input component, including when terms
    // cancel. Only a strict gap beyond the projected error rejects contact.
    const f64 error = 0x1p-24 * dot(magnitude(delta), magnitude(n));
    return dot(delta, n) > span + error;
}

PlaneSide side(const Plane& plane, const Obb& b, const Mat3d& axes) noexcept {
    const auto n = widen(plane.normal);
    const f64 d = dot(n, widen(b.centre_m)) + plane.distance_m;
    const f64 r = radius(axes, b.half_extents_m, n);
    if (d > r) return PlaneSide::front;
    if (d < -r) return PlaneSide::back;
    return PlaneSide::straddling;
}

f32 outward(f64 extent) noexcept {
    HX_CHECK(extent <= std::numeric_limits<f32>::max());
    const f32 rounded = f32(extent);
    return rounded < extent ? std::nextafter(rounded, std::numeric_limits<f32>::infinity()) : rounded;
}

Obb refit(const Mat3x4& m, const Obb& b) noexcept {
    const auto points = corners(b);
    Vec3 low = transform_point(m, points[0]), high = low;
    HX_CHECK(is_finite(low));
    for (usize i = 1; i < points.size(); ++i) {
        const Vec3 p = transform_point(m, points[i]);
        HX_CHECK(is_finite(p));
        low = min(low, p);
        high = max(high, p);
    }
    const Vec3 c = to_f32((widen(low) + widen(high)) * 0.5);
    // Rounding the midpoint can make one endpoint farther away.
    const Vec3d a = widen(c) - widen(low), z = widen(high) - widen(c);
    return {c, {outward(std::max(a.x, z.x)), outward(std::max(a.y, z.y)),
                outward(std::max(a.z, z.z))}, quat_identity};
}

bool perpendicular(const Mat3d& frame) noexcept {
    for (int i = 0; i < 3; ++i) {
        const auto a = frame.columns[i], b = frame.columns[(i + 1) % 3];
        // Only cancellation between terms can hide shear. An absolute
        // tolerance here would drop a small skew on a very long box.
        if (std::fabs(dot(a, b)) > 0x1p-21 * dot(magnitude(a), magnitude(b))) return false;
    }
    return true;
}

Quat orientation(Mat3d frame) noexcept {
    auto& axes = frame.columns;
    for (auto& a : axes) if (length_squared(a) != 0) a = normalize(a);
    // A collapsed dimension has no preferred direction. Complete the
    // surviving line or rectangle without changing its nonzero axes.
    for (int i = 0; i < 3; ++i) {
        const auto x = axes[i];
        if (length_squared(x) == 0) continue;
        auto& y = axes[(i + 1) % 3];
        auto& z = axes[(i + 2) % 3];
        if (length_squared(y) == 0 && length_squared(z) == 0) {
            const Vec3d seed = std::fabs(x.x) < 0.75 ? Vec3d{1, 0, 0} : Vec3d{0, 1, 0};
            y = normalize(cross(seed, x));
        }
        if (length_squared(y) == 0) y = normalize(cross(z, x));
        if (length_squared(z) == 0) z = normalize(cross(x, y));
        if (determinant(frame) < 0) axes[0] = -axes[0];
        return to_f32(quat_from_mat3(frame));
    }
    return quat_identity;
}

}

Obb obb_from_aabb(const Aabb& a, const Transform& t) noexcept {
    check(a);
    const Vec3d lo = widen(a.min_m), hi = widen(a.max_m);
    const Vec3d e = (hi - lo) * 0.5 * magnitude(widen(t.scale));
    Obb result{t.translation_m, to_f32(e), t.rotation};
    const Mat3d axes = basis(result);
    result.centre_m = to_f32(widen(t.translation_m) + axes * ((lo + hi) * 0.5 * widen(t.scale)));
    return result;
}

std::array<Vec3, 8> corners(const Obb& b) noexcept {
    const auto axes = basis(b);
    const auto [x, y, z] = widen(b.half_extents_m);
    std::array<Vec3, 8> out;
    for (usize i = 0; i < out.size(); ++i) {
        const Vec3d local{i & 1 ? x : -x, i & 2 ? y : -y, i & 4 ? z : -z};
        out[i] = to_f32(widen(b.centre_m) + axes * local);
    }
    return out;
}

Aabb enclosing_aabb(const Obb& b) noexcept {
    const auto [x, y, z] = basis(b).columns;
    const auto e = b.half_extents_m;
    const Vec3d r = magnitude(x) * e.x + magnitude(y) * e.y + magnitude(z) * e.z;
    return {to_f32(widen(b.centre_m) - r), to_f32(widen(b.centre_m) + r)};
}

bool contains(const Obb& b, Vec3 point_m) noexcept {
    return overlaps(b, Sphere{point_m, 0});
}

bool overlaps(const Obb& a, const Obb& b) noexcept {
    const auto x = basis(a), y = basis(b);
    const Vec3d delta = widen(b.centre_m) - widen(a.centre_m);
    return sat(x, y, [&](Vec3d n) {
        const f64 span = radius(x, a.half_extents_m, n) + radius(y, b.half_extents_m, n);
        return separated(delta, dot(delta, n) < 0 ? -n : n, span);
    });
}

bool overlaps(const Aabb& a, const Obb& b) noexcept {
    check(a);
    const auto axes = basis(b);
    return sat(mat3d_identity, axes, [&](Vec3d n) {
        // Keep the original endpoints: a rounded midpoint can erase a one-ulp gap.
        const auto lo = widen(a.min_m), hi = widen(a.max_m);
        const Vec3d near{n.x < 0 ? hi.x : lo.x, n.y < 0 ? hi.y : lo.y, n.z < 0 ? hi.z : lo.z};
        const Vec3d far{n.x < 0 ? lo.x : hi.x, n.y < 0 ? lo.y : hi.y, n.z < 0 ? lo.z : hi.z};
        const f64 r = radius(axes, b.half_extents_m, n);
        return separated(near - widen(b.centre_m), n, r) || separated(widen(b.centre_m) - far, n, r);
    });
}

bool overlaps(const Obb& b, const Sphere& s) noexcept {
    HX_CHECK(is_finite(s.centre_m) && std::isfinite(s.radius_m) && s.radius_m >= 0);
    const Vec3d p = transpose(basis(b)) * (widen(s.centre_m) - widen(b.centre_m));
    const auto [x, y, z] = magnitude(p) - widen(b.half_extents_m);
    const Vec3d gap{std::max(x, 0.0), std::max(y, 0.0), std::max(z, 0.0)};
    return length_squared(gap) <= f64(s.radius_m) * s.radius_m;
}

PlaneSide classify(const Plane& p, const Obb& b) noexcept {
    HX_CHECK(std::isfinite(p.distance_m) && std::fabs(length_squared(widen(p.normal)) - 1) <= 1e-6);
    return side(p, b, basis(b));
}

FrustumRelation classify(const Frustum& f, const Obb& b) noexcept {
    if (aligned(b)) return classify(f, enclosing_aabb(b));
    const auto axes = basis(b);
    auto result = FrustumRelation::inside;
    for (const Plane& p : f.planes()) {
        const auto relation = side(p, b, axes);
        if (relation == PlaneSide::back) return FrustumRelation::outside;
        if (relation == PlaneSide::straddling) result = FrustumRelation::intersecting;
    }
    return result;
}

std::optional<f32> ray_hit_distance_m(const Ray& ray, const Obb& b) noexcept {
    HX_CHECK(is_finite(ray.origin_m) && std::fabs(length_squared(widen(ray.unit_direction)) - 1) <= 1e-6);
    const auto inverse_axes = transpose(basis(b));
    const Vec3d p = inverse_axes * (widen(ray.origin_m) - widen(b.centre_m));
    const Vec3d d = inverse_axes * widen(ray.unit_direction);
    const auto e = b.half_extents_m;
    f64 low = 0, high = std::numeric_limits<f64>::infinity();
    const auto slab = [&](f64 origin, f64 direction, f64 extent) {
        if (direction == 0) return std::fabs(origin) <= extent;
        const f64 a = (-extent - origin) / direction, z = (extent - origin) / direction;
        low = std::max(low, std::min(a, z));
        high = std::min(high, std::max(a, z));
        return low <= high;
    };
    if (!slab(p.x, d.x, e.x) || !slab(p.y, d.y, e.y) || !slab(p.z, d.z, e.z)) return std::nullopt;
    if (low > std::numeric_limits<f32>::max()) return std::numeric_limits<f32>::infinity();
    return f32(low);
}

Obb transform_obb(const Mat3x4& m, const Obb& b) noexcept {
    for (auto c : m.columns) HX_CHECK(is_finite(c));
    const auto axes = basis(b);
    const auto centre = transform_point(m, b.centre_m);
    HX_CHECK(is_finite(centre));
    const Mat3d map{{widen(m.columns[0]), widen(m.columns[1]), widen(m.columns[2])}};
    const auto unit = [](Vec3d v) {
        const auto a = magnitude(v);
        if (a.x + a.y + a.z == std::max({a.x, a.y, a.z})) return length_squared(v) == 1;
        return std::fabs(length_squared(v) - 1) <= 0x1p-21;
    };
    if (unit(map.columns[0]) && unit(map.columns[1]) && unit(map.columns[2]) &&
        perpendicular(map) && determinant(map) > 0) {
        return {centre, b.half_extents_m, orientation(map) * b.rotation};
    }
    // Only scales along the source box's own axes keep the image rectangular.
    const auto image = map * axes;
    if (!perpendicular(image)) return refit(m, b);
    const auto& [x, y, z] = image.columns;
    const Vec3d scale{length(x), length(y), length(z)};
    return {centre, to_f32(scale * widen(b.half_extents_m)), orientation(image)};
}

}
