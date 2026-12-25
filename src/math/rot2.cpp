#include "cogitar/math/rot2.hpp"

#include "cogitar/math/transcendental.hpp"

#include <algorithm>

namespace hx::math {

Rot2 rot2_from_angle(f32 angle_rad) noexcept {
    HX_ASSERT(std::isfinite(angle_rad));
    return {math::cos(angle_rad), math::sin(angle_rad)};
}

Rot2 integrate(Rot2 q, f32 delta_rad) noexcept {
    const Vec2 v{q.c, q.s};
    const Vec2 unit = normalize(v + left_perp(v) * delta_rad);
    return {unit.x, unit.y};
}

f32 relative_angle(Rot2 target, Rot2 reference) noexcept {
    const Rot2 delta = inv_mul(reference, target);
    return math::atan2(delta.s, delta.c);
}

Rot2 nlerp(Rot2 a, Rot2 b, f32 t) noexcept {
    HX_ASSERT(t >= 0 && t <= 1);
    const Vec2 chord = Vec2{a.c, a.s} * (1 - t) + Vec2{b.c, b.s} * t;
    if (chord == Vec2{}) return {-a.s, a.c};
    // Below sqrt(FLT_MIN) the dominant square can lose precision or vanish.
    const f32 scale = std::max(std::fabs(chord.x), std::fabs(chord.y));
    const Vec2 unit = normalize(scale < 0x1p-63f ? chord / scale : chord);
    return {unit.x, unit.y};
}

}
