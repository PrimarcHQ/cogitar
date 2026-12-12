#pragma once

#include "cogitar/math/vec.hpp"
#include "sample_random.hpp"

#include <array>
#include <cmath>
#include <numbers>
#include <vector>

namespace hx::test {

using Points = std::vector<math::Vec3>;

inline f32 signed_unit(MathRandom& random) {
    return random.next_f32_unit() * 2.0f - 1.0f;
}

inline math::Vec3 random_direction(MathRandom& random) {
    for (;;) {
        const math::Vec3 v{signed_unit(random), signed_unit(random), signed_unit(random)};
        const f32 length_squared_value = math::length_squared(v);
        if (length_squared_value > 0.01f && length_squared_value <= 1.0f) return math::normalize(v);
    }
}

inline Points sphere_surface(u32 count, f32 radius_m, u32 seed) {
    MathRandom random(seed);
    Points points;
    for (u32 i = 0; i < count; ++i) points.push_back(random_direction(random) * radius_m);
    return points;
}

inline Points cube_surface(u32 count, f32 half_extent_m, u32 seed) {
    MathRandom random(seed);
    Points points;
    for (u32 i = 0; i < count; ++i) {
        const u32 face = random.next_u32() % 6u;
        const f32 side = face < 3u ? half_extent_m : -half_extent_m;
        const f32 u = signed_unit(random) * half_extent_m;
        const f32 v = signed_unit(random) * half_extent_m;
        const u32 axis = face % 3u;
        points.push_back(axis == 0u   ? math::Vec3{side, u, v}
                         : axis == 1u ? math::Vec3{u, side, v}
                                      : math::Vec3{u, v, side});
    }
    return points;
}

inline Points cylinder_surface(u32 count, f32 radius_m, f32 half_height_m, u32 seed) {
    MathRandom random(seed);
    Points points;
    for (u32 i = 0; i < count; ++i) {
        const f32 angle = random.next_f32_unit() * 2.0f * std::numbers::pi_v<f32>;
        const math::Vec3 rim{std::cos(angle) * radius_m, 0.0f, std::sin(angle) * radius_m};
        if (random.next_u32() % 2u == 0u) {
            points.push_back(rim + math::Vec3{0.0f, signed_unit(random) * half_height_m, 0.0f});
        } else {
            const f32 cap = random.next_u32() % 2u == 0u ? half_height_m : -half_height_m;
            points.push_back(rim * std::sqrt(random.next_f32_unit()) + math::Vec3{0.0f, cap, 0.0f});
        }
    }
    return points;
}

inline Points clusters(u32 count, u32 seed) {
    MathRandom random(seed);
    std::array<math::Vec3, 5> centres_m{};
    for (math::Vec3& centre : centres_m) {
        centre = math::Vec3{signed_unit(random), signed_unit(random), signed_unit(random)} * 10.0f;
    }
    Points points;
    for (u32 i = 0; i < count; ++i) {
        const math::Vec3 centre = centres_m[random.next_u32() % centres_m.size()];
        points.push_back(centre + random_direction(random) * random.next_f32_unit());
    }
    return points;
}

// A 2 m long, 2 mm thick needle 100 m from the origin: long thin faces whose planes are set by
// coordinates only a few f32 steps apart.
inline Points needle(u32 count, u32 seed) {
    Points points = sphere_surface(count, 1.0e-3f, seed);
    for (math::Vec3& p : points) p = {p.x * 1000.0f, p.y + 100.0f, p.z};
    return points;
}

}
