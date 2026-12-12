#pragma once

// Column vectors make each transform a weighted sum of its basis columns.

#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"

namespace hx::math {

// Vulkan assumes a positive-height viewport. Both conventions use depth [0, 1].
enum class ClipConvention : u8 { vulkan, metal };

inline constexpr Vec3 world_right{.x = 1.0f, .y = 0.0f, .z = 0.0f};
inline constexpr Vec3 world_up{.x = 0.0f, .y = 1.0f, .z = 0.0f};
inline constexpr Vec3 world_backward{.x = 0.0f, .y = 0.0f, .z = 1.0f};
inline constexpr Vec3 view_forward{.x = 0.0f, .y = 0.0f, .z = -1.0f};
// These are the nearest IEEE encodings, independent of a standard-library header.
// NOLINTBEGIN(modernize-use-std-numbers)
inline constexpr f32 pi_f32 = 0x1.921fb6p+1f;
inline constexpr f64 pi_f64 = 0x1.921fb54442d18p+1;
static_assert(cross(world_right, world_up) == world_backward);

}
