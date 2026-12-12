#pragma once

#include "cogitar/math/mat3.hpp"

namespace hx::math {

// Product order, not application order: xyz means Rx(x) * Ry(y) * Rz(z).
enum class EulerOrder : u8 { xyz, xzy, yxz, yzx, zxy, zyx };
inline constexpr EulerOrder euler_order_default = EulerOrder::yxz;

struct EulerAngles { f32 x_rad, y_rad, z_rad; };
struct EulerAnglesd { f64 x_rad, y_rad, z_rad; };

[[nodiscard]] Quat quat_from_euler(EulerAngles angles, EulerOrder order) noexcept;
[[nodiscard]] Quatd quat_from_euler(EulerAnglesd angles, EulerOrder order) noexcept;
[[nodiscard]] Mat3 mat3_from_euler(EulerAngles angles, EulerOrder order) noexcept;
[[nodiscard]] Mat3d mat3_from_euler(EulerAnglesd angles, EulerOrder order) noexcept;

// The middle factor is in [-pi/2, pi/2], the others in [-pi, pi]. At exact lock the last is +0.
[[nodiscard]] EulerAngles euler_from_mat3(const Mat3& rotation, EulerOrder order) noexcept;
[[nodiscard]] EulerAnglesd euler_from_mat3(const Mat3d& rotation, EulerOrder order) noexcept;
[[nodiscard]] EulerAngles euler_from_quat(Quat unit_rotation, EulerOrder order) noexcept;
[[nodiscard]] EulerAnglesd euler_from_quat(Quatd unit_rotation, EulerOrder order) noexcept;

// Choose the closer of the two solutions after wrapping each component toward the hint.
[[nodiscard]] EulerAngles euler_from_quat(Quat unit_rotation, EulerOrder order, EulerAngles hint) noexcept;
[[nodiscard]] EulerAnglesd euler_from_quat(Quatd unit_rotation, EulerOrder order, EulerAnglesd hint) noexcept;

}
