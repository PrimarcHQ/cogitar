# Euler angles

`<cogitar/math/euler.hpp>` stores radians by axis in `EulerAngles` (f32) or
`EulerAnglesd` (f64). Order names spell matrix products: `xyz` means
Rx(x) · Ry(y) · Rz(z), intrinsic X, Y′, Z″ or world Z, Y, X on column vectors.
All six permutations are available. The default is `yxz`: Ry(yaw) · Rx(pitch) · Rz(roll).

```cpp
using namespace hx::math;
EulerAngles a{.x_rad = 0.1f, .y_rad = 0.2f, .z_rad = 0.3f};
auto q = quat_from_euler(a, euler_order_default);
auto m = mat3_from_euler(a, euler_order_default);
auto canonical = euler_from_mat3(m, euler_order_default);
auto nearby = euler_from_quat(q, euler_order_default, a);
```

Use finite angles, unit quaternions and proper rotation matrices. Without a
hint, both extractors return the middle factor in [−π/2, π/2] and the others
in [−π, π]. At exact gimbal lock the first absorbs the last, which becomes +0.
A rounded quarter turn need not produce an exactly locked matrix. For curves,
pass the previous triple as a hint to wrap both solutions toward it and pick
the nearer one.
