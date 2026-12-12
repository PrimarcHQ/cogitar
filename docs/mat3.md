# Linear maps

`<cogitar/math/mat3.hpp>` provides `hx::math::Mat3` and `Mat3d`. They store
three columns without padding (36 and 72 bytes). `linear(affine)` drops the
translation. `mat3x4_from(m, translation_m)` puts it back.

```cpp
using namespace hx::math;
Mat3 m{{{2, 0, 0}, {1, 1, 0}, {0, 0, 1}}};
auto tangent = m * Vec3{0, 1, 0};                    // (1, 1, 0)
auto normal = inverse_transpose(m) * Vec3{1, 0, 0};  // (0.5, -0.5, 0)
```

`inverse` and `inverse_transpose` trap on a zero or non-finite determinant
or a non-finite inverse, including reciprocal overflow. Use `try_inverse`
to get `std::nullopt` instead. Convert between unit quaternions and rotations
with `mat3_from_rotation` and `quat_from_mat3`.
