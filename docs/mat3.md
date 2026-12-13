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

## Symmetric eigendecomposition

`eigen_symmetric` takes a `Mat3f` (an alias for `Mat3`) or `Mat3d` and returns
`Eigen3` or `Eigen3d`. Supply finite entries in the upper triangle: column 0's
x, column 1's x and y, and all of column 2. The lower triangle is ignored.

```cpp
using namespace hx::math;
Mat3f inertia{{{3, 0, 0}, {1, 3, 0}, {0, 0, 1}}};
auto [moments, axes] = eigen_symmetric(inertia); // moments: (4, 2, 1)
```

`values` lists eigenvalues from largest to smallest (x, y, z). The matching
columns of `vectors` form an orthonormal, right-handed frame. Equal values
need not have unique axes. Sorting preserves ties and negates the last axis
for an odd permutation.

Both precisions use eight cyclic Jacobi sweeps in the order (0,1), (0,2),
(1,2), without early exit. A rotation is the identity when the coupling's
magnitude is at most one machine epsilon times the largest absolute input
entry. This controls absolute error at the matrix scale, not relative error
in a nearly zero eigenvalue. The same non-contracting arithmetic runs on
every CPU tier.
