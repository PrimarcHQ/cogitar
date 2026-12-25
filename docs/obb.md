# Oriented boxes

Include `<cogitar/math/obb.hpp>`. `Obb` stores a centre and non-negative
half extents in metres, then a unit quaternion from box to world. Use
`obb_from_aabb(local, transform)` for signed local scales. `transform_obb`
uses the composed orientation for rigid motion and the transformed axes for
box-aligned scale. For shear it can fall back to the target axes. Every frame
is fitted to the affine image, so even a near-rotation can grow the extents.
`enclosing_aabb` rounds the tree proxy outwards.

As with `Aabb`, bounds are closed. `contains`, `overlaps`, `classify` and
`ray_hit_distance_m` accept finite inputs; a ray starting inside hits at zero.
For an identity rotation, frustum culling uses the rounded endpoints of
`enclosing_aabb` when they fit in `f32`. If any endpoint exceeds that range,
the box uses the same plane tests as a rotated box, projecting its half
extents onto each stored normal.

Box overlap tries six face normals before nine edge pairs. A sweep of
100,000 unit directions rounded to float gave a maximum relative contact
offset below 4.72e-8 and squared cross length below 2.30e-15 against the
unrounded direction. The separating test allows 2⁻²⁴ times the sum of
absolute projected displacement terms and skips cross axes shorter than
2⁻²⁴ (squared length below 2⁻⁴⁸). Uncertain contacts count as overlap.

To reproduce the sweep, seed Python's `random.Random` with 81. For each
sample take three consecutive `uniform(-1, 1)` draws, divide each by the
triple's `math.hypot` to get **v**, then round each component to binary32
and widen back to binary64 to get **w**. Track the maxima of **v**·**w** − 1
and |**v** × **w**|², summing in binary64 from x to z without contraction.
