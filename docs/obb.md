# Oriented boxes

Include `<cogitar/math/obb.hpp>`. `Obb` stores a centre and non-negative
half extents in metres, then a unit quaternion from box to world. Use
`obb_from_aabb(local, transform)` for signed local scales. `transform_obb`
keeps rigid motion and box-aligned scale; for shear it bounds the eight
transformed corners in the target axes. `enclosing_aabb` supplies a tree proxy.

As with `Aabb`, bounds are closed. `contains`, `overlaps`, `classify` and
`ray_hit_distance_m` accept finite inputs; a ray starting inside hits at zero.
An identity rotation uses the same rounded endpoints for frustum culling as
an `Aabb`. Rotated boxes project their half extents onto each stored normal.

Box overlap tries six face normals before nine edge pairs. A sweep of
100,000 unit directions rounded to float gave a maximum relative contact
offset below 4.72e-8 and squared cross length below 2.30e-15 against the
unrounded direction. The separating test allows 2⁻²⁴ times the sum of
absolute projected displacement terms and skips cross axes shorter than
2⁻²⁴ (squared length below 2⁻⁴⁸). Uncertain contacts count as overlap.
