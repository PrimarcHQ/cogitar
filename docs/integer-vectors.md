# Integer vectors

Include `<cogitar/math/veci.hpp>` and use `hx::math`. `Vec2i`, `Vec3i` and
`Vec4i` have signed 32-bit lanes; the `u` suffix selects unsigned lanes.
`Vec3i16` and `Vec4u8` are storage formats: `widen` before arithmetic.
`narrow_to_i16(Vec3i)` checks the range.

Addition, subtraction, negation, multiplication and `sum` wrap modulo 2³².
`dot_i64` and `length_squared_i64` accept only signed vectors and accumulate
modulo 2⁶⁴. `abs` traps on
INT_MIN; `abs_wrapping` leaves that lane unchanged. Shift counts must be
0–31. Signed right shifts preserve the sign.

`/` and `%` truncate toward zero. For grids, `floor_div(Vec2i{-1,-16},16)`
gives `{-1,-1}` and `floor_mod` gives `{15,0}`. Nonzero floor remainders
have the divisor's sign. All four operations trap on zero divisors and
INT_MIN divided by −1.

`==` compares whole vectors. `less`, `less_equal`, `greater`, `greater_equal`,
`equal` and `not_equal` compare integer or f32 lanes, returning `Vec2b`,
`Vec3b` or `Vec4b`. Reduce with `any` or `all`; `select(mask,a,b)` picks
`a` for true lanes. Use `lexicographic_less` for ordering. `hash(Vec3i)`
is 32-bit FNV-1a over x, y, z in little-endian order (offset 2166136261,
prime 16777619).

`to_f64` is exact. `to_f32` follows the current rounding mode, which
defaults to nearest with ties to even.
`trunc_to_i32`, `floor_to_i32`, `ceil_to_i32`, `round_to_i32` and their
`_u32` counterparts accept f32 or f64 vectors. `round` uses ties to even.
Non-finite input and out-of-range results trap.
