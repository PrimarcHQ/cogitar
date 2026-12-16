# Third-party notices

## Jolt

The following files adapt Jolt Physics at `9ef191427303`:

- `include/cogitar/base/config.hpp` and `include/cogitar/base/compiler.h`:
  platform and compiler macros from `Jolt/Core/Core.h`.
- `src/base/cpu/arm64.cpp` and `src/base/cpu/x86.cpp`: counter reads and scoped
  floating-point controls from `Jolt/Core/TickCounter.h`, `FPFlushDenormals.h`
  and `FPException.h`, plus `FPControlWord.h` on arm64.
- `include/cogitar/math/simd_matrix.hpp`: matrix products from `Jolt/Math/Mat44.inl`.
- `src/math/quat.cpp`: slerp structure from `Jolt/Math/Quat.inl`, as detailed below.
- `src/math/convex_hull.cpp`, `src/math/convex_hull_builder.hpp`,
  `src/math/convex_hull_builder.cpp` and `src/math/convex_hull_merge.cpp`:
  from `Jolt/Geometry/ConvexHullBuilder.h` and `ConvexHullBuilder.cpp`, as detailed below.

The inverse in `src/math/matrix.cpp` uses the cofactor order from
`Mat44::Inversed` in `Jolt/Math/Mat44.inl` at `cf16769bb0ed`.

Copyright 2021 Jorrit Rouwe

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Slerp structure in `src/math/quat.cpp` follows Jolt Physics v5.7.0 `Jolt/Math/Quat.inl` (`Quat::SLERP`, line 346), DirectXMath `DirectXMathMisc.inl` (`XMQuaternionSlerpV`), and GLM 1.0.1 `glm/ext/quaternion_common.inl` (`slerp`).

`src/math/convex_hull.cpp`, `src/math/convex_hull_builder.hpp`, `src/math/convex_hull_builder.cpp` and `src/math/convex_hull_merge.cpp` adapt Jolt Physics `Jolt/Geometry/ConvexHullBuilder.h` and `ConvexHullBuilder.cpp` (commit 6c9f691): the half-edge face loops, initial simplex, horizon walk, face plane fan, and the face merge and edge repair steps.

## OpenGL Mathematics

`quat_from_mat3x4` in `src/math/matrix.cpp` adapts the largest-diagonal branch from GLM 1.0.1 `glm/gtc/quaternion.inl` (`quat_cast`).

Copyright (c) 2005 - G-Truc Creation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## ARM Optimized Routines

Covers `src/math/vendor/arm-optimized-routines/` and the exp and log kernels in
`src/math/batch_body.h`, distributed here under MIT.

Copyright (c) 1999-2022, Arm Limited.
Copyright (c) 2017-2023, Arm Limited.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## CORE-MATH

Covers code in `src/math/vendor/core-math/`, and the binary64 trigonometric,
inverse trigonometric and power kernels plus the binary32 exp, log and tan table
kernels in `src/math/batch_body.h`, which adapt CORE-MATH's fast paths to unfused
Veltkamp-Dekker SIMD arithmetic with verified rounding bounds. `f64/tan.c` also carries code copied from
CORE-MATH's `src/binary64/pow/dint.h`, `pow.h` and `pow.c`, whose notices give the CERN and Inria
lines below. `f32/tanf.c` and `f64/tan.c` are modified for MSVC, as the other files here are:
128-bit integers go through `wide_uint.h` and compiler builtins through `cogitar/base/compiler.h`
and `<math.h>`. `f64/tan.c` also extends the short argument reduction to
multiple turns for magnitudes up to 256 radians, retaining the full reduction
near multi-turn cell boundaries and for larger arguments.

`f32/sinf.c`, `f32/cosf.c`, `f32/asinf.c`, `f32/acosf.c`, `f64/cos.c`,
`f64/tan.c`, `f64/asin.c`, `f64/acos.c`, `f64/atan.c`, `f64/atan2.c` and
`f64/pow.c` now return a canonical quiet NaN at exceptional exits instead of
passing through platform-dependent NaN signs and payloads.

Copyright (c) 2022-2025 Alexei Sibidanov.
Copyright (c) 2022-2025 Paul Zimmermann and Tom Hubrecht.
Copyright (c) 2022, 2023 CERN and Inria. Authors: Tom Hubrecht and Paul Zimmermann.
Copyright (c) 2022-2025 CERN and Inria. Authors: Tom Hubrecht and Paul Zimmermann.
Copyright (c) 2023-2026 Alexei Sibidanov and Paul Zimmermann.
Copyright (c) 2026 Paul Zimmermann and Alexei Sibidanov.
Copyright (c) 2026 Paul Zimmermann.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The local `f32/sinf.c` and `f64/sin.c` files are modified from their upstream
CORE-MATH counterparts. `canonical_nan.h`, `f32/sincosf.h` and `f64/sin_pair.h` are Cogitar-added
headers, not modified upstream files.

`hx_sincosf` in `f32/sinf.c` shares the reduction and polynomial work from the
vendored `f32/sinf.c` and `f32/cosf.c` (`src/binary32/sin/sinf.c` and
`src/binary32/cos/cosf.c` upstream; copyright 2022–2025 and 2022–2023,
respectively, Alexei Sibidanov).

`hx_sin_pair` in `f64/sin.c` uses the same moderate-argument kernel as
the vendored scalar sine (`src/binary64/sin/sin.c` upstream; copyright
2026 Paul Zimmermann and Alexei Sibidanov).

### Inverse trigonometry

These files come from
[CORE-MATH `b438e5e4d8d3b0b6c2002fdc6230c3bb7a96b502`](https://gitlab.inria.fr/core-math/core-math/-/tree/b438e5e4d8d3b0b6c2002fdc6230c3bb7a96b502)
under the MIT terms above. Local paths are relative to `src/math/vendor/core-math/`.
The inverse-trig sources and `tint.h` are modified for native MSVC support:
compiler intrinsics use portable equivalents, and the binary64 `atan2`
rounding helper uses two-word integer arithmetic.
In addition to the NaN handling described above, `f32/acosf.c` evaluates
independent polynomial branches in parallel on AVX2 without changing the
rounding order. `f64/atan2.c` uses direct comparisons instead of `fmax` and
`fmin` once it has excluded zero and non-finite arguments.
Separately, `f64/tint.h` traps instead of printing a diagnostic and exiting when
neither the rounding interval nor the exception table determines the result.
The unused debug printer and its standard I/O includes are removed from `f64/tint.h`.

| Local file | Upstream path and lines | Copyright notice |
|---|---|---|
| `f32/asinf.c` | `src/binary32/asin/asinf.c:1–120` | Copyright (c) 2023 Alexei Sibidanov. |
| `f32/acosf.c` | `src/binary32/acos/acosf.c:1–115` | Copyright (c) 2023 Alexei Sibidanov. |
| `f32/atanf.c` | `src/binary32/atan/atanf.c:1–118` | Copyright (c) 2022-2025 Alexei Sibidanov. |
| `f32/atan2f.c` | `src/binary32/atan2/atan2f.c:1–238` | Copyright (c) 2022-2026 Alexei Sibidanov \<sibid@uvic.ca> and Paul Zimmermann. |
| `f64/asin.c` | `src/binary64/asin/asin.c:1–394` | Copyright (c) 2022-2026 Alexei Sibidanov \<sibid@uvic.ca>. |
| `f64/acos.c` | `src/binary64/acos/acos.c:1–431` | Copyright (c) 2024-2025 Alexei Sibidanov. |
| `f64/atan.c` | `src/binary64/atan/atan.c:1–286` | Copyright (c) 2023-2026 Alexei Sibidanov \<sibid@uvic.ca>. |
| `f64/atan2.c` | `src/binary64/atan2/atan2.c:1–592` | Copyright (c) 2024-2025 Paul Zimmermann and Alexei Sibidanov |
| `f64/tint.h` | `src/binary64/atan2/tint.h:1–641` | Copyright (c) 2023-2024 Paul Zimmermann and Alexei Sibidanov |
| `f64/tint.h` (`as_ldexp`) | `src/binary64/exp/exp.c` | Copyright (c) 2022-2026 Alexei Sibidanov \<sibid@uvic.ca>. |
### Power (pow / powf)

These files come from
[CORE-MATH `50eb354340549a2686179d2d0ff8ab6558248842`](https://gitlab.inria.fr/core-math/core-math/-/tree/50eb354340549a2686179d2d0ff8ab6558248842)
under the MIT terms above. Modified for `cogitar/base/compiler.h`, `roundeven_compat.h`, `pow_u128.h` / `wide_uint.h`, `core_math_pow_port.h`, and musl `fma` on Windows.

| Local file | Upstream path | Copyright notice |
|---|---|---|
| `f32/powf.c` | `src/binary32/pow/powf.c` | Copyright (c) 2022-2025 Alexei Sibidanov and Paul Zimmermann |
| `f64/pow.c` | `src/binary64/pow/pow.c` | Copyright (c) 2022-2025 CERN and Inria |
| `f64/pow.h` | `src/binary64/pow/pow.h` | Copyright (c) 2022-2025 CERN and Inria |
| `f64/dint.h` | `src/binary64/pow/dint.h` | Copyright (c) 2022-2023 CERN and Inria |
| `f64/qint.h` | `src/binary64/pow/qint.h` | Copyright (c) 2022-2023 CERN and Inria |

## musl

Sources from [musl v1.2.5 (`0784374d561435f7c787a555aeab8ede699ed298`)](https://github.com/ifduyue/musl/tree/0784374d561435f7c787a555aeab8ede699ed298),
adapted to use private Cogitar symbols and compiler shims.

| Local file | Upstream path and lines | License |
|---|---|---|
| `src/math/vendor/musl/fma.c` | `src/math/fma.c:1–183` | MIT |
| `src/math/vendor/musl/fmaf.c` | `src/math/fmaf.c:1–92`, via FreeBSD `lib/msun/src/s_fmaf.c` | BSD-2-Clause |

```text
Copyright © 2005-2020 Rich Felker, et al.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

```text
Copyright (c) 2005-2011 David Schultz <das@FreeBSD.ORG>
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
SUCH DAMAGE.
```

## Box2D

`find_best_sibling` and `rotate` in `src/math/bvh.cpp` adapt `b2FindBestSibling` and `b2RotateNodes` from Box2D `src/dynamic_tree.c` at commit 1b7aa84, rewritten for 3D boxes and a parent-linked node array.

MIT License

Copyright (c) 2022 Erin Catto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## earcut.hpp

The polygon triangulation in `src/math/triangulation.cpp` adapts earcut.hpp at 2fbafad (`include/mapbox/earcut.hpp`): the ring linking, point filtering, ear test, local-intersection cure, split search, hole bridge search and diagonal tests, without its z-order index and block index.

ISC License

Copyright (c) 2015, Mapbox

Permission to use, copy, modify, and/or distribute this software for any purpose
with or without fee is hereby granted, provided that the above copyright notice
and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER
TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
THIS SOFTWARE.

## Shewchuk predicates

The exact `orient2d` and `incircle` in `src/math/triangulation.cpp` follow Jonathan Richard Shewchuk's `predicates.c` (http://www.cs.cmu.edu/~quake/robust.html, fetched 2026-12-12): the error bounds, and the two-sum, two-product, grow and scale expansion operations. The file's own declaration, copied verbatim from its first 29 lines:

```
/*****************************************************************************/
/*                                                                           */
/*  Routines for Arbitrary Precision Floating-point Arithmetic               */
/*  and Fast Robust Geometric Predicates                                     */
/*  (predicates.c)                                                           */
/*                                                                           */
/*  May 18, 1996                                                             */
/*                                                                           */
/*  Placed in the public domain by                                           */
/*  Jonathan Richard Shewchuk                                                */
/*  School of Computer Science                                               */
/*  Carnegie Mellon University                                               */
/*  5000 Forbes Avenue                                                       */
/*  Pittsburgh, Pennsylvania  15213-3891                                     */
/*  jrs@cs.cmu.edu                                                           */
/*                                                                           */
/*  This file contains C implementation of algorithms for exact addition     */
/*    and multiplication of floating-point numbers, and predicates for       */
/*    robustly performing the orientation and incircle tests used in         */
/*    computational geometry.  The algorithms and underlying theory are      */
/*    described in Jonathan Richard Shewchuk.  "Adaptive Precision Floating- */
/*    Point Arithmetic and Fast Robust Geometric Predicates."  Technical     */
/*    Report CMU-CS-96-140, School of Computer Science, Carnegie Mellon      */
/*    University, Pittsburgh, Pennsylvania, May 1996.  (Submitted to         */
/*    Discrete & Computational Geometry.)                                    */
/*                                                                           */
/*  This file, the paper listed above, and other information are available   */
/*    from the Web page http://www.cs.cmu.edu/~quake/robust.html .           */
/*                                                                           */
```

## delaunator-cpp

The Delaunay sweep in `src/math/triangulation.cpp` adapts delaunator-cpp at c1521f6 (`include/delaunator.hpp`): the seed triangle, radial insertion order, hull hash, and edge legalisation. Its predicates are replaced by exact ones.

MIT License

Copyright (c) 2018 Volodymyr Bilonenko

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
