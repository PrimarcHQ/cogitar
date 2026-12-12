#include "fp_oracle.hpp"
#include "cogitar/base/types.hpp"

hx::f32 hx::test::fp::contraction_witness(f32 a, f32 b, f32 c) noexcept {
    return a * b + c;
}
