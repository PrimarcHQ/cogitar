#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/transcendental.hpp"

#include <array>

namespace hx::test {

template <class Word>
struct OracleCase {
    Word arg;
    std::array<Word, 4> expected;
};

#include "oracle_cases.inc"

template <class Float>
using MathFunction = Float (*)(Float) noexcept;

template <class Float>
inline constexpr std::array<MathFunction<Float>, 4> transcendental_functions{math::sin, math::cos,
                                                                             math::exp, math::log};

}
