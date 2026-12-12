#pragma once

#include "cogitar/base/types.hpp"

#include <array> // IWYU pragma: keep

namespace hx::test {

template <class Word>
struct PowOracleCase {
    Word x;
    Word y;
    Word expected;
};

#include "oracle_pow_cases.inc"

}
