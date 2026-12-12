#pragma once

#include "cogitar/base/types.hpp"

#include <array>

namespace hx::test {

template <class Word>
struct TanOracleCase {
    Word arg;
    Word expected;
};

#include "tan_oracle_cases.inc"

} // namespace hx::test
