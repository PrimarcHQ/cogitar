#include "cogitar/base/config.hpp"

#if defined(HX_POSIX)
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"

extern "C" void cogitar_ambiguous_atan2_rounding();

TEST_CASE("atan2_rounding_traps_when_the_interval_and_exception_table_cannot_decide") {
    CHECK(hx::test::child_traps(cogitar_ambiguous_atan2_rounding));
}
#endif
