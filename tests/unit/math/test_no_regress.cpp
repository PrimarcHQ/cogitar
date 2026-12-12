#include "cogitar/base/types.hpp"
#include "hx/test/no_regress.hpp"
#include "hx/test/test.hpp"

#include <string_view>

namespace {

using namespace hx;
using test::Regress;

// Compare relative slowdown to each row's slack.
constexpr std::string_view baseline = "# R1 baseline\n"
                                      "\n"
                                      "sin f32 8.0 0.10\n"
                                      "sin f64 10.0 0.10\n"
                                      "cos f32x 1.0 0.10\n"
                                      "radix_sort 32-bit keys 8.0 0.30\n";

TEST_CASE("a_baseline_20_percent_faster_than_measured_fails_the_row") {
    const f64 measured_ns = 10.0;
    CHECK(test::judge_regress("R1", "sin f32 8.0 0.10\n", "sin f32", measured_ns) ==
          Regress::regressed);
    CHECK(test::judge_regress("R1", baseline, "sin f32", measured_ns) == Regress::regressed);
}

TEST_CASE("a_row_within_ten_percent_of_its_baseline_or_faster_passes") {
    CHECK(test::judge_regress("R1", baseline, "sin f64", 10.5) == Regress::within);
    CHECK(test::judge_regress("R2", baseline, "sin f64", 10.9) == Regress::within);
    CHECK(test::judge_regress("R1", baseline, "sin f64", 7.0) == Regress::within);
    CHECK(test::judge_regress("R1", baseline, "sin f64", 11.2) == Regress::regressed);
}

TEST_CASE("a_noisy_row_is_judged_against_its_own_wider_slack") {
    CHECK(test::judge_regress("R1", baseline, "radix_sort 32-bit keys", 10.0) == Regress::within);
    CHECK(test::judge_regress("R1", baseline, "radix_sort 32-bit keys", 10.5) ==
          Regress::regressed);
    CHECK(test::judge_regress("R1", baseline, "sin f32", 8.9) == Regress::regressed);
}

TEST_CASE("an_empty_reference_machine_reports_without_judging") {
    CHECK(test::judge_regress("", baseline, "sin f32", 100.0) == Regress::not_judged);
    CHECK(test::judge_regress("", "", "exp f64", 100.0) == Regress::not_judged);
}

TEST_CASE("a_named_machine_fails_a_row_its_baseline_lacks") {
    CHECK(test::judge_regress("R1", baseline, "cos f32", 1.0) == Regress::missing);
    CHECK(test::judge_regress("R1", "", "sin f32", 1.0) == Regress::missing);
    CHECK(test::judge_regress("R1", baseline, "f32", 1.0) == Regress::missing);
}

TEST_CASE("baseline_rows_are_read_whole_and_comments_skipped") {
    // A missing row reads as zeros, which no expected value below matches.
    const auto row = [](std::string_view text, std::string_view name) {
        return test::baseline_row(text, name).value_or(test::BaselineRow{.ns = 0, .slack = 0});
    };
    CHECK(row(baseline, "sin f32").ns == 8.0);
    CHECK(row(baseline, "cos f32x").ns == 1.0);
    CHECK(row(baseline, "radix_sort 32-bit keys").slack == 0.30);
    CHECK_FALSE(test::baseline_row(baseline, "# R1").has_value());
    CHECK(row("log f64 3.5 0.12", "log f64").slack == 0.12);
}

}
