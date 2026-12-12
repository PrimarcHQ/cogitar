#include "base/cpu/tier.hpp"
#include "fast_f64_cases.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>

namespace {

using namespace hx;
namespace cases = hx::test::fast_f64;

constexpr usize block_size = 4096;
constexpr usize worker_count = 6;
constexpr u64 default_count = u64{1} << 32;

struct Worst {
    std::array<f64, 2> arguments{};
    u64 ulp = 0;

    void record(u64 error, f64 a, f64 b) {
        if (error > ulp) *this = {{a, b}, error};
    }
};

template <class Fn>
class SweepBlock {
public:
    explicit SweepBlock(const Fn& fn) : fn_(fn) {}

    void push(f64 a, f64 b = 0) {
        a_[count_] = a;
        b_[count_] = b;
        if (++count_ == block_size) flush();
    }

    void flush() {
        if (count_ == 0) return;
        // Padding sends the final sample through SIMD, not the scalar tail.
        const auto tail = static_cast<std::ptrdiff_t>(count_);
        std::fill(a_.begin() + tail, a_.end(), a_[count_ - 1]);
        if constexpr (std::is_same_v<Fn, cases::Unary>) {
            fn_.fast_batch(a_, out_);
            for (usize i = 0; i < count_; ++i) {
                worst.record(cases::ulps(out_[i], fn_.oracle(a_[i])), a_[i], 0);
            }
        } else {
            std::fill(b_.begin() + tail, b_.end(), b_[count_ - 1]);
            fn_.fast_batch(a_, b_, out_);
            for (usize i = 0; i < count_; ++i) {
                worst.record(cases::ulps(out_[i], fn_.oracle(a_[i], b_[i])), a_[i], b_[i]);
            }
        }
        count_ = 0;
    }

    Worst worst;

private:
    const Fn& fn_;
    std::array<f64, block_size> a_, b_, out_;
    usize count_ = 0;
};

template <class Fn>
bool sweep(const Fn& fn, u64 count) {
    std::array<Worst, worker_count> results{};
    std::array<std::jthread, worker_count> workers;
    for (usize worker = 0; worker < workers.size(); ++worker) {
        workers[worker] = std::jthread([&, worker] {
            SweepBlock block(fn);
            for (u64 offset = worker * block_size; offset < count;
                 offset += worker_count * block_size) {
                const u64 end = std::min(offset + block_size, count);
                for (u64 i = offset; i < end; ++i) {
                    if constexpr (std::is_same_v<Fn, cases::Unary>) {
                        block.push(cases::stratified(fn, i));
                    } else {
                        const auto args = cases::stratified(fn, i);
                        block.push(args[0], args[1]);
                    }
                }
            }
            block.flush();
            results[worker] = block.worst;
        });
    }
    SweepBlock hard(fn);
    u64 hard_count = 0;
    cases::hard_cases(fn, [&](auto... args) { hard.push(args...); ++hard_count; });
    hard.flush();
    for (auto& worker : workers) worker.join();
    for (const auto& r : results) hard.worst.record(r.ulp, r.arguments[0], r.arguments[1]);
    std::printf("%s %" PRIu64 " + %" PRIu64 " %" PRIu64 " %a %a\n", fn.name, count, hard_count,
                hard.worst.ulp, hard.worst.arguments[0], hard.worst.arguments[1]);
    std::fflush(stdout);
    return hard.worst.ulp <= 4;
}

}

int main(int argc, char** argv) {
    if (argc > 3) return EXIT_FAILURE;
    const auto tier = math::fast::batch_kernel_tier();
    if (const char* forced = std::getenv("COGITAR_FORCE_TIER")) {
        if (cpu::parse_kernel_tier_name(forced) != tier) {
            std::fprintf(stderr, "Requested %s but selected tier %d\n",
                         forced, static_cast<int>(tier));
            return EXIT_FAILURE;
        }
    }
    const std::string_view filter = argc > 1 ? argv[1] : "";
    u64 count = default_count;
    if (argc == 3) {
        const std::string_view arg = argv[2];
        const auto* end = arg.data() + arg.size();
        const auto result = std::from_chars(arg.data(), end, count);
        if (result.ec != std::errc{} || result.ptr != end || count == 0 || count > default_count) {
            return EXIT_FAILURE;
        }
    }
    std::printf("tier %d; function sampled + hard max_ulp arg1 arg2\n", static_cast<int>(tier));
    bool seen = false, passed = true;
    const auto run = [&](const auto& functions) {
        for (const auto& fn : functions) {
            if (filter.empty() || filter == fn.name) {
                seen = true;
                passed &= sweep(fn, count);
            }
        }
    };
    run(cases::unary);
    run(cases::binary);
    return seen && passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
