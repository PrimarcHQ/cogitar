"""Generate the MPFR replay pins and hard cases, or check a replay bit dump.

On x86-64 Linux, redirect stdout to inverse_trig_replay.inc to regenerate it.
To find the first bad lane, pass --check-dump and pipe in a run with
COGITAR_INVERSE_TRIG_DUMP set to a width and function, such as f32.atan2.
"""

import ctypes as c
import math
import random
import struct
import sys

from generate_oracle import Mpfr, inverse_trig_rows, lib, ref


OPS = ("asin", "acos", "atan", "atan2")
for name in OPS:
    getattr(lib, "mpfr_" + name).argtypes = (
        (ref, ref, ref, c.c_int) if name == "atan2" else (ref, ref, c.c_int)
    )

# src/binary{32,64}/<op>/<op>[f].wc at b438e5e4d8d3b0b6c2002fdc6230c3bb7a96b502.
# The cases were selected by instrumenting the named rounding paths.
HARD_CASES = (
    (32, "atan2", "atan2f refinement", "0x1.b8748cp-2", "-0x1.9cf606p23"),
    (32, "atan2", "atan2f refinement", "0x1.df84fp-2", "-0x1.7a931p21"),
    (32, "atan2", "atan2f refinement", "0x1.ad0cp-2", "-0x1.7a931p+20"),
    (64, "asin", "asin hard-case table", "0x1.7137449123ef6p-26", "0x0p0"),
    (64, "asin", "asin hard-case table", "0x1.4f747439b3489p-25", "0x0p0"),
    (64, "asin", "asin hard-case table", "0x1.a0b1709cc13cbp-24", "0x0p0"),
    (64, "acos", "acos refinement", "0x1.022efc1ed056dp-1", "0x0p0"),
    (64, "acos", "acos refinement", "0x1.064abf8e63253p-1", "0x0p0"),
    (64, "acos", "acos refinement", "0x1.08e9c87f4b0a6p-3", "0x0p0"),
    (64, "atan", "atan refinement", "0x1.000321dec01a8p-10", "0x0p0"),
    (64, "atan", "atan refinement", "0x1.00046968c6c71p+11", "0x0p0"),
    (64, "atan", "atan refinement", "0x1.00094221b47e5p+7", "0x0p0"),
    (64, "atan2", "atan2 shift by 64", "0x1.fd91dd151d97ep+51", "0x1.985ea7b4feb7p+52"),
    (64, "atan2", "atan2 shift by 64", "0x1.ee78ef8fef755p+53", "0x1.b696308212d01p+53"),
    (64, "atan2", "atan2 shift by 64", "0x1.3db3b9ec18c79p+53", "0x1.a94e3865f04ap+52"),
    (64, "atan2", "atan2 shift by at least 128", "0x1p-1074", "0x.fffffffffffffp-1022"),
    (64, "atan2", "atan2 shift by at least 128", "-0x1p-1074", "0x.fffffffffffffp-1022"),
    (64, "atan2", "atan2 shift by at least 128", "0x1.8f4f154d2451ep+51", "0x1.3bf6138efe156p+52"),
)

# First wrong replay lanes for each width with the statically linked UCRT.
WINDOWS_FMA_CASES = (
    (32, "asin", "Windows CRT fmaf: tiny asin", "-0x1.cd9aeap-123", "0x0p0"),
    (64, "atan", "Windows CRT fma: tiny atan", "-0x1.6c325d5780de9p-1021", "0x0p0"),
)


class Oracle:
    def __init__(self, width, precision):
        self.real, self.word, self.nan = (
            (">f", ">I", 0x7fc00000) if width == 32 else (">d", ">Q", 0x7ff8000000000000)
        )
        self.get = lib.mpfr_get_flt if width == 32 else lib.mpfr_get_d
        self.a, self.b, self.out = (c.byref(Mpfr()) for _ in range(3))
        for value in (self.a, self.b, self.out):
            lib.mpfr_init2(value, precision)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        for value in (self.a, self.b, self.out):
            lib.mpfr_clear(value)

    def bits(self, value):
        return self.nan if math.isnan(value) else struct.unpack(self.word, struct.pack(self.real, value))[0]

    def unbits(self, word):
        return struct.unpack(self.real, struct.pack(self.word, word))[0]

    def rounded(self, op, y, x):
        f = getattr(lib, "mpfr_" + op)
        lib.mpfr_set_d(self.a, self.unbits(y), 0)
        if op == "atan2":
            lib.mpfr_set_d(self.b, self.unbits(x), 0)
            f(self.out, self.a, self.b, 0)
        else:
            f(self.out, self.a, 0)
        return self.bits(self.get(self.out, 0))


def mt19937():
    # Python's seed mixer differs from std::mt19937(seed); their 624-word state does not.
    state = [0x8b27]
    for index in range(1, 624):
        prev = state[-1]
        state.append((1812433253 * (prev ^ (prev >> 30)) + index) & 0xffffffff)
    rng = random.Random()
    rng.setstate((3, tuple(state + [624]), None))
    return rng


def digests(width, precision, unary, pairs):
    hashes = [14695981039346656037] * (len(OPS) + 1)

    def add(op, value):
        for key in (0, op + 1):
            hashes[key] = ((hashes[key] ^ value) * 1099511628211) & ((1 << 64) - 1)

    lanes = 128 // width
    for index in range(0, len(unary), lanes):
        for op in range(3):
            for lane in range(lanes):
                add(op, unary[(index + lane) % len(unary)][op + 1])
    for index in range(0, len(pairs), lanes):
        for lane in range(lanes):
            add(3, pairs[(index + lane) % len(pairs)][2])

    rng = mt19937()

    def next_word():
        high = rng.getrandbits(32)
        return (high << 32) | rng.getrandbits(32) if width == 64 else high

    with Oracle(width, precision) as oracle:
        sign = 1 << (width - 1)
        one, half = oracle.bits(1.0), oracle.bits(0.5)
        fraction = oracle.bits(2.0) - one - 1
        for _ in range((64 * 1024) // lanes):
            rows = [(next_word(), next_word()) for _ in range(lanes)]
            for lane in range(0, lanes, 2):
                y, x = rows[lane]
                rows[lane] = ((y & (sign | fraction)) | half, (x & (sign | fraction)) | one)
            for index, op in enumerate(OPS):
                for y, x in rows:
                    add(index, oracle.rounded(op, y, x))
    return hashes


def write_fixtures():
    print("// Regenerate on x86-64 Linux with generate_inverse_trig_replay.py. Do not edit by hand.")
    for width, word, suffix in ((32, "u32", "u"), (64, "u64", "ull")):
        unary, pairs = inverse_trig_rows(width)
        hashes = digests(width, 256, unary, pairs)
        assert hashes == digests(width, 512, unary, pairs)
        combined, *by_op = (f"0x{digest:016x}ull" for digest in hashes)
        print(f"\nconstexpr ReplayDigests replay_mpfr_{width}{{")
        print(f"    {combined},")
        print(f"    {{{', '.join(by_op)}}},")
        print("};")

        with Oracle(width, 256) as lo, Oracle(width, 512) as hi:
            for prefix, suite in (("hard", HARD_CASES), ("windows_fma", WINDOWS_FMA_CASES)):
                cases = [row[1:] for row in suite if row[0] == width]
                kind = f"HardCase<{word}>, {len(cases)}"
                print(f"\nconstexpr std::array<{kind}> {prefix}_mpfr_{width}{{{{")
                for op, label, y_hex, x_hex in cases:
                    y, x = (lo.bits(float.fromhex(arg)) for arg in (y_hex, x_hex))
                    expected = lo.rounded(op, y, x)
                    assert expected == hi.rounded(op, y, x)
                    words = ", ".join(f"0x{v:0{width // 4}x}{suffix}" for v in (y, x, expected))
                    print(f'    {{"{label}", {OPS.index(op)}, {words}}},')
                print("}};")


def check_dump(lines):
    count = 0
    with Oracle(32, 256) as f32, Oracle(64, 256) as f64, \
         Oracle(32, 512) as f32_hi, Oracle(64, 512) as f64_hi:
        for line in lines:
            if not line.startswith("inverse-trig-bits "):
                continue
            _, name, y, x, actual = line.split()
            width, op = name.split(".")
            lo, hi = (f32, f32_hi) if width == "f32" else (f64, f64_hi)
            args = int(y, 16), int(x, 16)
            expected = lo.rounded(op, *args)
            assert expected == hi.rounded(op, *args)
            count += 1
            if expected != int(actual, 16):
                print(f"lane {count}: {name} y=0x{y} x=0x{x} got=0x{actual} MPFR=0x{expected:x}")
                return 1
    if not count:
        print("no inverse-trig-bits rows", file=sys.stderr)
        return 2
    print(f"{count} replay lanes match MPFR")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-dump"]:
        sys.exit(check_dump(sys.stdin))
    write_fixtures()
