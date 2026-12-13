"""Emit binary32/64 fixtures using MPFR 4.2, not the engine or platform libm.

Run on x86-64 Linux: python3 tests/unit/math/generate_oracle.py > <scratch>/oracle_cases.inc
Each value is rounded twice independently at 256 and 512 bits, then narrowed
directly to the target format with ties to even; reject disagreement.
"""

import ctypes as c
import math
import struct
import sys
from decimal import Decimal, getcontext

class Mpfr(c.Structure):
    _fields_ = [("precision", c.c_long), ("sign", c.c_int),
                ("exponent", c.c_long), ("limbs", c.POINTER(c.c_ulong))]

ops = ("sin", "cos", "exp", "log")
lib = c.CDLL("libmpfr.so.6")
ref = c.POINTER(Mpfr)
lib.mpfr_init2.argtypes = (ref, c.c_long)
lib.mpfr_set_d.argtypes = (ref, c.c_double, c.c_int)
lib.mpfr_clear.argtypes = (ref,)
for op in ops:
    getattr(lib, "mpfr_" + op).argtypes = (ref, ref, c.c_int)
for suffix, ty in (("flt", c.c_float), ("d", c.c_double)):
    get = getattr(lib, "mpfr_get_" + suffix)
    get.argtypes = (ref, c.c_int)
    get.restype = ty

def evaluate(x, width, precision):
    a, y = Mpfr(), Mpfr()
    lib.mpfr_init2(c.byref(a), precision)
    lib.mpfr_init2(c.byref(y), precision)
    lib.mpfr_set_d(c.byref(a), x, 0)
    get = lib.mpfr_get_flt if width == 32 else lib.mpfr_get_d
    out = []
    for op in ops:
        getattr(lib, "mpfr_" + op)(c.byref(y), c.byref(a), 0)
        out.append(get(c.byref(y), 0))
    lib.mpfr_clear(c.byref(a))
    lib.mpfr_clear(c.byref(y))
    return out

def corpus(width):
    frac, exp, real, word = (23, 8, "f", "I") if width == 32 else (52, 11, "d", "Q")
    sign = 1 << (width - 1)
    inf = ((1 << exp) - 1) << frac
    quiet_nan = inf | (1 << (frac - 1))

    def bits(x):
        return quiet_nan if math.isnan(x) else struct.unpack(">" + word, struct.pack(">" + real, x))[0]

    def unbits(x):
        return struct.unpack(">" + real, struct.pack(">" + word, x))[0]

    values = {0, sign, inf, sign | inf, quiet_nan | 7, sign | inf | 3}
    bounds = (1.0, 0.5, math.pi / 2, math.pi, 16.0, 1048576.0,
              2.0 ** (2 - (1 << (exp - 1))), abs(math.log(unbits(1))),
              abs(math.log(unbits(1)) - math.log(2)), math.log(unbits(inf - 1)))
    for x in bounds:
        for b in range(bits(x) - 2, bits(x) + 3):
            values.update((b, b | sign))
    if width == 64:
        # Cover both polynomial thresholds and their neighbours.
        lo = 1.0 - 2.0**-4
        hi = 1.0 + float.fromhex("0x1.09p-4")
        for endpoint in (lo, hi):
            values.update(range(bits(endpoint) - 2, bits(endpoint) + 3))
        for i in range(1, 128):
            values.add(bits(lo + (hi - lo) * i / 128))
    values.update((1, sign | 1, inf - 1, (inf - 1) | sign))
    state = 0x2909123ae918aa44
    for i in range(192):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        e = 1 + ((i * (inf >> frac)) // 192)
        m = (state >> (64 - frac)) & ((1 << frac) - 1)
        b = (e << frac) | m
        values.update((b, b | sign))
        small = ((state >> 43) - (1 << 20)) * 2.0**-13
        values.add(bits(small))
    for b in sorted(values):
        x = unbits(b)
        lo = tuple(map(bits, evaluate(x, width, 256)))
        hi = tuple(map(bits, evaluate(x, width, 512)))
        assert lo == hi, (width, b, lo, hi)
        yield b, lo


lib.mpfr_tan.argtypes = (ref, ref, c.c_int)


def evaluate_tan(x, width, precision):
    a, y = Mpfr(), Mpfr()
    lib.mpfr_init2(c.byref(a), precision)
    lib.mpfr_init2(c.byref(y), precision)
    lib.mpfr_set_d(c.byref(a), x, 0)
    get = lib.mpfr_get_flt if width == 32 else lib.mpfr_get_d
    lib.mpfr_tan(c.byref(y), c.byref(a), 0)
    value = get(c.byref(y), 0)
    lib.mpfr_clear(c.byref(a))
    lib.mpfr_clear(c.byref(y))
    return value


def tan_extra_arguments(width, bits, unbits):
    sign = 1 << (width - 1)
    values = set()
    half_pi = math.pi * 0.5
    for n in range(-48, 49):
        pole = (2 * n + 1) * half_pi
        for delta in (
            0.0,
            math.copysign(1.0, pole) * 2.0**-33,
            -math.copysign(1.0, pole) * 2.0**-33,
            math.copysign(1.0, pole) * 2.0**-20,
            -math.copysign(1.0, pole) * 2.0**-20,
            math.copysign(1.0, pole) * 2.0**-10,
            -math.copysign(1.0, pole) * 2.0**-10,
        ):
            x = pole + delta
            values.add(bits(x))
            values.add(bits(x) | sign)
        base = bits(pole)
        for offset in range(-6, 7):
            values.add(base + offset)
            values.add((base + offset) | sign)
    huge_samples = (
        (1e10, 1e20, 1e30)
        if width == 32
        else (1e10, 1e20, 1e30, 1e100, 1e200, 1e300)
    )
    for huge in huge_samples:
        values.add(bits(huge))
        values.add(bits(-huge))
    max_finite = unbits(((1 << (11 if width == 64 else 8)) - 2) << (52 if width == 64 else 23))
    values.add(bits(max_finite))
    values.add(bits(-max_finite))
    return values


def write_tan_oracle():
    lines = ["// MPFR tan fixtures; regenerate with generate_oracle.py tan. Do not edit by hand."]
    for width, ty, suffix in ((32, "u32", "u"), (64, "u64", "ull")):
        frac, exp, real, word = (23, 8, "f", "I") if width == 32 else (52, 11, "d", "Q")
        sign = 1 << (width - 1)
        inf = ((1 << exp) - 1) << frac
        quiet_nan = inf | (1 << (frac - 1))
        mask = (1 << width) - 1

        def bits(x):
            return quiet_nan if math.isnan(x) else struct.unpack(">" + word, struct.pack(">" + real, x))[0]

        def unbits(b):
            return struct.unpack(">" + real, struct.pack(">" + word, b & mask))[0]

        args = set()
        for arg, _ in corpus(width):
            args.add(arg)
        args.update(tan_extra_arguments(width, bits, unbits))
        cases = []
        for arg in sorted(args):
            x = unbits(arg)
            lo = bits(evaluate_tan(x, width, 256))
            hi = bits(evaluate_tan(x, width, 512))
            assert lo == hi, (width, arg, lo, hi)
            cases.append((arg, lo))
        lines.append(f"constexpr std::array<TanOracleCase<{ty}>, {len(cases)}> tan_oracle_{width}{{{{")
        for arg, expected in cases:
            lines.append(
                f"    {{.arg = 0x{arg:0{width // 4}x}{suffix}, .expected = 0x{expected:0{width // 4}x}{suffix}}},"
            )
        lines.append("}};")
    print("\n".join(lines))


# Two-argument pow writes its own fixture file, so the one-argument digests never move:
# python3 tests/unit/math/generate_oracle.py pow > <scratch>/oracle_pow_cases.inc
lib.mpfr_pow.argtypes = (ref, ref, ref, c.c_int)


def evaluate_pow(x, y, width, precision):
    a, b, z = Mpfr(), Mpfr(), Mpfr()
    for value in (a, b, z):
        lib.mpfr_init2(c.byref(value), precision)
    lib.mpfr_set_d(c.byref(a), x, 0)
    lib.mpfr_set_d(c.byref(b), y, 0)
    lib.mpfr_pow(c.byref(z), c.byref(a), c.byref(b), 0)
    get = lib.mpfr_get_flt if width == 32 else lib.mpfr_get_d
    out = get(c.byref(z), 0)
    for value in (a, b, z):
        lib.mpfr_clear(c.byref(value))
    return out


def pow_corpus(width):
    real, word = ("f", "I") if width == 32 else ("d", "Q")
    quiet_nan = 0x7FC00000 if width == 32 else 0x7FF8000000000000
    largest = struct.unpack(">" + real, struct.pack(">" + word, 0x7F7FFFFF if width == 32
                                                    else 0x7FEFFFFFFFFFFFFF))[0]
    tiny = struct.unpack(">" + real, struct.pack(">" + word, 1))[0]
    mantissa_digits = 24 if width == 32 else 53
    min_exponent = -149 if width == 32 else -1074

    def narrow(x):
        if math.isnan(x) or math.isinf(x):
            return x
        if abs(x) > largest:
            return math.copysign(largest, x)
        return struct.unpack(">" + real, struct.pack(">" + real, x))[0]

    def bits(x):
        return quiet_nan if math.isnan(x) else struct.unpack(">" + word, struct.pack(">" + real, x))[0]

    def unbits(b):
        return struct.unpack(">" + real, struct.pack(">" + word, b))[0]

    def neighbours(x, reach):
        b = bits(abs(narrow(x)))
        steps = range(max(b - reach, 0), min(b + reach, bits(largest)) + 1)
        return [math.copysign(unbits(n), x) for n in steps]

    pairs = set()

    def add(x, y):
        pairs.add((bits(narrow(x)), bits(narrow(y))))

    inf, nan = math.inf, math.nan
    odd_big = 2.0 ** mantissa_digits - 1
    even_big = 2.0 ** mantissa_digits
    # C23 F.10.4.5: every special row, crossed with ordinary and boundary values on the other side.
    xs = (0.0, -0.0, inf, -inf, nan, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 3.0, -3.0, 0.75, 1.5,
          tiny, -tiny, largest, -largest)
    ys = (0.0, -0.0, inf, -inf, nan, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.5, -0.5, 2.5, -2.5, 1.5,
          odd_big, -odd_big, even_big, -even_big, largest, -largest, tiny, -tiny)
    for x in xs:
        for y in ys:
            add(x, y)
    # Results at the overflow edge and at the subnormal edge, a few units either side.
    log_largest = math.log(largest)
    log_half_tiny = math.log(tiny) - math.log(2.0)
    for x in (2.0, 0.5, 10.0, math.e, 1.0001, 0.9999, 7.5, 0.1):
        for target in (log_largest, log_half_tiny, math.log(tiny), math.log(2.0) * (min_exponent
                                                                                   + mantissa_digits)):
            for y in neighbours(target / math.log(x), 3):
                add(x, y)
    # Subnormal results across the whole subnormal range.
    steps = 96
    for i in range(steps + 1):
        e = min_exponent - 1 + (mantissa_digits + 1) * i / steps
        add(2.0, e)
        add(0.5, -e)
        add(3.0, e * math.log(2.0) / math.log(3.0))
    # Integer exponents, on positive and negative bases.
    state = 0x6A09E667F3BCC909
    def next_unit():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return (state >> 11) * 2.0**-53
    for _ in range(96):
        x = 0.5 + 3.5 * next_unit()
        y = float(int(-40 + 81 * next_unit()))
        add(x, y)
        add(-x, y)
    add(-2.0, 3.0)
    add(-2.0, 4.0)
    add(-2.0, -3.0)
    add(-8.0, 1.0 / 3.0)
    # The general path: y ln x spread over the whole finite result range, x near one included.
    exponent_max = 127 if width == 32 else 1023
    for _ in range(384):
        x = 2.0 ** (exponent_max * (2.0 * next_unit() - 1.0))
        if x == 1.0:
            continue
        t = log_half_tiny + (log_largest - log_half_tiny) * next_unit()
        add(x, t / math.log(x))
    for _ in range(96):
        delta = 2.0 ** (-(mantissa_digits - 1) * next_unit() - 1.0)
        x = narrow(1.0 + delta if next_unit() < 0.5 else 1.0 - delta)
        if x == 1.0:
            continue
        t = log_half_tiny + (log_largest - log_half_tiny) * next_unit()
        add(x, t / math.log(x))
    # Subnormal results on and halfway between grid points, where a second rounding shows: the
    # result moves by only about 1e-13 of itself per ulp of y, so y's neighbours stay on the point.
    for m in (0, 1, 2, 3, 7, 100, 4097, 1 << 20, (1 << (mantissa_digits - 1)) - 1):
        for half in (0.0, 0.5):
            if m == 0 and half == 0.0:
                continue
            # Half the smallest subnormal underflows as a double, so its log is taken in parts.
            log_target = math.log(m + half) + math.log(tiny)
            for x in (3.0, 0.7, 1.37, 10.1, 0.123, 1.0001):
                for y in neighbours(log_target / math.log(x), 2):
                    add(x, y)
    # The overflow edge: a step of y moves the result by hundreds of ulps, so random bases are
    # searched for powers within one ulp of the rounding threshold, largest + ulp / 2, on each side.
    getcontext().prec = 60
    ulp_largest = Decimal(largest - unbits(bits(largest) - 1))
    threshold = Decimal(largest) + ulp_largest / 2
    log_threshold = threshold.ln()
    if width == 64:
        # The review's two cases: just below the overflow threshold, and just above half the
        # smallest subnormal.
        add(float.fromhex("0x1.5f9e02be2e2e5p+0"), float.fromhex("0x1.178f6c31005bbp+11"))
        add(float.fromhex("0x1.81a85e11ea4a2p-1"), float.fromhex("0x1.48b0011d5c8fdp+11"))
    # Within 1/8 ulp, so an error of a fraction of an ulp before the last rounding shows.
    edge_window = Decimal(1) / 8
    below, above = 0, 0
    for _ in range(400000):
        if below >= 24 and above >= 24:
            break
        x = narrow(1.001 + 99.0 * next_unit())
        if next_unit() < 0.5:
            x = narrow(1.0 / x)
        y = narrow(float(log_threshold / Decimal(x).ln()))
        distance = ((Decimal(y) * Decimal(x).ln()).exp() - threshold) / ulp_largest
        if abs(distance) >= edge_window:
            continue
        if distance < 0 and below < 24:
            below += 1
            add(x, y)
        elif distance > 0 and above < 24:
            above += 1
            add(x, y)
    # Subnormal results within 2^-51 relative of a midpoint between subnormals, on each side, where
    # rounding e^r to a double before the subnormal rounding would decide the tie wrongly.
    tie_window = Decimal(2) ** -51
    below, above = 0, 0
    for _ in range(400000):
        if below >= 24 and above >= 24:
            break
        m = (0, 0, 1, 2, 5, 1000, 1 << 19)[int(7 * next_unit())]
        midpoint = (Decimal(m) + Decimal(0.5)) * Decimal(tiny)
        x = narrow(1.001 + 99.0 * next_unit())
        if next_unit() < 0.5:
            x = narrow(1.0 / x)
        y = narrow(float(midpoint.ln() / Decimal(x).ln()))
        relative = (Decimal(y) * Decimal(x).ln()).exp() / midpoint - 1
        if abs(relative) >= tie_window:
            continue
        if relative < 0 and below < 24:
            below += 1
            add(x, y)
        elif relative > 0 and above < 24:
            above += 1
            add(x, y)
    for bx, by in sorted(pairs):
        x, y = unbits(bx), unbits(by)
        lo = bits(evaluate_pow(x, y, width, 256))
        hi = bits(evaluate_pow(x, y, width, 512))
        assert lo == hi, (width, bx, by, lo, hi)
        yield bx, by, lo


def write_pow_oracle():
    print("// MPFR pow fixtures; regenerate with generate_oracle.py pow. Do not edit by hand.")
    for width, ty, suffix in ((32, "u32", "u"), (64, "u64", "ull")):
        cases = list(pow_corpus(width))
        print(f"constexpr std::array<PowOracleCase<{ty}>, {len(cases)}> oracle_pow_{width}{{{{")
        for x, y, expected in cases:
            def literal(v):
                return f"0x{v:0{width // 4}x}{suffix}"

            print(f"    {{.x = {literal(x)}, .y = {literal(y)}, .expected = {literal(expected)}}},")
        print("}};")


def inverse_trig_rows(width):
    unary = ("asin", "acos", "atan")
    for op in unary:
        getattr(lib, "mpfr_" + op).argtypes = (ref, ref, c.c_int)
    lib.mpfr_atan2.argtypes = (ref, ref, ref, c.c_int)
    real, word, frac = ("f", "I", 23) if width == 32 else ("d", "Q", 52)
    sign = 1 << (width - 1)

    def bits(value):
        if math.isnan(value):
            return inf | (1 << (frac - 1))
        return struct.unpack(">" + word, struct.pack(">" + real, value))[0]

    def unbits(value):
        return struct.unpack(">" + real, struct.pack(">" + word, value))[0]

    inf = bits(math.inf)
    edges = (0, sign, bits(1.0), bits(-1.0), inf, inf | sign,
             bits(math.nan) | 7, sign | inf | 3)
    values = set(edges)
    for value in (1, 0.5, 7 / 16, 11 / 16, 19 / 16, 39 / 16, unbits(1 << frac)):
        for neighbor in range(bits(value) - 2, bits(value) + 3):
            values.update((neighbor, neighbor | sign))
    for shift in range(1, frac + 2):
        near_one = bits(1.0 - 2.0**-shift)
        values.update((near_one, near_one | sign))
    values.update((1, sign | 1, inf - 1, sign | (inf - 1),
                   bits(1.5), bits(-1.5), bits(2.0), bits(-2.0), bits(1e10), bits(-1e10)))
    pairs = {(y, x) for y in edges for x in edges}
    extremes = (1, 2, 1 << frac, inf - 1, bits(0.5), bits(2.0))
    pairs.update((y | sy, x | sx) for y in extremes for x in extremes
                 for sy in (0, sign) for sx in (0, sign))
    state = 0x07a2f60ce95438bd

    def next_word():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return state >> (64 - width)

    mantissa = (1 << frac) - 1
    one = bits(1.0)
    for _ in range(256):
        y, x = next_word(), next_word()
        values.update((y, bits(6.0 * (y / sign - 1.0)), bits(y / sign - 1.0)))
        pairs.add((y, x))
        # Comparable exponents keep ratios out of the saturated tails.
        pairs.add(((y & (sign | mantissa)) | one,
                   (x & (sign | mantissa)) | (one - ((y % 7) << frac))))

    def evaluate_rows(precision):
        a, b, out = Mpfr(), Mpfr(), Mpfr()
        for value in (a, b, out):
            lib.mpfr_init2(c.byref(value), precision)
        get = lib.mpfr_get_flt if width == 32 else lib.mpfr_get_d
        for arg in sorted(values):
            lib.mpfr_set_d(c.byref(a), unbits(arg), 0)
            expected = []
            for op in unary:
                getattr(lib, "mpfr_" + op)(c.byref(out), c.byref(a), 0)
                expected.append(bits(get(c.byref(out), 0)))
            yield (arg, *expected)
        for y, x in sorted(pairs):
            lib.mpfr_set_d(c.byref(a), unbits(y), 0)
            lib.mpfr_set_d(c.byref(b), unbits(x), 0)
            lib.mpfr_atan2(c.byref(out), c.byref(a), c.byref(b), 0)
            yield (y, x, bits(get(c.byref(out), 0)))
        for value in (a, b, out):
            lib.mpfr_clear(c.byref(value))

    lo, hi = list(evaluate_rows(256)), list(evaluate_rows(512))
    assert lo == hi, (width, next((a, b) for a, b in zip(lo, hi) if a != b))
    return lo[:len(values)], lo[len(values):]


def write_oracle():
    print("// MPFR fixtures; regenerate with generate_oracle.py. Do not edit by hand.")
    widths = ((32, "u32", "u"), (64, "u64", "ull"))
    for width, ty, suffix in widths:
        cases = list(corpus(width))
        print(f"constexpr std::array<OracleCase<{ty}>, {len(cases)}> oracle_{width}{{{{")
        for arg, expected in cases:
            def literal(x):
                return f"0x{x:0{width // 4}x}{suffix}"

            print(f"    {{.arg = {literal(arg)}, .expected = {{{', '.join(map(literal, expected))}}}}},")
        print("}};")
    for width, ty, suffix in widths:
        for name, rows in zip(("inverse_trig", "atan2"), inverse_trig_rows(width)):
            print(f"\nconstexpr std::array<std::array<{ty}, {len(rows[0])}>, {len(rows)}> "
                  f"oracle_{name}_{width}{{{{")
            for row in rows:
                print("    {" + ", ".join(f"0x{v:0{width // 4}x}{suffix}" for v in row) + "},")
            print("}};")


if __name__ == "__main__":
    if sys.argv[1:] == ["tan"]:
        write_tan_oracle()
    elif sys.argv[1:] == ["pow"]:
        write_pow_oracle()
    else:
        write_oracle()
