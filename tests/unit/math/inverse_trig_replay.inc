// Regenerate on x86-64 Linux with generate_inverse_trig_replay.py. Do not edit by hand.

constexpr ReplayDigests replay_mpfr_32{
    0x937a06d148152ec1ull,
    {0x157ccfd4b6f27c15ull, 0x9e80e8c97e104c0eull, 0xaafd82ed5ce52af9ull, 0x521e71477285110aull},
};

constexpr std::array<HardCase<u32>, 3> hard_mpfr_32{{
    {"atan2f refinement", 3, 0x3edc3a46u, 0xcb4e7b03u, 0x40490fdau},
    {"atan2f refinement", 3, 0x3eefc278u, 0xca3d4988u, 0x40490fdau},
    {"atan2f refinement", 3, 0x3ed68600u, 0xc9bd4988u, 0x40490fdau},
}};

constexpr std::array<HardCase<u32>, 1> windows_fma_mpfr_32{{
    {"Windows CRT fmaf: tiny asin", 0, 0x8266cd75u, 0x00000000u, 0x8266cd75u},
}};

constexpr ReplayDigests replay_mpfr_64{
    0xca05cbf3974ead9eull,
    {0x34564e6f786f180bull, 0x85928364175af81cull, 0x0b419f8afdd1882aull, 0x293581c942eefd9aull},
};

constexpr std::array<HardCase<u64>, 15> hard_mpfr_64{{
    {"asin hard-case table", 0, 0x3e57137449123ef6ull, 0x0000000000000000ull, 0x3e57137449123ef7ull},
    {"asin hard-case table", 0, 0x3e64f747439b3489ull, 0x0000000000000000ull, 0x3e64f747439b348aull},
    {"asin hard-case table", 0, 0x3e7a0b1709cc13cbull, 0x0000000000000000ull, 0x3e7a0b1709cc13d6ull},
    {"acos refinement", 1, 0x3fe022efc1ed056dull, 0x0000000000000000ull, 0x3ff0ad1f27f8943full},
    {"acos refinement", 1, 0x3fe064abf8e63253ull, 0x0000000000000000ull, 0x3ff086f4ccb61e07ull},
    {"acos refinement", 1, 0x3fc08e9c87f4b0a6ull, 0x0000000000000000ull, 0x3ff70eaaa4ebae50ull},
    {"atan refinement", 2, 0x3f5000321dec01a8ull, 0x0000000000000000ull, 0x3f500031c8938d9eull},
    {"atan refinement", 2, 0x40a00046968c6c71ull, 0x0000000000000000ull, 0x3ff91ffb5d198240ull},
    {"atan refinement", 2, 0x40600094221b47e5ull, 0x0000000000000000ull, 0x3ff901fca72350b9ull},
    {"atan2 shift by 64", 3, 0x432fd91dd151d97eull, 0x433985ea7b4feb70ull, 0x3fe1d99b16a756f4ull},
    {"atan2 shift by 64", 3, 0x434ee78ef8fef755ull, 0x434b696308212d01ull, 0x3feb0c0eb63fbcd1ull},
    {"atan2 shift by 64", 3, 0x4343db3b9ec18c79ull, 0x433a94e3865f04a0ull, 0x3fef63ddc878f8beull},
    {"atan2 shift by at least 128", 3, 0x0000000000000001ull, 0x000fffffffffffffull, 0x3cb0000000000001ull},
    {"atan2 shift by at least 128", 3, 0x8000000000000001ull, 0x000fffffffffffffull, 0xbcb0000000000001ull},
    {"atan2 shift by at least 128", 3, 0x4328f4f154d2451eull, 0x4333bf6138efe156ull, 0x3fe2088a3454573eull},
}};

constexpr std::array<HardCase<u64>, 1> windows_fma_mpfr_64{{
    {"Windows CRT fma: tiny atan", 2, 0x8026c325d5780de9ull, 0x0000000000000000ull, 0x8026c325d5780de9ull},
}};
