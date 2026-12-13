# Building Cogitar

Cogitar needs CMake 3.25 or newer.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCOGITAR_BUILD_TESTS=ON -DCOGITAR_BUILD_EXAMPLES=ON
cmake --build build --config Release
ctest --test-dir build -C Release
cmake --install build --config Release --prefix build/prefix
```

## Windows

Use a Visual Studio generator with `-A x64`. Add `-T ClangCL` for clang-cl.
On Windows hosts, install Git Bash before configuring with tests enabled.
CTest uses it to run the forced SIMD tier tests.

To test under Wine on Linux, run `scripts/test-windows-wine.sh /path/to/xwin/sdk`
for clang-cl or `scripts/test-windows-msvc-wine.sh /path/to/msvc` for MSVC.
The MSVC directory must contain the executable `bin/x64/cl` wrapper. Set
`MSVC_ROOT` to that directory to omit the argument.

## Options

### COGITAR_SANITIZE

Enables ASan and UBSan for GCC, Clang and Apple Clang on Linux and macOS. In-tree
targets that link Cogitar inherit the instrumentation, including `std::vector`
container-overflow checks. Installed consumers inherit only the runtime link
requirements. MSVC and clang-cl ignore this option with a warning.

### COGITAR_SCALAR_ONLY

Omits the SIMD dispatch objects and exports the scalar setting, so inline code in
consumer headers agrees with the library.

### COGITAR_X86_LEVEL

Sets the lowest x86-64 level the x64 library assumes: 1 (default) or 3.

At level 1 the scalar CORE-MATH kernels pick a baseline or hardware-FMA build on
first use. `COGITAR_SCALAR_ONLY` keeps only the baseline. At level 3 only the FMA
build exists, and programs that link the library reject older CPUs at startup.

This option does not raise the instruction set needed to compile consumer code.

### COGITAR_SANITIZE_FLOAT_CAST

Builds a standalone
[UBSan float-cast check](https://clang.llvm.org/docs/UndefinedBehaviorSanitizer.html#ubsan-checks).
It needs Clang or GCC. Configure with `-DCOGITAR_SANITIZE_FLOAT_CAST=ON`, build, then run:

```sh
ctest --test-dir build -R '^cogitar_bvh_float_cast$' --output-on-failure
```

The check fails on the first invalid float-to-integer conversion in the BVH
subnormal-box case.

## Runtime dispatch

Set `COGITAR_FORCE_TIER=scalar|neon|sse42|avx2|avx512` to lower the SIMD tier
chosen at runtime.
