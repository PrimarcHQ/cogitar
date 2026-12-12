"""Run the x86 SIMD differential under the Sapphire Rapids profile."""

import os
import subprocess
import sys


binary, emulator = sys.argv[1:]
if not binary:
    print("Skipped math SIMD under SDE: this preset does not run x86 ISA copies under emulation.")
    sys.exit(77)
if not emulator or emulator.endswith("-NOTFOUND") or not os.path.isfile(emulator):
    print("Skipped math SIMD under SDE: Intel SDE is not installed.")
    sys.exit(77)

result = subprocess.run(
    [emulator, "-spr", "--", binary, "--test-case=each_runnable_x86_value_row_matches_its_fp_oracle"],
    env={**os.environ, "HX_TEST_EXPECT_AVX512": "1"},
    check=False,
)
sys.exit(1 if result.returncode == 77 else result.returncode)
