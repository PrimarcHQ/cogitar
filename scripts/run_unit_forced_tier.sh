#!/usr/bin/env bash
set -euo pipefail

tier=${1:?tier name required}
probe=${2:?tier probe executable required}
unit=${3:?unit test executable required}

readonly skip_exit_code=77

if "$probe" "$tier"; then
  exec env COGITAR_FORCE_TIER="$tier" "$unit"
else
  probe_status=$?
  if [[ $probe_status -eq $skip_exit_code ]]; then
    exit "$skip_exit_code"
  fi
  exit "$probe_status"
fi
