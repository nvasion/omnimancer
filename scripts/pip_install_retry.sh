#!/usr/bin/env bash
# Shared helper for CI steps: retries `pip install` on transient network
# failures (e.g. "Connection broken: IncompleteRead(...)") instead of
# letting one bad download fail the whole job.
#
# Usage: scripts/pip_install_retry.sh <args passed straight to `pip install`>
#   scripts/pip_install_retry.sh -e ".[dev]"
#   scripts/pip_install_retry.sh --upgrade pip
#
# Every pipeline stage that installs the project (lint/test/security/build in
# factory-pipeline.yml) calls this instead of invoking `pip install` directly,
# so the retry/backoff/timeout policy lives in exactly one place.
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "pip_install_retry.sh: no arguments given (expected pip install args)" >&2
  exit 2
fi

max_attempts="${PIP_INSTALL_RETRY_MAX_ATTEMPTS:-5}"
base_delay="${PIP_INSTALL_RETRY_BASE_DELAY:-5}"

attempt=1
while true; do
  # --no-cache-dir: a half-written cache entry from a prior IncompleteRead
  # can otherwise be replayed on every retry, turning a transient failure
  # into a permanent one.
  # --retries/--timeout: give pip's own connection-retry logic a wider
  # budget before we fall back to a fresh process-level attempt.
  if pip install \
      --no-cache-dir \
      --retries 5 \
      --timeout 60 \
      "$@"; then
    exit 0
  fi

  if [ "$attempt" -ge "$max_attempts" ]; then
    echo "pip_install_retry.sh: giving up after ${attempt} attempts installing: $*" >&2
    exit 1
  fi

  delay=$((base_delay * attempt))
  echo "pip_install_retry.sh: attempt ${attempt}/${max_attempts} failed, retrying in ${delay}s..." >&2
  sleep "$delay"
  attempt=$((attempt + 1))
done
