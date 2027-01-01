#!/usr/bin/env bash
# Run a published image and check one question with a known answer.
set -euo pipefail
output=$(docker run --rm "$1" "What is a smoke test?")
echo "$output"
grep -q "deployment.txt" <<< "$output"
echo "Smoke test passed for $1"
