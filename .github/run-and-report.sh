#!/bin/bash
# Runs a command and shows its output as usual. If it fails, also posts the
# last 40 lines as an error note on the run's page, which anyone can read
# (full step logs are only shown to the repository's admins).
#
# Usage: bash .github/run-and-report.sh COMMAND [ARGS...]
log=$(mktemp)
"$@" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}
if [ "$status" -ne 0 ]; then
  # GitHub's note format needs %, carriage returns and newlines escaped.
  message=$(tail -n 40 "$log" | python3 -c 'import sys; s = sys.stdin.read(); print(s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A"))')
  echo "::error title=${1##*/} ${2##*/} failed::$message"
fi
exit "$status"
