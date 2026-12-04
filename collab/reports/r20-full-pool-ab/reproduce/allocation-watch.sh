#!/usr/bin/env bash
set -u
account=$1
session=$2
base=/mnt/d/Codex/Artifacts/gga-r19-gates/full-pool-ab
exec >>"$base/$session.watch.log" 2>&1
while [[ ! -f "$base/no-more-gpu" && ! -f "$base/$session.allocated" ]]; do
  if ! ps -eo args= | awk -v file="$base/allocate.sh" -v account="$account" -v session="$session" '($1=="bash" && $2==file && $3==account && $4==session){found=1} END{exit !found}'; then
    printf '%s renew allocation %s\n' "$(date -Is)" "$session"
    bash "$base/allocate.sh" "$account" "$session"
    result=$?
    if ((result!=0)); then
      printf '%s allocator ended with non-capacity error %s\n' "$(date -Is)" "$result"
      exit "$result"
    fi
  fi
  sleep 5
done
