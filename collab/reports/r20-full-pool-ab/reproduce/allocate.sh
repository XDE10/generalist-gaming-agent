#!/usr/bin/env bash
set -u
source ~/.proxy_env.sh
export PATH="$HOME/.local/bin:$PATH" COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_REQUEST_TIMEOUT=60
account=$1
session=$2
base=/mnt/d/Codex/Artifacts/gga-r19-gates/full-pool-ab
exec >>"$base/$session.allocate.log" 2>&1
deadline=$((SECONDS+1200))
while ((SECONDS<deadline)); do
  if [[ -f "$base/no-more-gpu" ]]; then exit 0; fi
  if timeout 18s "$account" sessions | grep -Fq "[$session]"; then
    printf '%s %s\n' "$account" "$session" > "$base/$session.allocated"
    exit 0
  fi
  printf '%s requesting %s %s\n' "$(date -Is)" "$account" "$session"
  status=0
  output=$(timeout 68s "$account" new -s "$session" --gpu G4 2>&1) || status=$?
  echo "$output" | tail -n 9
  if [[ $status != 0 && $status != 124 && "$output" != *503* && "$output" != *"Service Unavailable"* && "$output" != *"already exists"* && "$output" != *"RESOURCE_EXHAUSTED"* ]]; then exit "$status"; fi
  if [[ $status != 0 ]]; then sleep 5; fi
done
echo "allocation deadline reached" 
