#!/usr/bin/env bash
set -eu
source ~/.proxy_env.sh
export PATH="$HOME/.local/bin:$PATH"
d=/mnt/d/Codex/Artifacts/gga-r19-gates/rush-0400
a=$1
label=$2
tag=gga-rush-$label-1204
exec >>"$d/$tag.run.log" 2>&1
while [[ ! -s "$d/$tag.allocated" || ! -s "$d/g4-base.zip" ]]; do sleep 5; done
timeout 15s rclone lsf mydrive:gga_game_pool/r16_model_cache/qwen38-w4a16-pennyroyal-v253 --max-depth 1 --contimeout 7s --timeout 9s
cd "$d"
for i in 1 2 3; do
 if timeout 100s "$a" upload -s "$tag" "$d/g4-base.zip" /content/gga-public-pair-payload.zip &&
    timeout 30s "$a" upload -s "$tag" ~/.config/rclone/rclone.conf /content/gga-public-pair.drive.conf &&
    timeout 35s "$a" exec -s "$tag" -f "$d/../full-pool-ab/bootstrap.py" --timeout 22; then
    printf '%s\n' "BOOTSTRAPPED $tag"
    touch "$d/$tag.bootstrapped"
    break
 fi
 sleep 8
done
while [[ ! -s "$d/g4-overlay.zip" ]]; do sleep 5; done
while ! timeout 60s "$a" upload -s "$tag" "$d/g4-overlay.zip" /content/gga-rush-overlay.zip; do sleep 10; done
while ! timeout 45s "$a" exec -s "$tag" -f "$d/start-g4-$label.py" --timeout 28; do sleep 14; done
while :; do
 state=$(timeout 19s "$a" exec -s "$tag" -f "$d/g4-status.py" --timeout 12 2>&1) || true
 printf '%s %s\n' "$(date -Is)" "$state" | tail -n 8
 if [[ "$state" == *RUSH_ARCHIVED* ]]; then
    printf '%s\n' "$state" | grep RUSH_ARCHIVED >"$d/$tag.archived"
    timeout 30s "$a" stop -s "$tag"
    if ! timeout 18s "$a" sessions | grep -Fq "[$tag]"; then echo RELEASED; fi
    exit 0
 fi
 if [[ "$state" == *RUSH_FAILED* ]]; then exit 1; fi
 sleep 35
done

