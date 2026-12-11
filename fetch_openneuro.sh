#!/usr/bin/env bash
# Download an OpenNeuro dataset (or a prefix of it) from the public S3 bucket.
# Usage: fetch_openneuro.sh <dataset> <out-dir> [prefix-under-dataset] [parallel=4]
# Resumable: curl -C - skips/continues files already present.
set -euo pipefail
DS=$1; OUT=$2; SUB=${3:-}; P=${4:-4}
BASE="https://s3.amazonaws.com/openneuro.org"
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); LIST="$OUT/.keys_${SUB//\//_}"; : > "$LIST"
TOKEN=""
while :; do
  URL="$BASE?list-type=2&prefix=$DS/$SUB"; [ -n "$TOKEN" ] && URL="$URL&continuation-token=$(python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1]))' "$TOKEN")"
  XML=$(curl -sf "$URL")
  echo "$XML" | tr '<' '\n' | grep '^Key>' | sed 's/^Key>//' >> "$LIST"
  echo "$XML" | grep -q '<IsTruncated>true' || break
  TOKEN=$(echo "$XML" | grep -oE '<NextContinuationToken>[^<]+' | sed 's/.*>//')
done
echo "$(wc -l < "$LIST") files under $DS/$SUB"
cd "$OUT"
grep -v '/$' "$LIST" | xargs -P "$P" -I{} sh -c 'f="${1#*/}"; mkdir -p "$(dirname "$f")"; curl -sf -C - --retry 5 -o "$f" "'"$BASE"'/$1" && echo "ok $f" || echo "FAIL $f"' _ {}
echo FETCH_DONE
