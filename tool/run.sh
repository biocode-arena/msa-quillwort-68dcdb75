#!/usr/bin/env bash
# Usage: run.sh <in.fasta> <out.afa> <threads>
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$#" -lt 2 ]; then
  echo "usage: run.sh <in.fasta> <out.afa> [threads]" >&2
  exit 2
fi
IN="$1"
OUT="$2"
THREADS="${3:-1}"
BIN="$DIR/bin/quillwort"
if [ ! -x "$BIN" ]; then
  bash "$DIR/build.sh" >&2
fi
exec "$BIN" "$IN" "$OUT" "$THREADS"
