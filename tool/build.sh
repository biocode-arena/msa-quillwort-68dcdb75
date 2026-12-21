#!/usr/bin/env bash
# Build the Quillwort aligner binary into ./bin (inside this directory).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${CXX:-}" ]; then
  COMPILER="$CXX"
elif [ -x /opt/nbb-agent-env/bin/g++ ]; then
  COMPILER=/opt/nbb-agent-env/bin/g++
else
  COMPILER=g++
fi
mkdir -p "$DIR/bin"
FLAGS="-O3 -std=c++17 -pthread -fno-math-errno"
# static C++ runtime so the binary does not depend on the compiler's lib dir
if ! "$COMPILER" $FLAGS -static-libstdc++ -static-libgcc -o "$DIR/bin/quillwort.tmp" "$DIR/src/msa.cpp"; then
  "$COMPILER" $FLAGS -o "$DIR/bin/quillwort.tmp" "$DIR/src/msa.cpp"
fi
mv -f "$DIR/bin/quillwort.tmp" "$DIR/bin/quillwort"
