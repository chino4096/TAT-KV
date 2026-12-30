#!/bin/sh
# Builds mini_engine on Linux with g++ (C++17).
#   LLAMA_SOURCE  folder with the source code of llama.cpp (only headers are used, from include, ggml/include and src)
#   LLAMA_LIB     folder with the ready-made package: libllama.so, libggml.so, libggml-base.so (and libggml-cuda.so)
#   CXX           compiler, default g++
#   OUT           program to write, default mini_engine next to this script
#
#   LLAMA_SOURCE=... LLAMA_LIB=... sh engine/build.sh
set -eu
: "${LLAMA_SOURCE:?set LLAMA_SOURCE to the source folder of llama.cpp}"
: "${LLAMA_LIB:?set LLAMA_LIB to the folder with libllama.so}"
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-$here/mini_engine}
for f in "$LLAMA_SOURCE/include/llama.h" "$LLAMA_SOURCE/ggml/include/ggml.h" "$LLAMA_SOURCE/src/llama-ext.h" \
         "$LLAMA_LIB/libllama.so" "$LLAMA_LIB/libggml.so" "$LLAMA_LIB/libggml-base.so"; do
    if [ ! -f "$f" ]; then
        echo "build.sh: not found: $f" >&2
        exit 1
    fi
done
# -mavx2 ... -mbmi   the oldest CPU it runs on, as in the Windows build. The AVX-512 parts are marked in the source and
#                    are used only if the CPU has them.
# -ffp-contract=off  g++ would otherwise join a multiplication and an addition into one step with other rounding. Turned
#                    keys must have the same bytes on every CPU.
"${CXX:-g++}" -std=c++17 -O2 -mavx2 -mfma -mf16c -mbmi -ffp-contract=off -pthread -Wall \
    -I"$LLAMA_SOURCE/include" -I"$LLAMA_SOURCE/ggml/include" -I"$here" -I"$LLAMA_SOURCE/src" \
    "$here/mini_engine.cpp" -o "$out" -L"$LLAMA_LIB" -lllama -lggml -lggml-base -ldl
echo "built $out"
