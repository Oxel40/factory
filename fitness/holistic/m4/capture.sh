#!/usr/bin/env bash
# fitness/holistic/m4/capture.sh: capture M4's reference, once, by a human.
#
#   fitness/holistic/m4/capture.sh [OUT_DIR [PROMPT [N_GENERATE]]]
#
# Builds fitness/holistic/m4/dump (m4-dump: llama.cpp's CPU qwen4exp graph from Strata's
# third_party, ggml pinned as M3's) outside the repository and runs it over PROMPT and its greedy
# continuation, one token per decode call. It writes every position's residuals, routes and logits
# into OUT_DIR/pos-P (default ~/.local/share/factory/reference/m4), then the sha256 of every file.
#
# Every position reads about 4 GB of weights through mmap, in a user scope capped at MEMORY_MAX.
# Beside a loaded Strata the page cache cannot hold them, so each position reads its experts from
# disk again: run it with Strata unloaded (POST /unload?wait=1) and the factory loop between tasks,
# or expect several minutes per position.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
model=/home/erik/Documents/gits/Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
llama=/home/erik/Documents/gits/Strata/third_party/llama.cpp
build=${M4_DUMP_BUILD:-$HOME/.cache/factory/m4-dump-build}
out=${1:-$HOME/.local/share/factory/reference/m4}
# Short, so `app forward --check` over every position fits an agent's 840 s command limit.
prompt=${2:-The capital of France is}
n_generate=${3:-6}
memory_max=${MEMORY_MAX:-8G}

main() {
	mkdir -p "$build" "$out"
	cmake -S "$here/dump" -B "$build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$llama" >/dev/null
	nice -n 10 cmake --build "$build" --target m4-dump -j6 >/dev/null
	rm -rf "$out"/pos-* "$out"/*.txt "$out/SHA256SUMS"
	systemd-run --user --scope --quiet --collect -p MemoryMax="$memory_max" -p MemorySwapMax=0 \
		timeout 10800 "$build/m4-dump" "$model" "$out" "$prompt" "$n_generate" 2>&1 |
		grep -E '^m4-dump|flash_attn|error' | tail -n 30
	git -C "$llama" rev-parse HEAD >"$out/source-commit.txt"
	(cd "$out" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | sed 's|^\./||' |
		xargs sha256sum >SHA256SUMS && wc -l <SHA256SUMS && du -sh . && sha256sum SHA256SUMS)
}

main "$@"
exit $?
