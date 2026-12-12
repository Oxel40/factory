#!/usr/bin/env bash
# fitness/holistic/m3/capture.sh: capture M3's reference, once, by a human.
#
#   fitness/holistic/m3/capture.sh [OUT_DIR [TOKENS]]
#
# Builds fitness/holistic/m3/dump (m3-dump, llama.cpp's CPU qwen4exp graph from Strata's
# third_party, ggml pinned to the x86-64 baseline) outside the repository, runs it over TOKENS,
# and writes the residual before and after every layer, the routing and the logits into OUT_DIR
# (default ~/.local/share/factory/reference/m3), and every named node of the blocks in NODES
# (default 0,1) into OUT_DIR/nodes. Prints the sha256 of every file for README.md.
#
# Strata's engine cannot write these dumps for this model: its only pack is native, and a native
# pack always takes the speculative path, which writes no layer dump (2026-11-26).
#
# The run reads the model through mmap, in a user scope capped at MEMORY_MAX, so it cannot take
# memory from anything else. One token reads about 4 GB of weights and runs beside a loaded Strata;
# the whole prompt reads many more experts and wants Strata unloaded (POST /unload?wait=1) and the
# factory loop stopped between tasks.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
model=/home/erik/Documents/gits/Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
llama=/home/erik/Documents/gits/Strata/third_party/llama.cpp
build=${M3_DUMP_BUILD:-$HOME/.cache/factory/m3-dump-build}
out=${1:-$HOME/.local/share/factory/reference/m3}
# "The capital of France is Paris, and the capital of Japan is", by Strata's own tokenizer
# (tools/strata_tokenizer.py with the iq3_s pack's vocab.json, merges.txt and tokenizer.json).
# M3 needs position 0 only, and a causal model's position 0 does not depend on the tokens after it,
# so the default is the first token.
tokens=${2:-760}
memory_max=${MEMORY_MAX:-8G}
nodes=${NODES:-0,1}

main() {
	mkdir -p "$build" "$out/nodes"
	cmake -S "$here/dump" -B "$build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$llama" >/dev/null
	nice -n 10 cmake --build "$build" --target m3-dump -j6 >/dev/null
	rm -f "$out"/*.bin "$out/index.tsv" "$out"/nodes/*.bin "$out/nodes/index.tsv"
	M3_DUMP_NODES="$nodes" systemd-run --user --scope --quiet --collect -p MemoryMax="$memory_max" -p MemorySwapMax=0 \
		timeout 3600 "$build/m3-dump" "$model" "$out" "$tokens" 2>&1 | tail -n 5
	printf '%s\n' "$tokens" >"$out/tokens.txt"
	git -C "$llama" rev-parse HEAD >"$out/source-commit.txt"
	# Two flat lists: the product reads the top one and refuses a path in it.
	(cd "$out/nodes" && sha256sum index.tsv ./*.bin >SHA256SUMS && wc -l <SHA256SUMS)
	(cd "$out" && sha256sum index.tsv tokens.txt ./*.bin >SHA256SUMS && wc -l <SHA256SUMS && du -sh .)
}

main "$@"
exit $?
