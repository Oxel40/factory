#!/usr/bin/env bash
# fitness/holistic/m3/capture.sh: capture M3's reference from Strata, once, by a human.
#
#   fitness/holistic/m3/capture.sh [OUT_DIR]
#
# Runs the Strata engine one-shot on the fixed prompt below and writes its residual after every
# layer, its routing and its logits into OUT_DIR (default ~/.local/share/factory/reference/m3),
# then prints the sha256 of each file for README.md. The engine loads the whole model, so Strata's
# server must be unloaded first (POST /unload?wait=1) and the factory loop stopped between tasks:
# two loaded engines do not fit in RAM. The script refuses to start with less than
# MIN_AVAILABLE_GB of memory available.
set -euo pipefail

strata=/home/erik/Documents/gits/Strata
data=/home/erik/Documents/gits/Strata-data
out=${1:-$HOME/.local/share/factory/reference/m3}
min_available_gb=${MIN_AVAILABLE_GB:-52}
# "The capital of France is Paris, and the capital of Japan is", by Strata's own tokenizer
# (tools/strata_tokenizer.py with the iq3_s pack's vocab.json, merges.txt and tokenizer.json).
tokens=760,6511,314,9338,369,11751,11,321,279,6511,314,6124,369

main() {
	local available_gb
	available_gb=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
	if [ "$available_gb" -lt "$min_available_gb" ]; then
		printf 'capture: %s GB available, %s needed: unload Strata first\n' \
			"$available_gb" "$min_available_gb" >&2
		exit 1
	fi
	mkdir -p "$out"
	# The engine's arguments are the serve profile's (strata-iq3_s.json) without what only serving
	# or speed needs: no speculation, no MTP draft, no vision, and an f16 KV cache, not int8.
	LD_LIBRARY_PATH=/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} timeout 1800 \
		"$strata/engine/strata" \
		--pack "$data/packs/iq3_s" \
		--native "$data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" \
		--ple-gguf "$data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" \
		--expert-profile "$strata/data/expert-profile.bin" \
		--expert-cache auto \
		--max-context 4096 \
		--tokens "$tokens" \
		--max-new 1 \
		--dump-layers "$out/layers.f32" \
		--dump-routing "$out/routing.bin" \
		--dump-logits "$out/logits.bin" \
		2>&1 | tee "$out/capture.log"
	printf '%s\n' "$tokens" >"$out/tokens.txt"
	git -C "$strata" rev-parse HEAD >"$out/strata-commit.txt"
	(cd "$out" && sha256sum layers.f32 routing.bin logits.bin tokens.txt && ls -l)
}

main "$@"
exit $?
