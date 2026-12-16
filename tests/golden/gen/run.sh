#!/usr/bin/env bash
# Rebuild the golden samples of tests/golden/: the dequantization samples of quant/ and the op
# outputs of ops/.
#
# Reads the model in place (only the sampled blocks) and Strata's ggml in place (never a build
# dependency of the Zig program), and writes nothing into the repository except the sample files,
# the ggml lookup tables under tables/, and the README that documents them all.
#
# Usage: run.sh [--out DIR]
#
# `--out DIR` writes that same tree under DIR - DIR/ops/ and DIR/quant/, with the same relative
# paths inside the two - instead of into tests/golden/, so the goldens can be regenerated somewhere
# else and compared with the committed tree.
#
# Both modes generate the whole tree under a fresh temporary directory and copy it into place only
# after every generator exited 0. A run that stops in the middle therefore leaves its destination
# exactly as it found it: no README truncated before the loop that fills it, no half-written .bin,
# and no .bin emptied by an open that sits before the check that refuses the run. The objects and
# the ten programs stay cached in $build, in both modes, so a second run costs what it costs now.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
strata=/home/erik/Documents/gits/Strata/source
ggml=$strata/engine/third_party/strata-ggml/ggml
model_dir=/home/erik/Documents/gits/Strata/data/models/IQ3_S
dest=$root/tests/golden # the tree this run copies its generated files into
build=${TMPDIR:-/tmp}/golden-gen # objects and the binary, never inside the tree
gen='' # the phase this run is in; empty before the first one and after the last

# `--out DIR` is the only argument; DIR need not exist, its two directories are created below when
# the generated tree is complete.
while [ $# -gt 0 ]; do
	case "$1" in
	--out)
		if [ $# -lt 2 ]; then
			printf 'run.sh: --out needs a directory\n' >&2
			exit 2
		fi
		dest=$2
		shift 2
		;;
	*)
		printf 'run.sh: unknown argument %s (usage: run.sh [--out DIR])\n' "$1" >&2
		exit 2
		;;
	esac
done

# The tree is generated here and copied to $dest only once every generator exited 0. A fresh
# directory per run is what keeps a file an earlier failed run staged from being copied as if this
# run had written it.
stage=$(mktemp -d "${TMPDIR:-/tmp}/golden-gen-stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
# The name of whatever is running is kept so a run that stops says which generator stopped it,
# and stops before the copy step.
trap 'if [ -n "$gen" ]; then printf "run.sh: %s failed\n" "$gen" >&2; fi' ERR
out=$stage/quant
out_ops=$stage/ops

mkdir -p "$build" "$build/cpu" "$out" "$out/tables" "$out_ops"
# ggml.c includes the generated ggml-version.h; the checkout has only the .in file.
printf '#pragma once\n#define GGML_VERSION ""\n#define GGML_COMMIT ""\n' > "$build/ggml-version.h"
# A fixed optimization level, no fused multiply-add, and the SIMD macros pinned to the SSE2 of the
# x86-64 baseline: zig cc derives those macros from the target it is handed, and ggml chooses its
# code paths by #if on them. The dequantizers ggml compiles, and so every byte this writes, must
# not depend on the machine that ran it, and must follow plain C float semantics that a Zig port
# reproduces operation for operation.
cflags=( -O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -ffp-contract=off
	-ffunction-sections -fdata-sections
	-I"$ggml/src" -I"$ggml/include" -I"$build" )
# The pin, checked against the compiler before a byte is written: __SSE2__ is the SIMD macro of the
# x86-64 baseline, defined on every x86-64 target, and any wider macro that ggml branches on is
# refused. -mno-avx alone drops __AVX2__, __FMA__, __F16C__ and the whole __AVX512*__ family with
# __AVX__, and -mno-sse3 drops __SSE3__ and with it __SSSE3__, __SSE4A__, __SSE4_1__ and
# __SSE4_2__; the four AVX flags are named anyway because those are the macros of ggml's own
# branches. __AMX*__ is refused rather than dropped: these five flags do not remove it, and a
# target that defines it is not the baseline these bytes were made on.
wider='^#define __(SSE3|SSSE3|SSE4_1|SSE4_2|SSE4A|FMA|F16C|AVX|AVX2|AVX512[A-Z0-9_]*|AMX[A-Z_]*)__ 1$'
printf '\n' | zig c++ "${cflags[@]}" -E -dM - > "$build/macros.txt"
if grep -qE "$wider" "$build/macros.txt" || ! grep -q '^#define __SSE2__ 1$' "$build/macros.txt"; then
	printf 'run.sh: %s must define __SSE2__ and no wider SIMD macro. It defines:\n' "${cflags[*]}" >&2
	grep -E '^#define __[A-Z0-9_]*(SSE|AVX|FMA|AMX)[A-Z0-9_]*__ 1$' "$build/macros.txt" >&2 || true
	exit 1
fi
gen='compile the four ggml objects'
zig cc "${cflags[@]}" -c "$ggml/src/ggml.c" -o "$build/ggml.o"
zig cc "${cflags[@]}" -c "$ggml/src/ggml-quants.c" -o "$build/ggml-quants.o"
zig c++ "${cflags[@]}" -c "$ggml/src/gguf.cpp" -o "$build/gguf.o"
zig c++ "${cflags[@]}" -c "$ggml/src/ggml-threading.cpp" -o "$build/ggml-threading.o"
# ggml.c references backend functions that live in ggml-backend.cpp and are never called here;
# the section pair lets the linker drop them instead of failing on them.
gen='link dequant.c'
zig cc "${cflags[@]}" "$root/tests/golden/gen/dequant.c" "$build"/*.o \
	-o "$build/dequant" -lm -lc++ -Wl,--gc-sections

# Nine of the ten generators of tests/golden/gen/ run ggml's own op
# implementations through `ggml_graph_compute`, which lives in ggml-cpu/ggml-cpu.c, where
# `dequant.c` needs only the dequantizers of ggml-quants.c; `ple_rows.c` links the same objects for
# the GGUF metadata reads of `ops_common.h` and computes its rows with host integer arithmetic and
# no graph. `-D_GNU_SOURCE` for the
# thread-affinity calls of ggml-cpu.c, and
# `-DGGML_CPU_GENERIC` so the reference dot products of ggml-cpu/quants.c keep their plain names
# (`ggml-cpu/arch-fallback.h` renames the `_generic` ones). The flags of `cflags` are the same
# here: x86-64 always defines `__SSE2__`, and with no `__AVX512F__`, `__AVX2__` or `__FMA__` the
# first branch `ggml_vec_swiglu_f32` of `ggml-cpu/vec.cpp` can take is its `__SSE2__` one.
# `dequant.c` still links the objects above alone, so the bytes of quant/ cannot move when these
# appear.
cpu_cflags=( "${cflags[@]}" -I"$ggml/src/ggml-cpu" -D_GNU_SOURCE -DGGML_CPU_GENERIC )
gen='compile the ggml-cpu objects'
for source in ggml-cpu/ggml-cpu.c ggml-cpu/quants.c ggml-alloc.c; do
	zig cc "${cpu_cflags[@]}" -c "$ggml/src/$source" -o "$build/cpu/${source//[\/.]/_}.o"
done
for source in ggml-cpu/ggml-cpu.cpp ggml-cpu/repack.cpp ggml-cpu/iqp.cpp ggml-cpu/hbm.cpp \
	ggml-cpu/traits.cpp ggml-cpu/binary-ops.cpp ggml-cpu/unary-ops.cpp ggml-cpu/vec.cpp \
	ggml-cpu/ops.cpp ggml-cpu/amx/amx.cpp ggml-cpu/amx/mmq.cpp ggml-backend.cpp ggml-opt.cpp; do
	zig c++ "${cpu_cflags[@]}" -c "$ggml/src/$source" -o "$build/cpu/${source//[\/.]/_}.o"
done
# One generator per op of tests/golden/, ten programs. They share `ops_common.h` - the shards, the
# metadata, the rng, the ggml run and the README block - and each is one translation unit of it, so
# the flags and the objects above are the only thing that decides the bytes it writes. The ten are
# built with the same command; only the source name and the output name change.
# -UNDEBUG: the generators' assertions are checks on the values they write, so they have to be live
# when they run.
ops_gen=( rms_norm matvec swiglu mrope router conv1d gdn_step dense_attn hc_mix ple_rows )
gen='compile the ten generators'
for op in "${ops_gen[@]}"; do
	zig cc "${cpu_cflags[@]}" -UNDEBUG "$root/tests/golden/gen/$op.c" "$build"/*.o "$build/cpu"/*.o \
		-o "$build/$op" -lm -lc++ -Wl,--gc-sections
done
model_shards=( "$model_dir"/*-00001-of-00002.gguf "$model_dir"/*-00002-of-00002.gguf )

gen=dequant
{
	cat << 'README'
# Golden dequantization samples

One file per weight format of `src/gguf/tensor_type.zig`, holding the samples that
`tests/golden/framing_test.zig` checks its framing against and that the dequantizers of
`src/quant/` will be measured bit-exact against.

Generated by `tests/golden/gen/run.sh`, which compiles `tests/golden/gen/dequant.c` against
Strata's ggml (`third_party/llama.cpp/ggml`) and runs it on the model files. Every f32 value in
these files is what ggml made of the model's own bytes: ggml's
`ggml_get_type_traits(type)->to_float` (the `dequantize_row_*` of `ggml-quants.c`), or
`ggml_fp16_to_fp32` / `ggml_bf16_to_fp32` for the synthetic samples. F32 is the one format ggml
gives no `to_float` - an F32 to f32 conversion is a byte copy - so its sample's values are the
block bytes themselves. Re-running `run.sh` reproduces these bytes.

## Sample framing

Samples back to back, little-endian, no padding. One sample is `16 + byte_count + 4 ×
element_count` bytes:

| field | width | meaning |
| --- | --- | --- |
| `type_id` | `u32` | the ggml/GGUF tensor type id, the value a GGUF tensor info stores |
| `element_count` | `u32` | elements in this sample |
| `byte_count` | `u64` | raw block bytes that follow |
| block bytes | `byte_count` bytes | the model's own block bytes, copied unchanged |
| f32 values | `element_count` × 4 bytes | what ggml dequantized those bytes to |

`element_count` is 4096 for every model sample - a whole number of blocks of every format - or,
for the two synthetic samples, the number of boundary values written.

## Samples

README
	printf '| file | sample | tensor | element offset | ggml call |\n'
	printf '| --- | --- | --- | --- | --- |\n'
} > "$out/README.md"
"$build/dequant" "$out" "$model_dir"/*-00001-of-00002.gguf "$model_dir"/*-00002-of-00002.gguf \
	>> "$out/README.md"

printf '\nStrata commit: `%s`\n' "$(git -C "$strata" rev-parse HEAD)" >> "$out/README.md"

{
	cat << 'README'
# Golden op outputs

One file per reference op of milestone M2: `rms_norm.bin`, `matvec.bin`, `swiglu.bin`,
`mrope.bin`, `router.bin`, `conv1d.bin`, `gdn_step.bin`, `dense_attn.bin`, `hc_mix.bin` and
`ple_rows.bin`, the outputs that the ops of M2, which will live in
`src/ops/`, are measured against. Every f32 value in them is what ggml made: `ggml_rms_norm` and
`ggml_mul`, `ggml_mul_mat`, `ggml_swiglu_split`, `ggml_rope_multi`, and for the router
`ggml_soft_max`, `ggml_argsort_top_k`, `ggml_get_rows`, `ggml_sum_rows`, `ggml_clamp` and
`ggml_div`, for the conv `ggml_transpose`, `ggml_concat`, `ggml_ssm_conv`, `ggml_view_3d` and `ggml_cont`,
for the recurrent step `ggml_scale`, `ggml_permute`, `ggml_exp`, `ggml_sub` and `ggml_sum_rows`,
and for the dense attention `ggml_mul_mat`, `ggml_soft_max_ext`, `ggml_transpose`, `ggml_sigmoid`
and `ggml_mul`, and for the hyper-connections `ggml_rms_norm`, `ggml_mul`, `ggml_mul_mat`,
`ggml_scale`, `ggml_silu`, `ggml_sigmoid`, `ggml_reshape_2d`, `ggml_reshape_3d`, `ggml_view_2d`,
`ggml_cont`, `ggml_repeat_4d` and `ggml_add`, each built as a ggml graph and computed by
`ggml_graph_plan` and `ggml_graph_compute` on one
thread, which run ggml's own CPU implementations (`ggml_graph_compute` of `ggml-cpu/ggml-cpu.c`
reaching the op kernels of `ggml-cpu/ops.cpp`). Generated by `tests/golden/gen/run.sh`, which
compiles `tests/golden/gen/ops.c` against Strata's ggml (`third_party/llama.cpp/ggml`) and runs it
on the model files. Re-running `run.sh` reproduces these bytes.

Those bytes are what ggml's SSE2 paths made. `run.sh` compiles ggml with `-mno-avx -mno-avx2
-mno-avx512f -mno-fma -mno-sse3`, requires `__SSE2__` - the SIMD macro every x86-64 target
defines - and refuses to write anything when the compiler also defines a wider SIMD macro that
ggml branches on. So `ggml_vec_swiglu_f32` of `ggml-cpu/vec.cpp` takes its `__SSE2__` branch, and
all 640 words of `swiglu.bin` come from the `__m128` `ggml_v_expf` (ggml-cpu/vec.h:1278-1306) and
the `__m128` `ggml_v_silu` (:1309-1316) that calls it - the overload `vec.h` compiles when
`__SSE2__` is the widest SIMD macro it defines, and there `MADD128` and `NMADD128` expand to
`_mm_add_ps(_mm_mul_ps(x, y), z)` and `_mm_sub_ps(z, _mm_mul_ps(x, y))` (:1270-1271) rather than
to the fused pair of the `__FMA__` branch (:1267-1268). Define `__AVX2__` and `__FMA__` and the
`__m256` pair is compiled instead (:1215-1252 and :1255-1262): the same eight hex coefficients in
the same order, fused. Define `__AVX512F__` and `__AVX512DQ__` and the `__m512` pair is (:1172 and
:1200), and that one is another polynomial: `_mm512_scalef_ps` (:1190) where the `__m128` one
scales by `k`, `s1` and `s2`. `GGML_SIMD` of `ggml-cpu/simd-mappings.h` is defined only in its
x86-64 `__AVX512F__`, `__AVX__` and `__SSE3__` branches, none of which is defined here, so it is
off.

The values not made by ggml are the second output array of a matvec case - each of its rows is
dequantized with ggml's `ggml_get_type_traits(type)->to_float` and then dotted with the input
vector in `double`, which is what the case's `vec_dot_type` column and the Matvec accuracy table
below are about - and every row index of `ple_rows.bin`, which Strata computes on the host because
ggml has no int64 and no xor (`src/models/qwen4exp.cpp:1038-1040`), so its generator ports that
loop rather than building a graph.

## Case framing

Cases back to back, little-endian, no padding. One case is `20 + a_bytes + 4 × vector_elements +
vec_dot_bytes + 4 × output_values` bytes, where `a_bytes` is `ggml_row_size(type_id, vector_elements
× row_count)` and `vec_dot_bytes` is `ggml_row_size(vec_dot_type_id, vector_elements)`:

| field | width | meaning |
| --- | --- | --- |
| `type_id` | `u32` | the ggml/GGUF tensor type id of operand a, 0 (F32) for RMSNorm and SwiGLU |
| `vector_elements` | `u32` | elements of operand b, and of one row of operand a |
| `row_count` | `u32` | rows of operand a: 1 for RMSNorm and SwiGLU, 16 for a matvec case |
| `output_values` | `u32` | f32 values in the output section |
| `vec_dot_type_id` | `u32` | the `vec_dot_type` of `ggml_get_type_traits_cpu(type_id)`, the type ggml quantizes operand b to before it dots a row of operand a with it |
| operand a | `a_bytes` | the model's own bytes of the `vector_elements × row_count` elements from element 0 of the named tensor, framed as `row_count` rows of `vector_elements`; for RMSNorm the norm weight and for SwiGLU the gate vector, both f32 |
| operand b | `vector_elements` × 4 bytes | the vector RMSNorm normalizes, the input vector of a matvec case, the up vector of SwiGLU |
| vec_dot | `vec_dot_bytes` | operand b as `from_float` of that `vec_dot_type` writes it, the bytes ggml dots operand a with; an F32 case's `vec_dot_type` is F32, so its section is operand b again |
| output | `output_values` × 4 bytes | ggml's result; for a matvec case, ggml's `row_count` values followed by the `row_count` exact dot products |

The `ffn_down_*` weights of the model are 640 elements wide and `ple_conv1d` and `ssm_conv1d` are 4,
so a matvec case of one of them reads a flat range of elements rather than whole rows of the tensor:
every block of a quantized format is self-contained, and 2560 is a whole number of blocks of every
format the model uses, so the range still holds whole model blocks.

`vector_elements` is 2560, `qwen4exp.embedding_length`, for RMSNorm and for every matvec case, and
640, `qwen4exp.expert_feed_forward_length`, for the SwiGLU case. The model's tensors use 13 formats,
and `matvec.bin` holds one case for every one of them, each of 2560 input elements and 16 rows.

## Rope case framing

`mrope.bin` is written in a second framing, because the framing above declares the second operand
as one row of the first operand, and a rope case's second operand is the position tensor of the
model's rope call: `GGML_MROPE_SECTIONS` (`4`) values per token, a length no row of the first
operand has. Sixteen bytes of header, then three sections, each declared by its own element count:

| field | width | meaning |
| --- | --- | --- |
| `op_id` | `u32` | the kind of case; `0` is mRoPE, `1` is the MoE router, `2` is the causal conv1d, `3` is the DeltaNet recurrent step, `4` is the dense gated attention of one query token and `5` is the hyper-connection mix and combine of one token, the six kinds this framing holds |
| `element_count` | `u32` | elements of the operand the op reads first: dims per head x heads x tokens of a rope case, the logits of a router case, the window values of a conv case, the three operands and the starting state of a step case, the query, output gate, key and value tensors of a dense attention case, or the four streams, the norm gamma row and - for the mix case - the block output and the residual streams of a hyper-connection case |
| `aux_count` | `u32` | the values of the second operand: `int32_t` values a rope or router case holds - four positions per token, or the expert ids it kept - the f32 kernel rows of a conv case, taps x channels, the two gate arrays of a step case, the four counts and the mask row of one query token of a dense attention case, or the five shape values of a hyper-connection case |
| `output_count` | `u32` | elements ggml wrote; a rope case writes its operand's shape, a router case the `k` experts it kept, a conv case one value per channel, a step case its output and its state after the step, a dense attention case its gated head, one vector per query head, and a hyper-connection case its normed streams, the two projection results, their `silu`, the mixed vector and - for the mix case - the inject row and the combined streams |

`op_id` is read as a case kind rather than a ggml type: a rope or conv case's operand type is
always `f32` and its shape is a triple, not the pair the framing above declares.
`tests/golden/sample.zig` reads the file of this framing with `OpCases`.

## Cases

README
	printf '| file | op | operand a | element range | vector elements | rows | operand a type | ggml call |\n'
	printf '| --- | --- | --- | --- | --- | --- | --- | --- |\n'
} > "$out_ops/README.md"
# The generators run in the order the README reads: the three case-framing programs write the rows
# of its Cases table, the matvec program run a second time with `--accuracy` writes the metadata
# block and the Matvec accuracy table that its own formats are about, and the seven second- and third-
# framing programs write their own sections, `ple_rows` last. Each program writes its own .bin; the second matvec run
# recomputes its cases from the same streams to print its table and writes no .bin at all, so
# it cannot leave a partial matvec.bin behind the one the first matvec run wrote.
for op in rms_norm matvec swiglu; do
	gen=$op
	"$build/$op" "$out_ops" "${model_shards[@]}" >> "$out_ops/README.md"
done
gen='matvec --accuracy'
"$build/matvec" --accuracy "$out_ops" "${model_shards[@]}" >> "$out_ops/README.md"
for op in mrope router conv1d gdn_step dense_attn hc_mix ple_rows; do
	gen=$op
	"$build/$op" "$out_ops" "${model_shards[@]}" >> "$out_ops/README.md"
done

# The byte total of the whole set, summed from the files this run has just written, so that the
# sentence below is where the number is written down and no generator carries a copy of it. The
# count is the length of the list that built the programs above: the list owns both numbers.
bin_bytes=0
for op in "${ops_gen[@]}"; do
	bin_bytes=$((bin_bytes + $(wc -c < "$out_ops/$op.bin")))
done
printf '\nThe %d .bin files this run writes cost %d bytes in all.\n' "${#ops_gen[@]}" "$bin_bytes" \
	>> "$out_ops/README.md"

printf '\nStrata commit: `%s`\n' "$(git -C "$strata" rev-parse HEAD)" >> "$out_ops/README.md"

# The staged tree is complete: every generator exited 0 and both READMEs hold every row. Up to this
# point the run wrote only under $stage, so a run that stopped earlier never touched $dest.
gen='the copy into the destination'
mkdir -p "$dest/quant" "$dest/ops"
cp -R "$out/." "$dest/quant/"
cp -R "$out_ops/." "$dest/ops/"
printf 'run.sh: %s and %s written\n' "$dest/quant" "$dest/ops"
