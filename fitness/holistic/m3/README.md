# M3 reference: one forward pass of the real model, layer by layer

What `app forward --check` (T-099) compares the product with. The humans capture it with
`fitness/holistic/m3/capture.sh`; agents read it and never write it.

## Where it is

`/home/erik/.local/share/factory/reference/m3/`. It is outside the repository and must never be
copied into it. Check it with `cd <dir> && sha256sum -c SHA256SUMS`. The `SHA256SUMS` file
itself has sha256 `cdc82f6054d7276d1b6db5efc6ded2ad0babd2341b4ccddf25bbdd061425a291`.

## What computed it

llama.cpp's CPU graph for `qwen4exp` (`src/models/qwen4exp.cpp`). It was built from Strata's
checkout `third_party/llama.cpp` at the commit in `source-commit.txt`, by
`fitness/holistic/m3/dump/` (`m3-dump`), with ggml pinned the way `tests/golden/gen/run.sh`
pins it:
- the x86-64 baseline: no AVX, no FMA, no F16C;
- `-ffp-contract=off`;
- no llamafile sgemm and no repacked layouts.

and with attention as the product ports it: **flash attention off and an F32 KV cache**, the
non-flash graph `tests/golden/gen/dense_attn.c` records. The first capture (2026-11-26) took
llama.cpp's defaults, flash attention and an F16 cache. It equals this one through layer 2 and
then drifts, from the first attention layer: `rel_l2` 8.8e-4 after layer 3, 1.6e-2 after layer 47
and 3.8e-2 on the logits, with 16 routes ordered or chosen differently. No port of the non-flash
graph could have met the M3 tolerance against it. It was recaptured on 2026-12-03 and is kept,
unused, at `reference/m3.flash-f16-2026-11-26/`.

So it is ggml's plain `vec_dot` arithmetic, the same arithmetic the M2 op goldens come from. It
is not Strata's GPU engine: that engine cannot write layer dumps for this model's native pack.

Input: one token, `760` ("The"), at position 0, with nothing cached (`tokens.txt`). M3 is one
token. A causal model's position 0 does not depend on later tokens, so this is also position 0 of
any prompt that starts with "The".

## Files

Raw little-endian values, no header. `index.tsv` lists every file with its ggml type and its shape
`ne0 ne1 ne2 ne3`, `ne0` varying fastest.

| file | type | shape | what it is |
|---|---|---|---|
| `hc_init.bin` | f32 | 2560 x 4 | the wide residual before layer 0: 4 copies of the embedding row of token 760 (`qwen4exp.cpp:389-392`) |
| `l_last-N.bin`, N = 0..47 | f32 | 2560 x 4 | the wide residual after layer N (`cb(res_hc, "l_last", il)`, `qwen4exp.cpp:442`): stream s is values `s*2560 .. s*2560+2559` |
| `ffn_moe_topk-N.bin` | i32 | 10 | the experts layer N's router chose, in the router's order |
| `ffn_moe_weights-N.bin` | f32 | 1 x 10 | their router weights before normalization |
| `ffn_moe_weights_norm-N.bin` | f32 | 1 x 10 | the same weights normalized, as they scale the experts' outputs |
| `ffn_moe_weights_sum-N.bin`, `ffn_moe_weights_sum_clamped-N.bin` | f32 | 1 | the normalizer, before and after its clamp |
| `result_output.bin` | f32 | 248320 | the logits |

The PLE injection at block 1 (`qwen4exp.ple.layers`), every stage of `build_inp_ple` and
`build_ple` in `qwen4exp.cpp`, added on 2026-12-04 for T-103. The files above did not change.
llama.cpp names four of them (`cb`); `m3-dump` names the others after the weight they read.

| file | type | shape | what it is |
|---|---|---|---|
| `ple_embd.bin` | f32 | 2560 | the 16 gathered rows of `per_layer_token_embd`, 160 values each, head-major |
| `ple_key-1.bin` | f32 | 10240 | `ple_key` times `ple_embd`: one key of 2560 per stream |
| `ple_value-1.bin` | f32 | 2560 | `ple_value` times `ple_embd`: one value for every stream |
| `ple_key_normed-1.bin` | f32 | 2560 x 4 | the key after the grouped RMSNorm (`ple_norm_key`), per stream |
| `ple_query_normed-1.bin` | f32 | 2560 x 4 | the wide residual after the grouped RMSNorm (`ple_norm_query`) |
| `ple_gate-1.bin` | f32 | 1 x 4 | the gate of each stream: the sigmoid of the signed root of the scaled key-query dot |
| `ple_gated_value-1.bin` | f32 | 2560 x 4 | the value broadcast to the four streams, times each stream's gate |
| `ple_conv_in-1.bin` | f32 | 2560 x 4 | the gated value after the grouped RMSNorm (`ple_norm_conv`), what the conv reads |
| `ple_conv_out-1.bin` | f32 | 2560 x 4 | the conv's output after its SiLU (position 0: a zero history) |
| `ple_out-1.bin` | f32 | 2560 x 4 | the wide residual after the injection, `l_last-0 + (gated + conv_out)` bit for bit, the input of block 1's first hyper-connection mix |

Sanity, as captured: the four streams of `hc_init` are equal, every logit is finite, and the top 5
tokens are `Ġ`, `Ġpassage`, `Ġfollowing`, `Ġtext`, `Ġauthor` (logits 12.629, 12.375, 11.987,
11.568, 11.116). Every file equals position 0 of the M4 reference (`fitness/holistic/m4/`), which
another tool computed in another run.

## Tolerance

Fixed by the humans on 2026-12-01 from T-102's measurements (`factory/questions/T-102.md`).

The product and this reference do **not** share the matvec arithmetic yet. `src/ops/matvec.zig`
dequantizes each weight row and dots it with `x` exactly, in f64. ggml's `vec_dot` first quantizes
`x` to the format's `vec_dot_type` (Q8_K or Q8_0, or BF16/F16 for those formats) and dots in
integers. `tests/golden/ops/README.md` measured that gap at 2.7 % to 9.4 % per row for four
formats. T-102 measured `rel_l2 1.02e-2` and `max_abs 1.35e-3` at layer 0, with experts 130
and 309 swapped in the router's order. T-134 to T-138 port ggml's arithmetic.

Until T-138 is done:

- A layer checkpoint passes at `rel_l2 <= 2e-2` and `max_abs <= 5e-3`, for layer 0 only. Later
  layers are reported, not judged: the walk is chained, so the gap compounds.
- A route passes when its ten ids are the same set as `ffn_moe_topk-N.bin`'s (`reordered`).

From T-138 on, the product computes what this reference computes, so the gap closes:

- Every layer checkpoint passes at `rel_l2 <= 1e-3`, and every route must `match` in order.
- A task that cannot reach this asks the humans, with the numbers it measured. It does not
  propose a looser bound itself.

The logits' tolerance (T-105) is set when T-105 is planned.
