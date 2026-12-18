# M3 reference: one forward pass of the real model, layer by layer

What `app forward --check` (T-099) compares the product with. The humans capture it with
`fitness/holistic/m3/capture.sh`; agents read it and never write it.

## Where it is

`/home/erik/.local/share/factory/reference/m3/`. It is outside the repository and must never be
copied into it. Check it with `cd <dir> && sha256sum -c SHA256SUMS`. The `SHA256SUMS` file
itself has sha256 `cdc82f6054d7276d1b6db5efc6ded2ad0babd2341b4ccddf25bbdd061425a291`. It lists the
top directory only, flat, as `src/model/reference.zig` reads it; `nodes/` has its own
`SHA256SUMS`, with sha256 `d920c178969aa546a121a418374f25df408a3f6e730f4462006b6ae9aa4ba9af`.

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

The llama.cpp source it was built from is no longer in Strata's tree (its layout move of
2026-11-17). Strata's commit `c77572806996` (`source-commit.txt`) holds it as
`third_party/strata-llama`, whose `qwen4exp.cpp` has the lines this README cites; a read-only
extract is at `/home/erik/.local/share/factory/reference/strata-llama/`, and `AGENTS.md` points
agents there.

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

Every node of blocks 0 and 1, added on 2026-12-12 to find where block 1 leaves the tolerance
(T-103 measured layer 0 at `rel_l2` 8e-8, every PLE stage of block 1 at rounding size, and layer 1
at 1.19e-3). `nodes/` holds each f32 tensor of the graph whose llama.cpp name (`cb(...)` in
`qwen4exp.cpp` and the files it calls) ends in `-0` or `-1`, as `SEQ-NAME.bin`, SEQ the order the
graph computed it, so the same name appears once per use (`hc_norm-1` is the attention side's mix
at SEQ 0055 and the FFN side's at 0081). `nodes/index.tsv` gives each one's type and shape, and `nodes/SHA256SUMS` their digests. In
order, per block: the hyper-connection mix (`hc_norm`, `hc_gate`, `hc_mixed`), the delta-net
(`linear_attn_qkv_mixed`, the conv, `q_conv`, `k_conv`, `alpha`, `a_softplus`, `gate`,
`beta_sigmoid`, the state, `attn_output`, `norm`, `z`, `final_output`, `linear_attn_out`), the
combine (`hc_inject`, `hc_combine`), the FFN side's mix, the router (`ffn_moe_logits`,
`ffn_moe_probs`, the weights), the routed experts (`ffn_moe_gate`, `ffn_moe_up`, `ffn_moe_swiglu`,
`ffn_moe_down`, `ffn_moe_weighted`, `ffn_moe_out`), the shared expert (`ffn_gate`, `ffn_up`,
`ffn_swiglu`, `ffn_shexp`, `shared_expert_gate_sigmoid`, `ffn_shexp_gated`), `ffn_out`, and
`l_last`. Block 1 uses weight formats block 0 does not: `attn_qkv` Q5_K (block 0: Q6_K),
`attn_gate` Q6_K (Q4_K), `ffn_down_exps` Q2_0 (IQ4_NL), `ffn_gate_exps` and `ffn_up_exps` IQ2_S
(IQ3_XXS), `ffn_gate_shexp` IQ4_XS (Q4_K), `ffn_up_shexp` Q4_K (IQ4_XS). The files above did not
change: all 300 are bit for bit the same.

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

The logits' tolerance is not set yet. The humans set it from a measurement once every layer runs
(T-139) and block 1's error is understood (T-168), since every logit carries the error of all 48
layers before it. Until then a task reports the logits' `max_abs`, `rel_l2` and `kl`, and judges
only the top-1 token. At T-105's merge, with 36 of 48 layers in the walk: top-1 220 equal to the
reference's, `max_abs` 7.699, `rel_l2` 0.646, `kl` 0.992.
