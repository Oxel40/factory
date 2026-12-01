# M3 reference: one forward pass of the real model, layer by layer

What `app forward --check` (T-099) compares the product with. The humans capture it with
`fitness/holistic/m3/capture.sh`; agents read it and never write it.

## Where it is

`/home/erik/.local/share/factory/reference/m3/`. It is outside the repository and must never be
copied into it. Check it with `cd <dir> && sha256sum -c SHA256SUMS`. The `SHA256SUMS` file
itself has sha256 `f12bb0293b53130938614d0e4503689dac0890731ff6ff7dc6481582857b0073`.

## What computed it

llama.cpp's CPU graph for `qwen4exp` (`src/models/qwen4exp.cpp`). It was built from Strata's
checkout `third_party/llama.cpp` at the commit in `source-commit.txt`, by
`fitness/holistic/m3/dump/` (`m3-dump`), with ggml pinned the way `tests/golden/gen/run.sh`
pins it:
- the x86-64 baseline: no AVX, no FMA, no F16C;
- `-ffp-contract=off`;
- no llamafile sgemm and no repacked layouts.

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

Sanity, as captured: the four streams of `hc_init` are equal, every logit is finite, and the top 5
tokens are `Ġ`, `Ġpassage`, `Ġfollowing`, `Ġtext`, `Ġauthor` (logits 12.568, 12.392, 11.921,
11.464, 11.188).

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
