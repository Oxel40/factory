# M4 reference: a prompt and its greedy continuation, position by position

What `app forward --check` over a prompt (T-147) and `app generate` (T-154) compare the product
with. The humans capture it with `fitness/holistic/m4/capture.sh`; agents read it and never write
it.

## Where it is

`/home/erik/.local/share/factory/reference/m4/`. It is outside the repository and must never be
copied into it. Check it with `cd <dir> && sha256sum -c SHA256SUMS`. The `SHA256SUMS` file
itself has sha256 `4ac19d26ac92f0d62902afec7843629d82f10093d60469d6a37b30210624cc67`.

## What computed it

llama.cpp's CPU graph for `qwen4exp`, built by `fitness/holistic/m4/dump/` (`m4-dump`) from Strata's
checkout `third_party/llama.cpp` at the commit in `source-commit.txt`, with ggml pinned as for M3
(`fitness/holistic/m3/README.md`): the x86-64 baseline, `-ffp-contract=off`, no llamafile sgemm, no
repacked layouts. Its source is the one M3's README names: an extract of Strata's commit
`c77572806996` at `/home/erik/.local/share/factory/reference/strata-llama/`. Two context settings
differ from llama.cpp's defaults, as in M3's capture, so that the reference computes what the
product ports:

- **Flash attention is off.** Attention is the non-flash graph that
  `tests/golden/gen/dense_attn.c` records and `ops.attention` follows: `ggml_soft_max_ext` over f32
  scores, then the values.
- **The KV cache is F32.** k and v are kept as computed, not rounded to F16.

**One token per `llama_decode` call.** Every position is its own decode, so the DeltaNet takes its
recurrent step (as the product does) and not the chunked form a batched prompt would take. The PLE
predecessors and conv history, the DeltaNet state and the KV cache carry from one call to the next
inside llama.cpp, exactly as a session (T-146) carries them.

**Greedy.** After the prompt, the argmax of the last position's logits is the next token (the
lowest id on a tie, as llama.cpp's greedy sampler), decoded at the next position, until
`continuation.txt` holds `N_GENERATE` tokens or an end-of-generation token. The last token of the
continuation is not decoded: it is the argmax of the last position.

## The capture

| | |
|---|---|
| prompt (`prompt.txt`, no trailing newline) | `The capital of France is` |
| prompt tokens (`tokens.txt`, the first `prompt_tokens.txt` of them) | `760 6511 314 9338 369` |
| continuation (`continuation.txt`) | `11751 13 561 6511 314 9564` |
| positions (`pos-0` .. `pos-9`) | 10: 5 prompt, then 5 of the 6 generated tokens |

No BOS (`tokenizer.ggml.add_bos_token` is false), special tokens parsed.

## Files

`tokens.txt` holds the token decoded at each position, one per line as M3's. `continuation.txt`
holds the generated ids the same way, `prompt_tokens.txt` how many positions are the prompt, and
`prompt.txt` the prompt text.

`pos-P/` holds, for position `P`, the files `fitness/holistic/m3/README.md` lists for position 0,
in the same raw formats and with its own `index.tsv`: `hc_init.bin`, `l_last-N.bin` for N = 0..47,
the `ffn_moe_*` routes, the `ple_*` stages of block 1 (the n-gram rows and the conv history of the
earlier positions show there first), and `result_output.bin` (the 248,320 logits of that
position). Each
position's tensors hold that one token only.

As text, the prompt and continuation read `The capital of France is` ` Paris. The capital of
Germany`. `pos-0` equals the M3 reference file for file, bit for bit: two tools in two runs, so
the capture is deterministic and the batch size changes no arithmetic.

## Tolerance

Fixed by the humans on 2026-12-03, before any task measured it. The product computes what this
reference computes from T-138 on (ggml's quantized dot products), so the M3 bound carries over to
every position:

- Every layer checkpoint of every position passes at `rel_l2 <= 1e-3`, and every route must
  `match` in order.
- The top-1 token of every position's logits equals the reference's argmax. From position
  `prompt_tokens - 1` on, that is the continuation, so `app generate` reproduces it.
- State carries error forward from position to position. A task that cannot reach this bound asks
  the humans with the numbers it measured, per position. It does not propose a looser bound itself.
