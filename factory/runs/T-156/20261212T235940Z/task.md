## T-156: Find and fix where block 1 leaves the tolerance
status: in-progress

Milestone M3. T-103 measured layer 0 at `rel_l2` 8e-8 and every PLE stage of block 1 at rounding
size, but layer 1 at 1.19e-3 and layer 2 at 3.3e-3, over the M3 tolerance of `1e-3`
(`fitness/holistic/m3/README.md`). Block 0 runs the same code and matches, so the cause is
something only block 1 exercises. One lead, not a finding: block 1 reads weight formats block 0
does not (`attn_qkv` Q5_K, `attn_gate` Q6_K, `ffn_down_exps` Q2_0, `ffn_gate_exps` and
`ffn_up_exps` IQ2_S, `ffn_gate_shexp` IQ4_XS, `ffn_up_shexp` Q4_K; the README lists block 0's).

The reference now holds every named node of blocks 0 and 1 in `nodes/`, in the order llama.cpp's
graph computed them (the README lists them: the hyper-connection mixes, every delta-net stage, the
combine, the router, the routed and shared experts, `ffn_out`).

1. Make `app forward --check` compare each node of `nodes/` that the walk computes with its file,
   one line per node and in `--json`, in the capture's order, each file checked against
   `nodes/SHA256SUMS` (a list of its own: the top one stays flat). A node the walk has no buffer for
   prints `missing`; the plan says which and why.
2. Find the first node of block 1 that is over `rel_l2 <= 1e-3` while the nodes it reads are within
   it, and fix the code that computes it. This task may change any merged code under `src/` the
   cause is in (`ops`, `quant`, `model`), with a unit test or golden case that fails before the
   fix and passes after.
3. If the cause is a weight format's matvec or dot product, say in the plan which of the formats
   the model uses the goldens cover at the model's row lengths, and add a case for any that the
   cause shows to be uncovered.

### Acceptance
- **`app forward --check` reports layers 0, 1 and 2 within the tolerance**, every PLE stage within
  it, and the routes of blocks 0, 1 and 2 `match`. Paste the node lines of block 1 before the fix
  and after it, and the whole output after.
- The plan names the cause in one sentence, and the test that pins it.
- A reference the reader refuses prints the file and the error before the exit status 1: today a
  digest list with a path in it, or one over 32 KiB, exits 1 with no output at all (2026-12-12).
- If every node of block 1 is within the tolerance and layer 1 still is not, or the first node
  over it computes what ggml computes on its inputs, answer `NEEDS_GUIDANCE` with the node table.

