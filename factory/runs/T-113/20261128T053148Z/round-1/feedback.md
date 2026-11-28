VERDICT: REVISE

1. `src/ops.zig:5-7` — the header's last clause is false in two ways, and contradicts the clause
   before it. It reads: "The area sits above `quant` and below `model`, the order
   `fitness/analyzer/src/layers.zig` lists, and the whole area is one flat namespace of ops:
   `src/model/` reaches every op through this file, and the `cli/` area is the only thing above
   it." Measured this session: `fitness/analyzer/src/layers.zig:27` is
   `{ "gguf", "quant", "ops", "model", "cli", "main" }`, so `model` and `main` sit above `ops` —
   and the same sentence has already put ops "below `model`". And no `src/model/` file reaches an
   op through this root: `grep -rln '@import("ops' src` returns only `src/main.zig` (its test
   block, `_ = @import("ops.zig")` at `src/main.zig:26`) and `src/ops.zig` itself, while the one
   product call site is a path import, `src/model/config.zig:25`
   `const ple_rows = @import("../ops/ple_rows.zig");` — one op, by path, not through the root.
   The base comment that was deleted here said it correctly ("the product reaches an op by path
   from the file that calls it"). Do not ship the fence's sentence: write the true relation, e.g.
   "the product reaches an op by path from the file that calls it (`src/model/config.zig` names
   `../ops/ple_rows.zig`); this root re-exports names for the test modules and registers the
   area's files", and drop "the `cli/` area is the only thing above it" (this root's own header
   must not contradict `layers.zig`).

## Nits (non-blocking)

- `src/model/weights_test.zig:813` — the comment reads "which `src/ops/ple_rows.zig:27` prices at
  64". That line citation was written against the base, where `ple_rows.zig:27` was the doc line
  of `pub const head_count_max: u32 = 64`; this comment-only change moved that declaration, and
  line 27 is now `ngram_size: u32, // qwen4exp.ple.ngram_size ...`, an unrelated field.
  `fitness/citations.sh` passes it (the line exists and is not blank), so the gate cannot see it.
  Re-point the citation to the declaration by name — "`head_count_max` of
  `src/ops/ple_rows.zig`", no line number — since a line number into a comment-heavy file is
  exactly what a comment sweep invalidates. Pre-existing citation, broken by this diff; the file
  is outside the plan's §3 list, so this is a follow-up, not a round-2 item.

## Notes

**Scope and the reverted violation.** `git diff --stat 3307e14 -- src tests bench build.zig
build.zig.zon` touches exactly the eight §3 files. The one violation in `violations.txt` is
`factory/runs/T-113/20261128T053148Z/orchestrator.md`, a run log: reverting it changes no product,
test or build input, and the copied tree below passes without it.

**Acceptance, re-measured here (not read from the report).** Base `3307e141dde4`. Per file,
`path:N` citations and comment-only lines (comment-stripped text via
`sed -E 's#[[:space:]]*//.*##' <f> | grep .`, diffed against the base):

```
file                    base_cites after_cites base_clines after_clines code_diff
src/ops.zig                 0          0          20         8          0
src/ops/rms_norm.zig        8          0          34        20          0
src/ops/swiglu.zig         11          0          37        22          0
src/ops/ple_gate.zig       16          0          80        34          0
src/ops/router.zig         22          0          93        42          0
src/ops/matvec.zig          1          0         102        46          0
src/ops/rope.zig           26          0         114        51          0
src/ops/ple_rows.zig        9          0         171        77          0
TOTAL comment-only base=651 after=300 floor=325 (plan target 302)
```

Code bytes are identical for all eight, so every assert, fixture, literal and needle survived;
that also settles the implementer's claim that no assertion or fixture was touched. Pub
declarations keep their doc comments in every file (only `src/ops.zig`'s 31 one-line re-exports
have none, as at the base). No `test` body lost an assertion.

**Deviations audited against `plan.md`.** All grepped: plan.md:151 (§7.3 maxima), :372
("`hidden_size` of gen/ops.c"), :603 ("`expert_groups` is 1"), :613 ("`tests/golden/gen/ops.c`
writes into the golden's generator"), and the §3 table rows :42-:44, which cite "Appendix F" for
`matvec.zig`, "Appendix G" for `rope.zig` and "Appendix H" for `ple_rows.zig` while
`grep -n '^## Appendix'` yields only A-F and F is `src/ops/rope.zig`. So Deviations 1-3 describe a
real plan defect, not a phantom step: matvec and ple_rows had no fence, and the implementer wrote
them. Deviations 4-5 were checked at the source: `tests/golden/ops/README.md:169-170` does record
no `ggml_scale` step and `expert_group_count: 0`, so the fence's "`expert_groups` is 1" is false
and the tree's replacement is true; `router_sum_minimum` is `tests/golden/gen/router.c:39`
(6.103515625e-5 = 2^-14) and no `tests/golden/gen/ops.c` exists; `exact_dots` is
`tests/golden/gen/ops_common.h:523`. Deviation 6's rope sentence was deleted, not rewritten — the
model's `11, 11, 10, 0` and the key `qwen4exp.rope.dimension_sections` are confirmed at
`tests/golden/ops/README.md:134`.

**Comment truth, checked at the reference.** `LLAMA_MAX_PLE_NGRAM 8` and `LLAMA_MAX_PLE_HEADS 64`
at `third_party/llama.cpp/src/llama-hparams.h:13-14`, with `ple_layer_multipliers` /
`ple_head_offsets` / `ple_head_vocab_sizes` declared at those widths (:320, :322-323) and
`ple_n_heads // (ngram_size - 1) * heads_per_ngram` at :312 — all as `ple_rows.zig` now says. The
PLE gate formulas match `build_ple` in `src/models/qwen4exp.cpp` (`ggml_clamp(ggml_abs(s), 1e-6f,
INFINITY)`, `ggml_sqrt`, `ggml_sgn`, `ggml_sigmoid`, scale by `1/sqrt(n_embd)` on the node
before). `ggml_vec_swiglu_f32` is `ggml-cpu/vec.cpp:417` and `ggml_silu_f32` is
`ggml-cpu/vec.h:1046` (`x/(1.0f + expf(-x))`), matching the swiglu header and the code's
`gate / (1.0 + @exp(-gate)) * up`. The router's "each group of four exponentials reaches as an
f32 sum" is the SSE2 branch of `ggml_vec_soft_max_f32` (`ggml-cpu/vec.cpp:531`, `i + 3 < n; i +=
4`, `sum += (ggml_float)_mm_cvtss_f32(val)`) ✓. `op_sgn` is in `ggml-cpu/unary-ops.cpp`,
`ggml_vec_sgn_f32` / `ggml_vec_mul_f32` / `ggml_vec_sum_f32` in `ggml-cpu/vec.h`, `cmp_argsort`
and `ggml_compute_forward_soft_max_f32` in `ggml-cpu/ops.cpp` ✓. The two mRoPE cases cited for
`mrope.bin` are the two README rows at :147-148. The numbers in the hand-written test comments
were re-derived by hand and hold: ulp of 1e8 in f32 is 8 (so the f32 total of ten values ends at
0.0, f64 at 8.0 = 0x4100_0000); `[0x3f80_0001, -1.0]` against `{1e7, 1e7}` gives 10000001 − 10000000
= 1.0 in f32 and 1.1920928955 = 0x3F98_9680 in f64; a Q8_0 block is 34 bytes with sum 0..31 = 496,
scaled 1.0 (0x3c00) and 2.0 (0x4000). The rms_norm doc's "919 of the 2 560 values" was reproduced
by this session's plant below (919 differing elements).

**Mutants.** `round-1/fitness.json` reports `mutants_planted 27`, `27 of 27 killed`, `0 survived`,
4 invalid — but a comment-only diff gives the operators almost nothing to plant, so those 27 are
code lines adjacent to changed comments, not coverage of the task. Hand plants, one per bash call,
in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with fresh
`ZIG_LOCAL_CACHE_DIR` (control first: `29/29 steps succeeded; 683/683 tests passed`, exit 0):

1. `src/ops/rms_norm.zig` `(value * scale) * weight_value` → `(value * weight_value) * scale`:
   `rms_norm_test.test.the RMSNorm op reproduces the output of its golden case bit for bit`
   failed, `expected 0, found 919` — 682/683.
2. `src/ops/matvec.zig` `@as(f64, row_value) * @as(f64, x_value)` → `@as(f64, row_value *
   x_value)`: 3 test failures + 1 crash (`ops.matvec.test.the dot is summed in f64 and its
   products are taken in f64`), 679/683.
3. `src/ops/ple_rows.zig` `mixed % vocab + offset` → `(mixed + offset) % vocab`: 11 crashes
   including `ple_rows_test.test.every row equals the row the Zig port of Strata's loop computes`,
   672/683.
4. `src/ops/ple_rows.zig` `predecessors[predecessors.len - slot]` → `predecessors[slot - 1]`: 6
   crashes, 677/683.

4 planted, 4 killed; these are the order/state plants the operator set cannot reach. No
`tests/equivalent_mutants.jsonl` entry was added, and none was needed.

**Metric-gaming sweep.** No new test, no split function, no assert restating a guard: the code is
byte-identical, so `assert_density 2.092`, `tests 538` and `fuzz_tests 6` are unchanged by
construction rather than by construction of a workaround. `line_citations` fell 251 → 155 and
`citations_bad` is 0 for these files. `symbols_bad` stays at 2, both outside the eight files
(`src/cli/inspect.zig:134`, `src/model/testing.zig:248`) — correctly untouched.

**One borderline wording, not held against the round.** `src/ops/ple_rows.zig:6` "The window's
older slots come from the caller, not the attention cache" is true of the op but, sitting right
after the `llm_graph_input_ple::set_input` port citation, invites the opposite of the base fact
(the reference does take them from the KV cells, `mctx->get_prev_tokens`,
`third_party/llama.cpp/src/models/qwen4exp.cpp:1096`). True-but-easily-misread; if item 1 is
being edited anyway, restoring "which is not this area's to reach" costs one line.
