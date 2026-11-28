# T-113, round 2 evaluation

VERDICT: APPROVE

## What was checked, and what it showed

**Round-1 feedback addressed.**

1. The blocking item — the `src/ops.zig` header claiming `model/` and `cli/` reach ops only
   through this file, and that this file "is how the product reaches an op" — is gone. The header
   now reads "Only names are re-exported: the product reaches an op by path from the file that
   calls it. The test block at the end registers every file of the area." I confirmed the
   relation independently: `src/model/config.zig` imports `../ops/ple_rows.zig` and
   `src/model/weights_test.zig` imports `../ops/ple_gate.zig` by path, and
   `fitness/analyzer/src/layers.zig:89` lists the layers as
   `{ "gguf", "quant", "ops", "model", "cli", "main" }`.
   The implementer's push-back is also right: the quoted clause ("`ops/` sits in a flat namespace
   … `cli/` is the only thing above it") is in no revision of the header — `git show 3307e14:src/ops.zig`
   and `git show 6fb12f2:src/ops.zig` both lack it, and neither is in `plan.md` or
   `round-1/evaluation.md`. The header is now true.
2. The Notes item — `src/ops/ple_rows.zig`'s header saying the n-gram window comes "from the
   sequence" — now reads "The window's older slots come from the caller: the reference reads them
   from its attention cache, which is not this area's to reach." Checked against the reference:
   `llm_graph_input_ple::set_input` in `src/models/qwen4exp.cpp` calls
   `mctx->get_prev_tokens(*ubatch, n_prev, prev)` under the comment "predecessors come from the KV
   cells (ext.tok)". True, and `ple_rows.zig` imports only `std` and `assert`, so the cache is in
   fact out of the area's reach.

**Acceptance, re-measured by my own greps, not the report's.** Citation lines per listed file
(`grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`) go 0, 8, 11, 16, 22, 1, 26, 9 at the base to **0 in
all eight**; comment-only lines (`grep -cE '^[[:space:]]*//'`) go 20, 34, 37, 80, 93, 102, 114, 171
to **8, 20, 22, 34, 42, 46, 51, 78** — every file at or under §7.3's maximum (rope is 51 against a
promised 52) and the eight-file total 651 → **301**, under the 325 floor (46.1 % cut). The diff
touches only the eight listed files.

**No code changed.** For each of the eight files I stripped comments and compared against the base
the same way: `sed 's://.*::'` then `grep -vE '^[[:space:]]*$'`, then diff. All eight diffs are
empty. That is the load-bearing evidence this round, and it pins asserts, test names, test bodies
and byte literals along with the statements — the `sed` only clears text after `//`, so a changed
`try expectEqual(@as(u32, 919), …)` would still show. In a writable copy of `src tests build.zig
build.zig.zon` (fresh `ZIG_LOCAL/GLOBAL_CACHE_DIR`), `zig build test` passes **683/683**.

**Mutants.** The tool planted 0 of 1 attempts (the one candidate was an operand inside an
`assert(` line, rejected as untestable), so `no-surviving-mutants` and `minimum-mutants` carried no
information this round — as the implementer says. I hand-planted what the operators cannot reach,
in the copy, one plant per command: flipping `rms_norm.zig`'s multiply order to
`(value * weight_value) * scale` fails the whole golden suite ("expected 0, found 919"), which is
what earns that file's bit-exactness comment its keep. For a comment-only diff the sed-diff above,
not a mutant, is the proof.

**Comment truth, checked against the references and by running the code.**
`rms_norm.zig`: the f32 accumulator over the golden row prints `2559905000`, mean `999962.9`, and
element bits `3f80009c` (= 1.0000186) when I replay the row's accumulation in Zig in index order —
the comment's three numbers, transcribed from a real print. The zero-row epsilon claim (`1/0 = inf`,
then NaN) and the 919-diff figure hold (919 = 2560 − 1541, and my order flip reproduced exactly
919 failures). `ple_gate.zig`: `sigmoid(4) = 0x3F7B6541`, `sigmoid(9) = 0x3F7FF7EA`,
`sigmoid(±1e-3) = 0x3F001062 / 0x3EFFDF3C`, `sigmoid(sqrt(1e-8)) = 0x3F0001A4` — all four claims in
the test comments, reproduced. `router.zig`: `GGML_OP_REG_SOFT_MAX` exists
(`include/ggml/ggml.h:349`), and the interleaved argsort and the
`soft_max → sum → max(sum, router_sum_minimum) → normalize` order are `build_moe_ffn` of
`src/llama-graph.cpp` as cited. `rope.zig`: `assert(sections[0] > 0 || sections[1] > 0 ||
sections[2] > 0)` and `GGML_ASSERT(sect_dims <= ne0)` are in `ggml_rope_multi` of
`ggml-cpu/ops.cpp`, so the two refusal comments are right, and the 384 kept dimensions in the
192-past-the-rotation test match `n_rot = 64` of two 256-wide heads. `matvec.zig`: Q8_0 is 34 bytes
so `(r + 1) * 496` for 0..31 is right, and the doc's error list matches the code's returns
line for line. `ple_rows.zig`: the quoted "because ggml has no int64 and no xor" is verbatim
`src/models/qwen4exp.cpp:1040`. `fitness/citations.sh` reports `citations 463 bad 0 unresolved 0`
and `fitness/symbols.sh` lists only two bad names, both outside the listed files
(`src/cli/inspect.zig:134`, `src/model/testing.zig:248`), so "fix every name in these files" is
vacuously met.

**Deviations, audited against `plan.md` by grep.** All six citations in `round-2/implementer.md`
exist as quoted: `plan.md:42-44` do cite Appendices F, G and H for `matvec.zig`, `rope.zig` and
`ple_rows.zig` while the plan has only A–F and `plan.md:878` is Appendix F = `src/ops/rope.zig`
(so `matvec.zig` and `ple_rows.zig` had no dictated text — a plan defect, not an implementer one);
`plan.md:372` does say "`hidden_size` of gen/ops.c" (there is no `gen/ops.c`; `hidden_size` is
`tests/golden/gen/ops_common.h:72`); `plan.md:603` does say "`expert_groups` is 1" while
`tests/golden/ops/README.md:276` records `expert_group_count: 0`; `plan.md:613` does name
`tests/golden/gen/ops.c`. Each replacement in the tree is the true one, and the Appendix A deviation
is the round-1 fix. `tests/equivalent_mutants.jsonl` is unchanged (10 lines, no new claim), and the
`no-history-refs` grep (`mutant|the plan|the evaluator|renamed|T-[0-9]`) is clean across the eight
files.

## Nits (non-blocking)

- `src/ops/swiglu.zig:22-23` — the new doc clause "and finite operands give no NaN and no infinity"
  is false as written: with `gate = 1e38`, `up = 1e38` (both finite) the product is `+inf`
  (measured: `silu=1e38`, `product=inf`). The base sentence was hedged ("no input of any case
  produces a NaN or an infinity while the operands are finite"); re-hedge it to the fixtures
  ("no case below yields a NaN or an infinity") or delete the clause.
- `src/ops/ple_gate.zig:59-60` — "both past the 1.0 a saturating gate stops at" is false:
  `sigmoid(4) = 0x3F7B6541` (0.982) and `sigmoid(9) = 0x3F7FF7EA` (0.99988) are both *below* 1.0,
  and a sigmoid never passes it. Say "both nearer 1.0 than the pair the test asserts", or drop the
  clause; the two hex values are fine.
- `src/model/weights_test.zig:813` — the only line citation in the tree that points into the swept
  files, and this diff made it stale: it reads "which `src/ops/ple_rows.zig:27` prices at 64", but
  line 27 is now `pub const Parameters = struct {` (`head_count_max` sits at :35). Re-point it to
  "`head_count_max` of `src/ops/ple_rows.zig`". It is outside the task's file list, and the task's
  sweep grep is confined to the listed files, so it needs its own change rather than this round's.

## Notes

- The `no-increase` gates `comments` (2445), `line_length_max` (100), `assert_density` (2.151) and
  `test_blocks` (538) were already red at the base at exactly the values they hold now; nothing this
  round moved them, and no listed file gained a comment line.
- `line_citations` fell 251 → 155 (−96) whole-tree. My own occurrence count over the eight files at
  the base is 95 (`git show 3307e14:$f | grep -oE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' | wc -l`), and
  §3's per-file numbers (8, 11, 16, 22, 1, 26, 9) are lines-with-a-citation, not occurrences; the
  analyzer counts neither exactly. The acceptance claim that matters — 0 citation lines in the eight
  listed files — I measured directly.
- The `rms_norm.zig:65` figure "2 559 905 000" is Zig's own shortest-round-trip print of the f32
  accumulator whose exact value is 2 559 905 024; a reader recomputing in decimal will not land on
  it. Do not "correct" the number — it is a transcription of a measurement, and re-running Zig
  prints `2559905000`.
- Two loose wordings inherited from the base, both true in consequence and not worth a cycle:
  `src/ops.zig:4-6` says Zig "resolves a relative `@import` inside the directory of the importing
  module's root file", where what it does is resolve relative to the importing *file* and reject a
  target outside the module's root directory (reproduced in `$TMPDIR`: a module rooted in `t/`
  fails both `@import("../sub.zig")` and `@import("sub.zig")`, while `src/model/config.zig`'s
  `../ops/ple_rows.zig` works because the module root is `src/`); and `src/ops/rope.zig:53` puts
  the "ggml refuses four sections" comment *below* the assert it explains, above the unrelated
  `ext_factor` assert (line 52 is 90 columns, so no trailing form fits).
- Plan defects for the retro, not the code: `plan.md:42-44` name Appendices F, G and H for three
  files, and the plan has only A–F, with F covering `rope.zig` — so `matvec.zig` (46 ≤ 46) and
  `ple_rows.zig` (78 ≤ 78) shipped dictated-free prose that then met §7.3 by luck rather than by
  fence, and §3's "52" for `rope.zig` came out as 51. A plan that promises a fence per file should
  have one per file.
