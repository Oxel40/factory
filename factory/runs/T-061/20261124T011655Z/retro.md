# Retro T-061 — Fuzz the GGUF writer through the parser

## Outcome

Approved in one round with every gate green: `src/gguf/fuzz.zig` 411 → 1605 lines and it is the **only**
file the diff touches (`1202 −8`), `fuzz_tests` 5 → 6, `fuzz_edges` 640 → 848, `tests` 331 → 333, 6 of 6
planted mutants killed, no path violations or stalls. `plan_prediction` matched `plan_actual` on every key
except `loc` (17506 predicted, 17560 measured) and `tests` (332 / 333), both from the one test the
implementer added on its own. The whole cost of the run was the planner: **two attempts, 8434 s**, because
attempt 1 hit the 5400 s cap having never written `plan.md`.

## What went well

- The four appendices were pasted **byte-for-byte**: the evaluator diffed each plan fence against the file
  (Appendix D, 1132 lines, against finished lines 420–1551) and every diff came back empty. That is why the
  round was judgeable at all — the product is the plan.
- The task's acceptance check works: deleting the tensor-offset comparison (`src/gguf/fuzz.zig:1086`) makes
  `zig build fuzz` exit 1 with `offsets: never compared`, exactly as plan §6 step 9 predicted.
- The evaluator did its job on a diff the mutation pass cannot reach: five hand plants, three killed —
  including a product plant (`tensor_info.zig:101`, `offset % alignment` → `offset % 32`) that the new
  harness caught, which is the proof the task actually wanted.
- The implementer reported the plan's own errors instead of arbitrating them silently (three wrong
  `file:NNN` citations, a `catch unreachable` claim about a file with none, the corpus contradiction), and
  wrote the bound-pinning test the plan never anticipated to kill the six `limit` mutants. Its probe
  instrumentation was reverted: `git diff --name-only fd0d051d` is one file.

## What went wrong

- **Planner attempt 1 lost 89 minutes and left nothing.** Its session (243 entries, 1.7 MB) is one long
  scratch session: `$TMPDIR/block.zig` written and then patched with a python heredoc about twenty times,
  `zig build test`/`fuzz` runs interleaved, and its **last entry is a `compaction`** — the 5400 s cap landed
  mid-compaction with no `plan.md`, so there is no `plan-attempt-1.md` and `plan_prediction` came entirely
  from attempt 2, which resumed the same `$TMPDIR` tree and spent ~50 minutes *writing what already existed*.
  Root cause: the existing rule ("append each appendix the moment the command that measured it returns") has
  no trigger for a harness appendix, because that block is never measured once — it is a living file for the
  whole session. This is the third "produced no plan (status 2: timed out)" after T-040 and T-058.
- **Four false or decorative lines in the appendix, and all four are the plan's own**, since every fence
  diffed empty: a counter incremented *beside* its comparison instead of inside the same call
  (`counts.data_bytes += 1`, `:1102`), so the byte-for-byte data comparison could be deleted with 112/112
  tests passing and the `Counts` doc comment false; a comparison *helper* every check routes through and
  nothing pinning it (`expectEqual(expected, actual)` → `expectEqual(expected, expected)` in `compare_u64`
  neuters all 1132 lines); a pinned corpus entry whose comment claims an alignment entry the word never
  reaches (`.alignment = 256` is even, `draw_shape`'s declared arm needs an odd word); and a bound-check
  `assert` placed *above* the writes it validates (`:872` judged the previous entry's lengths). Root cause:
  for an all-test diff the mutation pass plants only on container-scope constants — 9 generated, 6 planted,
  all on bound limits — so nothing tests the harness's own machinery, and the only defence is how the plan
  constructs it.
- **Prose unmeasured where the code was measured.** Two §4.1 rows tagged `measured:` no command printed:
  `alignment_shift_max = log2_int(u64, gguf_file.alignment_max) = 5` with `alignment_max = 1048576` while
  `src/gguf/file.zig:60` says `4_096` (so 12, and the section's own sweep row drew 13 alignments), and
  `widest_type` "Q5_K 176 bytes/256 elements" where `tensor_type.zig:43` prices 210. §2 cited the fuzz step
  at `build.zig:156-176` (it is 27-40), the registration at `src/gguf.zig:44` (it is 21), and "`finish`'s two
  `catch unreachable` sites" in a file where `grep -c 'catch unreachable'` prints 0. And §7's corpus prose
  (`&.{"a", "", shape_corpus.bytes}`, "14 pinned entries") contradicts the fence the plan orders pasted
  verbatim (`&.{input}`, one entry). Nothing cost a round: the appendix derived every one of those values
  correctly in code, so the plan's prose is the only casualty — which is exactly the class no gate sees.

## Changes made

- `factory/agents/planner.md` (Guidance, wall-clock bullet): the checkpoint rule made applicable to a harness
  appendix — paste the block the moment it first compiles green and re-run the same paste command after every
  later patch, so the plan never lags the scratch file. Prevents: an 89-minute attempt 1 that left no plan.
- `factory/agents/planner.md` (Guidance, new bullet): a harness appendix is judged by what a plant can delete
  from it, and an all-test diff is planted on only at its container-scope constants. Four named shapes
  (counter beside the comparison; an unpinned comparison helper, with the `expectError` pin that fixes it; a
  corpus word that never reaches the arm its comment claims; an assert above the writes it validates) plus two
  consistency rules — prose that counts what the appendix does is grepped in the fence, and §Tests names the
  literal that pins each bound constant because `limit` mutants do land on them. Prevents: this round's four
  nits and the `tests` prediction miss.
- `factory/agents/planner.md` (Guidance, table-rows bullet): a row tagged `measured:` is a command output from
  this session, and any number derived from another file's constant comes from the `grep -n` that quoted that
  constant; a claim of *how many* sites a pattern has is `grep -c`. Prevents: `alignment_shift_max = 5`,
  `Q5_K 176/256`, and the two nonexistent `catch unreachable` sites.
- `factory/lessons.md` (Evaluator bullet): corrected the stale half — an all-test diff does not plant 0, it
  plants its container-scope constants (T-061: 6, all bound limits) — and added the two plants the pass
  cannot make: a deleted comparison call inside a test body, and a comparison helper neutered to
  `expectEqual(x, x)`. (Trimmed two redundant lines to stay at the 150-line cap.)
- `factory/agents/retro.md` (Guidance): "produced no plan (status 2)" has no `plan-attempt-1.md` to diff, so
  read the sessions for work-vs-writing and treat a final `compaction` as context exhaustion; and on an
  all-test round whose fences diff empty, every nit line is plan-authored.
- `fitness/manifest.json`: none. Every `<=` gate sits at 0, `assertion-density` (2.010 vs 2) and
  `line-length` (100/100) and `function-length` (56/70) are `fixed` style rules, and `fuzz_edges` is still
  too noisy to ratchet (below).

## Proposals

1. **Analyzer: a plant inside test bodies for a test-only diff.** Neuter the comparison call inside a helper
   `fn` (`expectEqual(a, b)` → `expectEqual(a, a)`) and delete a comparison call inside a `test` body. Both
   of T-061's surviving hand plants are exactly these, and the pass reported 6 of 6 killed without ever
   seeing either; with the "counter moves inside the same call" rule now in the plan contract, such a plant
   *is* killable, so it is not a guaranteed survivor. This extends T-066's proposal 2 (how `/// Test helper:`
   should decide the skip) rather than contradicting it.
2. **Metrics: record session `compaction`s, and separate them from plain timeouts.** Three of the last twelve
   planner attempts are "produced no plan (status 2: timed out)" (T-040, T-058, T-061) and `metrics.jsonl`
   cannot tell "never wrote the file" from "context exhausted at the cap", which are different fixes (a
   checkpoint rule vs a per-role context budget or a mid-run nudge to write the plan).
3. **Backlog: `src/gguf/fuzz.zig` is now the hotspot this task made.** 411 → 1605 lines, 5th in
   `factory/hotspots.sh` (2 tasks, 1621 lines changed), and it now holds two unrelated harnesses — the five
   byte-level fuzz tests and this 1132-line shape harness, the largest file in `src/gguf/`. If the next GGUF
   fuzz task would append a third, split the shape harness into `src/gguf/fuzz/shape.zig` reached from the
   `gguf_fuzz` module instead; the task's own scope rule ("only `src/gguf/`") allows it, but a new file needs
   the registration check, so it is a human call.
4. **`fuzz_edges` — unchanged from T-066 proposal 4.** This task moved it 640 → 848 (real, and the
   implementer pasted both `Coverage:` lines), but the same bytes still move ±20 with corpus-cache warmth, so
   nothing is ratcheted until the corpus and cache directory are pinned per run.
