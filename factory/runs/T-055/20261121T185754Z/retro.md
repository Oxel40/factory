# Retro T-055 — Kill or claim every surviving mutant in `src/quant/dequantize.zig`

## Outcome

Approved in one round, every gate green, `## Nits` empty. The plan measured the task's own named-file
mutation run on a scratch tree (33 generated, 26 planted, 2 survivors), killed the one survivor with two
literal-byte pins inside an existing test, and claimed the other in `tests/equivalent_mutants.jsonl` with a
reason the evaluator re-derived and re-measured; the diff is 10 lines in two files, no product line.

## What went well

- The plan's §2 settled the two boundary questions before anyone wrote code: why T-038's hand-judged
  `@divExact` equivalence gets **no** claim line (the analyzer has no operator for a builtin call, shown by
  `--mutants` output: 33 mutants, none on line 111, `grep -c divExact` 0), and why the fixture-constant
  survivor is a missing test rather than an equivalent. Both calls were confirmed by the evaluator.
- The claim's texts were copied out of the run's own JSON, so the matcher read it (`equivalent: 1`) instead
  of the claim sitting inert in a reviewed file — the failure mode §2 of the plan named.
- The evaluator did not accept `fitness.json`'s `mutants_planted 0`: it re-ran the named-file run and added
  four hand plants, one of which (`@memset(target[attn_bytes..norm_offset - 1], …)`, a `/// Test helper` body
  the tool never mutates) proved the second pin is not redundant with the first. That is what an APPROVE of a
  vacuous-gate round should look like.
- The implementer ran the named single-file run three times in the foreground with its own `timeout`
  (~100 s each) and no backgrounded or whole-tree pass: the T-049/T-050 stall shape never appeared.

## What went wrong

- The round's `no-surviving-mutants` gate passed vacuously (`only test blocks … changed`, 0 planted). Not a
  role's fault — the task's acceptance is a *named-file* run and the round's run is *diff-shaped*, and both
  the plan (§8) and the report said so. But nothing in the factory checks that a newly appended claim line
  matches a mutant some run actually planted: had the claim text been one character off, this round would
  still have been all-green. It only caught anything because this task's text names the run and the
  implementer and evaluator both ran it.
- §7.2's rationale for the `gap_last` pin argued from an unreachable input ("a fixture whose padding were 19
  or 21 bytes"): `padding_bytes`, `norm_offset` and `padding_fill` are pinned by `comptime` asserts at
  `:428-430`, so that change does not compile. The pin is load-bearing for a different reason — a wrong
  `@memset` range at `:461`. A §Tests justification that names an inexpressible input is the same defect as
  a vacuous assert, one section over; the evaluator's plant caught it, so no round was lost, but the plan
  prose was wrong.
- §8 predicted `fuzz_edges: 615`, measured on the scratch tree, and the value then came out 618, 642 and 614.
  The number is Zig's random-fuzzer edge count, so no amount of measuring makes it predictable; the cost was
  one Deviations paragraph and one evaluator paragraph about noise. (Predicting a *random* metric is a plan
  rule problem, not an implementer deviation.)
- Appendix C.1's prose "the 7 invalid are the `limit` ones … and one more" miscounts by one (6 of the 7 are
  the fixture-byte-map `limit` mutants). Plan prose about a set, off by one, already lesson'd; it described
  an old run and shipped nothing.

## Changes made

- `factory/agents/planner.md` (Guidance, `fitness-prediction` bullet): leave `fuzz_edges` out of the block —
  it is a random-fuzzer count that moves between runs of one tree (615 → 618, 642, 614 here); §8 may say it
  tracks. Prevents: a false "Deviation" and an evaluator paragraph on a metric no one can predict.
- `factory/agents/planner.md` (Guidance, new bullet): a §Tests rationale for a new pin must name an edit that
  still compiles — a constant a `comptime` block pins cannot move, so the reachable edit is the *write* that
  produces the byte. Prevents: T-055 §7.2's unreachable-padding argument, i.e. a plan defending a good pin
  with an input the tree cannot express.
- `factory/lessons.md`: unchanged (at its 150-line cap; the two shapes above belong to the planner prompt, and
  the vacuous-gate and hypothetical-input lessons already exist there).
- `fitness/manifest.json`: unchanged. Nothing in this run argues for a ratchet — the only soft metrics that
  moved are `fuzz_edges` (random) and `loc` (+9).

## Proposals

1. **Validate a new claim line against a real run.** When the diff adds a line to
   `tests/equivalent_mutants.jsonl`, `fitness/run.sh` should pass each claimed `file` to `fitness/mutate.sh`
   as a named file (its existing "mutated whole" mode, ~100 s per file), so a claim whose `original`/`mutated`
   texts match no planted mutant is reported as inert instead of passing a round that planted nothing. T-055's
   round ran zero mutants; the claim's liveness rests entirely on the two roles choosing to re-run the
   named-file command. Analyzer feature — no role can add it.
2. **Pay down the un-swept mutation debt area by area.** `no-surviving-mutants` only sees the lines a task
   changes, which is why T-055 existed at all. Propose backlog tasks that run the named-file sweep per area —
   `fitness/mutate.sh . "$TMPDIR/m" HEAD src/gguf/model_files.zig src/gguf/file.zig …`, then `src/cli/`,
   `src/model/` — never all at once (a whole-tree pass is the 900 s stall). Roughly 100 s per file, so two or
   three files per task, each survivor killed or claimed the way T-055 did.
3. **Backlog refactor: take the GGUF fixture out of `src/quant/dequantize.zig`.** It is the top hotspot
   (`factory/hotspots.sh report . 20`: 11 tasks, 1053 lines changed, 841 lines now) and is coupled to
   `src/main.zig` and `tests/golden/dequantize_test.zig` in 8 tasks each. About 300 of its lines are a test
   fixture living inside a product file: the byte-map constants at `:400-430`, `write_fixture_data`,
   `build_fixture_file`, `parse_fixture`, `Fixture`. Moving them to `src/quant/testing.zig` — the pattern
   `src/gguf/testing.zig` already uses, registered by `_ = @import("quant/testing.zig")` in `src/quant.zig` —
   would keep fixture work out of product code (T-055's scope had to say "only the test blocks of
   `dequantize.zig`"), and would take the 7 `invalid` fixture-constant `limit` mutants out of every future
   mutation run of that file.
4. **A builtin-call operator for the analyzer?** T-038 judged `@divExact(out_elements, row_elements)` → `/`
   equivalent and T-055 confirmed no operator reaches it (33 mutants for the whole file, none on line 111).
   Either add one to `fitness/analyzer/src/mutants.zig` (`@divExact` → `@divFloor`, `@divTrunc`) or accept
   that such equivalences stay in reports, where nothing audits them. Human decision: it changes what the
   mutation gates measure.
