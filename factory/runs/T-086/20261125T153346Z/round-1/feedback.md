VERDICT: APPROVE

## What I checked

**Plan conformance.** All twelve §7 test names exist verbatim in `tests/golden/hc_mix_test.zig`
(385, 426, 444, 456, 470, 492, 507, 526, 559, 572, 600, 629), plus the §7 items 13–15 in
`tests/golden/ops_test.zig` (`@embedFile`, `assert(hc_mix_bin.len == 445_528)`, the `2_837_244`
sum, the `"hc_mix.bin"` needle, `assert(attn_section < hc_section)`), the `build.zig` module
registration, `hc_mix` in `run.sh`'s `ops_gen`, and the `gdn_step.c` total. Nothing outside the
plan's file list is in the diff (`git diff --stat` over src, tests, build.zig, build.zig.zon: 9
files). No `src/` line changed, as planned.

**Deviations audited against `plan.md`.** I grepped all nine. Deviations 1 (`:446-448`), 2
(`dense_attn.c:87`/`ops_common.h:131` → 24 < `hc_stream_base` 30), 3 (2 560 = one stream,
`qwen4exp.cpp:281`), 4 (23 `dsv4_hc` hits; `ops.cpp:11248`, `ggml-cpu.c:2106`), 5
(`vec.cpp:390-393` `ggml_v_silu`, `unary-ops.cpp:31-33` reached from `:265-267`), 6 (gates run
−13.44…23.04, so the old "inside the range a sigmoid returns" was false; and the weight really is
`2*sigmoid(inject/4)` — `qwen4exp.cpp:332-333` — which `derive_combine` at `hc_mix_test.zig:361`
computes and the test comment at `:583` names) came out **true**. Deviation 8's first two bullets
came out true. **Deviation 8's third bullet is false**, and the sentence it justifies is wrong in
the tree — see nit 1. Deviation 9 is honest and is nit 2.

**Acceptance.** `bash tests/golden/gen/run.sh` in a copy of `tests/` under `$TMPDIR` (24 s, ggml
objects warm) regenerated every file, and `diff -rq` against the worktree's `tests/` was clean;
`sha256 tests/golden/ops/hc_mix.bin` = `9b80d3e4…ba24`, as the report claims; `du -bc *.bin` =
2 837 244, matching the nine-file total in README:340 and README:567 and in `ops_test.zig:199`.
The README cites every step with its `qwen4exp.cpp` line and states the summation order in
full (`((gated[0*2560 + e] + gated[1*2560 + e]) + gated[2*2560 + e]) + gated[3*2560 + e]` times
`1/4` at the end), and I checked that claim against `qwen4exp.cpp:302-311` and the combine's
`residual + block*w` at `:341-346`.

**Mutants (this session, in `$TMPDIR/plant` with a private `ZIG_LOCAL_CACHE_DIR`; baseline 19/19,
exit 0).** The tool's pass is not vacuous: 11 of 11 compiled mutants killed, 4 rejected by the
build. The tool cannot reach test bodies or `/// Test helper` bodies, so I planted by hand:
reversed stream order in `derive_mixed` (KILLED, 17408 → 18432 ulps), `.little`→`.big` in `at`
(KILLED), `mean = sum / dim` instead of `/ width` (KILLED), one inject value for all four streams
in `derive_combine` (KILLED), gamma row read without its stream offset (KILLED), deleted
`total += hc_mix_bin.len` in `ops_test.zig:199` (KILLED, 2 391 716 ≠ 2 837 244), `op_id_hc_mix`
5→6 (KILLED), swapped `.aux`/`.output` offsets in `section_of` (KILLED), swapped their lengths
(KILLED), `cases[case_index]`→`cases[0]` in `input_at` (KILLED), `within_ulp_bound` neutered
(invalid, unused parameter). **Two survived**: `>`→`>=` at `hc_mix_test.zig:264`, and deleting the
`report.differing_elements += 1` at `:263` — both green 19/19. Those two fields are never read
outside their own tautological assert (nit 3). Twelve hand plants: 10 killed, 2 survived, 1
invalid.

## Nits (non-blocking)

- `tests/golden/sample.zig:293` — the doc comment of `op_id_hc_mix` says "Its input section holds
  the four streams, the gamma row and the block output, and for the mix case the residual streams",
  which puts the block output in **both** cases. Case 1's input section is 20 480 elements, streams
  plus gamma only: `hc_mix_test.zig:161` asserts `assert(head_input_elements == block_at); // case
  1 has no block row and no residual row`, and the generated README says "Those two rows are what
  case 1 lacks: its section ends after the gamma row" (README:532-533) and the framing table says
  "the four streams, the norm gamma row and - for the mix case - the block output and the residual
  streams" (README:71). Deviation 8's third bullet ("case 1's input holds the block output too, its
  2 560 values end the section at `block_at`") is the false belief behind it — `block_at` is where
  case 0's block row *starts*. Write: "Its input section holds the four streams and the gamma row
  and, for the mix case, the block output and the four residual streams the combine adds to".
- `tests/golden/hc_mix_test.zig:609` — `assert(finite <= item.last_byte - item.first_byte); // one
  value per four bytes` can never fire: `finite` accumulates to at most `(file_bytes - 32) / 4 =
  111 374` while the smaller of the two case spans is 176 676 bytes (README:566), so a factor of
  four sits between the two sides whatever the bytes are, and the fact it names is carried by the
  same test's `expectEqual((file_bytes - 32) / 4, finite)` at `:613`. Do not just delete it
  (`assert_density` sits at 2.0276 over a 2.0 gate): count per case inside the loop and assert the
  equality the comment states, e.g. `assert(values * 4 == item.last_byte - item.first_byte - 16)`
  with `values` the case's three sections, which fails if `section_of` ever reads across a case
  boundary.
- `tests/golden/hc_mix_test.zig:243,245,263,266` — `Report.differing_elements` and
  `Report.worst_index` are written and never read: the increment deleted and `>` weakened to `>=`
  at `:264` both leave the suite green (measured above, 19/19). `gdn_step_test.zig:429` pins the
  same quantity with `expectEqual(measured_index[case_index], report.worst_index)`; either pin the
  worst index of each comparison in this file the same way (a measured literal per section) or
  drop both fields and the `assert(report.worst_index < made.len);` at `:268`, which restates the
  loop bound (`index < made.len`) and cannot fire.
- `tests/golden/ops/README.md:18` and `:99` — the committed README says run.sh "compiles
  `tests/golden/gen/ops.c`" and that the seed is "the `rng_seed` constant of
  `tests/golden/gen/ops.c`". No `ops.c` exists in `tests/golden/gen/` (the generators are
  `rms_norm.c … hc_mix.c` plus `dequant.c`, and `rng_seed` is `ops_common.h:81`). Pre-existing at
  the base, but this change re-wrapped the paragraph holding `:18`, so fix it where it is owned:
  the two heredoc sentences in `tests/golden/gen/run.sh` (before the `ops_gen` loop, and the
  `Seed:` line), then regenerate. Nothing needles those sentences, so no test needs to change.

## Notes

- The `explicit-int-sizes` row (189 `usize` against 135 before) is a non-gating `warn`; the new
  test file follows `gdn_step_test.zig`'s `usize`-everywhere style for section offsets, and no
  `src/` line changed, so I read it as the sibling pattern rather than a regression to fix.
- Fitness's Mutation footer is informative this round ("11 of 11 killed", "4 did not compile"), and
  no entry was added to `tests/equivalent_mutants.jsonl`, so there were no equivalence claims to
  judge.
- `hc_mix_test.zig:437` cites `sample.zig:355` for the id refusal; the guard itself is `:356` and
  `:355` is the comment above it stating the order. Off by one line, true in substance — not worth
  a cycle.
- The fixture-shape asserts at `hc_mix_test.zig:152-174` (`assert(head_input_elements == block_at)`,
  `assert(mix_input_elements != head_input_elements)`, the three cross-case checksum differences)
  are the pattern the lessons ask for: they pin the fixture, not the code. `expect(mix.inject)` /
  `expect(!head.inject)` at `:462-463` are what make the combine tests skipping case 1 safe rather
  than silently vacuous.
