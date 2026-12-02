# T-134 round 3 — implementer

## Summary

Round 2's Zig side and golden data stand; this round fixed the prose the seed-layout change left
false and shipped the one plan-named pin that was missing.

1. `tests/golden/gen/ops_common.h` now names the three operand-b streams as macros and the README's
   seed paragraph prints them, so the sentence cannot drift from the case tables:

```
143:#define first_framing_case_count 7u
146:#define first_framing_row_count (1u + matvec_format_count + 1u)
153:#define rms_norm_vector_stream first_framing_case_count             /* 7u */
154:#define matvec_vector_stream   (first_framing_case_count + 1u)      /* 8u */
155:#define swiglu_vector_stream   (2u * first_framing_case_count - 1u) /* 13u */
```

   Regenerated `tests/golden/ops/README.md` (`bash tests/golden/gen/run.sh`, exit 0; no `.bin` file
   changed — `git status --short tests/golden/` lists only the sources and the README). The
   paragraph now reads, as printed:

```
Every operand the case table above writes is drawn from a splitmix64 stream
seeded from `rng_seed`. Operand a comes from `rng_seed + case_index`, the
`case_index` of its row of that table, and only the SwiGLU row draws operand a:
every other row's operand a is the model's own bytes. Operand b comes from the
`vector_stream` of its row: `7` for the RMSNorm row, `8` for each of the 13
matvec rows - all of them dotted with the same input vector - and `13` for the
SwiGLU row. Each value is
```

2. `tests/golden/ops_test.zig` pins all 13 accuracy rows plus two needles for that seed sentence
   (`grep -c "matvec.bin | " tests/golden/ops_test.zig` → `13`), and `tests/golden/matvec_test.zig`
   pins the shared-vector layout the sentence claims. `zig build test` exit 0; the two test modules
   run their own binaries: `All 29 tests passed.` (ops_test) and `All 19 tests passed.` (matvec_test).

## Files changed

`git diff --numstat HEAD` (round 3 only; the task base is `fa75bed`):

```
16	15	tests/golden/gen/matvec.c
32	18	tests/golden/gen/ops_common.h
3	3	tests/golden/gen/rms_norm.c
3	3	tests/golden/gen/swiglu.c
23	0	tests/golden/matvec_test.zig
11	8	tests/golden/ops/README.md
20	7	tests/golden/ops_test.zig
```

No `src/`, `bench/`, `build.zig` or `build.zig.zon` line changed. `tests/golden/ops/*.bin`,
`tests/golden/compare.zig` and `tests/golden/ops_table.zig` are byte-for-byte what round 2 left:
the regeneration reproduced them, which the `golden-regen` gate checks on its own.

## Deviations from the plan

1. **The seed layout is not the one plan §2/§3 dictate** (this is feedback item 6, recorded here as
   the round requires). Plan §2 lines 30-32:

```
- `first_framing_case_count` (the seed layout: operand a from `rng_seed + case_index`, operand b
  from `rng_seed + case_index + first_framing_case_count`, the second framing at
  `2 * first_framing_case_count + k`) rises with the case count, so all ten `.bin` files and the
  stream numbers the README prints change.
```

   and §3 line 42-43 dictates `matvec_format_count 5 -> 13`, `first_framing_case_count` defined from
   it (`1 + 13 + 1 = 15`). What ships instead: `first_framing_case_count` stays `7u`
   (`ops_common.h:143`) and is only the stream base of the second framing; a new
   `first_framing_row_count` (`ops_common.h:146`, `1u + matvec_format_count + 1u` = 15) counts the
   rows of the first framing's table, which is what `case_index` is bounded by
   (`ops_common.h:651`); and each `case_spec` row carries a `vector_stream` naming the stream its
   operand b is drawn from, with all 13 matvec rows sharing `matvec_vector_stream` = 8. The reason
   is in the comment at `ops_common.h:136-142`: raising the 7 moves every second-framing stream
   (`rope_stream_base`, `router_stream`, `conv_stream_base` are `2u * first_framing_case_count + k`)
   and re-generates the seven files that read them, and 13 distinct streams would make the matvec
   rows dotted with 13 different vectors instead of one. Evidence that the seven files did not move
   — `git diff fa75bed -- tests/golden/ops_table.zig` changes three rows and the sum, not seven:

```
-        .{ .file = "rms_norm.bin", .op_id = null, .file_bytes = 30_736 },
-        .{ .file = "matvec.bin", .op_id = null, .file_bytes = 229_840 },
-        .{ .file = "swiglu.bin", .op_id = null, .file_bytes = 7_696 },
+        .{ .file = "rms_norm.bin", .op_id = null, .file_bytes = 40_980 },
+        .{ .file = "matvec.bin", .op_id = null, .file_bytes = 742_844 },
+        .{ .file = "swiglu.bin", .op_id = null, .file_bytes = 10_260 },
...
-    try expectEqual(@as(u64, 2_839_684), total_bytes);
+    try expectEqual(@as(u64, 3_365_496), total_bytes);
```

   (the `mrope.bin`, `router.bin`, `conv1d.bin`, `gdn_step.bin`, `dense_attn.bin`, `hc_mix.bin` and
   `ple_rows.bin` rows of that diff are untouched; the total moved by 525_812, which is the sum of
   those three rows' growth.) Plan §9 is `## Out of scope` (`grep -n "^## " plan.md` → line 174), so
   the "all ten `.bin` files change" claim cited by the round-2 feedback is §2's, at lines 31-32.
2. The seed paragraph prints its stream numbers with `%u` from those macros and its case count with
   `%u` from `matvec_format_count`, rather than the literals the feedback's item 1 spells out
   (`rng_seed + 7`, `+ 8`, `+ 13`). Same printed bytes; it is what keeps the sentence and the 15
   table rows from drifting apart. Verified: regenerating after the change printed a README
   byte-identical to the one the literals produced (`diff` against the saved copy: no output).
3. Plan §7 dictates test names the tree does not use ("the case framing prices the quantized input
   vector …", "matvec per-format bounds"); their content is pinned at `ops_test.zig:113-124` and
   `matvec_test.zig:31-45`, as round 2's evaluation recorded. Unchanged this round.

## Feedback addressed

1. **The false seed sentence (`ops_common.h`, `README.md:119-121`).** Rewrote the heredoc of
   `print_model_metadata` to the shipped layout and regenerated. The old text ("`rng_seed +
   case_index + case_count` for operand b") appears nowhere in `tests/golden/ops/README.md` now:
   `grep -n "case_count\` for operand b" tests/golden/ops/README.md` prints nothing. The three
   stream numbers come from the macros the case tables use
   (`matvec.c:30-42` holds `matvec_vector_stream` in all 13 rows; `rms_norm.c:23` and `swiglu.c:23`
   hold their own). The paragraph's subject is also narrowed from the base's "this file" to "the
   case table above", which is the 15 first-framing rows of README section `## Cases`; the sentence
   was never true of the seven second-framing files, which draw at `2u * first_framing_case_count + k`.
2. **10 unpinned accuracy rows.** `tests/golden/ops_test.zig` now holds 13 needles, copied from
   `matvec.c:70-72`'s `printf` and matched against the regenerated README:
   `| matvec.bin | q4_K | \`16\` | \`2560\` | q8_K | \`0.0426469\` |` …
   `| matvec.bin | f32 | \`16\` | \`2560\` | f32 | \`3.85626e-06\` |`. They equal, in the same order,
   the 13 `relative_max` literals of `matvec_test.zig:32-44`, so each figure has a pin in both
   places. Hand plants (copy of the committed README, restored from a `$TMPDIR` copy):
   - deleting the `q6_K`, `iq4_xs`, `q5_K` and `f16` rows → `zig build test` exit 1, failing at
     `tests/golden/ops_test.zig` in `test.the README names the tensors, the metadata and the ggml
     build the run recorded`;
   - planting the wrong column in the generator's `printf` (`spec->vector_elements` →
     `spec->row_count`, regenerated) → `TEST_EXIT=1`, same test; the README printed ``16`` where the
     needles want ``2560``.
3. **Five mislabeled fixture comments** (`ops_test.zig:471-475`): relabeled to their own tensor's
   format in `matvec.c`'s row order — `blk.0.ffn_down_shexp.weight` iq4_nl,
   `blk.0.ffn_gate_exps.weight` iq3_xxs, `blk.1.ffn_gate_exps.weight` iq2_s,
   `blk.1.ffn_down_exps.weight` q2_0, `blk.4.ffn_up_shexp.weight` q5_K.
4. **`case_index`'s comment named the wrong constant**: it now reads "the first framing's table of
   `first_framing_row_count` rows", the constant that actually bounds it
   (`assert(cases[slot].case_index < first_framing_row_count)` at `ops_common.h:651`). The sibling
   comments that said "the five cases" say "the 13 matvec cases"; `run_first_framing`'s doc names
   both `case_index` and `vector_stream`, and `rms_norm.c` / `swiglu.c` state which operand each row
   draws. `mrope.c`'s stale `0..13` digit was already replaced in round 2.
5. **Nothing pinned the shared vector.** New `/// Test helper vector_section(file, case)` prices an
   operand-b section from the pinned `compare.zig` table (not from the walk), and
   `the quantized input vector is not the vector itself, except where ggml keeps it` now pins:
   13 of the 13 matvec operand-b sections byte-equal to case 0's
   (`expectEqual(@as(u32, 13), cases_of_one_vector)`), the RMSNorm vector's equal width, and that
   both the RMSNorm and SwiGLU vectors differ from it. Hand plant — row 3 of `matvec.c` moved to
   `matvec_vector_stream + 1u`, regenerated: `zig build test` exit 1, two failures,
   `matvec_test.zig:173` (the op-vs-golden comparison) and `matvec_test.zig:453` (the 13-equal pin).
   Restored `matvec.c`, regenerated, README byte-identical to the saved copy, tests green.
6. Recorded above under Deviations 1.

## Fitness

```
$ timeout 840 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness4"
### Fitness: all gates pass
FITNESS_EXIT=0
```

50 rows, all `pass`; the rows this round moved: `test_ok 1`, `test_releasesafe_ok 1`, `fmt_ok 1`,
`assert_density 2.008771929824561 >= 2`, `tests 675 no_decrease (previous 672)`,
`usize_count 0 no_increase`, `comment_ratio 0.302 <= 0.307`, `line_length_max 100 <= 100`,
`golden_regen_ok 1`, `citations_bad 0`, `symbols_bad 0`, `line_citations 100 no_increase`,
`unreferenced_files 0`, `inspect_real_ok 1`, `forward_ok 1`, `forward_layers 36`.

The first gate run failed `explicit-int-sizes` (`usize_count 1`, my helper's `index: usize`); the
helper takes a `compare.Case` now and the gate is `0 no_increase`.

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . \
      "$TMPDIR/mutation" fa75bed04b27d4c9f4f3242ebcfa5a3087b6a2f1
### Mutation: 25 of 25 mutants killed (lines changed since `fa75bed04b27`)

6 did not compile and count for nothing; 134 s.

No mutant survived.
```

No claim was added to `tests/equivalent_mutants.jsonl` (still 35 lines).
`zig fmt --check src tests build.zig` → exit 0; `zig build` → exit 0; `zig build test` → exit 0.
The `failed command:` lines and the `expected this output` block a green `zig build test` prints
come from `src/model/testing.zig`'s `probe_aborts` children, as round 2's Notes record.
The shipping modes are untouched: the diff holds no `src/` line, and the gates' own
`tests-releasesafe` step builds and runs every test binary in ReleaseSafe.

## Concerns

- The mutation pass plants nothing inside a `test` body, a `/// Test helper` body or a string
  literal, so neither the 13 accuracy needles, the two seed-sentence needles, nor the shared-vector
  pins are inside its reach — hence the four hand plants above, each with its command and exit code.
- The accuracy needles and the `matvec_test.zig:32-44` bound table hold the same 13 figures in two
  owners; a regenerated golden moves both, and a generator that prints a different figure in one
  row fails both. If a future round wants one owner, the test table can read the README, which no
  test does today.
- Two needles quote the README across its line wraps
  (`"`7` for the RMSNorm row, `8` for each of the 13"` and
  `"matvec rows - all of them dotted with the same input vector - and `13` for the"`), so they pin
  the paragraph's exact wrapping as well as its words; re-wrapping the heredoc means re-taking them
  from the printed bytes.
- The regenerated paragraph carries one short line ("SwiGLU row. Each value is") from the heredoc's
  hand-wrapping. Cosmetic; no needle touches it.
- `first_framing_case_count` = 7 is still smaller than the 15 rows of the first framing, and the
  first framing's streams therefore overlap the matvec rows' `case_index` values 7…13 with the
  second framing's base range only through `2u * first_framing_case_count`. `run_first_framing`'s
  own bounds (`case_index < first_framing_row_count`, `vector_stream` inside the checked range) keep
  the tables legal; the layout is argued in the comment at `ops_common.h:136-142` rather than
  computed from the case count.
