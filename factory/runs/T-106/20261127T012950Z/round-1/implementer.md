# T-106 round 1 — implementer

## Summary

Everything the plan leaves to this round is in: §7 items 1-12 as twelve tree tests with the two
test helpers they need, §7 item 13's probe run under `$TMPDIR`, and the three plan-dictated claims
that measurement refutes corrected in place. I did not rewrite Appendix A's product code except for
one line it got wrong (its `build_fixture` entry count, Deviation 2) and three sentences of its
prose (Deviations 1 and 3).

§6 step 1-6 ran in order; `zig build test` was re-run after each step and ended at exit 0.

§7 item 13, the probe (`$TMPDIR/probe/probe.zig`, `layer_kind` over `0..48` of a `Config` carrying
the two numbers `app inspect` prints for shard 1 — `block_count = 48`,
`full_attention_interval = 4`):

```
$ "$TMPDIR/zig-out/bin/app" inspect …-00001-of-00002.gguf | grep -E 'block_count|full_attention'
block_count = 48
full_attention_interval = 4

$ cd "$TMPDIR/probe" && zig run probe.zig
 3 7 11 15 19 23 27 31 35 39 43 47
attention 12
delta_net 36
```

That is the expected answer: attention at `3 7 11 15 19 23 27 31 35 39 43 47` (12) and
`delta_net 36`. The probe files (`probe.zig`, `meta.py`, `cmp.py`, tree copies) live under
`$TMPDIR`; nothing diagnostic is in the worktree.

Twelve tests were added, which is what the `tests` metric shows (465 → 477).

Mutation pass with the task base, run before the final polish and again after it
(`MUTATION_BUDGET_S=600 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation3"
35a6885f815cf99ec3501e9f1552036729447469`):

```
### Mutation: 39 of 40 mutants killed (lines changed since `35a6885f815c`)

2 did not compile and count for nothing; 62 s.

No mutant survived.
```

One mutant survived the first pass and is a true equivalence, claimed in
`tests/equivalent_mutants.jsonl` (line 13): `limit` on
`const fixture_buffer_bytes: u64 = 2_048;` → `const fixture_buffer_bytes: u64 = 2049;`. No input
reaches it — every test reads the slice `build_fixture` returns, whose length comes from the priced
entries, and `parse_fixture` asserts that prefix is shorter than the buffer. Its `original` and
`mutated` texts are copied from the tool's survivor line.

## Files changed

```
$ git diff --numstat 35a6885
500	21	src/model/config.zig
1	tests/equivalent_mutants.jsonl
```

(the three `factory/runs/…` rows are the orchestrator's plan/task commit, not mine.)

- `src/model/config.zig` — 1236 → 1505 lines. Added: the twelve §7 tests, `config_of` and
  `expect_config_error` (both marked `/// Test helper:` so mutation skips their bodies), the
  missing `added_key` term in `build_fixture`'s entry count, and the corrected prose.
- `tests/equivalent_mutants.jsonl` — one claim appended. The file is tracked and already held 12
  claims; the first 12 lines of the final file are byte-identical to the base's
  (`diff <(git show 35a6885:tests/equivalent_mutants.jsonl) <(head -12 tests/equivalent_mutants.jsonl)`
  prints nothing).

## Deviations from the plan

1. **The real shard does have `qwen4exp.ple.image_token_id`.** plan.md:183-184: "The two rows the
   real shard does not have are the gate's value (an `int32` array of one element in the file) and
   the image id (absent there)", and plan.md:254: "no `attention.recurrent_layers` key and no
   `ple.image_token_id` key". Reading the 67 KV entries of shard 1 (bounded read,
   `$TMPDIR/meta.py`) answers:

   ```
   KV qwen4exp.ple.layers type=9 array elem_type=5 count=1 [1]
   KV qwen4exp.ple.ngram_size type=4 3
   KV qwen4exp.ple.heads_per_ngram type=4 8
   KV qwen4exp.ple.conv_kernel type=4 4
   KV qwen4exp.ple.eos_token_id type=4 248044
   KV qwen4exp.ple.image_token_id type=4 248056
   has qwen4exp.attention.recurrent_layers: False
   ```

   So the gate claim is right (one `int32` element, value 1) and `recurrent_layers` really is
   absent, but the image id is present, as `uint32` 248056. Appendix A's row comment
   (`src/models` copy at plan Appendix line 602: "The other row the real shard does not have: it
   leaves this key out…") and the `fixture_specs` doc ("The two rows that are not in the real file
   are marked below") are therefore false, and the doc's "holding the values dumped out of …
   `gguf`" is false for that row. Both comments are rewritten to what I measured and can derive: the
   two marked rows are the two whose *value* here is not the real file's, and the written image id is
   the fixture's own end-of-text id plus one (§7 items 1 and 2 assert `248_045`, so the literal stays
   248_045; 248056 appears nowhere in the tree). `$TMPDIR/cmp.py` re-checks every row of
   `fixture_specs` against the real metadata and reports exactly those two DIFFs, so the corrected
   quantifier ("the two rows whose value here is not the value the real file holds") is pinned.
2. **Appendix A's `build_fixture` cannot write an added key.** The committed code counts entries by
   walking `fixture_specs`, then asserts that count equals
   `fixture_entry_count - intFromBool(omitted_key) + intFromBool(added_key)`. The loop never counts
   the added key, so the first §7 item 10 case panicked:

   ```
   panic: reached unreachable code
     src/model/config.zig:625:11: in build_fixture
       assert(entries == fixture_entry_count - @as(u64, @intFromBool(fixture.omitted_key != null)) +
   ```

   (It passed `zig build test` at the orchestrator's commit because no test used `added_key`.) I
   kept the assert — it is the independent count the base's comment describes — and added the term
   the loop was missing:

   ```zig
   // The one key the table does not hold is one entry more than its rows.
   entries += @as(u64, @intFromBool(fixture.added_key != null));
   ```

   All three §7 item 10 cases pass with it, including the `bool`-valued one.
3. **PLE does not inject at layer 0.** plan Appendix lines 328 and 408 put "the PLE block that feeds
   the embedding of layer 0" in the file header and "PLE injects at layer 0" on the `Ple` type. The
   key that gates the block is a list of layer *indices* — the real file's holds `1`, and the
   reference sets `is_ple_impl.set(il)` for each entry and refuses a list of more than one
   (`src/models/qwen4exp.cpp:73-77`: `if (n_ple != 1) { … throw … }`). Both sentences are rewritten
   to that, citing `:73-77`; the true sentences the rewrite had swallowed were restored verbatim.
4. **`tests/equivalent_mutants.jsonl` is a change §3 forbids.** plan.md:46: "No other file changes:
   … `build.zig.zon` and `tests/**` stay as they are." The contract's mutant-claim mechanism requires
   that exact path, so one line was appended; §3's sentence is written for the product tree and does
   not cover a claim file the evaluator has to read.
5. **"the 13 tests of §7" is thirteen items, twelve tests.** plan.md:44 and §6 step 4 count §7 item
   13, which its own text runs "in `$TMPDIR`, not in the tree". The tree gained the twelve tests of
   §7 items 1-12 (477 − 465 = 12), and §3's "roughly 230 lines" for them measured 269
   (1505 − 1236).

## Feedback addressed

Round 1: none.

## Fitness

`FITNESS_MUTATION_BASE=35a6885f815cf99ec3501e9f1552036729447469 MUTATION_BUDGET_S=600
/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness3"` → **all gates pass**. Rows worth recording:

```
| build | build_ok | 1 | == 1 | … | pass |
| tests | test_ok | 1 | == 1 | … | pass |
| format | fmt_ok | 1 | == 1 | … | pass |
| function-length | fn_lines_max | 65 | <= 70 | … | pass |
| line-length | line_length_max | 100 | <= 100 | … | pass |
| assertion-density | assert_density | 2.018867924528302 | >= 2 | 2.027027027027027 | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | … | pass |
| tests-never-shrink | tests | 477 | no_decrease | 465 | pass |
| explicit-int-sizes | usize_count | 0 | no_increase | 0 | pass |
| registered-files | unregistered_files | 0 | <= 0 | … | pass |
| no-history-comments | history_refs | 0 | <= 0 | … | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | … | pass |
| citations-bad | citations_bad | 9 | track | 9 | pass |
| mutation-runs | mutation_ok | 1 | == 1 | … | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | pass |
| mutation-score | mutation_score | 1 | track | 1 | pass |
| mutants-planted | mutants_planted | 40 | track | 6 | pass |
```

`zig build`, `zig build test` (exit 0) and `zig fmt src build.zig` were run after every step and
last after the final edit; `awk 'length > 100'` over `src/model/config.zig` prints nothing. The
advisory citation list is unchanged at the same nine pre-existing entries (none in
`src/model/config.zig`); the new citations (`:73-77`, `:85-91`, `:92-93`, `:95`, `:97`, `:100`,
`:127-134`, `:128`, `:69-70`, `:89-90`) were each checked with `grep -n`/`sed -n` against both
reference copies, which agree line for line.

## Concerns

- `assert_density` is 2.018867924528302 against a 2.0 gate, down from the 2.027027027027027 the
  runner reports as previous: my 255 added lines bring no new `assert` (the §7 tests answer with
  `std.testing.expect*`), so the ratio fell. A follow-up that adds declarations to this file without
  asserts will fail that gate.
- Mutation planted on the changed lines of this file only; the two invalid mutants are ones the
  analyzer could not build. `tests/**` lines are not planted, so the twelve new tests were verified
  by what they kill in product code, not by mutation of themselves.
- I used `write` on the tracked `tests/equivalent_mutants.jsonl` and briefly replaced its 12 existing
  claims; they were restored from `git show 35a6885:…` and the restore is verified by the `diff`
  pasted above. Anyone reading the file should treat it as append-only.
- The PLE gate's own value stays unread, so `qwen4exp.ple.layers` holding `[]` (a zero-element array,
  which the reference refuses at `:73-77`) would still open the block here — presence is the gate by
  design (T-107 reads the array). `config.ple` is not printed by `src/cli/inspect.zig`:
  `config_print_fields` (lines 137-164) holds no `ple` row, which §3 leaves untouched, so the new
  group is still invisible in the CLI.
