# T-114, round 3 — implementer

## Summary

Round 1's sweep still stands; this round changes only the two comment lines the round-2 feedback
names — three comment lines in two files, no line of code. With comments stripped by the task's own
command, all six files are byte-identical to `03291d5` (`strip_diff=0` below), and this round's own
diff is 3 insertions / 3 deletions, every one a whole-line `///`.

Comment-only lines (`grep -c '^[[:space:]]*//'`), `03291d5` → now:

```
src/model/config.zig       base=230 now=106  strip_diff=0
src/model/config_test.zig  base=268 now=126  strip_diff=0
src/model/testing.zig      base=172 now=74   strip_diff=0
src/model/weights.zig      base=137 now=66   strip_diff=0
src/model/weights_test.zig base=167 now=72   strip_diff=0
src/model.zig              base=5   now=3    strip_diff=0
```

Sum 447 of the base's 979 (half of 979 is 489.5); each file at or under its §3 cap
(106/129/81/66/82/3). Line citations, `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`, `0` for all six
(base `25 1 2 2 1 0` → `0 0 0 0 0 0`). `awk 'length > 100 {print FILENAME":"FNR}'` over the six
prints nothing; the three lines written this round measure 91, 79 (`src/model/testing.zig:38,39`)
and 98 (`src/model/weights.zig:175`) columns. `zig fmt --check src/model/ src/model.zig` exits 0, and
`zig fmt src build.zig` changes nothing (`git status --short` after it lists only the two files).

```
 M src/model/testing.zig
 M src/model/weights.zig
```

`git diff --name-only 03291d57e3000f8f6e0cad6bc62057b2633479c3 -- src tests bench build.zig
build.zig.zon` lists exactly the six files the task names.

## Files changed

`src/model/testing.zig` (comment lines 38-39) and `src/model/weights.zig` (comment line 175). This
round's diff, pasted:

```diff
--- a/src/model/testing.zig
+++ b/src/model/testing.zig
@@ -35,8 +35,8 @@ pub const Spec = struct {
 
 /// The fixture's entries, in file order: `general.architecture`, one row per key of `key_reads`,
 /// and one row per key of `ple_key_reads`, holding the values dumped out of
-/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`. The one row whose key that file does
-/// not hold is marked below.
+/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`. The one row whose value here is
+/// not the real file's is marked below (the file holds 248056 under that key).
 pub const fixture_specs = [_]Spec{
--- a/src/model/weights.zig
+++ b/src/model/weights.zig
@@ -172,7 +172,7 @@ pub const Derived = struct {
     ff_shared: u64,
     /// The first dimension of `per_layer_token_embd.weight`: the row width the config's
-    /// `embedding_length_per_layer_input`; the PLE mix's norms, key and conv use `hc_dim`.
+    /// `embedding_length_per_layer_input` prices; the PLE mix's norms, key and conv use `hc_dim`.
     ple_dim: u64,
```

Nothing else in `src/`, `tests/`, `bench/`, `build.zig` or `build.zig.zon` is touched, and
`tests/equivalent_mutants.jsonl` is not appended to (the mutation pass planted nothing; see Fitness).

**How the new number and the singular quantifier were measured.** Shard 1 was copied to the first
16 MiB under `$TMPDIR` — never the tree — and parsed with a scratch Python script there (no product
code, no file written in the worktree):

```
$ head -c $((16 << 20)) <shard-1> > shard1_16MiB.bin
$ grep -aob 'qwen4exp.ple.image_token_id' shard1_16MiB.bin
10946006:qwen4exp.ple.image_token_id
$ python3 dump_kv.py shard1_16MiB.bin kv.json
n_kv 67 n_tensors 1223 metadata ends 10946733
39 qwen4exp.ple.eos_token_id u32 248044 keypos 2029
40 qwen4exp.embedding_length_per_layer_input u32 160 keypos 2070
54 qwen4exp.ple.image_token_id u32 248056 keypos 10946006
```

The key really is in the file — at byte 10,946,006, inside a metadata section that ends at
10,946,733, which is why the round-2 claim ("the key that file does not hold", from an ASCII scan of
the first 8 MB only) was wrong: 8 MiB is 8,388,608 bytes, short of the key. The hedge now names the
real defect, the value. The singular ("the one row") is the comparison of every scalar row of
`fixture_specs`, read out of the Zig source, against that same dump:

```
fixture scalar rows: 32
rows differing from shard 1: 1
  ('qwen4exp.ple.image_token_id', 248045, 248056)
keys absent from shard 1: 0
```

and the five `array_specs` rows, element for element:

```
qwen4exp.rope.dimension_sections int32_array fixture_len 4 file_len 4 equal True
qwen4exp.ple.layers int32_array fixture_len 1 file_len 1 equal True
qwen4exp.ple.layer_multipliers uint64_array fixture_len 3 file_len 3 equal True
qwen4exp.ple.head_offsets uint64_array fixture_len 16 file_len 16 equal True
qwen4exp.ple.head_vocab_sizes uint64_array fixture_len 16 file_len 16 equal True
```

So: every one of the 32 scalar rows holds the file's value except the marked `image_token_id` row,
and no row's key is missing from the file. The row's own "end-of-text id plus one" comment
(`src/model/testing.zig:71-72`) is untouched — the file holds `qwen4exp.ple.eos_token_id` 248044 and
the fixture writes 248_044 there, so 248_045 is that plus one.

The `weights.zig` sentence, re-derived from the code it describes: `out.ple_dim` is priced at
`config.ple.embedding_length_per_layer_input` (`src/model/weights.zig:367`) and its only use as a
dimension is the first dimension of `"per_layer_token_embd.weight"` (`:427`
`.{ d.ple_dim, d.ple_rows_min, 1, 1 }`). Of the six tensors `bind_ple_mix` requires (`:623-633`),
`ple_norm_key`, `ple_norm_query`, `ple_norm_conv` (`:626-628`), `ple_key`'s second dimension
(`:624`) and `ple_conv1d`'s second dimension (`:632`) are `d.hc_dim`; `ple_value.weight` is
`.{ d.n_embd, d.n_embd }` (`:625`). "the PLE mix's norms, key and conv use `hc_dim`" names exactly
that set, and `hc_dim` is `product(out.hc, out.n_embd)` (`:322`), the two factors the doc at `:318`
names.

## Deviations from the plan

1. **`src/model/weights.zig:175` does not carry the plan's second sentence.** `plan.md:2916`
   (Appendix D) reads, verbatim:

   ```
   /// `embedding_length_per_layer_input` prices. The `blk.N.ple_*` tensors are `hc_dim` wide
   ```

   That second sentence is false for one tensor the sweep binds: `ple_value.weight` is
   `.{ d.n_embd, d.n_embd }` (`src/model/weights.zig:625`), not `hc_dim` wide. The tree keeps the
   plan's verb `prices` (this round's item 2 restores it, since the round-2 shortening dropped it)
   and states the narrower true set. This is the deviation round 2 reported and the round-2
   evaluation audited as real.
2. **`src/model/testing.zig:38-39` is not the plan's wording.** `plan.md:2231-2232` (Appendix C)
   ends the `fixture_specs` doc with "`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, as
   `docs/ROADMAP.md` records them.`"; that clause is false (`grep -c token_id docs/ROADMAP.md
   docs/GGUF.md` prints `0` and `0`) and was dropped in round 2 on feedback item 1. This round
   replaces the round-2 hedge with the value hedge the feedback dictated, word for word — so these
   two lines come from `round-2/feedback.md`, not from the plan. No file value was written into the
   fixture itself; the number appears only in the comment.

The plan's §7 adds no test and §9 forbids touching code: no test was added, changed or deleted
(`tests` 538, `fuzz_tests` 6, `assert_density` 2.0923566878980893 — all unchanged from the base).

## Feedback addressed

**Item 1 (`src/model/testing.zig:38-39`, the hedge names the wrong defect).** Replaced with the
value hedge, exactly the two lines the feedback writes: line 38
"`/// \`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf\`. The one row whose value here is`"
(91 columns) and line 39
"`/// not the real file's is marked below (the file holds 248056 under that key).`" (79 columns).
Line-neutral, so `testing.zig` stays at 74 comment lines. Re-measured as the item demands — over 16
MiB, not 8 — and the whole KV dump plus the row-by-row comparison is pasted above; the false 8 MB
scan evidence of round 2 is not repeated anywhere in this report. `docs/ROADMAP.md` stays out of the
sentence, and no file value was written into the fixture.

**Item 2 (`src/model/weights.zig:175`, the first clause asserts nothing).** The verb is restored:
the line now reads "`/// \`embedding_length_per_layer_input\` prices; the PLE mix's norms, key and
conv use \`hc_dim\`.`", 98 columns as the line actually measures it (the feedback's "94 columns"
counts the line without its four-space indent; 98 is inside the 100-column gate, and
`awk 'length > 100'` over the six files prints nothing). The second clause is unchanged and its
claim is re-derived above.

## Fitness

`zig build` exit 0; `zig build test --summary all` → `Build Summary: 29/29 steps succeeded`, exit 0
(`ZIG_LOCAL_CACHE_DIR="$TMPDIR/zc-debug"`, re-run after the last edit); `zig fmt src build.zig` exit
0 and changes nothing. `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` exit 0 — every row
`pass`, no gate failing. The rows that move, and the rows this sweep must not move:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 66 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0923566878980893 | >= 2 | 2.0923566878980893 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 538 | no_decrease - | 538 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 2 | yes | pass |
| line-citations-never-grow | line_citations | 123 | no_increase - | 155 | yes | pass |
| comment-ratio | comment_ratio | 0.341 | <= 0.36 | 0.354 | yes | pass |
| size | loc | 27816 | track - | 28351 | no | pass |
```

`fitness/symbols.sh`'s one bad name is `src/cli/inspect.zig:134 dual_hidden_size`, outside the six
files (§9). Nothing this round writes a backticked name.

**Mutation pass, as the prompt shows it, over the six files against `03291d5`** — its whole output:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" 03291d57e3000f8f6e0cad6bc62057b2633479c3
### Mutation: not applicable (no src/ or tests/ line changed since `03291d57e300` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
mutate exit 0
```

The whole diff since the task base is comment lines, so the tool plants nothing — as §8 of the plan
predicts ("vacuous for a comment diff … never edit code to plant"). No `tests/equivalent_mutants.jsonl`
line is claimed: an equivalent-mutant claim needs a planted mutant, and none exists.

The dynamic evidence is hand plants in a `$TMPDIR` copy of `src tests build.zig build.zig.zon` with
its own `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`, one plant per `zig build test`, each file
restored from a second `$TMPDIR` copy (`cp -a pristine/src copy/`), never `git checkout`. Baseline in
that copy: `Build Summary: 29/29 steps succeeded; 683/683 tests passed`, exit 0.

| plant | result |
| --- | --- |
| `fixture_specs` `image_token_id` `248_045` → `248_044` (`testing.zig:73`) | `373/374 tests passed (1 failed)`, exit 1 — `expected 248045, found 248044` |
| `bind_ple_mix` key `.{ d.n_embd, d.hc_dim, …}` → `d.ple_dim` (`weights.zig:624`) | `371/374 tests passed (2 failed, 1 crashed)`, exit 1 |
| `ple_norm_query` `d.hc_dim` → `d.ple_dim` (`weights.zig:627`) | `372/374 tests passed (2 failed)`, exit 1 |
| `out.ple_dim = …(config.ple.embedding_length_per_layer_input)` → `(config.embedding_length)` (`weights.zig:367`) | `369/374 tests passed (5 failed)`, exit 1 |
| all plants reverted | `Build Summary: 29/29 steps succeeded`, exit 0 |

These pin both clauses of the `weights.zig` sentence this round wrote (which config key prices
`ple_dim`, and which PLE-mix tensors are `hc_dim` — the `value` plant of round 2 already pinned that
`value` is not one of them) and the marked row's fixture value that the `testing.zig` sentence points
at. None of those lines is reachable by the operators (unchanged code, or a test-fixture table), so
they are hand plants by rule.

## Concerns

- The round-2 Notes item (`src/model/testing.zig:36-37`: the two read tables name 33 keys and the
  table holds rows for 31, the other two living in `array_specs`) is left as it is: the wording is
  byte-identical to `03291d5`, this sweep neither wrote it nor needed it for the two lines it
  changed, and the comptime assert 30 lines below states the exact relation
  (`fixture_specs.len == key_reads.len + 1 + ple_key_reads.len - arrays_named_by_reads`,
  `src/model/testing.zig:347-348`, with `assert(arrays_named_by_reads == 2)` at `:357`). Fixing it
  would be a third comment edit outside both feedback items.
- The fitness run's `mutation*` rows print `-` when `FITNESS_MUTATION_BASE` is unset, which is why
  the `mutate.sh` line above was run separately; it too plants nothing on this diff, so the
  `no-surviving-mutants` gate is vacuous for it and stays vacuous for the round's own run unless the
  evaluator hand-plants. Nothing in this diff can make the denominator move without changing code,
  which §9 forbids.
- `line_length_max` is 100 for the tree and `weights.zig:175` now sits at 98. The file's header
  lines 2-4 already measure 97/100/99, so there is no headroom left in that file for a longer
  rewording of this field doc; a longer sentence would have to be re-wrapped.
