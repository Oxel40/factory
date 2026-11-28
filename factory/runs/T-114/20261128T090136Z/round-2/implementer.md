# T-114, round 2 — implementer

## Summary

Round 1's sweep stands; this round fixes the four comments the evaluation named — three false, one
ambiguous — and changes nothing else. Every edit is a comment line: with comments stripped by the
task's own command, all six files are byte-identical to `03291d5`.

Comment-only lines (`grep -c '^[[:space:]]*//'`), `03291d5` → now, per file:

| file | base | round 1 | round 2 | §3 cap |
| --- | --- | --- | --- | --- |
| `src/model/config.zig` | 230 | 106 | 106 | 106 |
| `src/model/config_test.zig` | 268 | 126 | 126 | 129 |
| `src/model/testing.zig` | 172 | 71 | 74 | 81 |
| `src/model/weights.zig` | 137 | 66 | 66 | 66 |
| `src/model/weights_test.zig` | 167 | 72 | 72 | 82 |
| `src/model.zig` | 5 | 3 | 3 | 3 |
| **sum** | **979** | **444** | **447** | 489 |

Line citations (`grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`), now `0` for all six:

```
src/model/config.zig 0
src/model/config_test.zig 0
src/model/testing.zig 0
src/model/weights.zig 0
src/model/weights_test.zig 0
src/model.zig 0
```

No code changed, the acceptance's own strip, per file (`diff` of the two strips, line count):

```
src/model/config.zig       code_strip_diff=0 comments=106
src/model/config_test.zig  code_strip_diff=0 comments=126
src/model/testing.zig      code_strip_diff=0 comments=74
src/model/weights.zig      code_strip_diff=0 comments=66
src/model/weights_test.zig code_strip_diff=0 comments=72
src/model.zig              code_strip_diff=0 comments=3
```

`awk 'length > 100'` prints nothing for the six; the four lines this round wrote are 76, 96, 29,
93, 87 (`testing.zig:37,38,39,147,148`) and 88, 91, 92 (`weights.zig:174,175,316`) columns.
`git diff --name-only 03291d57e3000f8f6e0cad6bc62057b2633479c3 -- src tests bench build.zig
build.zig.zon` lists exactly the six files the task names.

## Files changed

`src/model/testing.zig`, `src/model/weights.zig` — comment lines only. `git diff --stat` for this
round:

```
 src/model/testing.zig | 5 ++++-
 src/model/weights.zig | 4 ++--
 2 files changed, 6 insertions(+), 3 deletions(-)
```

`src/model/testing.zig:36-39` — the `fixture_specs` doc lost the false `docs/ROADMAP.md` clause and
grew the hedge back, singular:

```
-/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, as `docs/ROADMAP.md` records them.
+/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`. The one row whose key that file does
+/// not hold is marked below.
```

`src/model/testing.zig:147-148` — `pub const Fixture` has a doc comment again:

```
+/// How to vary the fixture: one entry omitted, two written with a different value, one added
+/// after the rows, and up to two `array_specs` rows written differently from the file.
 pub const Fixture = struct {
```

`src/model/weights.zig:174-175` — the `ple_dim` field doc, second clause replaced (line-neutral):

```
-    /// `embedding_length_per_layer_input` prices; the `blk.N.ple_*` tensors are `hc_dim` wide.
+    /// `embedding_length_per_layer_input`; the PLE mix's norms, key and conv use `hc_dim`.
```

`src/model/weights.zig:316` — the `price_stream` doc names the two factors (the nit):

```
-    /// The residual stream's width, the mix's count and low rank, and their product `hc_dim`.
+    /// Residual stream width, the mix's count and low rank, and `hc_dim` = `hc` * `n_embd`.
```

## Deviations from the plan

1. **Appendix D's `ple_dim` doc line is false and this round replaced it.** plan.md:2916 dictates
   `/// \`embedding_length_per_layer_input\` prices; the \`blk.N.ple_*\` tensors are \`hc_dim\` wide.`
   — quoted verbatim from the plan file now on disk. `bind_ple_mix` (`src/model/weights.zig:624-633`)
   prices `ple_value.weight` as `.{ d.n_embd, d.n_embd, 1, 1 }` and `ple_key.weight` as
   `.{ d.n_embd, d.hc_dim, 1, 1 }`, so "the `blk.N.ple_*` tensors are `hc_dim` wide" is false for
   `ple_value` and for `ple_key`'s first dimension. Round 1 copied the fence; the task's rule (a
   comment the sweep finds false is corrected) and the evaluation's item 3 both require the
   replacement. `ple_conv1d` priced with `hc_dim` and the three `ple_norm_*` with `hc_dim` are the
   claims the new clause makes; both are pinned — see *Fitness*.
2. **§6 step 8's `symbols.sh` expectation stays wrong in the plan, as round 1 reported.** The tree
   reports `symbols_bad 1` (`src/cli/inspect.zig:134 dual_hidden_size`, outside the six files);
   `03291d5` had `bad 2`, one of them in a swept file. Nothing further to do.

## Feedback addressed

1. **`src/model/testing.zig:36-38` — the table doc claimed every value is the real file's.** The
   ROADMAP clause is gone (`grep -c "token_id" docs/ROADMAP.md docs/GGUF.md` prints `0` for both, and
   ROADMAP records only `48 blocks`, hidden size 2560, vocabulary 248,320, context 262,144 of these
   rows) and the hedge is back in the singular. Verified against shard 1's own metadata bytes, read
   with a script under `$TMPDIR` (no product code touched, nothing written in the tree):

   ```
   shard 1 metadata: n_kv=67, qwen4exp/general keys read before tokenizer.*: 38 scalars + 6 arrays
   fixture_specs scalar rows: 32, equal to the real file's value: 31
     qwen4exp.ple.image_token_id: key absent from the real file (fixture writes 248045)
   array qwen4exp.rope.dimension_sections           file_len=4 fixture_len=4 elementwise_equal=True
   array qwen4exp.ple.layers                        file_len=1 fixture_len=1 elementwise_equal=True
   array qwen4exp.ple.layer_multipliers             file_len=3 fixture_len=3 elementwise_equal=True
   array qwen4exp.ple.head_offsets                  file_len=16 fixture_len=16 elementwise_equal=True
   array qwen4exp.ple.head_vocab_sizes              file_len=16 fixture_len=16 elementwise_equal=True
   ASCII scan of the first 8 MB for b'qwen4exp.ple.image_token_id': []
   ```

   31 of the 32 rows equal the file's value; the 32nd (`qwen4exp.ple.image_token_id`) names a key the
   file does not hold at all, and the mark comment above that row explains the chosen value. No file
   value was invented for it.
2. **`src/model/testing.zig:145-146` — `pub const Fixture` lost its doc.** Two lines naming what the
   declaration varies, from its own fields: `omitted_key` (one), `replaced_key`/`replaced_key2`
   (two), `added_key` (one, written after the rows — `build_fixture` writes it after
   `write_array_entries`), `broken_array_key`/`broken_array_key2` (up to two array rows, and the
   assert in `write_array_entries` requires the two keys differ). No new subject.
3. **`src/model/weights.zig:174-175` — "the `blk.N.ple_*` tensors are `hc_dim` wide" is false.**
   Replaced with the five `blk.N.ple_*` weights that `hc_dim` does price in `bind_ple_mix` — the
   three norms, `key` and `conv` — leaving `value` out, which is `{n_embd, n_embd}`. The clause's
   "norms, key and conv" are `Ple_mix`'s own field names (`src/model/weights.zig:112-119`).
4. **Nit `src/model/weights.zig:316`.** `hc_dim` = `hc` * `n_embd`, the two fields the next line
   multiplies: `out.hc_dim = try product(out.hc, out.n_embd);` (`:322`).

## Fitness

```
zig fmt --check src build.zig                      -> exit 0
timeout 600 zig build                              -> exit 0
timeout 880 zig build test --summary all           -> Build Summary: 29/29 steps succeeded; 683/683 tests passed, exit 0
```

(`zig build test` with a fresh `ZIG_LOCAL_CACHE_DIR`, as pasted. The incremental run prints only
`29/29 steps succeeded` plus a cosmetic `failed command: ... test --cache-dir=... --listen=-` line
and still exits 0.)

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **`### Fitness: all gates pass`**, exit 0.
The rows that moved or judge this task:

```
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0923566878980893 | >= 2 | 2.0923566878980893 | yes | pass |
| tests-never-shrink | tests | 538 | no_decrease - | 538 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 2 | yes | pass |
| line-citations-never-grow | line_citations | 123 | no_increase - | 155 | yes | pass |
| comment-ratio | comment_ratio | 0.341 | <= 0.36 | 0.354 | yes | pass |
```

(`line_citations` 123 is repo-wide and includes `tests/`; the six files themselves print `0` above.)

Mutation pass, as the prompt gives it:

```
MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . \
  "$TMPDIR/mutation" 03291d57e3000f8f6e0cad6bc62057b2633479c3
### Mutation: not applicable (no src/ or tests/ line changed since `03291d57e300` is mutable:
only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
mutate exit 0
```

Nothing planted, because every line this task changed since `03291d5` is a comment; the
`no-surviving-mutants` gate is vacuous for this diff, exactly as round 1's `fitness.md` reports. No
entry was added to `tests/equivalent_mutants.jsonl` — there is no mutant to claim, and claiming one
would misreport the count.

Because the tool plants nothing here, two controls were planted in a copy of the tree under
`$TMPDIR/ctl` (never in the worktree), each against the claims of the `ple_dim` sentence this round
wrote, to show the swept code's tests are live:

```
planted: ple_conv1d second dimension hc_dim -> n_embd
Build Summary: 27/29 steps succeeded (1 failed); 373/374 tests passed (1 failed)   exit 1
planted: ple_norm_query dimension hc_dim -> ple_dim
Build Summary: 27/29 steps succeeded (2 failed); 372/374 tests passed (2 failed)   exit 1
```

Both die. (`conv` priced with `n_embd` and a norm priced with `ple_dim` are each caught, so the new
clause is not decoration.)

## Concerns

- `src/model/weights.zig` sits exactly on §3's after-count of 66 comment lines, so any later comment
  work in that file has to be line-neutral or come with a deletion. This round's two `weights.zig`
  edits are line-neutral by construction.
- The `Fixture` doc and the `fixture_specs` hedge are prose claims about the fixture and the real
  shard; no test pins them, and no mutant can reach them. The evidence pasted above is the check.
- The mutation gate is vacuous for the whole task (a comment-only diff), so this round's green table
  carries no dynamic information beyond `zig build test`; the two control plants above are the only
  dynamic evidence offered.
- No optimize-mode build was run: the strip diff of 0 for all six files shows the emitted code is
  the base's, and `std.debug.runtime_safety` appears nowhere in the six files
  (`grep -c runtime_safety src/model/*.zig src/model.zig` prints `0` for each).
