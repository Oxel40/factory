# T-161 round 1 — implementer

## Summary

`step` in `src/model/attention.zig` wrote the token's key/value row and did `cache.written += 1`
before the call that can answer `AllKeysMasked`, so a refused token left the cache one row ahead and
the same position could never be stepped again (`PositionOutOfOrder` on the retry). The mask rule has
one owner: the scan `ops.attention.attention` already held is now `src/ops/attention.zig:
every_key_hidden`, which `attention` still calls, and the mixer calls it on the same slice the op
reads — `mask[0 .. position + 1]` — after the three shape guards and before the first projection. A
refused token therefore touches no cache byte and does not advance `written`.

`src/ops/attention.zig` (the whole product change):

```
+pub fn every_key_hidden(mask: []const f32) bool {
+    var top: f32 = -std.math.inf(f32); // the largest mask value; a hidden row is -inf
+    for (mask) |value| top = @max(top, value);
+    return !std.math.isFinite(top); // every key hidden, or one value +inf
+}
 ...
-    var mask_top: f32 = -std.math.inf(f32); // the largest mask value; a hidden row is -inf
-    for (mask) |value| mask_top = @max(mask_top, value);
-    if (!std.math.isFinite(mask_top)) return error.AllKeysMasked; // every key hidden, or one +inf
+    if (every_key_hidden(mask)) return error.AllKeysMasked; // every key hidden, or one +inf
```

`src/model/attention.zig`: `Error` gains `AllKeysMasked` (documented), `step` gains

```
+    // The attention's own refusal, read while the cache still holds nothing for this token.
+    if (ops_attention.every_key_hidden(mask[0 .. position + 1])) return Error.AllKeysMasked;
```

as the fourth guard — after `MaskLengthMismatch`, `CacheFull` and `PositionOutOfOrder`, before the
projections — and one new test block, `a mask that hides every visible row leaves the cache and the
position untouched`. It holds the acceptance clause: the cache memory starts at bits no step of the
test can write (`@bitCast(@as(u32, 0xDEAD_BEEF))`), is snapshotted as bytes, and after the refusal

```
try expectError(Error.AllKeysMasked, step(... 0, &.{ hidden, hidden }, ...));
try expectEqual(@as(u64, 0), cache.written);
try expectEqualSlices(u8, &before, std.mem.asBytes(&cache_memory));
```

the same position steps successfully with `&.{ visible, hidden }` (`written` 1, and `b.attn` equals
the one-visible-row answer `.{ 8.977747, 1.998178, 2.99963, 3.928055 }` that the tests above pin).
The block also pins the window the guard reads: `&.{ hidden, visible }` at position 0 refuses (a
value visible past the window names no key this token reads), `&.{ inf, hidden }` at position 0
refuses, position 1 with every row hidden answers `PositionOutOfOrder` (the guard ahead of the mask's
own), and `&.{ visible, hidden }` at position 1 plus `&.{ hidden, visible }` at position 1 both step
(a hidden row at the position is not a refusal, and a visible row at the position is not hidden).
No existing test, golden or fixture was edited.

## Files changed

`git diff --numstat` (task base `c0bdc533fb926c249b493f811354ff93659c23a1`):

```
149	1	src/model/attention.zig
9	3	src/ops/attention.zig
```

`git status --short` also lists `?? factory/runs/T-161/20261218T124917Z/plan.md`. Nothing outside
`src/` and the run journal was written; `zig fmt --check src build.zig` exits 0.

## Deviations from the plan

None. The change is the plan's: the two files of §3, the predicate signature and guard window of §4,
the step order of §6, and all seven cases of §7 shipped under the names §7 gives. §8 was filled from
`not run` placeholders to measured rows, and one §8 sentence records a gate this change did trip
during the build: "An earlier draft of the test's comments ran 101 and failed this gate; the shipped
sentences are shorter."

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` after the last source edit, exit 0:

```
### Fitness: all gates pass
```

Rows this change moves (value | threshold | previous):

```
| function-length | fn_lines_max | 68 | <= 70 | 68 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0032626427406197 | >= 2 | 2.0065359477124183 | yes | pass |
| tests-never-shrink | tests | 856 | no_decrease - | 855 | yes | pass |
| comment-ratio | comment_ratio | 0.301 | <= 0.303 | 0.301 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| forward-check-layer0-gate | forward_rel_l2_layer0 | 7.8104485826178E-8 | <= 0.001 | 7.8104485826178E-8 | yes | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 846 | track - | 844 | no | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
```

`density_asserts` 1228 -> 1228 and `density_functions` 612 -> 613: `every_key_hidden` enters the
denominator with no assertion, which is the only reason `assert_density` fell; it stays above 2.
`step` is 66 lines at the base and 68 now, and 68 was already the tree's maximum.

Mutation pass, the command the prompt gives:

```
MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" c0bdc533fb926c249b493f811354ff93659c23a1

### Mutation: 5 of 5 mutants killed (lines changed since `c0bdc533fb92`)
0 did not compile and count for nothing; 137 s.
No mutant survived.
```

`mutants_generated 5, mutants_planted 5, mutants_killed 5, mutants_survived 0, mutants_unrun 0,
mutants_invalid 0, mutants_truncated false` — the pass reached the last mutant, so no
`MUTANTS_OFFSET` re-run. No equivalent mutant is claimed and `tests/equivalent_mutants.jsonl` was
not touched.

Six semantic plants the tool does not generate were run in a copy of the tree under `$TMPDIR` (the
worktree was never touched); each fails the build, so none survives my tests:

| plant | what `zig build test` printed |
|---|---|
| model guard deleted | `exit=1 error: 'model.attention.test.a mask that hides every visible row leaves the cache and the position untouched' failed` |
| window `mask[0 .. position]` | `exit=1 error: 'model.attention.test.one token through one query head and one KV head' failed error: 'model.attention.test.a position past zero turns the query and the key the cache holds' failed` |
| window `mask[0..]` | `exit=1 error: 'model.attention.test.a mask that hides every visible row leaves the cache and the position untouched' failed` |
| window `mask[position .. position + 1]` | `exit=1 error: 'model.attention.test.the mask reads the cache in row order, and -inf hides a row' failed error: 'model.attention.test.a mask that hides every visible row leaves the cache and the position untouched' failed` |
| `@max` -> `@min` | `exit=1 error: 'dense_attn_test.test.the op reads the rows a case declares and not the padding the file records' failed error: 'ops.attention.test.equal scores average the values of the key rows that head reads' failed` |
| `!isFinite(top)` -> `top == -inf` | `exit=1`, `Build Summary: 29/31 steps succeeded (1 failed); 1007/1008 tests passed (1 crashed)`, the crash trace naming `test.a mask that hides every visible row leaves the cache and the position untouched` inside `ops_attention.attention` — the `+inf` mask reached the softmax |
| `top` starting at `0.0` | `+- run test 26 pass, 3 crash (29 total)` / `error: 'dense_attn_test.test.the op reads its group's KV head and nothing behind a mask of minus infinity' terminated with signal ABRT` / `error: 'ops.attention.test.a zero head width, no keys, a short scratch and a hidden row are refused, and 1 answers' terminated with signal ABRT` |

## Concerns

- `step` is now 68 lines, 2 under the `function-length` ceiling of 70, and equal to the tree's
  longest function. Any further guard in `step` needs a split.
- The out-of-scope item in plan §9 is real and unchanged: `try project(b.out, mixer.out, ...)` runs
  after `cache.written += 1`, so a malformed `attn_output.weight` still fails a step that has already
  appended its row. Its inputs are facts of the tensor rather than of the token, and pinning them in
  the mixer would copy `matvec`'s guard list.
- `model.attention.step` has no caller in `src/` — `grep -rn '\.step(' src` reaches
  `model_layer.step`, `model_delta_net.step` and `model_ffn.step` only, and `src/model/layer.zig` has
  no attention branch — so no CLI path exercises this fix yet; `session.zig` uses the `Cache`, not
  `step`. The behavior is pinned by the test above until a session route appears.
- Moving the scan did not change the NaN behavior of the mask, which is worth knowing: `@max` returns
  the operand that is not NaN (a run answers `@max(-inf, nan) = -inf`), so an all-NaN mask is a
  refusal because the running maximum never leaves `-inf`, while a mask like `{0.0, nan}` is not.
- The base doc on `ops.attention.AttentionError.AllKeysMasked` reads "Every mask value is hidden, so
  the softmax would price `exp(-inf - -inf)`", but the same guard also refuses a mask holding `+inf`;
  my new predicate and error docs state the condition ("its largest value is not finite") instead of
  that story. The base sentence is outside my diff, so I left it — a nits task could restate it.
