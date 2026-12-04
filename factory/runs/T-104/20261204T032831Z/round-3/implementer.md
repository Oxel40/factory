# T-104 round 3 — implementer

## Summary

Round 3 is the four feedback items, all in `src/model/attention.zig`: `+15 / -12`, one file, no
other tracked path touched (this report aside, under `factory/runs/`):

```
$ git diff --name-only HEAD
src/model/attention.zig
$ git diff --numstat HEAD
15	12	src/model/attention.zig
$ git diff --numstat b6391d5b048bcbd0d4ddb3d711b663f36bda718a -- src tests bench build.zig build.zig.zon
1	0	src/model.zig
1222	0	src/model/attention.zig
```

The suite on the final tree, one cold-cache run so the counts are the tree's own:

```
$ zig build test --summary all --cache-dir "$TMPDIR/cc3"
Build Summary: 31/31 steps succeeded; 890/890 tests passed
+- run test 564 pass (564 total) 11s MaxRSS:27M      (the src/model.zig module: attention included)
EXIT 0
```

`zig fmt src build.zig` printed nothing (no file needed reformatting) and `fmt_ok` is 1 below.

## Files changed

- `src/model/attention.zig` — `Buffers.from_slice`'s length cases in
  `test "Buffers carves exactly the run it was given"` (one value short and one long of each
  fixture's `total_elements`, the two older runs renamed to say how far short they are); the
  `43 values` comment; the `step` doc comment's cache clause; four asserts deleted
  (`project`, `split_norm_query`, `cache_token`, `step`).
- Nothing else. `src/model.zig` keeps its round-1 `+1`; `src/cli/`, `src/model/layer.zig` and
  `src/model/forward.zig` are untouched, and `forward_layers` stays 36 (fitness table below).

## Deviations from the plan

None. §7's `Buffers carves exactly the run it was given` says "`BufferLengthMismatch` for one value
short and one long of each fixture's `total_elements`", and round 3 is what makes the test do that.
One arithmetic slip in the *feedback*, not the plan: item 1 asks me to rename `[42]` as "four short
of 47"; 47 − 42 is 5, so the name and comment say five. `[44]` is three short, as the item says.

## Feedback addressed

1. **A buffer longer than the price is never refused.** `test "Buffers carves exactly the run it
   was given"` now hands `Buffers.from_slice` `[46]` (one short of `small_shape.total_elements` 47),
   `[48]` (one long), and for `wide_shape` (71) the existing `wide_memory[0..70]` plus `[72]`; the
   two older runs are now `five_short: [42]f32` and `three_short: [44]f32`, comments saying so.
   The kill was measured, in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (never in
   the worktree), one `zig build test -j2` per plant, restoring the copy from the worktree between
   plants:

   ```
   baseline exit 0 after 13s
   lt@157                 killed(exit 1)
   gt@157                 killed(exit 1)
   lt@225                 killed(exit 1)
   gt@225                 killed(exit 1)
   elapsed 63s
   ```

   `lt@157` and `gt@157` replace `attention.zig:157`'s
   `if (@as(u64, memory.len) != total)` with `<` and with `>`; `lt@225` and `gt@225` do the same to
   the cache guard at `:225` (`!= want`).

   The `lt@157` plant is the one round 2 measured as a survivor (`564/564 tests passed, exit 0`); it
   now dies. Both new long runs reach the carve, and the carve's own
   `assert(cursor.at == memory.len)` panics there.
2. **The false value count.** `// The views do not overlap: the buffer holds 47 values and the
   carve walks it in order.` 47 is `small_shape.total_elements`, asserted two lines above the same
   test; the neighbouring `last == first + 44 * 4` line and `b.out`'s 3 values are its 44 + 3.
3. **The `step` doc stutter.** Now: "`cache` comes back with this token appended as one more row
   per KV head."
4. **The four restating asserts.** Deleted exactly the four named — `project`'s `out.len ==
   row_count and x.len == row_elements` after `matvec`, `split_norm_query`'s `b.q.len + b.gate.len
   == s.q_columns`, `cache_token`'s `cache.keys.len % (cache.rows * width) == 0`, and `step`'s
   `b.out.len == s.embd` (which restated its own guard at the top of the function). `step`'s
   `b.attn.len == s.out_rows` stayed: nothing above it equates that length with `s.out_rows`, the
   two projections compare it with tensor dimensions. The cross-checking asserts the item names
   (`cursor.at == memory.len`, `total == s.total_elements`, `q_columns == 2 * out_rows`, the walk
   bounds) are all still there. The density moved exactly as the item predicted: 1049 → 1045 of 516
   functions, `assert_density 2.0251937984496124`.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` on the final tree, exit 0:

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0251937984496124 | >= 2 | 2.004024144869215 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 738 | no_decrease - | 726 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.304 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| forward-check-layers | forward_layers | 36 | track - | 36 | no | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| size | loc | 39301 | track - | 38077 | no | pass |
```

(Two measures of the line-length gate against my file: `awk 'length > 100' src/model/attention.zig`
prints nothing, and `awk 'length == 100'` prints 15 of its lines — `9 81 255 352 372 432 481 485
487 495 496 775 782 932 1004` — which the `<= 100` threshold allows.) The mutation columns of that
table read `-` because the runner had no
`FITNESS_MUTATION_BASE`, which is the gate's own note that those gates did not run; the pass below
is the one that ran them.

Mutation, the prompt's command verbatim, exit 0:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" b6391d5b048bcbd0d4ddb3d711b663f36bda718a
### Mutation: 44 of 44 mutants killed (lines changed since `b6391d5b048b`)

5 did not compile and count for nothing; 600 s. 17 of the lines are in `/// Test helper` functions, which are never mutated (`src/model/attention.zig` 17): only a hand plant tests them. Only the first 49 of 144 ran.

No mutant survived.
```

No survivor, so nothing is claimed in `tests/equivalent_mutants.jsonl`; it is untouched this round.

The 600 s pass reaches only the first 49 of the 144 mutants the file generates, so the rest were
planted by hand in the `$TMPDIR` copy — the analyzer's own mutants, applied the way `mutate.sh`
applies them, one `zig build test` each. The 22 `statement-delete` mutants the budget never reaches
(every statement of the mixer body from `dequantize_vector` to the output projection, and the four
`try step(...)` calls in the test helpers):

```
baseline exit 0 after 13s
statement-delete@292   killed(exit 1)
statement-delete@311   invalid(exit 1)
statement-delete@317   killed(exit 1)
statement-delete@329   invalid(exit 1)
statement-delete@358   invalid(exit 1)
statement-delete@365   killed(exit 1)
statement-delete@395   killed(exit 1)
statement-delete@396   killed(exit 1)
statement-delete@397   killed(exit 1)
statement-delete@398   killed(exit 1)
statement-delete@399   killed(exit 1)
statement-delete@403   killed(exit 1)
statement-delete@404   killed(exit 1)
statement-delete@407   killed(exit 1)
statement-delete@408   killed(exit 1)
statement-delete@409   killed(exit 1)
statement-delete@411   killed(exit 1)
statement-delete@422   killed(exit 1)
elapsed 196s

baseline exit 0 after 12s
statement-delete@791   invalid(exit 1)
statement-delete@803   killed(exit 1)
statement-delete@938   killed(exit 1)
statement-delete@950   invalid(exit 1)
elapsed 37s
```

`invalid` is the analyzer's mutant that does not compile and counts for nothing; the other 17 die on
the fixture literals or on reading an unwritten buffer. With the tool's own 49 plus round 2's
measured reach of 125 (the round's run gets the default 1200 s and one build job per core, which is
how far it got both times), the union covers all 144 generated mutants of the new file.

## Concerns

- The mutation gate is budget-truncated, not vacuous: at `MUTATION_BUDGET_S=600` and two jobs the
  pass reaches 49 of 144, and 22 of them — every `statement-delete` on the mixer body — sit past the
  cut in both rounds. That tail is now hand-covered (above) rather than assumed.
- The first attempt at the mutation command died with `mutate: the tests fail without any mutant;
  mutation needs a green suite` while the worktree suite was green (`31/31 steps succeeded;
  890/890 tests passed`); a `$TMPDIR` copy of the same tree built and tested green at once, and the
  identical command then passed. Read it as the copy's baseline build failing under host memory
  pressure (`free` showed 6 GB available on a 61 GB host with other agents running), not as a
  broken suite.
- `cache_elements` is `pub`, returns `u64` and asserts `rows >= 1`, so a caller that hands it 0
  panics rather than getting an error. Round 2's note left that as a plan decision and I did not
  change it; `Cache.from_slice` is the only caller in the tree and it guards `rows == 0` first.
- Nothing calls `step` yet (T-139 wires it), so the mixer's only exercise is still the in-memory
  fixtures, which is what the task asks for; `app forward --check` still answers `MixerNotBuilt`
  with `forward_layers` 36.
