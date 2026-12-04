# T-104 round 2 — implementer

## Summary

Round 1's implementation stands: `src/model/attention.zig` composes the M2 mixer for one token
(`matvec` → `rms_norm` of q and k → `mrope` of q and of the cached key → `attention` → `matvec`),
`src/model.zig` carries the one registration line, and `src/cli/`, `src/model/layer.zig` and
`src/model/forward.zig` are untouched — the mixer is not wired into a layer, that is T-139.

Round 2 closes the one gate that failed, plus the pieces round 1 left open:

1. **The `guard-swap` survivor at `attention.zig:394` is killed.** §7's refusal case now calls
   `step` with a full cache *and* a mask of the wrong length: the mask guard answers
   `MaskLengthMismatch`, and `cache.written` is asserted to stay `1`, so the refused token also
   wrote no row.
2. **Plan §7's "`rows` 0 refused" is now an asserted refusal.** `Cache.from_slice` answers
   `CacheLengthMismatch` for a zero `rows`; at the round-1 base a zero `rows` fell into
   `cache_elements` and its `assert(rows >= 1)` answered a panic, so no test could assert it
   (Deviations 1). Two assertions pin the refusal and its order against the empty-run guard.
3. **A false number in a comment.** `shape` said `total_elements` is `40 960` for the real model;
   the eleven views `parts_of` returns price `47 104`. Measured from `app inspect` and the parts:

   ```
   embedding_length = 2560
   head_count = 24
   head_count_kv = 2
   attention_key_length = 256
   attention_value_length = 256
   parts [12288, 6144, 6144, 6144, 512, 512, 256, 256, 6144, 6144, 2560] total 47104 without q_turned 40960
   ```

   `40 960` is the ten-view sum: `47 104 - 6144`, i.e. the total without the `q_turned` view.
4. **Two comment sentences that wrapped into a stutter** ("come back for reading. / to read.",
   "which is what it / what it answers") now read as sentences.

Every gate passes, `no-surviving-mutants` included. 12 test blocks, unchanged in number.

## Files changed

Against the round-1 commit (`git diff --numstat`):

```
27	7	src/model/attention.zig
```

Against the task base (`git diff --name-only b6391d5b048bcbd0d4ddb3d711b663f36bda718a`), the
product files are the two plan §3 names — the `factory/runs/…` entries are the orchestrator's
committed round-1 artifacts, not mine:

```
factory/runs/T-104/20261204T032831Z/orchestrator.md
factory/runs/T-104/20261204T032831Z/plan.md
factory/runs/T-104/20261204T032831Z/round-1/feedback.md
factory/runs/T-104/20261204T032831Z/round-1/fitness.json
factory/runs/T-104/20261204T032831Z/round-1/fitness.md
factory/runs/T-104/20261204T032831Z/round-1/implementer.md
factory/runs/T-104/20261204T032831Z/task.md
src/model.zig
src/model/attention.zig
```

This round's diff, in full: the `47 104` comment; `if (rows == 0) return Error.CacheLengthMismatch;`
in `Cache.from_slice` (one line, plus its doc comment is unchanged); four assertions in the
`cache_elements prices the two blocks and the score scratch` test; the full-cache-plus-wrong-mask
case plus `cache.written` in the refusal test; two comment re-wraps.

## Deviations from the plan

1. **`Cache.from_slice` gained a guard the plan does not write.** §7's third case asks that
   "`rows` 0 [be] refused"; §4 gives `cache_elements(s, rows) u64` (no error set) with
   `assert(rows >= 1)`, so the refusal at that base is a panic and no `expectError` can reach it.
   The closest correct thing is the guard in the carve, reusing the plan's `CacheLengthMismatch`:
   a cache of no row prices no memory, so the memory a caller holds is never the length it prices.
   `cache_elements`'s own precondition assert is left as §4 writes it, so a direct
   `cache_elements(shape, 0)` still panics (see Concerns).
2. **The `40 960` comment is not the plan's** — the plan never states the real-model total; the
   round-1 comment carried the pre-`q_turned` sum. Corrected to the measured `47 104` above.
3. Round 1's `## Deviations from the plan` still describes the tree: this round's diff touches no
   code path those deviations discuss (the fixture helper, the by-hand projection oracle, the
   `rows == 1` multi-token refusal).

## Feedback addressed

Round-1 feedback is one item: `src/model/attention.zig:394 guard-swap survives`, and the gate
`no-surviving-mutants` failing on it. Addressed by the input the feedback's own plant needs — both
guards true in one call, the earlier guard's error expected:

```zig
    // Both guards apply to this one call: the cache is full and the mask holds a value too many.
    // The mask is the guard the mixer reads first, so the answer is the mask's error.
    try expectError(Error.MaskLengthMismatch, step(
        &b, &small_shape, &mixer, &cache, small_rope, .{ 0, 0, 0, 0 },
        &.{ 0.0, -std.math.inf(f32) }, scale_of_four, rms_epsilon, &token,
    ));
    try expectEqual(@as(u64, 1), cache.written); // still the one row the first token wrote
```

Planted the feedback's swap by hand (restore point `$TMPDIR/attention.r3.zig`, never
`git checkout`): `zig build test` exits `1`; the unswapped tree exits `0`.

Other mutants the tool cannot plant, hand-planted and killed this round (`exit=1` is killed, each
then restored):

| plant | result |
|---|---|
| `cache.keys`/`cache.values` swapped in the `attention` call | `exit=1` |
| `b.q_turned`/`b.gate` swapped in the same call | `exit=1` |
| `if (rows == 0) …` deleted (the new guard) | `exit=1` |
| `rows == 0` → `rows != 0` | `exit=1` |
| the new guard swapped with the `memory.len == 0` guard | `exit=1` |

The last three are the mutants the tool *will* plant on the new line; the `NoMemory` assertion at
`rows` 0 is what kills the swap. The earlier turns' statement-delete and test-helper plants (q/k/v
projections, the two `dequantize` calls, the two norm calls, the query `mrope`, the cache write,
`cache.written += 1`, the `attention` call, the output `matvec`, the multi-token helper calls, the
helper's byte order, its row/column counts and its stride) were likewise all killed.

## Fitness

```
build exit=0
test exit=0
fmt exit=0
```

`bash /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness3"` (06:41, after the last edit):

```
### Fitness: all gates pass
```

with every row `pass`, including the ones this diff can move:

```
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0329457364341086 | >= 2 | 2.004024144869215 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 738 | no_decrease - | 726 | yes | pass |
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.304 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
```

The `mutation-*` rows print `-` for this run because no `FITNESS_MUTATION_BASE` was set; the
prompt's pass is the mutation evidence, and it was run against the task base on this tree:

```
### Mutation: 43 of 43 mutants killed (lines changed since `b6391d5b048b`)

5 did not compile and count for nothing; 601 s. 17 of the lines are in `/// Test helper`
functions, which are never mutated (`src/model/attention.zig` 17): only a hand plant tests them.
Only the first 48 of 144 ran.

No mutant survived.
```

`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 …/mutate.sh . "$TMPDIR/mutation" b6391d5b…`.
The `no-surviving-mutants` gate therefore reads `0` for this tree. No mutant is claimed in
`tests/equivalent_mutants.jsonl`; nothing was appended to it this round.

`app forward --check` (advisory, inside the same run) prints the same 36 layers and the same
numbers as round 1's table — layer 0 `rel_l2 7.955551070242233E-8`, `routes: 48, matching the
capture in order: 0` — which is what it should, since nothing calls the mixer yet.

## Concerns

- **Mutation coverage, not mutation survival.** The prompt's 600 s pass attempted 48 of the 144
  mutants on the changed lines and killed every one it planted; round 1's pass attempted 125 of
  141 and reported exactly one survivor, the one this round kills. So roughly 90 mutants on lines
  unchanged since round 1 went unattempted in my window. A wider attempt
  (`MUTATION_JOBS=3 MUTATION_BUDGET_S=900`) overran the `timeout 840` I gave it and was killed
  before it wrote a report — a measurement gap of my own making, not a code finding, and I did
  not start a third pass after the stop-editing line.
- **`cache_elements` still panics on `rows` 0.** It is `pub`, returns `u64`, and §4 dictates that
  signature, so the precondition assert is the only refusal it can offer; the *carve* is what now
  answers an error. If a later task wants the pricing helper itself to answer one, its signature
  has to change.
- **The mixer has no caller.** Nothing in `layer.zig` or `app forward` reads it, so the real-model
  gates cannot see it; its only exercise is the in-memory fixtures. Per the task, T-139 wires it.
- Zero-length rope and head dimensions remain unreachable rather than guarded:
  `weights.derived()` ranges-checks the attention lengths, and no test can reach a zero divisor in
  `shape`. I added no assert for it, since nothing in the tree can make one fire.
