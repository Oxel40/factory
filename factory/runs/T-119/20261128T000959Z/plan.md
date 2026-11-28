PLAN
## T-119: `Config.validate` checks the PLE head count against the n-gram counts

## 1. Goal

`validate` refuses a PLE block whose `head_count` is not the count its own two factors derive,
`(ngram_size - 1) * heads_per_ngram`, so every later layer that indexes a per-head array by that
count can trust it; and `check_ple_head_ranges`, which no file outside `config.zig` calls, stops
being reachable from outside, so no caller can trade its assert for a panic.

## 2. Assumptions

- The new error is named `PleHeadCountMismatch` and joins `Error` beside `PleHeadCountInvalid`,
  the two counts' two questions. The task says "an error of its own" and leaves the name.
- The guard goes after the `ngram_size` range guard (so `ngram_size - 1` cannot underflow) *and*
  after the existing arrays'-length guard, and before `check_ple_head_ranges` -- the walk. The task
  fixes the two ends of that span; the arrays' length is put first because it is the fact the walk
  needs, and a count past it is out of this runtime either way it is derived. §7 pins both orders.
- `check_ple_head_ranges` becomes private. `grep -rn check_ple_head_ranges src` at `8dfa1c5` answers
  four lines, all in `src/model/config.zig` (the definition, the `validate` call, and two doc
  comments) and one test alias in `src/model/config_test.zig`; nothing else in `src/` needs it, so
  the task's second branch applies and its assert keeps a caller that has run the guards.
- The product is computed in `u64`, not `u32`: `*` on two `u32` traps on overflow, and a wrapped
  product could land on the declared count. Both operands widen before the multiply.
- The fixture shape a test may not break: `hand_config()`'s PLE group moves to `ngram_size` 3,
  `heads_per_ngram` 3, `head_count` 6, which is one derivation. The task's third bullet asks for
  exactly that ("fix fixtures that carry an inconsistent set"), and T-109's own baseline fixture is
  the one it names.
- The zero-count path stays as it is: a block with `head_count == 0` returns from `validate` before
  any PLE guard, because zero is the marker `injects_ple` reads for "no PLE block", and `0` is also
  what `(anything - 1) * 0` derives. That early return is not a hole in the new guard: a block that
  names heads and a `heads_per_ngram` of 0 is refused by the new guard (§7 item 5).

## 3. Files

Three files change, all of them whole-file appendices. Nothing else in the tree moves.

| path | change | lines (base -> after) | `git diff --numstat 8dfa1c5` (scratch) | appendix |
|---|---|---|---|---|
| `src/model/config.zig` | new `Error` tag, the guard in `validate`, two doc lines, `check_ple_head_ranges` made private, one `comptime` invariant | 612 -> 624 | 15 insertions, 3 deletions | Appendix A |
| `src/model/config_test.zig` | one new test, the fixture shape, and the three tests whose fixtures carried the inconsistent set | 1520 -> 1589 | 90 insertions, 21 deletions | Appendix B |
| `src/model/weights.zig` | its PLE test fixtures made consistent, and the new refusal reached through both binder entry points | 1543 -> 1557 | 15 insertions, 1 deletion | Appendix C |

`src/model/testing.zig`, `src/ops/ple_rows.zig`, `src/gguf/*`, `build.zig`,
`build.zig.zon`, `tests/**`, `fitness/**` and `bench/**` do not change: no gate, no fixture and no
golden file there depends on a PLE count the new guard refuses. `zig build test` and
`fitness/run.sh` on the scratch tree that holds all three appendics are green (§8).

## 4. Design

### 4.1 `src/model/config.zig` -- the error, the guard, the visibility

One new tag, in `pub const Error`, after `PleHeadCountInvalid`:

```zig
    PleHeadCountMismatch, // head_count is not (ngram_size - 1) * heads_per_ngram
```

`check_ple_head_ranges` loses `pub` and nothing else about it changes -- same signature, same
precondition assert, same loop:

```zig
fn check_ple_head_ranges(ple: *const Ple) Error!void {
```

Inside `pub fn validate(config: *const Config) Error!void`, between the arrays'-length guard and
`try check_ple_head_ranges(ple)`:

```zig
    const derived: u64 = @as(u64, ple.ngram_size - 1) * @as(u64, ple.heads_per_ngram);
    if (derived != @as(u64, ple.head_count)) return error.PleHeadCountMismatch;
```

Both operands are widened before the multiply: `@as(u64, ...)` on each, so the product is a `u64`
multiply that cannot trap and cannot wrap into the `u32` the count is stored in. The comparison
widens `ple.head_count` the same way. No new constant: the limits this guard needs are the ones
already named in the file, `ple_ngram_size_max` (the n-gram guard above it) and
`ple_head_count_max` (the arrays' length, now pinned to that constant in `comptime`, §4.3).

No signature, struct field, constant or import changes anywhere else. `validate` keeps its
`Error!void` return type; the guard is an early `return error.`, never a `switch` and never an assert.

### 4.2 Why the count is the relation to check, not the two factors

`read_ple` stores `head_count` from the file and never derives it: the reference derives it from
the two factors (`src/models/qwen4exp.cpp`, `read_ple`). So a `Config` that came out of
`from_metadata` can only reach an inconsistent set if the file itself disagrees with the reference's
derivation, and a hand-built `Config` -- which is what `ple_rows_min`, `bind_layer` and the later
indexing layers consume -- reaches one whenever its holder writes the three counts by hand. The
guard prices the set, not the file: the count is what every consumer indexes by, and one the factors
do not derive is a set no model has. The file's own doc comment on `Ple.head_count` already says
"Derived, never read"; Appendix A adds the two lines that say who enforces it.

### 4.3 Assertions to add

`validate` (4 asserts after the change, 31 lines):

```zig
    assert(ple.head_count == derived); // Paired with the guard that compared the product.
```

Postcondition. The edit that would make it fire is a guard rewritten to compare something else --
`derived > head_count`, or the two factors swapped -- while the code below keeps indexing by
`head_count`. It is not the guard restated: the guard has already returned by the time this runs, so
this one speaks about the value the rest of the function's asserts and every later consumer use.

The existing `comptime` block beside `Ple` gains one invariant, in the block whose comment already
says the length "is a fact of the field types, so the compiler checks it and no input can":

```zig
    assert(no_ple.head_offsets.len == ple_head_count_max); // the cap `validate` bounds by
```

Invariant between a fixed size and the named cap. It cannot fire at run time -- no input reaches it
-- and the edit that breaks it is a field declared with another length, which the build then
rejects. It is what makes `validate`'s existing `ple.head_count <= ple.head_offsets.len` postcondition
say something about `ple_head_count_max`, the cap `src/ops/ple_rows.zig` walks to.

`check_ple_head_ranges` keeps the one assert it has (`assert(ple.head_count <=
ple.head_offsets.len);`, a precondition now guaranteed by the guard 4 lines above its only call
site) and gains none: an assert there restated `validate`'s guard, which is the shape the
`no-vacuous-asserts` gate counts.

### 4.4 Invariants that follow

After `validate` returns without an error, for any `Config`:

1. `ple.head_count == 0`, or the block passed every PLE guard.
2. `2 <= ple.ngram_size <= ple_ngram_size_max` (8).
3. `ple.head_count == (ple.ngram_size - 1) * ple.heads_per_ngram`, as `u64` products.
4. `ple.head_count <= ple.head_offsets.len == ple.head_vocab_sizes.len == ple_head_count_max` (64).
5. `ple.layers < config.block_count`, and every `head_offsets[h] + head_vocab_sizes[h]` for
   `h < head_count` is `<= ple_head_range_max` with `head_vocab_sizes[h] != 0`.

2 to 4 are what `src/model/weights.zig`'s `dimension_range` and `ple_rows_min` and the later
indexing layers price and index by. Nothing in `src/` may assume 3 today; after this change every
consumer may, and §9 says the implementer must not start writing that assumption into new code.

## 5. Template

The product code copies the shape of `src/model/config.zig:check_ple_counts`, which already states
this exact relation for the file path (`const heads: u64 = @as(u64, ngram_size - 1) * @as(u64,
heads_per_ngram);`), including the widening and the reason the n-gram guard comes first. The new
guard is that function's question asked of a `Config` the file did not build.

| new thing | copy the structure of |
|---|---|
| the guard in `validate` | `src/model/config.zig:check_ple_counts` (the `u64` product, the guard order, its two asserts) |
| the new error tag | the tags above it in `pub const Error`, one per line with a trailing `//` gloss |
| the new test | `src/model/config_test.zig:"the PLE head count is bounded by the length of the two arrays it indexes"` -- `hand_config()`, then one field broken, then `expect_refuses` / `try validate` |
| the order cases | `src/model/config_test.zig:"the PLE guards refuse each other's neighbour, in the order validate runs them"` -- one config per adjacent guard pair |
| the binder cases | `src/model/weights.zig:"a PLE head table the config refuses is never priced"` -- `Binder.init(...).derived()` and `fix_bind_layer(...)` |

Appendix A, B and C are the compiled files, so the implementer pastes rather than writes; the table
says where each piece came from for a reviewer comparing the diff.

## 6. Steps

The base is `8dfa1c5` (`git rev-parse --short HEAD` at the task base). Every "before" measurement
below names that hash, because after the appendices are applied `HEAD` is the changed tree.

1. Paste Appendix A over `src/model/config.zig`. Check `zig build` exits 0, and that the visibility
   change is in: `grep -c 'pub fn check_ple_head_ranges' src/model/config.zig` prints `0`, and
   `grep -c 'PleHeadCountMismatch' src/model/config.zig` prints `2` (the tag, the guard).
2. Paste Appendix B over `src/model/config_test.zig`. Check the test module no longer names the
   private function: `grep -n 'check_ple_head_ranges' src/model/config_test.zig` prints nothing.
3. Paste Appendix C over `src/model/weights.zig`.
4. `zig fmt --check src build.zig` exits 0 (it does not wrap comments: no line over 100 columns may
   be added, so `awk 'length > 100' src/model/config.zig src/model/config_test.zig
   src/model/weights.zig` prints nothing).
5. `zig build test` exits 0. Read the exit code, not the log's `failed command:` lines; use a fresh
   `ZIG_LOCAL_CACHE_DIR` if the run must print its `N/N steps succeeded` line.
6. `fitness/run.sh . /tmp/fitness` -- every gate passes, and the numbers land where §8's
   `fitness-prediction` block says. `symbols_bad` stays 2 and `line_citations` stays 347.
7. The mutation pass the round prompt shows, over the three changed files against `8dfa1c5`, once,
   as one call. Any survivor gets a test named or a claim appended with `cat >>` to
   `tests/equivalent_mutants.jsonl`.
8. `fitness/run.sh`'s `real-model-inspect` row covers the real model. To see it directly:
   `zig build run --prefix "$TMPDIR/zig-out" -- inspect <first-shard>` prints the same PLE counts
   the base prints -- `ngram_size 4`, `heads_per_ngram 3`, `head_count 9` -- because `read_ple`
   already stored the product (§4.2). Measured at the base and in the scratch tree (§8).

## 7. Tests

One new test, and three existing tests whose fixtures were the inconsistent set. All of it is in
Appendix B; `src/model/weights.zig`'s binder test gains the two entry points of item 10.

1. `a PLE head count its two factors do not derive is refused, and one they do is not` -- the two
   sides of the task's first acceptance bullet, through `validate` alone.
   - `head_count` 5 and 7 against the baseline's derived 6, one loop, each through `expect_refuses`
     with `error.PleHeadCountMismatch`: one below and one above, and the baseline's own
     `ngram_size`/`heads_per_ngram` untouched, so nothing else about the config changed.
   - Four accepted shapes, three literals each (`ngram`, `heads_per_ngram`, `head_count`), each
     passing `try validate`: `(3, 3, 6)` the baseline, `(2, 6, 6)`, `(4, 2, 6)`, `(3, 4, 8)`. Same
     count from three different factorisations, and a second count from a fourth, so a product that
     swapped its operands, took `heads_per_ngram - 1`, or added the two counts refuses at least one
     row that the file's own derivation accepts.
   - `heads_per_ngram = 0` with `head_count = 6`: `PleHeadCountMismatch`. The zero-factor boundary,
     and the case that says the guard does not treat a zero factor as the "no PLE block" marker.
   - `heads_per_ngram = std.math.maxInt(u32)` with `head_count = 6`: `PleHeadCountMismatch`. The
     product is `8_589_934_590`, which a `u32` multiply traps on and a `u32` product could wrap onto
     6; this is the input that makes the widening load-bearing rather than defensive.
2. `the PLE head count is bounded by the length of the two arrays it indexes` (extended) -- the
   negative space of the new guard: a count the factors *do* derive, refused by the arrays alone.
   - `heads_per_ngram = 32` with `head_count = ple_head_count_max` (64): accepted, the arrays'
     length at it, and consistent.
   - `head_count` 65 and 100 (loop): `PleHeadCountInvalid`.
   - new `heads_per_ngram = 33`, `head_count = 66`: `PleHeadCountInvalid`. Consistent and still
     refused, which is what keeps the new guard from swallowing the length guard's error.
3. `the PLE n-gram size is refused outside the range the op implements, at both bounds` (extended)
   -- the underflow half of the task's second acceptance bullet.
   - `ngram_size` 0, 1 and 9 against the baseline's 3 factors: `PleNgramSizeInvalid` for all three,
     never `PleHeadCountMismatch`. 0 and 1 are the inputs that would underflow
     `ngram_size - 1`, and 9 is the other end; the literals are the point, so moving
     `ple_ngram_size_max` moves no input along with them.
   - the two accepted bounds now carry their own factors: `(2, 6, 6)` and `(8, 3, 21)` pass
     `validate`. A `ngram_size` bound test that left the count alone would fail on the new guard,
     which is what makes this half of the change visible in a test name.
4. `the PLE guards refuse each other's neighbour, in the order validate runs them` (extended) -- two
   new junctions, so the new guard has an error on each side of itself:
   - `head_count = 65` (past both arrays and not the derived count): `PleHeadCountInvalid`, the
     length guard answering first.
   - `heads_per_ngram = 30` with `head_count = ple_head_count_max` (60 derived against 64 declared)
     and `layers = 6` (`block_count`, so the layer guard would refuse too):
     `PleHeadCountMismatch`, the new guard answering before the layer one.
   - the four existing junctions are unchanged, and `head_count = 100` with `layers = 6` still
     answers `PleHeadCountInvalid`.
5. `a PLE head size past the row index is refused before that sum is taken` (rewritten) -- the
   acceptance bullet "no input reaches a panic in `check_ple_head_ranges`", in its error half. The
   `Ple` assembled field by field and handed to the private guard is gone: the pair now comes as a
   `Config` (`head_offsets[0] = ple_head_range_max`, `head_vocab_sizes[0] = maxInt(u64)`) through
   `expect_refuses(huge, error.PleHeadRangeInvalid)`, because `validate` is the only entry point a
   caller has to that walk. `expectEqual(@as(u32, 6), huge.ple.head_count)` pins that the walk runs
   over the baseline's six heads and stops at the offending one, not at a one-head block.
6. `hand_config()` (helper): `ngram_size = 3`, `heads_per_ngram = 3`, `head_count = 6`. Its closing
   `try validate(&config)` is the precondition that the baseline passes every guard the tests below
   break, so the fixture cannot stay inconsistent: at the base it was `4, 3, 6`, and
   `(4 - 1) * 3 = 9`.
7. The `src/model/config_test.zig` alias line `const check_ple_head_ranges =
   config_module.check_ple_head_ranges;` is deleted with its only use. After the change
   `grep -n check_ple_head_ranges src/model/config_test.zig` prints nothing; in the same tree
   `grep -rn check_ple_head_ranges src` answers four lines, all in `src/model/config.zig` --
   `:205` and `:214` doc comments, `:402` `fn check_ple_head_ranges(ple: *const Ple) Error!void {`,
   `:579` `try check_ple_head_ranges(ple);`.
8. `src/model/weights.zig`, `a PLE head table the config refuses is never priced` (extended) -- the
   new refusal named twice, once per binder entry point:
   - `no_shape.ple.heads_per_ngram = 3` against the fixture's `head_count = 2` and `ngram_size = 2`,
     through `Binder.init(&no_shards, &no_shape).derived()`:
     `expectError(error.PleHeadCountMismatch, ...)`.
   - the same config through `fix_bind_layer(fix_all, &no_shape, 0)`:
     `expectEqual(@as(?Error, error.PleHeadCountMismatch), refused_shape.reason)`.
   - `full_heads.ple.heads_per_ngram = 64` with `head_count = 64`, and `heads_per_ngram = 1` in the
     two single-head fixtures (`wrapped`, `at_rows`): the fixture states a real shape rather than a
     count that matches no model.
9. Negative space that is deliberately *not* a test: no input reaches
   `assert(ple.head_count <= ple.head_offsets.len)` inside `check_ple_head_ranges`, because its only
   call is 4 lines after `if (ple.head_count > ple.head_offsets.len) return
   error.PleHeadCountInvalid;` in `validate` (the guard is `src/model/config.zig:570`, the call is
   `:579`), and the function is no longer reachable from outside the file. A test that tried to trip
   it would have to call a private function.
10. Seven variants of the new guard were planted one at a time in the scratch tree and each one made
    `zig build test` fail, so the tests above are the kill set, measured rather than argued:
    swapped operands (`(heads_per_ngram - 1) * ngram_size`) -- 26 failures; `derived >` instead of
    `!=` -- 1 failure and 1 crash (the postcondition assert fires); `+` instead of `*` -- 46; no
    `- 1` -- 46; the guard deleted -- the unit-test step failed, 26 of 29 steps succeeding; `const derived: u32 = (ple.ngram_size - 1) *
    ple.heads_per_ngram` -- 1 crash (the `u32` multiply traps on the `maxInt(u32)` input); the
    `ngram_size < 2` clause dropped from the guard above -- 1 crash (the subtraction underflows).
    Changing only `pub` to private plants no behaviour the tests could tell apart; if the mutation
    pass reports one, it is an equivalent mutant on its face.

## 8. Fitness risks

Every number below is this session's run on the scratch tree that holds all three appendices
(`fitness/run.sh <scratch> <out>`), against the task base `8dfa1c5`. The base column is the same
commands run on an unmodified copy of the base tree, except where the table's `previous` column is
the merged history line for T-110.

| gate (manifest op) | metric | base | after | threshold | risk and how the plan avoids it |
|---|---|---|---|---|---|
| function-length `<= 70` | `fn_lines_max` | 69 | 69 | 69 of 70 | The longest function in the tree is `weights.zig:derived` at 69 lines, one line under the cap. Appendix C adds 15 lines only inside `a PLE head table the config refuses is never priced` and one doc line to the `fix_config` helper: nothing inside `derived`. `validate` itself goes from 30 to 31 lines. |
| line-length `<= 100` | `line_length_max` | 100 | 100 | hard at 100 | `zig fmt` wraps nothing, so every dictated comment line was measured: `awk 'length > 100'` over the three files prints nothing. Two draft lines at 101 and 102 columns were rewritten before the plan was saved. |
| assertion-density `>= 2` | `assert_density` | 2.1298701298701297 | 2.133116883116883 | `asserts` 683 -> 684, over `density_functions` 308 unchanged | One assert added, in `validate`'s postconditions. No assert is written to reach the density: the `check_ple_head_ranges` precondition assert is left as the single assert it already is, because restating `validate`'s guard there is the shape the next row counts. |
| no-vacuous-asserts `<= 0` | `vacuous_asserts` | 0 | 0 | hard zero | The new postcondition is not the guard two lines up: §4.3 names the edit (a comparison rewritten, factors swapped) that makes it fire while the code below keeps indexing by `head_count`. Measured 0 with the analyzer's own `vacuous` list, empty. |
| tests-never-shrink `no_decrease` | `tests` | 537 | 538 | never decreases | One new test declaration; nothing deleted. The rewritten test keeps its name and its assertions, and the deleted two lines are the alias and the private call inside it. |
| no-history-comments `<= 0` | `history_refs` | 0 | 0 | hard zero | The gate rejects task ids, mutants, roles, task documents and quoted declarations in `src/` comments. Two draft comment lines named a mutant and were rewritten before saving; the appended text measures 0. |
| citations-never-grow `<= 0` | `citations_bad` | 0 | 0 | hard zero (both from the scratch run and the analyzer over the whole tree) | No `path:N` citation is dictated anywhere in the appendices. |
| line-citations-never-grow `no_increase` | `line_citations` | 347 | 347 | may not grow | The two new `Ple.head_count` doc lines cite the reference by file and function, as the line above them already does; no new `path.ext:N` form. |
| symbols-never-grow `no_increase` | `symbols_bad` | 2 | 2 | may not grow | The two existing hits (`src/cli/inspect.zig:134 dual_hidden_size`, `src/model/testing.zig:248 ple_n_head`) are in files this change does not touch. Every backticked name the appendices add -- `validate`, `read_ple`, `check_ple_counts`, `check_ple_head_ranges`, `ple_head_count_max`, `head_offsets`, `injects_ple`, `dimension_range`, `ple_rows_min` -- exists in the tree after the change. |
| comment-ratio `<= 0.38` | `comment_ratio` | 0.372 | 0.373 | 0.38 | 0.007 of headroom left. The appendices add ~20 comment lines to 29k; §9 forbids a comment the plan did not dictate, and the implementer must not answer a review point by writing more. |
| tests `== 1`, format `== 1`, build `== 1` | `test_ok`, `fmt_ok`, `build_ok` | 1 | 1 | 1 | Scratch run: all three 1. The unit test step holds 374 tests -- the count every §7 item 10 build printed -- and `zig fmt --check src build.zig` exits 0. |
| fuzz `== 1`, fuzz-tests `no_decrease` | `fuzz_ok`, `fuzz_tests` | 1, 6 | 1, 6 | 1, never fewer | `read_ple` still derives the count, so a fuzzed file cannot reach the new guard with an inconsistent set; the fuzz step passes. `fuzz_edges` is advisory (`track`) and moved 844 -> 820 between the merged history line and this run; that count follows how warm the fuzz corpus in the Zig cache is, and chasing it is out of scope (§9). |
| golden-regen `== 1`, real-model-inspect `== 1` | `golden_regen_ok`, `inspect_real_ok` | 1, 1 | 1, 1 | 1 | The real model's declared counts already satisfy the guard: `read_ple` stores the product rather than the file's count (§4.2), so the parse path cannot be the one that disagrees. Both rows pass in the scratch run, which regenerates the goldens and runs `inspect` on the 83.6 GB pair. |
| mutation rows (`no-surviving-mutants <= 0`, advisory score, planted, equivalent) | `mutants_survived`, `mutants_planted` | 0, 0 | not run | survived 0 | The mutation pass is the evaluator's, and the scratch run left `FITNESS_MUTATION_BASE` unset, so the rows read `-`. §7 item 10 is the hand-run equivalent: seven variants of the new guard, each killed. The one change no test can score is `pub` to private -- a visibility edit that alters no behaviour, the class the round may claim in `tests/equivalent_mutants.jsonl`. |
| size `track` | `loc` | 28919 | 29014 | advisory | +95 lines of Zig, 95 of them tests and comments. |

```fitness-prediction
{"fn_lines_max": 69, "line_length_max": 100, "assert_density": 2.133116883116883, "asserts": 684, "density_functions": 308, "tests": 538, "loc": 29014, "files": 64, "functions": 400, "vacuous_asserts": 0, "history_refs": 0, "usize_count": 0, "todo_count": 0, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "unreferenced_files": 0, "unregistered_files": 0, "alloc_untested_files": 0, "fuzz_tests": 6, "citations_bad": 0, "allocation_sites": 3, "parse_errors": 0, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "dependencies": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fuzz_ok": 1, "golden_regen_ok": 1, "inspect_real_ok": 1}
```

## 9. Out of scope

- Do not make `check_ple_head_ranges` return `PleHeadCountInvalid` for a count past the arrays: the
  task offers that or privacy, `grep -rn check_ple_head_ranges src` chose privacy, and its assert
  stays as a precondition of a private function. Do not delete the function or fold its loop into
  `validate`.
- Do not touch `check_ple_counts`, `read_ple`, `get_int_array`, the `key_reads` table, or the GGUF
  fixture builder in `src/model/config_test.zig`: the file path already stores the product
  (`ple.head_count = try check_ple_counts(ple.ngram_size, ple.heads_per_ngram);`,
  `src/model/config.zig:366`), and no golden byte changes.
- Do not move, reorder or re-space any other guard in `validate`, and do not touch the
  `head_count == 0` early return: zero is the marker `injects_ple` reads for a model with no PLE
  block, and it is the value `(ngram_size - 1) * 0` derives too, so the new guard cannot be used to
  refuse it.
- No new error tag beyond `PleHeadCountMismatch`; no new constant; no `comptime` pin of a product
  (the three counts are fields, and §4.3's one `comptime` line pins the arrays' length to
  `ple_head_count_max` and nothing else).
- No comment beyond what Appendices A to C hold, and no `path.ext:N` line citation anywhere: the
  tree is at 347 of a may-not-grow gate, and the two new doc sentences name the reference by file
  and function only.
- Do not edit `tests/equivalent_mutants.jsonl` except by appending a claim with `cat >>`. Its line
  22 names `check_ple_head_ranges` inside the reason for a `weights.zig` boundary mutant; that
  entry stays exactly as it is -- the name still exists in `config.zig` after the change.
- Do not touch `src/ops/ple_rows.zig`, `src/model/testing.zig`, `src/gguf/**`, `src/cli/**`,
  `src/ops/**`, `tests/golden/**`, `bench/`, `build.zig`, `build.zig.zon`, `fitness/**`,
  `docs/**`, `BACKLOG.md` or `factory/**`. Nothing there prices or indexes a PLE array by a count
  the new guard refuses: `zig build test` is green with those files at the base.
- No whole-tree mutation sweep, and no re-run of the pass the round prompt shows over files this
  change did not touch. Do not "improve" `fuzz_edges`, the fuzz corpus, or the comment ratio.
- Do not assume the new postcondition in new code: no caller may drop its own bound on `head_count`
  on the strength of §4.4, and no consumer gains a `head_count`-shaped allocation or a removed
  guard in this change. That is later work.
- No new file. Nothing is written outside `src/model/config.zig`, `src/model/config_test.zig`,
  `src/model/weights.zig`, an appended line in `tests/equivalent_mutants.jsonl`, and the round
  report.

## Appendix A: `src/model/config.zig` (whole file, 624 lines)

The file as compiled in the scratch tree: the tag, the two doc lines on `Ple.head_count`, the `comptime` line, `check_ple_head_ranges` without `pub`, and the guard and postcondition assert in `validate`.

```zig
//! The model's hyperparameters: the `qwen4exp.*` keys named in `docs/ROADMAP.md`, read out of a
//! parsed `gguf.File` into one `Config`, and the questions every later layer asks of them — which
//! mixer layer *n* runs, a full-attention one or a DeltaNet one, and the scalars of the PLE block
//! that turns a token window into the hashed n-gram embedding PLE injects. Everything above this
//! file gets its shapes from here, so
//! a wrong number here is a wrong shape everywhere: the reads are strict about types and the
//! relations between the counts are checked as operating errors, never asserted.
//!
//! `general.architecture` is checked **before** any hyperparameter is read, because a file for
//! another architecture may hold these same keys with meanings that do not apply here: refusing
//! has to come first, not after the hyperparameter keys happened to parse. The architecture key is
//! the only one read here that carries no `qwen4exp.` prefix (`docs/GGUF.md`, "Metadata").
//!
//! Integer keys may hold any of the eight GGUF integer types — the format does not fix which, and
//! this repository has seen the same key written `uint32` by one writer and `int32` by another —
//! so `get_u32` widens every one to `u64` and range-checks it before narrowing. Float keys are
//! strict `float32`, which is what the real file holds; rounding a `float64` down into a count
//! would invent a hyperparameter the file never declared.

const std = @import("std");
const assert = std.debug.assert;

const gguf = @import("../gguf/file.zig");
const gguf_metadata = @import("../gguf/metadata.zig");
const ple_rows = @import("../ops/ple_rows.zig"); // the op that consumes two of the PLE counts

const Value = gguf_metadata.Value;

/// Every way `from_metadata` can fail. Input problems are errors, never assertions: a GGUF file
/// is attacker-controlled data, and a `Config` is a plain struct a caller can assemble by hand.
/// One name per reason, so a caller can tell a missing key from a wrong kind of value.
pub const Error = error{
    MissingKey, // the key is not in the file
    UnsupportedArchitecture, // general.architecture holds another name, or not a name
    InvalidValueType, // the key is there but holds the wrong kind of value
    OutOfRange, // a number, but not one this field can hold
    HeadCountNotMultiple, // head_count not tiled by head_count_kv (including head_count_kv == 0)
    TooManyExperts, // expert_used_count > expert_count
    BlockCountNotMultiple, // block_count not tiled by full_attention_interval (including 0)
    RecurrentLayersUnsupported, // the file lists its recurrent layers one by one
    FullAttentionIntervalZero, // an interval that tiles no layer at all
    PleConvKernelZero, // a PLE conv with no window reads no tap
    PleEmbeddingLengthZero, // a PLE embedding with no width holds nothing
    PleNgramSizeInvalid, // an n-gram length the PLE op does not implement
    PleHeadCountInvalid, // a PLE head count outside what its op addresses
    PleHeadCountMismatch, // head_count is not (ngram_size - 1) * heads_per_ngram
    InvalidArrayElementType, // the array under an array key holds elements of another type
    InvalidArrayLength, // the array's element count is not the count this key must hold
    PleLayerOutOfRange, // a PLE layer index negative, or at or past `block_count`
    PleHeadRangeInvalid, // a head's offset and size do not fit the row index the gather addresses
};

/// The only architecture this runtime runs (`docs/ROADMAP.md`). Every key below is this name plus
/// a dot, which is why the name is a constant rather than a literal inside `check_architecture`.
pub const architecture_name: []const u8 = "qwen4exp";

/// The architecture key, the one key `from_metadata` reads that carries no architecture prefix.
const key_general_architecture: []const u8 = "general.architecture";

/// The key whose presence is the question "does this model have PLE layers at all".
/// `from_metadata` asks only whether the key is in the file, and `read_ple` reads the one layer
/// index it holds. The reference asks the same question before it reads any of the scalars below:
/// it counts the array (`src/models/qwen4exp.cpp:69-70`) and enters the block only when the count
/// is above zero.
pub const key_ple_layers: []const u8 = "qwen4exp.ple.layers";

/// The three PLE arrays the reference reads after the scalars: the rolling-hash multipliers, and
/// the per-head offset and size of each head's hashed-embedding table. The reference reads them
/// with its array reader, which compares the element count against the length it asked for
/// (`src/llama-model-loader.cpp:375-381`); the length of each comes from a count read above it.
pub const key_ple_layer_multipliers: []const u8 = "qwen4exp.ple.layer_multipliers";
pub const key_ple_head_offsets: []const u8 = "qwen4exp.ple.head_offsets";
pub const key_ple_head_vocab_sizes: []const u8 = "qwen4exp.ple.head_vocab_sizes";

/// The key that would name the recurrent layers one by one. The interval is the rule this runtime
/// uses, and the reference lets this list win wherever both keys are present
/// (`src/models/qwen4exp.cpp:128`), so a file that carries it is refused rather than half-read.
const key_attention_recurrent_layers: []const u8 = "qwen4exp.attention.recurrent_layers";

/// The two limits of the PLE op, named by the file that owns them: a `Config` whose PLE counts fall
/// outside them describes a block this runtime cannot address.
pub const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;
pub const ple_head_count_max: u32 = ple_rows.head_count_max;

/// How many sections `qwen4exp.rope.dimension_sections` holds. The reference reads it into a
/// `std::array<int, 4>` and requires exactly that length
/// (`src/llama-hparams.h:164`, `src/models/qwen4exp.cpp:31`). Units: sections.
pub const rope_section_count: u32 = 4;

/// How many layer indices `qwen4exp.ple.layers` may hold. The reference loops the array but refuses
/// a second PLE layer (`src/models/qwen4exp.cpp:73-77`), so this runtime reads one. Units: layers.
pub const ple_layer_count: u32 = 1;

/// The largest row index the PLE gather can address. The reference narrows the file's `uint64`
/// offset and size to a `uint32` row index and rejects a pair that does not fit
/// (`src/models/qwen4exp.cpp:115-124`), so a pair has to stay inside a signed 32-bit range.
/// Units: vocabulary rows.
pub const ple_head_range_max: u64 = std.math.maxInt(i32);

/// The element type an array key must declare for a field of Zig type `T`: `int32` for the two
/// index arrays, `uint64` for the three value arrays. Any other element type is
/// `InvalidArrayElementType`, never a conversion.
fn array_element_type(comptime T: type) gguf_metadata.ValueType {
    return switch (T) {
        i32 => .int32,
        u64 => .uint64,
        else => @compileError("config reads int32 and uint64 arrays, not " ++ @typeName(T)),
    };
}

/// One PLE metadata key and the `Ple` field it fills, in read order. The order is what makes the
/// fallback work: the optional row is the one the reference marks optional because "files written
/// before this key fall back to the EOS token" (`src/models/qwen4exp.cpp:89-90`), and the fallback
/// below substitutes the EOS id this very table reads one row above it.
const Ple_key_read = struct {
    field: []const u8,
    key: []const u8,
    optional: bool = false,
};

pub const ple_key_reads = [_]Ple_key_read{
    .{ .field = "ngram_size", .key = "qwen4exp.ple.ngram_size" },
    .{ .field = "heads_per_ngram", .key = "qwen4exp.ple.heads_per_ngram" },
    .{ .field = "conv_kernel", .key = "qwen4exp.ple.conv_kernel" },
    .{ .field = "eos_token_id", .key = "qwen4exp.ple.eos_token_id" },
    .{ .field = "image_token_id", .key = "qwen4exp.ple.image_token_id", .optional = true },
    .{
        .field = "embedding_length_per_layer_input",
        .key = "qwen4exp.embedding_length_per_layer_input", // the width of a PLE embedding
    },
};

/// One metadata key and the `Config` field it fills. The pair is written as a row rather than
/// inferred: `indexer_head_count` is `qwen4exp.attention.indexer.head_count`, and `hyper_connection
/// .count` is `hyper_connection_count`, so no rule turns one name into the other. `from_metadata`
/// reads one row per `Config` field, in field order; a field with no row here is a compile error.
const Key_read = struct { field: []const u8, key: []const u8 };

pub const key_reads = [_]Key_read{
    .{ .field = "block_count", .key = "qwen4exp.block_count" },
    .{ .field = "context_length", .key = "qwen4exp.context_length" },
    .{ .field = "embedding_length", .key = "qwen4exp.embedding_length" },
    .{ .field = "head_count", .key = "qwen4exp.attention.head_count" },
    .{ .field = "head_count_kv", .key = "qwen4exp.attention.head_count_kv" },
    .{ .field = "attention_key_length", .key = "qwen4exp.attention.key_length" },
    .{ .field = "attention_value_length", .key = "qwen4exp.attention.value_length" },
    .{ .field = "layer_norm_rms_epsilon", .key = "qwen4exp.attention.layer_norm_rms_epsilon" },
    .{ .field = "rope_dimension_count", .key = "qwen4exp.rope.dimension_count" },
    .{ .field = "rope_dimension_sections", .key = "qwen4exp.rope.dimension_sections" },
    .{ .field = "rope_freq_base", .key = "qwen4exp.rope.freq_base" },
    .{ .field = "expert_count", .key = "qwen4exp.expert_count" },
    .{ .field = "expert_used_count", .key = "qwen4exp.expert_used_count" },
    .{ .field = "expert_feed_forward_length", .key = "qwen4exp.expert_feed_forward_length" },
    .{
        .field = "expert_shared_feed_forward_length",
        .key = "qwen4exp.expert_shared_feed_forward_length",
    },
    .{ .field = "full_attention_interval", .key = "qwen4exp.full_attention_interval" },
    .{ .field = "ssm_conv_kernel", .key = "qwen4exp.ssm.conv_kernel" },
    .{ .field = "ssm_state_size", .key = "qwen4exp.ssm.state_size" },
    .{ .field = "ssm_group_count", .key = "qwen4exp.ssm.group_count" },
    .{ .field = "ssm_time_step_rank", .key = "qwen4exp.ssm.time_step_rank" },
    .{ .field = "ssm_inner_size", .key = "qwen4exp.ssm.inner_size" },
    .{ .field = "hyper_connection_count", .key = "qwen4exp.hyper_connection.count" },
    .{ .field = "hyper_connection_low_rank", .key = "qwen4exp.hyper_connection.low_rank" },
    .{ .field = "indexer_head_count", .key = "qwen4exp.attention.indexer.head_count" },
    .{ .field = "indexer_key_length", .key = "qwen4exp.attention.indexer.key_length" },
    .{ .field = "indexer_top_k", .key = "qwen4exp.attention.indexer.top_k" },
    // The PLE group's gate: the only row that does not name a `u32` or `f32` field, because the
    // group is read behind this key's presence and its value is never looked at.
    .{ .field = "ple", .key = key_ple_layers },
};

/// The PLE block: the n-gram hash that turns a token window into the hashed embedding PLE injects.
/// The reference injects it at the layers the `qwen4exp.ple.layers` array names, and refuses a list
/// of more than one (`src/models/qwen4exp.cpp:73-77`); this file reads only that array's presence,
/// so the group is read for any file that carries the key. A file with no such key has no PLE at
/// all, and this group is all zeroes; `head_count` is zero exactly then, because
/// `check_ple_counts` refuses a declared block with no heads. Every count is bounded by what
/// `src/ops/ple_rows.zig` addresses. Every field defaults to zero: that is what a `Ple` assembled
/// field by field carries, and the same starting point `read_ple` gives the struct before it reads
/// any key.
pub const Ple = struct {
    ngram_size: u32 = 0,
    heads_per_ngram: u32 = 0,
    conv_kernel: u32 = 0,
    eos_token_id: u32 = 0,
    image_token_id: u32 = 0,
    embedding_length_per_layer_input: u32 = 0,
    /// Derived, never read: `(ngram_size - 1) * heads_per_ngram`, which the reference derives the
    /// same way (`src/models/qwen4exp.cpp:95`). Zero says the file declared no PLE block.
    /// `read_ple` always stores that product; `validate` refuses a hand-built group whose count
    /// differs from it, so every consumer that indexes an array by it reads the product.
    head_count: u32 = 0,
    /// The one layer index the `qwen4exp.ple.layers` array holds, 0 when the file declares no PLE
    /// block. The reference loops that array but refuses a second entry
    /// (`src/models/qwen4exp.cpp:73-77`), and rejects an index outside `0 .. n_layer_all - 1`
    /// (`:79-81`); `read_ple` does both, so this field is always a layer of this model.
    layers: u32 = 0,
    /// One entry per n-gram position: the multiplier of the rolling hash
    /// (`src/models/qwen4exp.cpp:104,108`). Slots past `ngram_size` are zero.
    layer_multipliers: [ple_ngram_size_max]u64 = @splat(0),
    /// Per head: the first row of that head's hashed-embedding table, and how many rows it holds
    /// (`src/models/qwen4exp.cpp:105-106`). The file holds both as `uint64`;
    /// `check_ple_head_ranges` refuses a pair that does not fit the `int32` row index the gather
    /// computes (`:115-124`), so a later op can narrow them without re-checking. Slots past
    /// `head_count` are zero.
    head_offsets: [ple_head_count_max]u64 = @splat(0),
    head_vocab_sizes: [ple_head_count_max]u64 = @splat(0),
};

comptime {
    // The two per-head fields hold one entry per head, alike in length, because both are sized to
    // the same bound: the walk in `check_ple_head_ranges` reads them at one and the same index.
    // The length is a fact of the field types, so the compiler checks it and no input can.
    const no_ple: Ple = std.mem.zeroes(Ple);
    assert(no_ple.head_offsets.len == no_ple.head_vocab_sizes.len);
    assert(no_ple.head_offsets.len == ple_head_count_max); // the cap `validate` bounds by
}

/// Which kind of mixer one layer runs — the two kinds the reference sets per layer in its
/// `is_recr_impl` bitset (`src/models/qwen4exp.cpp:127-134`).
pub const Layer_kind = enum { delta_net, attention };

/// The hyperparameters of `architecture_name`, one field per row of `key_reads`, in field order.
/// No defaults: a `Config` of a real model only ever comes out of `from_metadata`, which requires
/// every key the table holds and runs `validate` over the relations and ranges below. A `Config`
/// assembled by hand is the same plain struct, so its holder owes that same `validate` call to
/// every consumer that indexes an array by one of these counts or prices a dimension from one.
/// Nothing is derived except the PLE group's head count, whose two factors the file does declare,
/// so every later layer reads what the file said.
pub const Config = struct {
    block_count: u32,
    context_length: u32,
    embedding_length: u32,
    head_count: u32,
    head_count_kv: u32,
    attention_key_length: u32,
    attention_value_length: u32,
    layer_norm_rms_epsilon: f32,
    rope_dimension_count: u32,
    /// RoPE: the four dimension sections, the real shard's `int32` array `[11, 11, 10, 0]`
    /// (`src/models/qwen4exp.cpp:31`). Their sum, 32, is half the `rope_dimension_count` of 64 this
    /// file reads; the runtime that applies them is a later task, and nothing here checks that sum.
    rope_dimension_sections: [rope_section_count]i32,
    rope_freq_base: f32,
    expert_count: u32,
    expert_used_count: u32,
    expert_feed_forward_length: u32,
    expert_shared_feed_forward_length: u32,
    full_attention_interval: u32,
    ssm_conv_kernel: u32,
    ssm_state_size: u32,
    ssm_group_count: u32,
    ssm_time_step_rank: u32,
    ssm_inner_size: u32,
    hyper_connection_count: u32,
    hyper_connection_low_rank: u32,
    indexer_head_count: u32,
    indexer_key_length: u32,
    indexer_top_k: u32,
    /// The PLE block, read as one group; the `ple` row of `key_reads` carries its gate key.
    ple: Ple,
};

/// The `Config` this file declares: architecture checked first, then one read per `Config` field
/// in field order, then the relations between them. The function owns no check of its own — every
/// guard lives in the helper it belongs to, so the order of the guards is the order of the calls
/// here: a wrong architecture answers before a missing key is noticed, and a value no `u32` holds
/// is refused before any relation looks at it. Allocates nothing; `file.bytes` outlives the result.
pub fn from_metadata(file: *const gguf.File) Error!Config {
    try check_architecture(file);
    try check_recurrent_layers(file); // the interval is the only layer rule this runtime reads
    var config: Config = undefined;
    const Rope_sections = [rope_section_count]i32; // the one array field of `Config` itself
    // Zig 0.17 gives the field names and the field types as two parallel arrays of `@typeInfo`.
    const info = @typeInfo(Config).@"struct";
    // Row `i` of the table belongs to field `i`. The walk is over the fields, so a struct field
    // with no row is an out-of-bounds row -- a compile error, never an `undefined` field -- and the
    // test below names each row's field to catch a row put at the wrong index.
    inline for (info.field_names, info.field_types, 0..) |name, field_type, index| {
        const read: Key_read = key_reads[index];
        // The field's own type picks the reader: `f32` goes to `get_f32`, every other field the
        // struct holds today is a count and goes to `get_u32`. A field of another type -- a future
        // array key such as a `[4]u32` -- is refused at the assignment below, where the value the
        // reader hands back no longer fits the field, and that is where a new reader goes. The one
        // field that is neither is the `Ple` group: its row names the key that opens a whole block.
        if (field_type == Ple) {
            comptime {
                // `read_ple` bounds the PLE layer index by `block_count`, and this walk is the read
                // order, so the row that fills `block_count` has to come before the `ple` row.
                assert(std.meta.fieldIndex(Config, "block_count").? < index);
            }
            @field(&config, name) = try read_ple(file, read.key, config.block_count);
        } else if (field_type == Rope_sections) {
            // The one array key outside the PLE block. Its length is the field's own, so a file
            // with three or five sections is refused rather than half-read.
            var sections: Rope_sections = undefined;
            try get_int_array(file, read.key, i32, &sections, rope_section_count);
            @field(&config, name) = sections;
        } else if (field_type == f32) {
            @field(&config, name) = try get_f32(file, read.key);
        } else {
            @field(&config, name) = try get_u32(file, read.key);
        }
    }
    try validate(&config); // the one place a `Config`'s counts are bounded
    // Postcondition: the walk read one key for every row of the table, in field order.
    assert(info.field_names.len == key_reads.len);
    // Reaching here means every row of the table and the architecture key were found in the file.
    assert(file.entries.len >= key_reads.len + 1);
    return config;
}

/// `general.architecture` must name `architecture_name`, and must be a string to be a name.
/// A wrong or non-string architecture is `UnsupportedArchitecture` rather than `MissingKey`: the
/// key *is* there, the file is just not for this runtime.
fn check_architecture(file: *const gguf.File) Error!void {
    const value: Value = gguf.find_metadata(file, key_general_architecture) orelse
        return error.MissingKey;
    const name: []const u8 = switch (value) {
        .string => |v| v,
        else => return error.UnsupportedArchitecture, // a number under this key is not a name
    };
    if (!std.mem.eql(u8, name, architecture_name)) return error.UnsupportedArchitecture;
    assert(name.len == architecture_name.len); // Paired: only an exact match gets this far.
    assert(std.mem.eql(u8, architecture_name, "qwen4exp")); // The constant's value, as a literal.
}

/// A file that names its recurrent layers one by one is a file this runtime cannot honour: the
/// interval is the rule here, and the reference lets the list override the interval wherever both
/// are present (`src/models/qwen4exp.cpp:128`). The check runs after the architecture and
/// before a single hyperparameter, so the refusal does not depend on the rest of the metadata.
fn check_recurrent_layers(file: *const gguf.File) Error!void {
    if (gguf.find_metadata(file, key_attention_recurrent_layers) != null) {
        return error.RecurrentLayersUnsupported;
    }
    // The two presence checks of this file must look for two different keys, and both of them must
    // name this architecture: change either constant and one of these two fires.
    assert(!std.mem.eql(u8, key_attention_recurrent_layers, key_ple_layers));
    assert(std.mem.startsWith(u8, key_attention_recurrent_layers, architecture_name ++ "."));
}

/// The PLE block, read only when the file declares PLE layers at all: `gate_key` is the key of the
/// `ple` row of `key_reads`, and its own value is never read. Every key of the block is an integer;
/// the reference reads the same six (`src/models/qwen4exp.cpp:85-91`) and turns every zero default
/// into a rejection (`:92-93`), which is what `check_ple_lengths` and `check_ple_counts` do here.
fn read_ple(file: *const gguf.File, gate_key: []const u8, block_count: u32) Error!Ple {
    var ple: Ple = std.mem.zeroes(Ple);
    if (gguf.find_metadata(file, gate_key) == null) return ple; // a model with no PLE layers
    inline for (ple_key_reads) |read| {
        if (read.optional) {
            // An absent key means a file written before the key existed; the EOS id read one row
            // above is what the reference substitutes for it.
            const image: ?Value = gguf.find_metadata(file, read.key);
            if (image == null) {
                @field(&ple, read.field) = ple.eos_token_id; // the row above, as the reference does
            } else {
                @field(&ple, read.field) = try get_u32(file, read.key);
            }
        } else {
            @field(&ple, read.field) = try get_u32(file, read.key);
        }
    }
    try check_ple_lengths(&ple);
    ple.head_count = try check_ple_counts(ple.ngram_size, ple.heads_per_ngram);
    // Postcondition: the block fits the op the layer will call -- the two limits the checks above
    // each refused outside of.
    assert(ple.ngram_size >= 2 and ple.ngram_size <= ple_ngram_size_max);
    assert(ple.head_count <= ple_head_count_max); // Paired with the check that derived it.

    // The four arrays, in the order the reference reads them
    // (`src/models/qwen4exp.cpp:71,104-106`), each with the length its own count prices. The gate
    // key is read again here, as the array it is: the check above only asked whether it exists.
    // The two per-head ranges are not checked here: `validate` takes the whole `Config`, which is
    // where every consumer of one can rely on them, and it reaches a hand-assembled `Config` too.
    var layers: [ple_layer_count]i32 = undefined; // the element type the real file carries
    try get_int_array(file, gate_key, i32, &layers, ple_layer_count);
    if (layers[0] < 0 or @as(i64, layers[0]) >= @as(i64, block_count)) {
        return error.PleLayerOutOfRange; // the reference's own bound (`qwen4exp.cpp:79-81`)
    }
    ple.layers = @intCast(layers[0]); // both halves of the guard above ran first
    assert(ple.layers < block_count); // Postcondition: the bound, in the field's own width.

    const mult = &ple.layer_multipliers;
    try get_int_array(file, key_ple_layer_multipliers, u64, mult, ple.ngram_size);
    try get_int_array(file, key_ple_head_offsets, u64, &ple.head_offsets, ple.head_count);
    try get_int_array(file, key_ple_head_vocab_sizes, u64, &ple.head_vocab_sizes, ple.head_count);
    return ple;
}

/// The bound the PLE gather needs per head: a head with no rows, an offset past the row index, a
/// size past it, or a pair whose sum passes it, names a table this runtime cannot address
/// (`src/models/qwen4exp.cpp:115-124`, where the reference narrows both `uint64` to a `uint32` row
/// index and rejects what does not fit, its size test at `:118` running before the sum at `:119`).
/// Each half is bounded on its own before the sum is taken because `+` on a `u64` traps on
/// overflow: a size past the bound answers this error rather than a panic. The bound is
/// `ple_head_range_max` rather than `maxInt(u32)`: the row index is signed. `validate` runs this
/// over the whole `Config`, so a `Config` assembled by hand is bounded the same way as one read
/// out of a file, and it has bounded `head_count` by the two fields' own length before the walk
/// below runs, which is what the assert there is paired with.
fn check_ple_head_ranges(ple: *const Ple) Error!void {
    // Precondition: the count the walk runs to is bounded by the number the fields' own length is
    // sized to, one number named in two places -- `src/ops/ple_rows.zig` and `Ple` above.
    assert(ple.head_count <= ple.head_offsets.len);
    for (0..ple.head_count) |index| {
        const offset: u64 = ple.head_offsets[index];
        const size: u64 = ple.head_vocab_sizes[index];
        if (size == 0 or offset > ple_head_range_max or size > ple_head_range_max or
            offset + size > ple_head_range_max)
        {
            return error.PleHeadRangeInvalid; // Before any op addresses a row it cannot reach.
        }
    }
}

/// The `count` elements of type `T` under `key`, in file order, into the caller's slots. Guards
/// in order: the key must exist, then it must hold an array, then the array's element type must be
/// the one this key holds, then the element count must be exactly `count` -- the reference
/// compares the length and refuses a mismatch rather than filling the first slots
/// (`src/llama-model-loader.cpp:375-381`). Nothing is decoded before all four hold. A scalar under
/// an array key is `InvalidValueType`, the answer the scalar readers give an array. The slots from
/// `count` on are zeroed, so a caller that walks the whole field stops where the file stops.
pub fn get_int_array(
    file: *const gguf.File,
    key: []const u8,
    comptime T: type,
    out: []T,
    count: u64,
) Error!void {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    if (value != .array) return error.InvalidValueType; // a scalar or a string under an array key
    const array: gguf_metadata.Array = value.array;
    if (array.element_type != array_element_type(T)) return error.InvalidArrayElementType;
    if (array.count != count) return error.InvalidArrayLength; // neither more nor fewer elements
    // Precondition: the field holds every element the count may carry. The bound comes from
    // `src/ops/ple_rows.zig` and the field's length from `Ple` above, two owners of one number.
    assert(count <= out.len);
    // Precondition, from `parse_array`: a fixed-width array's payload is element width times its
    // count, so every element slice below sits inside the file. The count guard above is what makes
    // the payload's own length the length this call reads.
    assert(array.bytes.len == @as(u64, count) * @as(u64, @sizeOf(T)));
    for (out[0..count], 0..) |*slot, index| {
        const at: u64 = index * @as(u64, @sizeOf(T));
        slot.* = std.mem.readInt(T, array.bytes[at..][0..@sizeOf(T)], .little);
    }
    @memset(out[count..], 0); // the slots the file does not fill, so a whole-field walk stops
}

/// Does PLE inject at `layer`? Exactly the layer the `qwen4exp.ple.layers` array names, and no
/// other: the reference sets its `is_ple_impl` bit for the layers of that array
/// (`src/models/qwen4exp.cpp:78-83`) and `is_ple` answers from that bitset
/// (`src/llama-hparams.cpp:277-283`), where an index at or past `n_layer_all` aborts the process.
/// Here such an index answers false, and a file whose layer index is out of range never reaches
/// this function: `read_ple` refuses it with `PleLayerOutOfRange`. A `Config` can be assembled by
/// hand as well as by `from_metadata`, so nothing here asserts -- the shape of
/// `is_full_attention`.
pub fn injects_ple(config: *const Config, layer: u32) bool {
    if (config.ple.head_count == 0) return false; // no PLE block: the marker `Ple`'s doc names
    return layer == config.ple.layers;
}

/// The two PLE lengths that cannot be zero: the conv window and the width of the embedding the
/// block makes (`src/models/qwen4exp.cpp:92-93`, each a rejection naming its own key). A key the
/// file leaves out is `MissingKey` from the read above, before either guard here.
fn check_ple_lengths(ple: *const Ple) Error!void {
    if (ple.conv_kernel == 0) return error.PleConvKernelZero;
    if (ple.embedding_length_per_layer_input == 0) return error.PleEmbeddingLengthZero;
    assert(ple.conv_kernel > 0); // Paired with the guard above.
    // Paired with the other guard of this function.
    assert(ple.embedding_length_per_layer_input > 0);
}

/// The PLE head count the two counts derive, `(ngram_size - 1) * heads_per_ngram`
/// (`src/models/qwen4exp.cpp:95`), and the two bounds it has to land inside. The n-gram size is
/// checked **before** the product: the reference derives first (`:95`) and bounds after (`:97`,
/// `:100`), so there an n-gram of 0 wraps the subtraction into a huge count, where here the same
/// subtraction would stop the process. The product is taken wide, so `heads_per_ngram` cannot
/// overflow it either.
fn check_ple_counts(ngram_size: u32, heads_per_ngram: u32) Error!u32 {
    if (ngram_size < 2 or ngram_size > ple_ngram_size_max) return error.PleNgramSizeInvalid;
    const heads: u64 = @as(u64, ngram_size - 1) * @as(u64, heads_per_ngram);
    if (heads == 0 or heads > ple_head_count_max) return error.PleHeadCountInvalid;
    const head_count: u32 = @intCast(heads);
    assert(@as(u64, head_count) == heads); // Postcondition: the narrowing to `u32` lost nothing.
    assert(heads % @as(u64, ngram_size - 1) == 0); // Invariant: the heads split into whole n-grams.
    return head_count;
}

/// The `u32` under `key`, from any of the eight GGUF integer types. Guards in order: the key must
/// exist, then its type must be an integer, then the value must fit a `u32` — the bound is
/// on the widened value, **before** any narrowing, so truncation can never smuggle a too-large
/// number past it. A negative signed value is `OutOfRange` at `widen_signed`, before the bound.
fn get_u32(file: *const gguf.File, key: []const u8) Error!u32 {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    const widened: u64 = switch (value) {
        .uint8 => |v| v,
        .uint16 => |v| v,
        .uint32 => |v| v,
        .uint64 => |v| v,
        .int8 => |v| try widen_signed(i8, v),
        .int16 => |v| try widen_signed(i16, v),
        .int32 => |v| try widen_signed(i32, v),
        .int64 => |v| try widen_signed(i64, v),
        else => return error.InvalidValueType, // bool, string, array, float32, float64: no count
    };
    if (widened > std.math.maxInt(u32)) return error.OutOfRange; // Before any narrowing.
    const count: u32 = @truncate(widened);
    assert(@as(u64, count) == widened); // The narrowing lost no bit.
    assert(widened <= 4_294_967_295); // The bound as a literal, not as the guard above.
    return count;
}

/// A signed GGUF integer as a `u64`. Zig 0.17's `@truncate` refuses a signed operand and
/// `@intCast` of a negative is undefined rather than an error, so the sign is checked as an
/// operating error first: a negative count is corrupt input, not a programmer error.
fn widen_signed(comptime T: type, value: T) Error!u64 {
    comptime {
        assert(@typeInfo(T) == .int); // Only the four signed GGUF types reach this.
        assert(@typeInfo(T).int.signedness == .signed); // Paired: unsigned never widens here.
    }
    if (value < 0) return error.OutOfRange; // Before the cast: a negative one is UB.
    const widened: u64 = @intCast(value);
    assert(widened <= std.math.maxInt(i64)); // Postcondition: non-negative, sign-extended.
    return widened;
}

/// The `float32` under `key`, strictly: an integer or a `float64` under a float key is refused
/// rather than converted. Both hyperparameters of this kind are positive and finite in the
/// models this runtime loads, so a zero, negative, NaN or infinite one is `OutOfRange`.
/// The test `!(number > 0.0)` catches NaN on the same line as zero and the negatives.
fn get_f32(file: *const gguf.File, key: []const u8) Error!f32 {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    const number: f32 = switch (value) {
        .float32 => |v| v,
        else => return error.InvalidValueType, // only float32 is a hyperparameter here
    };
    if (!(number > 0.0) or !std.math.isFinite(number)) return error.OutOfRange;
    assert(number > 0.0); // Postcondition, paired with the guard above.
    assert(std.math.isFinite(number)); // Paired: the other half of the same guard.
    return number;
}

/// Every relation and range a `Config` must satisfy, in the one place they are checked. All
/// operating errors, never assertions: a `Config` from a corrupt file is bad input, and a caller
/// that assembles one by hand can put any number in it, so a consumer that indexes an array by a
/// config count, or multiplies counts into a dimension, relies on this having run. Guards in
/// order: the three `u32` relations first, because a `Config` that declares no PLE block returns
/// at its zero head count and still has to satisfy them; then the PLE group, whose zero head count
/// is the marker `injects_ple` reads for a model with no PLE block at all -- `read_ple` zeroes the
/// whole group in that case, so a block with no heads has no range of its own left to bound.
/// `from_metadata` calls this last, over the `Config` it read; the bounds `read_ple` sets on its
/// own numbers are the same ones earlier, because the counts there price the length of the array
/// read after them.
pub fn validate(config: *const Config) Error!void {
    if (!divides(config.head_count, config.head_count_kv)) return error.HeadCountNotMultiple;
    if (config.expert_used_count > config.expert_count) return error.TooManyExperts;
    if (!divides(config.block_count, config.full_attention_interval)) {
        return error.BlockCountNotMultiple;
    }
    const ple: *const Ple = &config.ple;
    if (ple.head_count == 0) return; // no PLE block: the marker every consumer reads
    try check_ple_lengths(ple);
    // The n-gram length the PLE op implements, and the length `layer_multipliers` holds slots for.
    if (ple.ngram_size < 2 or ple.ngram_size > ple_ngram_size_max) {
        return error.PleNgramSizeInvalid;
    }
    // The head count indexes the two per-head arrays, so it is bounded by their own length before
    // any walk of them runs.
    if (ple.head_count > ple.head_offsets.len) return error.PleHeadCountInvalid;
    // The count is the one the two factors the file declares derive. `read_ple` stores only that
    // product, so this guard is a hand-built `Config`'s: every later layer sizes and indexes its
    // per-head arrays by `head_count`, and a count no `(ngram_size - 1) * heads_per_ngram` gives
    // is a set of counts no model has. The product is taken in `u64` because `*` on a `u32` traps,
    // and the subtraction is safe because the n-gram guard above refused everything below 2.
    const derived: u64 = @as(u64, ple.ngram_size - 1) * @as(u64, ple.heads_per_ngram);
    if (derived != @as(u64, ple.head_count)) return error.PleHeadCountMismatch;
    if (ple.layers >= config.block_count) return error.PleLayerOutOfRange; // a layer of this model
    try check_ple_head_ranges(ple);
    // Postcondition: the two arrays a consumer indexes by `head_count` hold the slots it names.
    assert(ple.head_count <= ple.head_offsets.len);
    assert(ple.layers < config.block_count); // Paired with the guard, in the field's own width.
    assert(ple.ngram_size <= ple.layer_multipliers.len); // the other array these counts price
    assert(ple.head_count == derived); // Paired with the guard that compared the product.
}

/// Does `group` tile `count` exactly? The zero guard comes first **because it divides next**:
/// a `head_count_kv` or `full_attention_interval` of zero is corrupt input, and dividing by it
/// would stop the process instead of reporting it. Multiplication replaces `%` so the remainder
/// question is asked in the direction the model uses: `count` split into `groups` of `group`.
fn divides(count: u32, group: u32) bool {
    if (group == 0) return false; // Before the division below.
    const groups: u32 = count / group;
    assert(groups <= count); // Groups of at least one never outnumber the total.
    assert(groups * group <= count); // The groups fit inside the count, so no overflow either.
    return groups * group == count; // Exact tiling, nothing left over.
}

/// Which kind of mixer `layer` runs: the same answer `is_full_attention` gives, as a value rather
/// than a `bool`, and the same recurrence `(layer + 1) % full_attention_interval == 0`
/// (`src/models/qwen4exp.cpp:128-133`). `layer` is a zero-based index, not a one-based count —
/// the `+ 1` inside `is_full_attention` is what turns it into one. An interval of 0 is refused here
/// rather than answered `.delta_net`, because `validate` rules it out of every `Config` this file
/// hands back and an interval that tiles nothing has no kind to name.
pub fn layer_kind(config: *const Config, layer: u32) Error!Layer_kind {
    if (config.full_attention_interval == 0) return error.FullAttentionIntervalZero;
    assert(config.full_attention_interval != 0); // Paired with the guard: 0 is never answered.
    return if (is_full_attention(config, layer)) .attention else .delta_net;
}

/// Is `layer` one of the full-attention layers? Every `full_attention_interval`-th layer, going
/// from one: layer 3 with interval 4, so the real model's 48 blocks hold 12 of them
/// (`docs/ROADMAP.md`). The sum is one bit wider than `layer`, because `layer` may be
/// `maxInt(u32)` and a `u32` `+ 1` there would panic; the interval is zero-checked because a
/// `Config` can be assembled by hand, not only by `from_metadata`.
pub fn is_full_attention(config: *const Config, layer: u32) bool {
    const interval: u64 = config.full_attention_interval;
    if (interval == 0) return false; // No interval divides; refuse rather than trap.
    const ordinal: u64 = @as(u64, layer) + 1; // 1-based: layer 0 is the first layer.
    assert(ordinal > @as(u64, layer)); // Cannot wrap: one bit wider than `layer`.
    const group: u64 = ordinal % interval;
    assert(group < interval); // A real remainder, for a non-zero interval.
    return group == 0;
}
```

## Appendix B: `src/model/config_test.zig` (whole file, 1589 lines)

The file as compiled in the scratch tree: the deleted alias, the `hand_config` shape, the rewritten range-walk test, the extended array-length, n-gram and junction tests, and the new test.

```zig
//! The tests of `config.zig`: every one builds a metadata-only GGUF with the fixture of
//! `testing.zig`, parses it with `gguf/file.zig`, and asks `config.zig` the question under test,
//! so what reaches `from_metadata` is a file this repository's own writer wrote and its own reader
//! read back. Each test declares its own `fixture_buffer_bytes` buffer and keeps it alive as long
//! as it holds the `File`: `gguf.parse` copies no bytes, so every key and string value it hands
//! back is a view into that buffer.
const std = @import("std");

const gguf = @import("../gguf/file.zig");
const gguf_metadata = @import("../gguf/metadata.zig"); // test-only: the values these tests write
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the padding rule

const config_module = @import("config.zig"); // the reader every test below calls
const model_testing = @import("testing.zig"); // the fixture every test below builds on

const Value = gguf_metadata.Value;
const Config = config_module.Config;
const Error = config_module.Error;
const Ple = config_module.Ple;
const Layer_kind = config_module.Layer_kind;
const from_metadata = config_module.from_metadata;
const injects_ple = config_module.injects_ple;
const layer_kind = config_module.layer_kind;
const is_full_attention = config_module.is_full_attention;
const get_int_array = config_module.get_int_array;
const validate = config_module.validate; // the function every test in the block below calls
const ple_head_count_max = config_module.ple_head_count_max;
const key_ple_layers = config_module.key_ple_layers;
const key_ple_layer_multipliers = config_module.key_ple_layer_multipliers;
const key_ple_head_offsets = config_module.key_ple_head_offsets;
const key_ple_head_vocab_sizes = config_module.key_ple_head_vocab_sizes;
const key_reads = config_module.key_reads;
const ple_key_reads = config_module.ple_key_reads;
const ple_head_range_max = config_module.ple_head_range_max;
const ple_ngram_size_max = config_module.ple_ngram_size_max;
const Spec = model_testing.Spec;
const Fixture = model_testing.Fixture;
const build_fixture = model_testing.build_fixture;
const parse_fixture = model_testing.parse_fixture;
const write_array_entry = model_testing.write_array_entry;
const fixture_buffer_bytes = model_testing.fixture_buffer_bytes;
const fixture_specs = model_testing.fixture_specs;
const array_specs = model_testing.array_specs;
const arrays_named_by_reads = model_testing.arrays_named_by_reads;
const fixture_bytes = model_testing.fixture_bytes;
const fixture_infos_end = model_testing.fixture_infos_end;
const spec_bytes = model_testing.spec_bytes;
const spec_row = model_testing.spec_row;
const table_u32 = model_testing.table_u32;
const has_fixture_key = model_testing.has_fixture_key;

test "the parsed fixture's keys and values view the caller's own buffer" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);

    // `gguf.parse` copies no bytes, so every key and string value must sit inside the buffer the
    // test owns. A pointer outside this span means a fixture helper wrote its bytes into a frame
    // of its own — memory that is dead by the time `from_metadata` reads the key back, which is
    // how a missing-key test could pass for the wrong reason.
    const low: u64 = @intFromPtr(&buffer);
    const high: u64 = low + fixture_buffer_bytes; // the caller's span, from its own address
    for (file.entries) |entry| {
        const key_start: u64 = @intFromPtr(entry.key.ptr);
        try std.testing.expect(key_start >= low); // the key starts inside the buffer ...
        try std.testing.expect(key_start + @as(u64, entry.key.len) <= high); // ... and ends there
    }
    const architecture: Value = gguf.find_metadata(&file, "general.architecture").?;
    const name_start: u64 = @intFromPtr(architecture.string.ptr);
    try std.testing.expect(name_start >= low); // the value the architecture name points at too
    try std.testing.expect(name_start + @as(u64, architecture.string.len) <= high);
    try std.testing.expectEqualStrings("qwen4exp", architecture.string);
}

test "the fixture's byte map moves with the fixture, and the helper's guard knows it" {
    // Both fixture helpers assert where the plain fixture's bytes end — `fixture_infos_end` of
    // header and entries, padded to `fixture_bytes` — and both switch that assert off for a
    // modified fixture. Each of the four shapes below moves the entries by a whole alignment step
    // or more, so the padded file length moves with them and a helper that left its byte-map assert
    // switched on for one of these panics. Every expected length below is priced from
    // `fixture_specs` and `array_specs`, so adding a row to either table moves it too.
    const architecture: Spec = spec_row("general.architecture");
    const architecture_bytes: u64 = spec_bytes(architecture); // the row this test drops

    // A dropped key: `general.architecture` costs 8 + 20 key bytes + 4 type id + 8 + 8 value = 48
    // bytes, so the entries stop 48 below `fixture_infos_end` and the file is that rounded up, two
    // alignment steps below the plain fixture. And a file with no architecture key misses a key.
    const dropped_infos_end: u64 = fixture_infos_end - architecture_bytes;
    const dropped_len: u64 = gguf_tensor_info.data_start(dropped_infos_end, gguf.alignment_default);
    var dropped_buffer: [fixture_buffer_bytes]u8 = undefined;
    var dropped: gguf.File = try parse_fixture(std.testing.allocator, &dropped_buffer, .{
        .omitted_key = "general.architecture",
    });
    defer gguf.deinit(&dropped, std.testing.allocator);
    try std.testing.expectEqual(dropped_len, @as(u64, dropped.bytes.len)); // 48 bytes shorter
    try std.testing.expectError(error.MissingKey, from_metadata(&dropped)); // every key is required

    // A longer architecture name: the value grows from 16 bytes (a `u64` length plus "qwen4exp")
    // to 48 (a length plus 40 bytes), so the entries end 32 bytes above the plain fixture's and the
    // file is that rounded up, one alignment step *above* `fixture_bytes`. The name is still not
    // this runtime's.
    const other_name: []const u8 = "qwen4exp-not-the-architecture-and-longer"; // 40 bytes, 32 more
    const renamed: Spec = .{ .key = architecture.key, .value = .{ .string = other_name } };
    const longer_infos_end: u64 = fixture_infos_end - architecture_bytes + spec_bytes(renamed);
    const longer_len: u64 = gguf_tensor_info.data_start(longer_infos_end, gguf.alignment_default);
    var longer_buffer: [fixture_buffer_bytes]u8 = undefined;
    var longer: gguf.File = try parse_fixture(std.testing.allocator, &longer_buffer, .{
        .replaced_key = "general.architecture",
        .replacement = .{ .string = other_name },
    });
    defer gguf.deinit(&longer, std.testing.allocator);
    try std.testing.expectEqual(longer_len, @as(u64, longer.bytes.len)); // the 32-byte growth
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&longer));

    // The same move through the fixture's *second* replacement, which no other test combines with
    // a length change: both helpers must keep their byte-map assert switched off for it too.
    var second_buffer: [fixture_buffer_bytes]u8 = undefined;
    var second: gguf.File = try parse_fixture(std.testing.allocator, &second_buffer, .{
        .replaced_key2 = "general.architecture",
        .replacement2 = .{ .string = other_name },
    });
    defer gguf.deinit(&second, std.testing.allocator);
    try std.testing.expectEqual(longer_len, @as(u64, second.bytes.len)); // the same length again
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&second));

    // A broken array row in the fixture's *second* break slot, on its own. The derived head count
    // prices this row, so writing its 16 sizes as `int32` rather than `uint64` takes away half a
    // row: the entries stop 64 bytes below `fixture_infos_end` and the file is that rounded up,
    // two alignment steps below `fixture_bytes`. The row now carries the wrong element type.
    const head_count_of_fixture: u64 = (table_u32("qwen4exp.ple.ngram_size") - 1) *
        table_u32("qwen4exp.ple.heads_per_ngram"); // the derived head count, (3 - 1) * 8
    const halved_infos_end: u64 = fixture_infos_end - head_count_of_fixture * 4; // 8 bytes to 4
    const halved_len: u64 = gguf_tensor_info.data_start(halved_infos_end, gguf.alignment_default);
    var halved_buffer: [fixture_buffer_bytes]u8 = undefined;
    var halved: gguf.File = try parse_fixture(std.testing.allocator, &halved_buffer, .{
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .wrong_element_type = {} },
    });
    defer gguf.deinit(&halved, std.testing.allocator);
    try std.testing.expectEqual(halved_len, @as(u64, halved.bytes.len)); // half a row shorter
    try std.testing.expectError(error.InvalidArrayElementType, from_metadata(&halved));
}

test "the real model's hyperparameters parse into every Config field" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    const config: Config = try from_metadata(&file);

    try std.testing.expectEqual(@as(u32, 48), config.block_count);
    try std.testing.expectEqual(@as(u32, 262_144), config.context_length);
    try std.testing.expectEqual(@as(u32, 2_560), config.embedding_length);
    try std.testing.expectEqual(@as(u32, 24), config.head_count);
    try std.testing.expectEqual(@as(u32, 2), config.head_count_kv);
    try std.testing.expectEqual(@as(u32, 256), config.attention_key_length);
    try std.testing.expectEqual(@as(u32, 256), config.attention_value_length);
    try std.testing.expectEqual(@as(u32, 64), config.rope_dimension_count);
    try std.testing.expectEqual(@as(i32, 11), config.rope_dimension_sections[0]);
    try std.testing.expectEqual(@as(i32, 11), config.rope_dimension_sections[1]);
    try std.testing.expectEqual(@as(i32, 10), config.rope_dimension_sections[2]);
    try std.testing.expectEqual(@as(i32, 0), config.rope_dimension_sections[3]);
    try std.testing.expectEqual(@as(u32, 512), config.expert_count);
    try std.testing.expectEqual(@as(u32, 10), config.expert_used_count);
    try std.testing.expectEqual(@as(u32, 640), config.expert_feed_forward_length);
    try std.testing.expectEqual(@as(u32, 640), config.expert_shared_feed_forward_length);
    try std.testing.expectEqual(@as(u32, 4), config.full_attention_interval);
    try std.testing.expectEqual(@as(u32, 4), config.ssm_conv_kernel);
    try std.testing.expectEqual(@as(u32, 128), config.ssm_state_size);
    try std.testing.expectEqual(@as(u32, 16), config.ssm_group_count);
    try std.testing.expectEqual(@as(u32, 48), config.ssm_time_step_rank);
    try std.testing.expectEqual(@as(u32, 6_144), config.ssm_inner_size);
    try std.testing.expectEqual(@as(u32, 4), config.hyper_connection_count);
    try std.testing.expectEqual(@as(u32, 320), config.hyper_connection_low_rank);
    try std.testing.expectEqual(@as(u32, 4), config.indexer_head_count);
    try std.testing.expectEqual(@as(u32, 128), config.indexer_key_length);
    try std.testing.expectEqual(@as(u32, 2_048), config.indexer_top_k);

    // The two float keys as the exact f32 bit patterns the real file holds, not as approximate
    // decimals: 1e-6 is 9.999999974752427e-07 in f32, and 1e7 is 0x4B189680.
    const epsilon_bits: u32 = @bitCast(config.layer_norm_rms_epsilon);
    const freq_bits: u32 = @bitCast(config.rope_freq_base);
    try std.testing.expectEqual(@as(u32, 0x3586_37bd), epsilon_bits);
    try std.testing.expectEqual(@as(u32, 0x4B18_9680), freq_bits);
}

test "row i of `key_reads` names field i of `Config`, and the fixture holds every key" {
    // The read walk pairs row `i` of the table with field `i` of the struct, so a row put at the
    // wrong index reads the neighbouring key into the wrong field. Nothing at compile time joins
    // `Key_read.field` to the struct -- the walk reads `read.key`, never `read.field` -- so these
    // name comparisons are what a misnamed or misplaced row trips.
    const info = @typeInfo(Config).@"struct";
    try std.testing.expectEqual(info.field_names.len, key_reads.len); // one row per field, no spare
    for (key_reads, info.field_names) |read, name| {
        try std.testing.expectEqualStrings(read.field, name); // the row names this field
        try std.testing.expectEqualStrings("qwen4exp.", read.key[0..9]); // and is this model's key
        if (std.mem.eql(u8, read.field, "ple")) {
            // The gate key, and nothing else: the group's six keys belong to `ple_key_reads`.
            try std.testing.expectEqualStrings("qwen4exp.ple.layers", read.key);
        }
    }
    // The fixture holds exactly the keys this file reads, plus the architecture key: the gate key
    // in `key_reads` and the group's own keys in `ple_key_reads`.
    try std.testing.expectEqual(
        @as(u64, key_reads.len) + 1 + @as(u64, ple_key_reads.len) - arrays_named_by_reads,
        @as(u64, fixture_specs.len),
    ); // the array rows a read table does not name are not in the scalar table

    for (key_reads) |read| {
        // every key asked for is in one of the two fixture tables
        try std.testing.expect(has_fixture_key(read.key));
    }
    for (ple_key_reads) |read| {
        // the group's keys too, or its reader reads a key nobody wrote
        try std.testing.expect(has_fixture_key(read.key));
    }
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, "general.architecture")) continue;
        var asked: bool = false;
        for (key_reads) |read| {
            if (std.mem.eql(u8, read.key, spec.key)) asked = true;
        }
        for (ple_key_reads) |read| {
            if (std.mem.eql(u8, read.key, spec.key)) asked = true;
        }
        try std.testing.expect(asked); // and no row of the fixture asks for nothing
    }
}

test "a row's price is its key, its type id and its value's own width" {
    // Three prices pinned by a literal and not by the table: a `bool`, an `int64` and a 3-byte
    // string, each under the one-byte key "k" -- 8 bytes of key length, the key's own byte, a
    // value's 4-byte type id, and the value at 1, 8 and 8+3 bytes. `build_fixture` checks the same
    // function against the writer for every row the fixture writes, entry by entry.
    try std.testing.expectEqual(@as(u64, 14), spec_bytes(.{ .key = "k", .value = .{
        .bool = true,
    } })); // 8 length prefix + 1 key byte + 4 type id + 1 for a `bool`
    try std.testing.expectEqual(@as(u64, 21), spec_bytes(.{ .key = "k", .value = .{
        .int64 = -1,
    } })); // 8 + 1 + 4 + 8 for an `int64`
    try std.testing.expectEqual(@as(u64, 24), spec_bytes(.{ .key = "k", .value = .{
        .string = "abc",
    } })); // 8 + 1 + 4 + 8 length + 3 bytes of name
    // The fixture's own first row: "general.architecture" is 20 bytes, the value an 8-byte name.
    try std.testing.expectEqual(@as(u64, 48), spec_bytes(spec_row("general.architecture")));
}

test "every key of the fixture's table is required: dropping any one is MissingKey" {
    // Two rows of the table are not required: the gate key of the PLE block, whose *presence* is
    // the question and whose value is never read, and the one key the reference marks optional.
    // Both answers belong to the tests below, each naming the key it drops.
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, "qwen4exp.ple.layers")) continue;
        if (std.mem.eql(u8, spec.key, "qwen4exp.ple.image_token_id")) continue;
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        const bytes: []const u8 = try build_fixture(&buffer, .{ .omitted_key = spec.key });
        try std.testing.expect(@as(u64, bytes.len) < fixture_bytes); // the entry really vanished
        var file: gguf.File = try gguf.parse(std.testing.allocator, bytes);
        defer gguf.deinit(&file, std.testing.allocator);
        // Including `general.architecture`: a file with no architecture key misses a key, which
        // is a different answer from a file naming another architecture.
        try std.testing.expectError(error.MissingKey, from_metadata(&file));
    }
}

test "a wrong architecture is UnsupportedArchitecture, before the missing key beside it is read" {
    for ([_][]const u8{ "llama", "qwen4exp2", "Qwen4exp", "qwen4exp ", "" }) |name| {
        // `block_count` is dropped in the same file: an implementation that read every
        // hyperparameter key first would answer `MissingKey`, leaving the guard order untested.
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .omitted_key = "qwen4exp.block_count",
            .replaced_key = "general.architecture",
            .replacement = .{ .string = name },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&file));
    }

    var typed_buffer: [fixture_buffer_bytes]u8 = undefined;
    var typed: gguf.File = try parse_fixture(std.testing.allocator, &typed_buffer, .{
        .replaced_key = "general.architecture",
        .replacement = .{ .uint32 = 4 }, // the key is there; it is not a name
    });
    defer gguf.deinit(&typed, std.testing.allocator);
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&typed));
}

test "an integer key is accepted in every GGUF integer type" {
    const forty_eight = [_]Value{
        .{ .uint8 = 48 },
        .{ .int8 = 48 },
        .{ .uint16 = 48 },
        .{ .int16 = 48 },
        .{ .uint32 = 48 },
        .{ .int32 = 48 },
        .{ .uint64 = 48 },
        .{ .int64 = 48 },
    };
    for (forty_eight) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.block_count",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(@as(u32, 48), config.block_count);
        // The key this test did not touch holds the same 48: an arm that read the wrong tag would
        // have shifted every other read by the width it got wrong.
        try std.testing.expectEqual(@as(u32, 48), config.ssm_time_step_rank);
    }

    // The widest value each unsigned type holds, read back under `context_length`. Width alone is
    // not enough to pin the writer: an unsigned type written under a signed type id comes back
    // negative and is refused, so these three have to come back as the numbers they are.
    const widest = [_]struct { value: Value, want: u32 }{
        .{ .value = .{ .uint8 = 255 }, .want = 255 },
        .{ .value = .{ .uint16 = 65_535 }, .want = 65_535 },
        .{ .value = .{ .uint32 = 4_294_967_295 }, .want = 4_294_967_295 },
    };
    for (widest) |entry| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = entry.value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(entry.want, config.context_length);
    }
}

test "an integer key accepts zero in every signed GGUF type" {
    // Zero is the value `widen_signed`'s `value < 0` guard lets through: the smallest value that
    // is not negative, in each of the four signed GGUF types. `context_length` carries it because
    // it enters no relation in `validate`, so an accepted zero here is accepted by the whole of
    // `from_metadata`, not by one guard on its own. A guard weakened to `value <= 0` refuses
    // every one of the four zeros below, which is what these four pin.
    const zeros = [_]Value{
        .{ .int8 = 0 },
        .{ .int16 = 0 },
        .{ .int32 = 0 },
        .{ .int64 = 0 },
    };
    for (zeros) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(@as(u32, 0), config.context_length);
        // The key this test did not touch still holds the fixture's own 48: an arm that read the
        // wrong signed tag would have moved the reads around it.
        try std.testing.expectEqual(@as(u32, 48), config.block_count);
    }

    // One below zero, same four types: the guard stays pinned, so the four cases above are a
    // boundary and not a missing check.
    const below_zero = [_]Value{
        .{ .int8 = -1 },
        .{ .int16 = -1 },
        .{ .int32 = -1 },
        .{ .int64 = -1 },
    };
    for (below_zero) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }
}

test "an integer value no u32 holds is OutOfRange, and maxInt(u32) itself is not" {
    // `context_length` carries the boundary: it enters no relation, so an accepted value here is
    // accepted by `from_metadata`, not merely by `get_u32`.
    const too_big = [_]Value{
        .{ .uint64 = 4_294_967_296 }, // maxInt(u32) + 1
        .{ .uint64 = std.math.maxInt(u64) },
        .{ .int8 = -1 },
        .{ .int16 = -1 },
        .{ .int32 = -2_147_483_648 },
        .{ .int64 = -1 },
        .{ .int64 = std.math.maxInt(i64) },
    };
    for (too_big) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }

    var last_buffer: [fixture_buffer_bytes]u8 = undefined;
    var last: gguf.File = try parse_fixture(std.testing.allocator, &last_buffer, .{
        .replaced_key = "qwen4exp.context_length",
        .replacement = .{ .uint64 = std.math.maxInt(u32) }, // the largest accepted value
    });
    defer gguf.deinit(&last, std.testing.allocator);
    const config: Config = try from_metadata(&last);
    try std.testing.expectEqual(@as(u32, 4_294_967_295), config.context_length);
}

test "a value that is not an integer is InvalidValueType, not MissingKey" {
    const not_counts = [_]Value{
        .{ .string = "48" },
        .{ .bool = true },
        .{ .bool = false },
        .{ .float32 = 48.0 },
        .{ .float64 = 48.0 },
    };
    for (not_counts) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.block_count",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.InvalidValueType, from_metadata(&file));
    }
}

test "a float key takes a float32 only, and a positive finite one" {
    const not_floats = [_]Value{
        .{ .float64 = 1e-6 }, // the right number, the wrong width
        .{ .uint32 = 10_000_000 }, // the right value as a count
        .{ .string = "1e7" },
        .{ .bool = true },
    };
    for (not_floats) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.rope.freq_base",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.InvalidValueType, from_metadata(&file));
    }

    // The value has to be usable as well as a `float32`: a file declaring an epsilon of zero or
    // an infinite freq_base is corrupt, and `get_f32` refuses it. NaN is here because the
    // comparison that catches zero and the negatives has to catch it too.
    const unusable = [_]Value{
        .{ .float32 = 0.0 },
        .{ .float32 = -1e-6 },
        .{ .float32 = std.math.inf(f32) },
        .{ .float32 = -std.math.inf(f32) },
        .{ .float32 = @bitCast(@as(u32, 0x7fc0_0001)) }, // a quiet NaN, from its bits
    };
    for (unusable) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.attention.layer_norm_rms_epsilon",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }

    var tiny_buffer: [fixture_buffer_bytes]u8 = undefined;
    var tiny: gguf.File = try parse_fixture(std.testing.allocator, &tiny_buffer, .{
        .replaced_key = "qwen4exp.attention.layer_norm_rms_epsilon",
        .replacement = .{ .float32 = 1e-38 }, // the smallest usable value still reads
    });
    defer gguf.deinit(&tiny, std.testing.allocator);
    const small: Config = try from_metadata(&tiny);
    try std.testing.expect(small.layer_norm_rms_epsilon > 0.0);
    try std.testing.expect(small.layer_norm_rms_epsilon < 1e-6);
}

test "head_count must be a whole multiple of head_count_kv, which may not be zero" {
    var odd_buffer: [fixture_buffer_bytes]u8 = undefined;
    var odd: gguf.File = try parse_fixture(std.testing.allocator, &odd_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count",
        .replacement = .{ .uint32 = 25 }, // 25 of 2: one head left over
    });
    defer gguf.deinit(&odd, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&odd));

    var none_buffer: [fixture_buffer_bytes]u8 = undefined;
    var none: gguf.File = try parse_fixture(std.testing.allocator, &none_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 0 }, // refused as a relation, not as a division by zero
    });
    defer gguf.deinit(&none, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&none));

    var other_buffer: [fixture_buffer_bytes]u8 = undefined;
    var other: gguf.File = try parse_fixture(std.testing.allocator, &other_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 3 }, // 24 of 3: the rule is divisibility, not this model's 2
    });
    defer gguf.deinit(&other, std.testing.allocator);
    const config: Config = try from_metadata(&other);
    try std.testing.expectEqual(@as(u32, 8), config.head_count / config.head_count_kv);
}

test "expert_used_count may equal expert_count but not exceed it" {
    var equal_buffer: [fixture_buffer_bytes]u8 = undefined;
    var equal: gguf.File = try parse_fixture(std.testing.allocator, &equal_buffer, .{
        .replaced_key = "qwen4exp.expert_used_count",
        .replacement = .{ .uint32 = 512 }, // the boundary: equal is allowed
    });
    defer gguf.deinit(&equal, std.testing.allocator);
    const config: Config = try from_metadata(&equal);
    try std.testing.expectEqual(config.expert_count, config.expert_used_count);

    const over = [_]u32{ 513, 1_000, std.math.maxInt(u32) };
    for (over) |used| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.expert_used_count",
            .replacement = .{ .uint32 = used },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.TooManyExperts, from_metadata(&file));
    }
}

test "block_count must be a whole multiple of full_attention_interval, which may not be zero" {
    const intervals = [_]u32{ 5, 0 };
    for (intervals) |interval| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.full_attention_interval",
            .replacement = .{ .uint32 = interval },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.BlockCountNotMultiple, from_metadata(&file));
    }

    var six_buffer: [fixture_buffer_bytes]u8 = undefined;
    var six: gguf.File = try parse_fixture(std.testing.allocator, &six_buffer, .{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 6 }, // 48 of 6, and not this model's 4
    });
    defer gguf.deinit(&six, std.testing.allocator);
    const config: Config = try from_metadata(&six);
    try std.testing.expect(is_full_attention(&config, 5)); // layers 5 and 11, not 3 and 7
    try std.testing.expect(!is_full_attention(&config, 4));
}

test "two broken relations report the first one: head count before experts" {
    // The fixture's own numbers, from the untouched file: 24 attention heads, and 10 of its 512
    // experts used. They are what the two replacements below break, one per guard of `validate`.
    var plain_buffer: [fixture_buffer_bytes]u8 = undefined;
    var plain: gguf.File = try parse_fixture(std.testing.allocator, &plain_buffer, .{});
    defer gguf.deinit(&plain, std.testing.allocator);
    const model: Config = try from_metadata(&plain);
    try std.testing.expectEqual(@as(u32, 24), model.head_count);
    try std.testing.expectEqual(@as(u32, 10), model.expert_used_count);
    try std.testing.expectEqual(@as(u32, 512), model.expert_count);

    // Both relations broken in the same file: 24 heads are not tiled by 5 KV heads (24 / 5 leaves
    // 4 over), and 10 experts are used out of 1. The head guard comes first in `validate`, so it
    // is the error that reaches the caller; a `validate` that asked the expert question first
    // answers `TooManyExperts` here, and no single-relation test can tell.
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 5 }, // 24 heads, and 5 does not tile 24
        .replaced_key2 = "qwen4exp.expert_count",
        .replacement2 = .{ .uint32 = 1 }, // below the fixture's 10 experts used
    });
    defer gguf.deinit(&file, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&file));
}

test "is_full_attention is true for layers 3, 7, ... 47 of the real model" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    const config: Config = try from_metadata(&file);

    const first_eight = [_]bool{ false, false, false, true, false, false, false, true };
    for (first_eight, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, is_full_attention(&config, layer));
    }
    try std.testing.expect(!is_full_attention(&config, 46));
    try std.testing.expect(is_full_attention(&config, 47)); // the model's last layer
    try std.testing.expect(!is_full_attention(&config, 48)); // and one past it

    var full_layers: u32 = 0;
    for (0..config.block_count) |layer_index| {
        const layer: u32 = @intCast(layer_index);
        if (is_full_attention(&config, layer)) full_layers += 1;
    }
    try std.testing.expectEqual(@as(u32, 48), config.block_count); // the loop's own bound
    try std.testing.expectEqual(@as(u32, 12), full_layers); // 48 / 4, the roadmap's 12 layers
}

test "is_full_attention does not divide by zero and does not overflow at maxInt(u32)" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    // Patched by hand rather than read from a file: `validate` refuses a zero interval, and a
    // `Config` is a plain struct that a caller can assemble without going through it.
    var config: Config = try from_metadata(&file);

    config.full_attention_interval = 0;
    try std.testing.expect(!is_full_attention(&config, 0));
    try std.testing.expect(!is_full_attention(&config, 47));
    try std.testing.expect(!is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 1; // every layer
    try std.testing.expect(is_full_attention(&config, 0));
    try std.testing.expect(is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 2; // 4_294_967_296 is a multiple of 2
    try std.testing.expect(!is_full_attention(&config, 0));
    try std.testing.expect(is_full_attention(&config, 1));
    try std.testing.expect(is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 3; // and 4_294_967_296 is not a multiple of 3
    try std.testing.expect(!is_full_attention(&config, std.math.maxInt(u32)));
}

/// Test helper: the `Config` the fixture answers when varied by `fixture`. The buffer ends inside:
/// every field of `Config` is a number, so nothing in the answer views the fixture's bytes.
fn config_of(fixture: Fixture) !Config {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, fixture);
    defer gguf.deinit(&file, std.testing.allocator);
    return from_metadata(&file);
}

/// Test helper: the error the varied fixture answers. A fixture that builds a `Config` instead of
/// answering fails here, so an expected error is an answer and not a crash on the way to it.
fn expect_config_error(fixture: Fixture, expected: Error) !void {
    try std.testing.expectError(expected, config_of(fixture));
}

test "the PLE scalars are read as a group, every one into its own field" {
    const config: Config = try config_of(.{});

    try std.testing.expectEqual(@as(u32, 3), config.ple.ngram_size);
    try std.testing.expectEqual(@as(u32, 8), config.ple.heads_per_ngram);
    try std.testing.expectEqual(@as(u32, 4), config.ple.conv_kernel);
    try std.testing.expectEqual(@as(u32, 248_044), config.ple.eos_token_id);
    // The fixture writes an id different from the EOS id, so the fallback of the test below can
    // never pass in place of this read.
    try std.testing.expectEqual(@as(u32, 248_045), config.ple.image_token_id);
    try std.testing.expectEqual(@as(u32, 160), config.ple.embedding_length_per_layer_input);
    // Derived from the two counts above, never read: `(3 - 1) * 8`. A reader that took a seventh
    // key out of the file has no 16 to answer with.
    try std.testing.expectEqual(@as(u32, 16), config.ple.head_count);
}

test "the image token id falls back to the EOS id, and only that one key is optional" {
    const without_image: Config = try config_of(.{
        .omitted_key = "qwen4exp.ple.image_token_id",
    });
    try std.testing.expectEqual(@as(u32, 248_044), without_image.ple.image_token_id);
    try std.testing.expectEqual(without_image.ple.eos_token_id, without_image.ple.image_token_id);

    // The other id of the pair is required: a fallback needs a value to fall back to, and the row
    // above has no `optional` set, so an absent EOS id is a missing key, not a zero.
    try expect_config_error(.{ .omitted_key = "qwen4exp.ple.eos_token_id" }, error.MissingKey);
}

test "a file with no PLE group leaves every field of it zero, keys and all" {
    // Only the gate key is gone: the block's six other keys are still in this file, so a reader
    // that went straight to them would answer 3, 8, 4, 248044, 248045, 160 -- and a head count
    // derived from the first two of those. `head_count == 0` is the "no PLE" signal.
    const config: Config = try config_of(.{ .omitted_key = "qwen4exp.ple.layers" });
    try std.testing.expectEqual(std.mem.zeroes(Ple), config.ple);
}

test "the gate key is what opens the block: without it its keys are not read at all" {
    // A non-integer under a PLE key is accepted once the gate is gone, because nothing behind the
    // gate is read. The same replacement with the gate present is the test below, so the pair pins
    // the gate before every read of the block.
    const config: Config = try config_of(.{
        .omitted_key = "qwen4exp.ple.layers",
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .bool = true },
    });
    try std.testing.expectEqual(std.mem.zeroes(Ple), config.ple);
}

test "a PLE key that is not an integer is InvalidValueType, before the zero checks beside it" {
    // Two PLE keys hold a `bool` in one file. The n-gram read answers `InvalidValueType` first; a
    // reader that asked the two zero questions before reading would answer `PleConvKernelZero`
    // here, because the conv kernel it never read is still zero.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .bool = true },
        .replaced_key2 = "qwen4exp.ple.conv_kernel",
        .replacement2 = .{ .bool = true },
    }, error.InvalidValueType);
}

test "the conv kernel and the per-layer width are refused at zero, the conv kernel first" {
    // Both zero in one file: the conv guard is the first of the two, so it is the answer.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 0 },
        .replaced_key2 = "qwen4exp.embedding_length_per_layer_input",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleConvKernelZero);

    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 0 },
    }, error.PleConvKernelZero); // the width still holds the fixture's own 160

    try expect_config_error(.{
        .replaced_key = "qwen4exp.embedding_length_per_layer_input",
        .replacement = .{ .uint32 = 0 },
    }, error.PleEmbeddingLengthZero); // the conv kernel still holds the fixture's own 4

    // The other side of both bounds: one tap and one column are a window and an embedding.
    const one: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 1 },
        .replaced_key2 = "qwen4exp.embedding_length_per_layer_input",
        .replacement2 = .{ .uint32 = 1 },
    });
    try std.testing.expectEqual(@as(u32, 1), one.ple.conv_kernel);
    try std.testing.expectEqual(@as(u32, 1), one.ple.embedding_length_per_layer_input);
}

test "the n-gram size is refused outside 2..8, and its bound runs before the product" {
    // The three refusals are written as literals, so moving a bound in `check_ple_counts` moves no
    // input along with it. `0` is the n-gram whose subtraction would trap unguarded.
    for ([_]u32{ 0, 1, 9 }) |ngram| {
        try expect_config_error(.{
            .replaced_key = "qwen4exp.ple.ngram_size",
            .replacement = .{ .uint32 = ngram },
        }, error.PleNgramSizeInvalid);
    }

    const two: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 }, // the lower bound, at it
    });
    try std.testing.expectEqual(@as(u32, 8), two.ple.head_count); // (2 - 1) * the fixture's 8

    const wide: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 8 }, // the upper bound, at it
    });
    try std.testing.expectEqual(@as(u32, 8), wide.ple.ngram_size);
    try std.testing.expectEqual(@as(u32, 56), wide.ple.head_count); // (8 - 1) * the fixture's 8
}

test "the head count is derived and bounded, after the n-gram bound" {
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = 0 },
    }, error.PleHeadCountInvalid); // (3 - 1) * 0 heads

    const one: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 1 },
    });
    try std.testing.expectEqual(@as(u32, 1), one.ple.head_count); // (2 - 1) * 1, the smallest

    const full: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 }, // the upper bound, at it
    });
    try std.testing.expectEqual(@as(u32, 64), full.ple.head_count); // (2 - 1) * 64

    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 65 }, // one past the bound
    }, error.PleHeadCountInvalid);

    // Reachable only because the product is `u64`: `2 * 4_294_967_295` in `u32` would trap.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = std.math.maxInt(u32) },
    }, error.PleHeadCountInvalid); // (3 - 1) * 4_294_967_295
}

test "the two PLE bounds refuse each other's neighbour: n-gram before head count" {
    // Both PLE counts broken in one file. The n-gram question comes first, so a file with n-gram 9
    // and no heads answers `PleNgramSizeInvalid`; the heads-only refusal above cannot tell that
    // order from the other way round.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 9 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleNgramSizeInvalid);

    // An n-gram the count check refuses and a conv kernel the length check refuses, in one file:
    // `check_ple_lengths` runs before `check_ple_counts`, so the conv kernel is the answer.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 0 },
        .replaced_key2 = "qwen4exp.ple.conv_kernel",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleConvKernelZero);
}

test "a file that names its recurrent layers is refused, before any key is read" {
    // A key the fixture's table does not hold, added after its rows.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .uint32 = 3 },
    }, error.RecurrentLayersUnsupported);

    // The junction: `block_count` is missing in the same file. The check runs before the field
    // walk, so the refusal is the answer and not the missing key's `MissingKey`.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .uint32 = 3 },
        .omitted_key = "qwen4exp.block_count",
    }, error.RecurrentLayersUnsupported);

    // The value under the key is never looked at, so its type changes nothing.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .bool = false },
    }, error.RecurrentLayersUnsupported);
}

test "layer_kind names the four-layer cycle" {
    const four: Config = try config_of(.{
        .replaced_key = "qwen4exp.block_count",
        .replacement = .{ .uint32 = 4 }, // 4 tiles the fixture's interval 4
    });
    try std.testing.expectEqual(@as(u32, 4), four.block_count); // the cycle this array describes

    const kinds = [_]Layer_kind{
        .delta_net, .delta_net, .delta_net, .attention,
    };
    for (kinds, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&four, layer));
    }
}

test "layer_kind names the eight-layer cycle and the interval that tiles it twice" {
    const eight: Config = try config_of(.{
        .replaced_key = "qwen4exp.block_count",
        .replacement = .{ .uint32 = 8 }, // 8 tiles the fixture's interval 4: attention at 3 and 7
    });
    try std.testing.expectEqual(@as(u32, 8), eight.block_count); // the cycle this array describes
    const cycle = [_]Layer_kind{
        .delta_net, .delta_net, .delta_net, .attention,
        .delta_net, .delta_net, .delta_net, .attention,
    };
    for (cycle, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&eight, layer));
    }

    const twice: Config = try config_of(.{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 2 }, // the fixture's 48 tiles 2: every other layer
    });
    try std.testing.expectEqual(@as(u32, 48), twice.block_count);
    const alternating = [_]Layer_kind{
        .delta_net, .attention, .delta_net, .attention,
        .delta_net, .attention, .delta_net, .attention,
    };
    for (alternating, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&twice, layer));
    }

    // Patched by hand, as the zero-interval test of `is_full_attention` does: `validate` keeps a
    // zero interval out of every `Config` this file reads, and `layer_kind` has to answer the
    // hand-made one at every layer index, not only at the first.
    var zero: Config = try config_of(.{});
    zero.full_attention_interval = 0;
    try std.testing.expectError(error.FullAttentionIntervalZero, layer_kind(&zero, 0));
    try std.testing.expectError(error.FullAttentionIntervalZero, layer_kind(&zero, 47));
}
test "an array of the wrong element type is InvalidArrayElementType, whatever its length" {
    // The two array guards and which one answers: this file holds the wrong *kind* of element at a
    // count that is also wrong, 17 offsets where `head_count` prices 16, and the type guard sits
    // in front of the length guard. The count-only cases below, each with the type the key holds,
    // are what keep the pair from being one guard.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_type_at_count = 17 },
    }, error.InvalidArrayElementType);
    // The same shape on the other key type: five sections where the field holds four, and each
    // element is a `uint64` where the key holds `int32`.
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_type_at_count = 5 },
    }, error.InvalidArrayElementType);
}

test "a row of the wrong element type holds elements this fixture never writes" {
    // Every reader refuses a row of the wrong element type before it decodes one of its elements,
    // so no error test sees these bytes. They are the file's own, read back from the parsed entry:
    // the `qwen4exp.ple.head_offsets` row is a `uint64` one of 16 elements, and this file writes it
    // as 16 `int32`, every one the marker -- not the offsets of the row it breaks, and not what the
    // same scratch held for the `int32` rows written before it, the four sections and the one
    // layer index.
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .wrong_element_type,
    });
    defer gguf.deinit(&file, std.testing.allocator);
    const value: Value = gguf.find_metadata(&file, key_ple_head_offsets) orelse
        return error.TestUnexpectedError; // the row is in the file; only its element type differs
    const array: gguf_metadata.Array = switch (value) {
        .array => |v| v,
        else => return error.TestUnexpectedError, // an array row, written by `write_array_entry`
    };
    try std.testing.expectEqual(gguf_metadata.ValueType.int32, array.element_type);
    try std.testing.expectEqual(@as(u64, 16), array.count); // the count this fixture prices
    // 16 elements at the 4 bytes that the `int32` element type prices.
    try std.testing.expectEqual(@as(u64, 16 * 4), @as(u64, array.bytes.len));
    for (0..16) |index| {
        const element: i32 = std.mem.readInt(i32, array.bytes[index * 4 ..][0..4], .little);
        try std.testing.expectEqual(@as(i32, 2_147_483_647), element); // the unwritten marker
    }
}

test "an array's element count is the one its key prices, and both sides refuse" {
    // Every count below is a literal the test states, never the count the file's own scalars imply
    // plus or minus one: moving a bound would move such an input with it, so only a stated count
    // tells the two answers apart. The counts this fixture's scalars price are four sections, one
    // layer, `ngram_size` 3 multipliers, and the derived `head_count` 16 per-head values.
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_count = 3 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_count = 5 },
    }, error.InvalidArrayLength);

    // The reference's two refusals of `ple.layers`: "more than one element" and "zero elements".
    // The empty one is refused here and not by the gate above, because the key's *presence* already
    // opened the block: the entry exists, its array holds nothing, and the absence branch of the
    // gate check never runs.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_count = 2 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_count = 0 },
    }, error.InvalidArrayLength);

    // One element either side of the three multipliers, and of the sixteen per-head values. The
    // two per-head keys share one count, so breaking only one of them pins the read of the other:
    // a reader that asked for 16 offsets and 15 sizes would answer `InvalidArrayLength` for the
    // second key here rather than the first.
    try expect_config_error(.{
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 2 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 4 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_count = 15 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_count = 17 },
    }, error.InvalidArrayLength);

    // One element short of a field's bound, and the bound itself: 64 offsets are `head_count_max`,
    // which the fixture only writes when its two counts derive 64 heads. The counts below reach it,
    // so this is a length at the bound and not a count outside it.
    const wide: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 }, // (2 - 1) * 64 heads, the bound
    });
    try std.testing.expectEqual(@as(u32, 64), wide.ple.head_count);
    try std.testing.expectEqual(@as(u64, 20_000_171), wide.ple.head_vocab_sizes[15]);
    try std.testing.expectEqual(@as(u64, 20_000_171), wide.ple.head_vocab_sizes[63]);
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 },
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_count = 63 }, // one short of the count this file prices
    }, error.InvalidArrayLength);
}

test "every array key the reader asks for is required: dropping it is MissingKey" {
    // Four of the five array keys. The fifth, `qwen4exp.ple.layers`, is the gate of the whole PLE
    // block: dropping it closes the block instead of missing a key, and the PLE tests above pin
    // that answer for every field of it. The table walk of the missing-scalar test never sees these
    // four rows, because array rows live in `array_specs`, not `fixture_specs`.
    try expect_config_error(.{
        .omitted_key = "qwen4exp.rope.dimension_sections",
    }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_layer_multipliers }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_head_offsets }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_head_vocab_sizes }, error.MissingKey);
}

test "an array key holding a scalar is InvalidValueType, not MissingKey" {
    // The key is in the file and its entry is a scalar: the array row is dropped and the value
    // written back under the same key, so one entry of a scalar type sits where `get_int_array`
    // asks for `.array`. A reader that treated "not an array" as "absent" answers `MissingKey`
    // here, and a caller cannot tell a wrong type from a missing key.
    try expect_config_error(.{
        .omitted_key = key_ple_head_offsets,
        .added_key = key_ple_head_offsets,
        .added_value = .{ .uint32 = 16 }, // the count the key prices, as a scalar instead
    }, error.InvalidValueType);
    try expect_config_error(.{
        .omitted_key = "qwen4exp.rope.dimension_sections",
        .added_key = "qwen4exp.rope.dimension_sections",
        .added_value = .{ .bool = true },
    }, error.InvalidValueType);
    // The other junction of the same chain: a *string* is an array of one element to the reference,
    // and this reader refuses every non-array alike.
    try expect_config_error(.{
        .omitted_key = key_ple_head_vocab_sizes,
        .added_key = key_ple_head_vocab_sizes,
        .added_value = .{ .string = "offsets" },
    }, error.InvalidValueType);
}

test "the PLE counts are bounded before the arrays they price are read" {
    // `ngram_size` 9 is one past `ple_ngram_size_max`, and the fixture prices each array's length
    // from the count it writes, so this file carries nine multipliers where the field holds eight
    // slots. A reader that filled the field before bounding the count would write past it; bounding
    // first answers `PleNgramSizeInvalid` and never reaches the array.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 9 },
    }, error.PleNgramSizeInvalid);

    // `heads_per_ngram` 0 derives `head_count` 0, so the fixture writes the two per-head arrays
    // empty: the derived count is refused before their lengths are asked for, which is what keeps
    // an empty per-head array from being the `InvalidArrayLength` answer instead.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = 0 },
    }, error.PleHeadCountInvalid);

    // And the array length is not what bounds the counts: the same nine-element multiplier row
    // under a legal `ngram_size` is the length answer, because the count guard sits in front.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 3 },
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 9 },
    }, error.InvalidArrayLength);
}

test "a PLE layer index names a layer of this model, on both sides of block_count" {
    // The fixture's `block_count` is 48, so 47 is the last index the file can name.
    const last: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
    });
    try std.testing.expectEqual(@as(u32, 47), last.ple.layers); // the accepted side, read back

    // The other accepted end: 0 is a layer of this model too, so a guard that refused it alongside
    // the negatives would answer `PleLayerOutOfRange` on this file. The block at layer 0 is a
    // DeltaNet block, and the array puts the PLE block there.
    const first: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 0 } },
    });
    try std.testing.expectEqual(@as(u32, 0), first.ple.layers); // the layer index, read back
    try std.testing.expect(injects_ple(&first, 0)); // and the block sits at the layer it names
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 48 } },
    }, error.PleLayerOutOfRange);

    // The half an `int32` key alone never shows: the file's element is signed, and `-1` reads as
    // 4_294_967_295 in the `u32` field -- past every model's layer count, and a value the
    // reference's own `static_assert` never had to catch.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = -1 } },
    }, error.PleLayerOutOfRange);

    // Both range guards in one file, and which answers: the layer index is out of range *and* head
    // 15's size is zero. The layer guard runs first, because it prices the layer the block belongs
    // to before any head is looked at.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 48 } },
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleLayerOutOfRange);
    // The same file with the layer index back inside answers the head guard.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleHeadRangeInvalid);
}

test "a head's offset and row count fit the row index the gather addresses" {
    // The reference's guard, over every element. The fixture's own sizes are ~2e7, so a pair can
    // pass each half alone and fail the sum: offset 2_147_483_646 fits `int32`, and adding the
    // fixture's size for head 7, 20_000_077, gives 2_167_483_723 -- past `maxInt(i32)`.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 7, .value = 2_147_483_646 } },
    }, error.PleHeadRangeInvalid);

    // The offset past the row index on its own, before any sum is taken.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 3, .value = 2_147_483_648 } },
    }, error.PleHeadRangeInvalid);

    // The pair exactly at the bound is accepted: the fixture's size for head 5 is 20_000_063, so
    // offset 2_127_483_584 puts the sum at 2_147_483_647, `maxInt(i32)`. `>` instead of `>=` in the
    // guard would refuse this file, and every other answer here stays green.
    const at_bound: Config = try config_of(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 5, .value = 2_127_483_584 } },
    });
    try std.testing.expectEqual(@as(u64, 2_127_483_584), at_bound.ple.head_offsets[5]);

    // A head with no rows: its offset is the fixture's own 180_000_455, so the offset and the sum
    // both fit and only the zero half of the guard refuses. Dropping that conjunct survives every
    // other case in this file.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 9, .value = 0 } },
    }, error.PleHeadRangeInvalid);

    // The size half at the bound, accepted: the fixture's offset for head 0 is 0, so a size of
    // exactly `maxInt(i32)` sums to the bound. Widening that half to `>=` refuses this file, and
    // the test below, where the same half answers before the sum would trap, is what keeps it from
    // being a guard that only ever refuses.
    const size_at_bound: Config = try config_of(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 2_147_483_647 } },
    });
    try std.testing.expectEqual(@as(u64, 2_147_483_647), size_at_bound.ple.head_vocab_sizes[0]);

    // The last head is the one the guard has to reach, not only the first: this is the sixteenth of
    // sixteen, so a walk that stopped one short of `head_count` would let it through.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleHeadRangeInvalid);

    // The last head, accepted: the fixture's offset for head 15 is 300_001_275, and a size of
    // 1_800_000_000 puts the sum at 2_100_001_275, inside the bound. The element is the sixteenth,
    // so an accepted file shows the guard walked to it and the value came back in the field.
    const extra: Config = try config_of(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 15, .value = 1_800_000_000 } },
    });
    try std.testing.expectEqual(@as(u64, 1_800_000_000), extra.ple.head_vocab_sizes[15]);
    const short_of_range: Config = try config_of(.{});
    try std.testing.expectEqual(@as(u64, 0), short_of_range.ple.head_vocab_sizes[16]);
}

test "injects_ple names exactly the layer the `ple.layers` array holds" {
    const config: Config = try config_of(.{});
    try std.testing.expect(injects_ple(&config, 1)); // the real shard's layer: PLE injects
    try std.testing.expect(!injects_ple(&config, 0)); // below it
    try std.testing.expect(!injects_ple(&config, 2)); // above it, a DeltaNet layer
    try std.testing.expect(!injects_ple(&config, 47)); // the last layer of the fixture's model

    // The layer the file names, read from the array and asked back: a reader that hard-coded 1, or
    // left the field at its zero, answers differently at 47 and at 1.
    const high: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
    });
    try std.testing.expect(injects_ple(&high, 47));
    try std.testing.expect(!injects_ple(&high, 1));

    // No PLE block at all: the gate key is gone, so every field of `Ple` is zero and no layer
    // injects -- including layer 0, which is the index the zeroed field names.
    const none: Config = try config_of(.{ .omitted_key = key_ple_layers });
    try std.testing.expect(!injects_ple(&none, 0));
    try std.testing.expect(!injects_ple(&none, 1));
}

test "a PLE head size past the row index is refused before that sum is taken" {
    // The fixture cannot express this pair: `Element_at.value` is `i64`, so the largest size a
    // broken row can carry is `maxInt(i64)`, and the bound plus that still fits a `u64` -- that sum
    // would not trap. The `Config` assembled field by field can: the offset is at the bound and
    // the size is `maxInt(u64)`, the pair whose sum would trap. Without the size half of the
    // guard, `offset + size` is a `u64` overflow and the answer is `panic: integer overflow`, not
    // the `PleHeadRangeInvalid` asked for -- and `validate` is the only way a caller reaches that
    // walk, so it is the entry point this pair is handed to.
    var huge: Config = try hand_config();
    huge.ple.head_offsets[0] = ple_head_range_max; // `maxInt(i32)`, the bound itself
    huge.ple.head_vocab_sizes[0] = std.math.maxInt(u64); // past any bound the sum could hold
    try expect_refuses(huge, error.PleHeadRangeInvalid);

    // The other five heads keep the baseline's pair, so the walk runs over 6 heads and stops at
    // the offending one rather than at a single-head block.
    try std.testing.expectEqual(@as(u32, 6), huge.ple.head_count);
}

test "an array read zeroes the caller's slots past the elements the file holds" {
    // `read_ple` zeroes the whole `Ple` struct before it asks for any array, so no fixture shows
    // what this reader does with the slots past an array's count. This call hands it a field full
    // of a value the fixture's rows never hold, and asks for the fixture's three multiplier rows
    // out of the eight slots the field has.
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    var slots: [ple_ngram_size_max]u64 = @splat(std.math.maxInt(u64));
    try get_int_array(&file, key_ple_layer_multipliers, u64, &slots, 3);
    try std.testing.expectEqual(@as(u64, 23_703_573_157_769), slots[0]);
    try std.testing.expectEqual(@as(u64, 20_109_073_645_365), slots[1]);
    try std.testing.expectEqual(@as(u64, 8_052_911_324_071), slots[2]);
    for (slots[3..]) |slot| try std.testing.expectEqual(@as(u64, 0), slot); // the five others
}

// --------------------------------------------------------------- a Config built without a file

/// Test helper: a `Config` assembled field by field, with no GGUF behind it — the shape `Config`'s
/// own doc allows a caller to build, and the only way a count outside what `validate` bounds can
/// reach a consumer that indexes an array by it or prices a dimension from it. The answer is
/// `Error!Config` so that the `try validate` at the end of this helper is the precondition that the
/// baseline passes every check its tests below break one at a time. The two counts every guard
/// compares are different numbers here: 6 blocks tiled by an interval of 3, 4 attention heads over
/// 2 KV heads, 5 experts of which 2 are used, and a PLE block of 6 heads over n-grams of 3 --
/// (3 - 1) * 3 -- injected at layer 5, the last block.
fn hand_config() Error!Config {
    var config: Config = std.mem.zeroes(Config);
    config.block_count = 6;
    config.context_length = 32;
    config.embedding_length = 8;
    config.head_count = 4;
    config.head_count_kv = 2;
    config.attention_key_length = 4;
    config.attention_value_length = 6;
    config.layer_norm_rms_epsilon = 0.00001;
    config.rope_dimension_count = 4;
    config.rope_freq_base = 10000.0;
    config.expert_count = 5;
    config.expert_used_count = 2;
    config.expert_feed_forward_length = 5;
    config.expert_shared_feed_forward_length = 5;
    config.full_attention_interval = 3;
    config.ssm_conv_kernel = 2;
    config.ssm_state_size = 2;
    config.ssm_group_count = 2;
    config.ssm_time_step_rank = 3;
    config.ssm_inner_size = 6;
    config.hyper_connection_count = 4;
    config.hyper_connection_low_rank = 2;
    config.indexer_head_count = 2;
    config.indexer_key_length = 2;
    config.indexer_top_k = 4;
    config.ple.ngram_size = 3;
    config.ple.heads_per_ngram = 3; // (3 - 1) * 3 = the 6 heads the block declares
    config.ple.conv_kernel = 2;
    config.ple.embedding_length_per_layer_input = 16;
    config.ple.head_count = 6;
    config.ple.layers = 5; // the last of the 6 blocks, one below `block_count`
    config.ple.layer_multipliers = @splat(1);
    config.ple.head_offsets = @splat(7); // every head starts at row 7 ...
    config.ple.head_vocab_sizes = @splat(4); // ... and holds 4 rows, so its pair ends at row 11
    try validate(&config); // Precondition: the baseline passes every guard broken below
    return config;
}

/// Test helper: `validate`'s answer for a hand-assembled config, expected to be `expected`. The one
/// pin of this helper is the refusal test that opens the block below.
fn expect_refuses(config: Config, expected: Error) !void {
    try std.testing.expectError(expected, validate(&config));
}

test "a hand-assembled Config passes validate, and the refusal helper reports another error" {
    const base: Config = try hand_config();
    try validate(&base); // the baseline a file could have written
    try std.testing.expectEqual(@as(u32, 6), base.ple.head_count); // the count the gate reads
    try std.testing.expect(injects_ple(&base, 5)); // ... at the last of the 6 blocks
    try std.testing.expect(!injects_ple(&base, 4)); // and at no other

    // Every refusal test below routes through `expect_refuses`, so the helper is pinned once, the
    // way `src/gguf/fuzz.zig:1512` pins its comparison helpers: a config that answers nothing must
    // come back as a failed expectation, not as a pass. The same helper on a config refused with
    // the name it was handed is the accepted side.
    var past: Config = base;
    past.ple.head_count = 65;
    const accepted: Error!void = validate(&base);
    const missed: anyerror!void = std.testing.expectError(error.TooManyExperts, accepted);
    try std.testing.expectError(error.TestExpectedError, missed);
    try expect_refuses(past, error.PleHeadCountInvalid);
}

test "a hand-assembled Config with no PLE block passes validate with the whole group zero" {
    // `read_ple` zeroes the whole `Ple` for a file with no `qwen4exp.ple.layers` key, so a caller
    // that assembles the same model writes the same zeros: no range of them is left to bound.
    var none: Config = try hand_config();
    none.ple.ngram_size = 0;
    none.ple.heads_per_ngram = 0;
    none.ple.conv_kernel = 0;
    none.ple.embedding_length_per_layer_input = 0;
    none.ple.head_count = 0;
    none.ple.layers = 0;
    none.ple.layer_multipliers = @splat(0);
    none.ple.head_offsets = @splat(0);
    none.ple.head_vocab_sizes = @splat(0);
    try validate(&none);
    try std.testing.expect(!injects_ple(&none, 0)); // the zero layer index injects nothing either

    // The zero head count is read first, so the rest of the group is not looked at: this config
    // carries a layer index past its own block count, an n-gram of no positions and offsets past
    // any row index, and is still accepted, because it declares no PLE block.
    var absent: Config = try hand_config();
    absent.ple.head_count = 0;
    absent.ple.ngram_size = 0;
    absent.ple.layers = 9; // past the 6 blocks
    absent.ple.head_offsets = @splat(std.math.maxInt(u64));
    absent.ple.head_vocab_sizes = @splat(0);
    try validate(&absent);
}

test "the PLE head count is bounded by the length of the two arrays it indexes" {
    // The array's own length, at it: `ple_head_count_max` is what `head_offsets` and
    // `head_vocab_sizes` are declared with, so 64 heads is the most the walk can read.
    var full: Config = try hand_config();
    full.ple.heads_per_ngram = 32; // (3 - 1) * 32 = the 64 heads declared
    full.ple.head_count = ple_head_count_max;
    try validate(&full);

    // One head past those two arrays, and 100 heads, the count a caller of `bind_model` can hand
    // over today: the walk would read past the end of both arrays, so the count is refused before
    // the walk starts, not by it.
    for ([_]u32{ 65, 100 }) |heads| {
        var past: Config = full;
        past.ple.head_count = heads;
        try expect_refuses(past, error.PleHeadCountInvalid);
    }

    // A count the two factors do derive and the arrays still have no room for: 66 is (3 - 1) * 33,
    // so nothing is inconsistent here and only the arrays' own length refuses it. That bound keeps
    // its own input beside the guard that compares the product.
    var wide: Config = full;
    wide.ple.heads_per_ngram = 33;
    wide.ple.head_count = 66;
    try expect_refuses(wide, error.PleHeadCountInvalid);
}

test "a PLE head count its two factors do not derive is refused, and one they do is not" {
    // One head fewer and one head more than the 6 that the baseline's (3 - 1) * 3 derives. A count
    // bounded only by the two arrays' length lets both through.
    for ([_]u32{ 5, 7 }) |heads| {
        var off: Config = try hand_config();
        off.ple.head_count = heads;
        try expect_refuses(off, error.PleHeadCountMismatch);
    }

    // Three literals per row, so a change to the product moves no count along with its factors and
    // survives: the same 6 heads come from n-grams of 3 over 3, of 2 over 6, and of 4 over 2, and 8
    // heads from 3 over 4. Taking `heads_per_ngram - 1` instead, or adding the two counts instead
    // of multiplying them, refuses one of these four rows that the file's own derivation accepts.
    const Shape = struct { ngram: u32, per_ngram: u32, heads: u32 };
    for ([_]Shape{
        .{ .ngram = 3, .per_ngram = 3, .heads = 6 },
        .{ .ngram = 2, .per_ngram = 6, .heads = 6 },
        .{ .ngram = 4, .per_ngram = 2, .heads = 6 },
        .{ .ngram = 3, .per_ngram = 4, .heads = 8 },
    }) |shape| {
        var derived: Config = try hand_config();
        derived.ple.ngram_size = shape.ngram;
        derived.ple.heads_per_ngram = shape.per_ngram;
        derived.ple.head_count = shape.heads;
        try validate(&derived);
    }

    // `heads_per_ngram` 0 derives no heads at all while the block still names 6: that is not the
    // zero count that stands for a model with no PLE block, so the count is refused, not skipped.
    var no_heads: Config = try hand_config();
    no_heads.ple.heads_per_ngram = 0;
    try expect_refuses(no_heads, error.PleHeadCountMismatch);

    // The widest `heads_per_ngram` a file can name: (3 - 1) * 4_294_967_295 is 8_589_934_590 heads,
    // a product a `u32` would wrap. Taken wide, it is compared, and cannot land on 6 by accident.
    var huge: Config = try hand_config();
    huge.ple.heads_per_ngram = std.math.maxInt(u32);
    try expect_refuses(huge, error.PleHeadCountMismatch);
}

test "a PLE head pair is bounded before its sum, at the bound and past it" {
    // The pair that ends exactly at the row index the gather addresses: `ple_head_range_max` minus
    // one, plus one row. A guard of `>=` on that sum refuses this config, which is not one row too
    // large.
    var at: Config = try hand_config();
    at.ple.head_offsets[0] = ple_head_range_max - 1;
    at.ple.head_vocab_sizes[0] = 1;
    try validate(&at);

    // One row past it, and each half past it on its own: the offset and the size are separate
    // conjuncts, so a guard that lost one of them is caught by the other config.
    var past_offset: Config = at;
    past_offset.ple.head_offsets[0] = ple_head_range_max;
    try expect_refuses(past_offset, error.PleHeadRangeInvalid);

    var past_size: Config = at;
    past_size.ple.head_vocab_sizes[0] = std.math.maxInt(u64);
    try expect_refuses(past_size, error.PleHeadRangeInvalid);

    // The pair whose sum wraps a `u64`: each half is bounded before the addition, so the answer is
    // an error rather than the `panic: integer overflow` an unguarded `offset + size` gives.
    var wrapped: Config = at;
    wrapped.ple.head_offsets[0] = std.math.maxInt(u64);
    try expect_refuses(wrapped, error.PleHeadRangeInvalid);

    // A head of no rows, refused by that conjunct alone: its offset, and its sum with a zero size,
    // both sit inside the bound. This is the pair that leaves `ple_rows_min` with no row at all.
    var empty: Config = try hand_config();
    empty.ple.head_vocab_sizes[0] = 0;
    try expect_refuses(empty, error.PleHeadRangeInvalid);
}

test "the PLE layer index is bounded by block_count, at it and past it" {
    const last: Config = try hand_config(); // layer 5 of 6 blocks, accepted by the baseline
    try validate(&last);

    var at_count: Config = last;
    at_count.ple.layers = 6; // `block_count` itself: the array of blocks has no slot 6
    try expect_refuses(at_count, error.PleLayerOutOfRange);

    var past: Config = last;
    past.ple.layers = 9;
    try expect_refuses(past, error.PleLayerOutOfRange);
}

test "the PLE n-gram size is refused outside the range the op implements, at both bounds" {
    // Literals, so moving `ple_ngram_size_max` moves no input along with it. `0` is the n-gram
    // whose count the op's own subtraction would trap on, and 0 and 1 derive no 6 heads from the
    // baseline's factors either: their answer names this guard, so it runs ahead of the mismatch
    // guard, and ahead of the subtraction of `ngram_size - 1` that guard takes.
    for ([_]u32{ 0, 1, 9 }) |ngram| {
        var outside: Config = try hand_config();
        outside.ple.ngram_size = ngram;
        try expect_refuses(outside, error.PleNgramSizeInvalid);
    }
    // The accepted side carries its own factors, because a count the n-gram does not derive is a
    // mismatch of its own: 6 heads come from n-grams of 2, and 21 from n-grams of 8.
    const Shape = struct { ngram: u32, per_ngram: u32, heads: u32 };
    for ([_]Shape{
        .{ .ngram = 2, .per_ngram = 6, .heads = 6 },
        .{ .ngram = 8, .per_ngram = 3, .heads = 21 },
    }) |shape| { // both bounds of `ngram_size`, at them
        var inside: Config = try hand_config();
        inside.ple.ngram_size = shape.ngram;
        inside.ple.heads_per_ngram = shape.per_ngram;
        inside.ple.head_count = shape.heads;
        try validate(&inside);
    }
}

test "a PLE block with no conv taps or no per-layer width is refused, the taps first" {
    var no_taps: Config = try hand_config();
    no_taps.ple.conv_kernel = 0;
    try expect_refuses(no_taps, error.PleConvKernelZero);

    var no_width: Config = try hand_config();
    no_width.ple.embedding_length_per_layer_input = 0;
    try expect_refuses(no_width, error.PleEmbeddingLengthZero);

    // Both zero in one config: the conv guard is the first of the two, so it is the answer.
    var neither: Config = try hand_config();
    neither.ple.conv_kernel = 0;
    neither.ple.embedding_length_per_layer_input = 0;
    try expect_refuses(neither, error.PleConvKernelZero);

    // The other side of both bounds: one tap and one column are a window and an embedding.
    var thin: Config = try hand_config();
    thin.ple.conv_kernel = 1;
    thin.ple.embedding_length_per_layer_input = 1;
    try validate(&thin);
}

test "attention heads the KV heads do not tile are refused at each end and at a divisor of 0" {
    var uneven: Config = try hand_config();
    uneven.head_count = 5; // 2 KV heads tile no whole number of them
    try expect_refuses(uneven, error.HeadCountNotMultiple);

    var wider_kv: Config = try hand_config();
    wider_kv.head_count_kv = 3; // 3 KV heads tile no whole number of the 4 heads
    try expect_refuses(wider_kv, error.HeadCountNotMultiple);

    var no_kv: Config = try hand_config();
    no_kv.head_count_kv = 0; // a divisor of 0 tiles nothing, and divides nothing
    try expect_refuses(no_kv, error.HeadCountNotMultiple);

    var exact: Config = try hand_config();
    exact.head_count = 6;
    exact.head_count_kv = 3;
    try validate(&exact);
}

test "more experts used than the model holds is refused, the equal count is not" {
    var too_many: Config = try hand_config();
    too_many.expert_used_count = 6; // one past the model's 5
    try expect_refuses(too_many, error.TooManyExperts);

    var all: Config = try hand_config();
    all.expert_used_count = 5; // the count itself: using every expert is the model's business
    try validate(&all);
}

test "block_count not tiled by the full-attention interval is refused, an interval of 0 too" {
    var uneven: Config = try hand_config();
    uneven.block_count = 7; // the interval of 3 tiles no whole number of blocks
    try expect_refuses(uneven, error.BlockCountNotMultiple);

    var no_interval: Config = try hand_config();
    no_interval.full_attention_interval = 0;
    try expect_refuses(no_interval, error.BlockCountNotMultiple);

    var one_interval: Config = try hand_config();
    one_interval.full_attention_interval = 6; // one interval covering all 6 blocks
    try validate(&one_interval);
}

test "the three relations run before the PLE group, whichever of them breaks" {
    // Each config breaks a relation and two PLE guards at once, so an answer from the PLE group
    // shows the relations moved below it.
    var heads_and_ple: Config = try hand_config();
    heads_and_ple.head_count = 5;
    heads_and_ple.ple.head_count = 100;
    heads_and_ple.ple.conv_kernel = 0;
    try expect_refuses(heads_and_ple, error.HeadCountNotMultiple);

    var experts_and_ple: Config = try hand_config();
    experts_and_ple.expert_used_count = 6;
    experts_and_ple.ple.ngram_size = 9;
    try expect_refuses(experts_and_ple, error.TooManyExperts);

    var tiling_and_ple: Config = try hand_config();
    tiling_and_ple.block_count = 7;
    tiling_and_ple.ple.layers = 9;
    try expect_refuses(tiling_and_ple, error.BlockCountNotMultiple);
}

test "the PLE guards refuse each other's neighbour, in the order validate runs them" {
    // Six junctions, one per pair of adjacent guards. Each config trips two guards and expects
    // the earlier one's error, which is the only input that tells the two orders apart.
    var lengths_and_ngram: Config = try hand_config();
    lengths_and_ngram.ple.conv_kernel = 0;
    lengths_and_ngram.ple.ngram_size = 9;
    try expect_refuses(lengths_and_ngram, error.PleConvKernelZero);

    var ngram_and_heads: Config = try hand_config();
    ngram_and_heads.ple.ngram_size = 9;
    ngram_and_heads.ple.head_count = 100;
    try expect_refuses(ngram_and_heads, error.PleNgramSizeInvalid);

    var arrays_and_derived: Config = try hand_config();
    arrays_and_derived.ple.head_count = 65; // past both arrays, and no (3 - 1) * 3 either
    try expect_refuses(arrays_and_derived, error.PleHeadCountInvalid);

    var derived_and_layer: Config = try hand_config();
    derived_and_layer.ple.heads_per_ngram = 30; // (3 - 1) * 30 = 60, not the 64 named here
    derived_and_layer.ple.head_count = ple_head_count_max; // at the arrays' length, so they pass
    derived_and_layer.ple.layers = 6; // `block_count`: refused by the layer guard, if it ran
    try expect_refuses(derived_and_layer, error.PleHeadCountMismatch);

    var heads_and_layer: Config = try hand_config();
    heads_and_layer.ple.head_count = 100;
    heads_and_layer.ple.layers = 6; // `block_count`: refused by the layer guard, if it ran
    try expect_refuses(heads_and_layer, error.PleHeadCountInvalid);

    var layer_and_ranges: Config = try hand_config();
    layer_and_ranges.ple.layers = 6;
    layer_and_ranges.ple.head_vocab_sizes[0] = 0; // refused by the range walk, if it ran
    try expect_refuses(layer_and_ranges, error.PleLayerOutOfRange);
}
```

## Appendix C: `src/model/weights.zig` (whole file, 1557 lines)

The file as compiled in the scratch tree: the PLE test fixtures that state a real shape, and the new refusal named through `derived` and through `bind_layer`.

```zig
//! Bind a layer's weights by name.
//!
//! A model block is found by name, never by index: a `qwen4exp` checkpoint writes 16
//! hyper-connection and FFN tensors for every block, 9 more DeltaNet tensors for a recurrent
//! block, 10 more attention and indexer tensors for a full-attention block, and 6 PLE tensors for
//! the block the PLE config injects at. This file turns those names and `model/config.zig` into a
//! struct of `gguf/model_files.zig` tensor views: every name is looked up, and its four stored
//! dimensions are compared with the shape the config prices. No tensor byte is read on the way —
//! the views handed back are the shard's own bytes, bounded by `gguf/file.zig`'s `check_data`.
//!
//! A shape mismatch is an error, never a fallback: the config and the tensor table disagree, and
//! no number read out of that pair means anything. `Binder.trace` names the tensor that failed and
//! the layer it was looked for at, because the parsed table holds every name of the model and the
//! one that is wrong has to be findable.

const std = @import("std");
const assert = std.debug.assert;

const model_config = @import("config.zig");
// test-only: the writer the fixtures build with
const gguf_builder = @import("../gguf/builder.zig");
const gguf_file = @import("../gguf/file.zig"); // test-only: the fixtures parse a whole file
const gguf_model_files = @import("../gguf/model_files.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // the width of a stored dimension

const Config = model_config.Config;
const ModelFiles = gguf_model_files.ModelFiles;
const Tensor = gguf_model_files.Tensor;

/// One tensor's stored shape, the four slots a GGUF tensor info holds. Units: elements. A slot
/// this runtime does not use stays 1, which is what the real checkpoint writes there.
pub const Dims = [gguf_tensor_info.dimension_count_max]u64;

/// Room for one tensor name. Units: bytes. `name_of` builds into this and the trace copies it out.
const name_bytes_max: u64 = 64;

/// Every per-block name sits behind this prefix; a model-level name does not.
const layer_prefix: []const u8 = "blk.";

/// The `layer` a model-level tensor's refusal carries: no block owns it.
pub const layer_none: u32 = std.math.maxInt(u32);

comptime {
    // The buffer holds the longest name `name_of` can build: the prefix, the ten digits a `u32`
    // layer index can write, the dot, and the longest per-block name of the table below.
    assert(name_bytes_max > layer_prefix.len + 10 + 1 + "ffn_gate_inp_shexp.weight".len);
    assert(name_bytes_max > "per_layer_token_embd.weight".len); // the longest model-level name
    assert(name_bytes_max <= 4096); // a buffer inside one Binder, not a heap allocation
}

/// Why a binding stopped. Each one is reachable from a real file or a real config: a name the
/// checkpoint does not write, a tensor whose shape is not the config's, a shape the config prices
/// outside what a tensor can hold, and a PLE layer that is also a full-attention layer. The set
/// carries `model/config.zig`'s refusals too, because `derived` runs that file's `validate` over
/// the config before it prices a shape from it, and a config that fails it is refused with the
/// name of the count that failed, not with a binder's own.
pub const Error = error{
    MissingTensor,
    WrongShape,
    ShapeOutOfRange,
    PleLayerIsAttention,
} || model_config.Error;

/// What the last lookup refused, filled by `refuse` and read by the caller that reports the error.
/// `expected` is the shape the config priced; `found` is the shape the file stored, or all zeros
/// when the name was missing. Both are the shape of `name`, which `name_of` reads back.
pub const Trace = struct {
    name: [name_bytes_max]u8 = undefined,
    name_length: u64 = 0,
    layer: u32 = layer_none,
    expected: Dims = @splat(0),
    found: Dims = @splat(0),

    /// The refused name, as far as the buffer holds it.
    pub fn name_of(self: *const Trace) []const u8 {
        return self.name[0..self.name_length];
    }
};

/// The four hyper-connection tensors of one mix. The stored shapes are the checkpoint's: `norm`
/// holds `hc * embedding_length` values in one column, not the `embedding_length` the reference's
/// own declaration says (`src/models/qwen4exp.cpp:275`).
pub const Hc_mix = struct {
    norm: Tensor,
    down: Tensor,
    up: Tensor,
    inject: Tensor,
};

/// A recurrent block's mixer: the DeltaNet tensors the checkpoint writes under `attn_*` and
/// `ssm_*`. `conv_columns` is `2 * group_count * state_size + time_step_rank * state_size`.
pub const Delta_net = struct {
    qkv: Tensor,
    gate: Tensor,
    conv: Tensor,
    dt_bias: Tensor,
    alpha: Tensor,
    beta: Tensor,
    a: Tensor,
    norm: Tensor,
    out: Tensor,
};

/// A full-attention block's mixer: the attention projections and the four-factor indexer's
/// projections and norms. `q` holds `q` and `gate` side by side, twice the rows `out` maps to.
pub const Attention = struct {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    index_q: Tensor,
    index_k: Tensor,
    index_q_norm: Tensor,
    index_k_norm: Tensor,
};

/// The MoE FFN: the router, the shared expert's three projections and gate, and the stacked
/// experts' three. The stacked rows are the `[n, ff, experts]` cube the checkpoint stores.
pub const Ffn = struct {
    router: Tensor,
    gate_bias: Tensor,
    gate_exps: Tensor,
    up_exps: Tensor,
    down_exps: Tensor,
    gate_shexp: Tensor,
    up_shexp: Tensor,
    down_shexp: Tensor,
};

/// The PLE injection of one layer: its two projections, three norms and short causal convolution.
/// `conv1d` stores `[conv_kernel, ple_dim]`, transposed against the reference's declaration.
pub const Ple_mix = struct {
    key: Tensor,
    value: Tensor,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    conv: Tensor,
};

/// Which mixer a layer runs, the same two kinds `model/config.zig`'s `layer_kind` names.
pub const Mixer = union(model_config.Layer_kind) {
    delta_net: Delta_net,
    attention: Attention,
};

/// One model block: the two hyper-connection mixes, the mixer, the FFN, and the PLE injection
/// when the config injects at this layer. `index` is the layer these names were built from.
pub const Layer = struct {
    index: u32,
    kind: model_config.Layer_kind,
    hc_attn: Hc_mix,
    hc_ffn: Hc_mix,
    mixer: Mixer,
    ffn: Ffn,
    ple: ?Ple_mix,
};

/// The tensors that are not inside a block. `output` is `token_embd` when the checkpoint leaves
/// `output.weight` out, and `output_tied` says that happened; the two are then the same view.
/// `per_layer_token_embd` is null exactly when `config.ple.head_count` is 0, the same condition
/// that makes `Layer.ple` null.
pub const Model = struct {
    token_embd: Tensor,
    output: Tensor,
    hc_head_norm: Tensor,
    hc_head_down: Tensor,
    hc_head_up: Tensor,
    per_layer_token_embd: ?Tensor,
    output_tied: bool,
};

/// Dimensions the names are priced from, computed from `Config` once per bind. Every one is a
/// product of config counts: `hc_dim` is `hyper_connection_count * embedding_length`, the DeltaNet
/// projections' columns are `2 * ssm_group_count * ssm_state_size + ssm_time_step_rank *
/// ssm_state_size`, and `attn_q`'s columns are `head_count * attention_key_length * 2`.
pub const Derived = struct {
    n_embd: u64,
    hc: u64,
    hc_dim: u64,
    hc_lr: u64,
    key_len: u64,
    value_len: u64,
    attn_q_columns: u64,
    attn_kv_columns: u64,
    attn_v_columns: u64,
    attn_out_rows: u64,
    index_key_len: u64,
    indexer_heads: u64,
    index_q_columns: u64,
    conv_columns: u64,
    value_dim: u64,
    state_size: u64,
    time_step_rank: u64,
    conv_kernel: u64,
    expert_count: u64,
    ff_expert: u64,
    ff_shared: u64,
    /// The first dimension of `per_layer_token_embd.weight`: the row width the config's
    /// `embedding_length_per_layer_input` prices. The mix's own `blk.N.ple_*` tensors are `hc_dim`
    /// wide instead — in the real checkpoint 160 against 10 240 — so the two never trade places.
    /// A PLE block whose conv kernel or per-layer width is 0 is refused by the config's own
    /// `validate`, so neither price below is a window of no taps or a stream of no columns; a
    /// config that declares no PLE block at all -- the group `read_ple` leaves at zero -- prices
    /// neither of them, and so what `dimension_range` refuses for a block that has heads is a count
    /// past what a stored dimension can hold, never one of these two zeros.
    ple_dim: u64,
    ple_conv_kernel: u64,
    ple_rows_min: u64,
};

/// How many `Tensor` fields the struct `S` declares: the count every bind function asserts its own
/// lookups against, so a field added without its lookup, or a lookup dropped, fails the run.
fn tensor_field_count(comptime S: type) u64 {
    const info = @typeInfo(S).@"struct";
    var count: u64 = 0;
    inline for (info.field_types) |field_type| {
        if (field_type == Tensor) count += 1;
    }
    return count;
}

/// A view of one model's tensors, found by name. `bind_model` once, `bind_layer` per layer.
pub const Binder = struct {
    files: *const ModelFiles,
    config: *const Config,
    trace: Trace = .{},
    name_buffer: [name_bytes_max]u8 = undefined,
    tensors_bound: u64 = 0,

    pub fn init(files: *const ModelFiles, config: *const Config) Binder {
        return .{ .files = files, .config = config };
    }

    /// The refused `name`, its `layer`, and the two shapes, in `trace`; then `reason`. Every
    /// refusal in this file goes through here, so a caller that reports a binding failure has the
    /// whole story without the file's name list.
    fn refuse(
        self: *Binder,
        name: []const u8,
        layer: u32,
        reason: Error,
        expected: Dims,
        found: Dims,
    ) Error {
        // Precondition: the trace copies the whole name
        assert(@as(u64, name.len) <= name_bytes_max);
        self.trace.name_length = @intCast(name.len);
        self.trace.layer = layer;
        self.trace.expected = expected;
        self.trace.found = found;
        @memcpy(self.trace.name[0..name.len], name);
        // Postcondition: the refused name is stored
        assert(std.mem.eql(u8, self.trace.name_of(), name));
        return reason;
    }

    /// The name of `suffix` under `layer` — `blk.<layer>.<suffix>`, or `suffix` alone when `layer`
    /// is `layer_none`. The buffer is reused by the next lookup: the answer's own name views the
    /// shard's bytes, never this buffer.
    fn name_of(self: *Binder, layer: u32, comptime suffix: []const u8) []const u8 {
        if (layer == layer_none) return suffix; // a model-level name is the suffix itself
        const built: []const u8 = std.fmt.bufPrint(
            &self.name_buffer,
            "{s}{d}.{s}",
            .{ layer_prefix, layer, suffix },
        ) catch unreachable; // the `comptime` block above prices the longest name this can build
        assert(std.mem.startsWith(u8, built, layer_prefix)); // the prefix opens every block's name
        assert(built.len > suffix.len); // and it is real bytes, not a forgotten argument
        return built;
    }

    /// One lookup. `rows_slot` is the slot whose value the file chooses rather than the config —
    /// the row count of an embedding — and must be at least `expected[rows_slot]`; `null` prices
    /// every slot. A name that is missing and a shape that disagrees both fill `trace` first.
    fn lookup(
        self: *Binder,
        layer: u32,
        comptime suffix: []const u8,
        expected: Dims,
        rows_slot: ?u64,
    ) Error!Tensor {
        const name: []const u8 = self.name_of(layer, suffix);
        const found: Tensor = gguf_model_files.find_tensor(self.files, name) orelse
            return self.refuse(name, layer, error.MissingTensor, expected, @splat(0));
        assert(std.mem.eql(u8, found.info.name, name)); // the answer is the name that was asked for
        const actual: Dims = found.info.dimensions;
        for (0..expected.len) |slot| {
            const index: u64 = @intCast(slot);
            if (rows_slot != null and rows_slot.? == index) {
                if (actual[index] < expected[index]) {
                    return self.refuse(name, layer, error.WrongShape, expected, actual);
                }
                continue;
            }
            if (actual[index] != expected[index]) {
                return self.refuse(name, layer, error.WrongShape, expected, actual);
            }
        }
        self.tensors_bound += 1;
        return found;
    }

    /// A tensor whose every stored dimension the config prices.
    fn require(self: *Binder, layer: u32, comptime leaf: []const u8, dims: Dims) Error!Tensor {
        return self.lookup(layer, leaf, dims, null);
    }

    /// A tensor whose second stored dimension is the file's own row count: at least
    /// `expected[1]` rows, more rows than the config needs being the checkpoint's business.
    fn require_rows(self: *Binder, layer: u32, comptime leaf: []const u8, dims: Dims) Error!Tensor {
        return self.lookup(layer, leaf, dims, 1);
    }

    /// The dimensions the names are priced from. `model/config.zig`'s `validate` runs before the
    /// first price below: it is the one place a `Config`'s relations and ranges are checked, and it
    /// reaches a `Config` assembled by hand, which is what `ple_rows_min` walks. Its refusals carry
    /// their own names. Then this refuses a count that is a valid config number but no valid
    /// dimension (`ShapeOutOfRange`), which covers every product of two counts and the conv sum of
    /// two products too large for one: the guard is the same one `gguf/tensor_info.zig` prices a
    /// tensor's element count with, so a config that cannot be priced never reaches a lookup.
    pub fn derived(self: *const Binder) Error!Derived {
        const config: *const Config = self.config;
        // Every count priced below comes out of this config, and `ple_rows_min` walks the two
        // per-head arrays at `head_count`, so the config's own bounds run before a price does.
        try model_config.validate(config);
        var out: Derived = .{
            .n_embd = 0,
            .hc = 0,
            .hc_dim = 0,
            .hc_lr = 0,
            .key_len = 0,
            .value_len = 0,
            .attn_q_columns = 0,
            .attn_kv_columns = 0,
            .attn_v_columns = 0,
            .attn_out_rows = 0,
            .index_key_len = 0,
            .indexer_heads = 0,
            .index_q_columns = 0,
            .conv_columns = 0,
            .value_dim = 0,
            .state_size = 0,
            .time_step_rank = 0,
            .conv_kernel = 0,
            .expert_count = 0,
            .ff_expert = 0,
            .ff_shared = 0,
            .ple_dim = 0,
            .ple_conv_kernel = 0,
            .ple_rows_min = 0,
        };
        out.n_embd = try dimension_range(@intCast(config.embedding_length));
        out.hc = try dimension_range(@intCast(config.hyper_connection_count));
        out.hc_lr = try dimension_range(@intCast(config.hyper_connection_low_rank));
        out.key_len = try dimension_range(@intCast(config.attention_key_length));
        out.value_len = try dimension_range(@intCast(config.attention_value_length));
        out.state_size = try dimension_range(@intCast(config.ssm_state_size));
        out.time_step_rank = try dimension_range(@intCast(config.ssm_time_step_rank));
        out.conv_kernel = try dimension_range(@intCast(config.ssm_conv_kernel));
        out.expert_count = try dimension_range(@intCast(config.expert_count));
        out.ff_expert = try dimension_range(@intCast(config.expert_feed_forward_length));
        out.ff_shared = try dimension_range(@intCast(config.expert_shared_feed_forward_length));
        const groups: u64 = try dimension_range(@intCast(config.ssm_group_count));
        const heads: u64 = try dimension_range(@intCast(config.head_count));
        const heads_kv: u64 = try dimension_range(@intCast(config.head_count_kv));
        out.index_key_len = try dimension_range(@intCast(config.indexer_key_length));
        const index_heads: u64 = try dimension_range(@intCast(config.indexer_head_count));
        out.hc_dim = try product(out.hc, out.n_embd);
        out.attn_out_rows = try product(heads, out.key_len);
        out.attn_q_columns = try product(out.attn_out_rows, 2); // `attn_q` holds `q` and `gate`
        out.attn_kv_columns = try product(heads_kv, out.key_len);
        out.attn_v_columns = try product(heads_kv, out.value_len);
        out.indexer_heads = index_heads;
        out.index_q_columns = try product(index_heads, out.index_key_len);
        const key_dim: u64 = try product(out.state_size, groups);
        out.value_dim = try product(out.state_size, out.time_step_rank);
        // The sum of two stored dimensions, so past what one dimension can hold on its own.
        out.conv_columns = try dimension_range(try product(2, key_dim) + out.value_dim);
        // The two PLE counts price a dimension only for a config that declares a PLE block: a file
        // with no `qwen4exp.ple.layers` key leaves the group all zero, `validate` skips its PLE
        // guards at that zero head count, and `dimension_range` refuses a dimension of no elements.
        if (config.ple.head_count != 0) {
            out.ple_dim = try dimension_range(config.ple.embedding_length_per_layer_input);
            out.ple_conv_kernel = try dimension_range(config.ple.conv_kernel);
        }
        out.ple_rows_min = ple_rows_min(config);
        assert(out.ple_rows_min >= 1 or config.ple.head_count == 0); // the head walk found its rows
        return out;
    }

    /// The model-level tensors. `token_embd` is bound first: the checkpoint has no vocabulary
    /// count in its metadata, so its own row count is what `output.weight` is priced against.
    pub fn bind_model(self: *Binder) Error!Model {
        const before: u64 = self.tensors_bound;
        const d: Derived = try self.derived();
        const token_embd: Tensor = try self.require_rows(
            layer_none,
            "token_embd.weight",
            .{ d.n_embd, 1, 1, 1 },
        );
        const vocab: Dims = token_embd.info.dimensions;
        const found: Error!Tensor = self.require(layer_none, "output.weight", vocab);
        const output: Tensor = found catch |err| switch (err) {
            error.MissingTensor => token_embd, // the tied case: the embedding doubles as the output
            else => |e| return e,
        };
        var ple_table: ?Tensor = null;
        if (self.config.ple.head_count != 0) { // the config says whether there is a table
            ple_table = try self.require_rows(
                layer_none,
                "per_layer_token_embd.weight",
                .{ d.ple_dim, d.ple_rows_min, 1, 1 },
            );
        }
        const model: Model = .{
            .token_embd = token_embd,
            .output = output,
            .hc_head_norm = try self.require(
                layer_none,
                "output_hc_norm.weight",
                .{ d.hc_dim, 1, 1, 1 },
            ),
            .hc_head_down = try self.require(
                layer_none,
                "output_hc_down.weight",
                .{ d.hc_dim, d.hc_lr, 1, 1 },
            ),
            .hc_head_up = try self.require(
                layer_none,
                "output_hc_up.weight",
                .{ d.hc_lr, d.hc_dim, 1, 1 },
            ),
            .per_layer_token_embd = ple_table,
            .output_tied = gguf_model_files.find_tensor(self.files, "output.weight") == null,
        };
        const optional: u64 = @intFromBool(self.config.ple.head_count != 0);
        // A tied `output` reuses `token_embd`'s view instead of standing on a lookup of its own,
        // so one fewer name was bound than this struct has fields.
        const tied: u64 = @intFromBool(model.output_tied);
        const bound: u64 = tensor_field_count(Model) + optional - tied;
        assert(self.tensors_bound - before == bound); // Postcondition: every lookup is counted
        // Paired with the count above: the flag it subtracted names the view `output` holds.
        assert(model.output_tied == std.mem.eql(u8, model.output.info.name, "token_embd.weight"));
        // `down` and `up` share `hc_dim`
        assert(model.hc_head_down.info.dimensions[0] == model.hc_head_up.info.dimensions[1]);
        return model;
    }

    /// The tensors of block `layer`, its kind taken from the config's interval. Refuses
    /// `PleLayerIsAttention` when the config injects PLE at a layer the interval makes
    /// full-attention: the checkpoint holds `ple_*` for that block and none of `indexer.*`, and a
    /// struct cannot hold both halves of that contradiction.
    pub fn bind_layer(self: *Binder, layer: u32) Error!Layer {
        const before: u64 = self.tensors_bound;
        const d: Derived = try self.derived();
        // `is_full_attention` is total: it answers `false` for every layer when the interval is 0,
        // and `from_metadata` has already refused that config (`src/model/config.zig`'s
        // `check_recurrent_layers`), so no error can come out of the interval here.
        const full: bool = model_config.is_full_attention(self.config, layer);
        if (self.config.ple.head_count != 0 and model_config.injects_ple(self.config, layer) and
            full) return error.PleLayerIsAttention;
        const ple_present: bool = self.config.ple.head_count != 0 and
            model_config.injects_ple(self.config, layer);
        const layer_struct: Layer = .{
            .index = layer,
            .kind = if (full) .attention else .delta_net,
            .hc_attn = try self.bind_hc(layer, &d, "attn"),
            .hc_ffn = try self.bind_hc(layer, &d, "ffn"),
            .mixer = if (full)
                .{ .attention = try self.bind_attention(layer, &d) }
            else
                .{ .delta_net = try self.bind_delta_net(layer, &d) },
            .ffn = try self.bind_ffn(layer, &d),
            .ple = if (ple_present) try self.bind_ple_mix(layer, &d) else null,
        };
        var bound: u64 = 2 * tensor_field_count(Hc_mix) + tensor_field_count(Ffn);
        bound += if (full) tensor_field_count(Attention) else tensor_field_count(Delta_net);
        bound += if (ple_present) tensor_field_count(Ple_mix) else 0;
        assert(self.tensors_bound - before == bound); // Postcondition: every field above was bound
        assert(layer_struct.index == layer); // and the struct says which block it is
        assert(layer_struct.hc_attn.inject.info.dimensions[1] ==
            layer_struct.hc_ffn.inject.info.dimensions[1]); // the two mixes hold the same streams
        return layer_struct;
    }

    fn bind_hc(
        self: *Binder,
        layer: u32,
        d: *const Derived,
        comptime tag: []const u8,
    ) Error!Hc_mix {
        const before: u64 = self.tensors_bound;
        const mix: Hc_mix = .{
            .norm = try self.require(
                layer,
                "hc_" ++ tag ++ "_norm.weight",
                .{ d.hc_dim, 1, 1, 1 },
            ),
            .down = try self.require(
                layer,
                "hc_" ++ tag ++ "_down.weight",
                .{ d.hc_dim, d.hc_lr, 1, 1 },
            ),
            .up = try self.require(
                layer,
                "hc_" ++ tag ++ "_up.weight",
                .{ d.hc_lr, d.hc_dim, 1, 1 },
            ),
            .inject = try self.require(
                layer,
                "hc_" ++ tag ++ "_inject.weight",
                .{ d.hc_dim, d.hc, 1, 1 },
            ),
        };
        assert(self.tensors_bound - before == tensor_field_count(Hc_mix)); // four tensors per mix
        assert(mix.inject.info.dimensions[1] == d.hc); // `inject` maps to one column per stream
        // the low-rank face is shared
        assert(mix.down.info.dimensions[1] == mix.up.info.dimensions[0]);
        return mix;
    }

    fn bind_delta_net(self: *Binder, layer: u32, d: *const Derived) Error!Delta_net {
        const before: u64 = self.tensors_bound;
        const mixer: Delta_net = .{
            .qkv = try self.require(layer, "attn_qkv.weight", .{ d.n_embd, d.conv_columns, 1, 1 }),
            .gate = try self.require(layer, "attn_gate.weight", .{ d.n_embd, d.value_dim, 1, 1 }),
            .conv = try self.require(
                layer,
                "ssm_conv1d.weight",
                .{ d.conv_kernel, d.conv_columns, 1, 1 },
            ),
            .dt_bias = try self.require(layer, "ssm_dt.bias", .{ d.time_step_rank, 1, 1, 1 }),
            .alpha = try self.require(
                layer,
                "ssm_alpha.weight",
                .{ d.n_embd, d.time_step_rank, 1, 1 },
            ),
            .beta = try self.require(
                layer,
                "ssm_beta.weight",
                .{ d.n_embd, d.time_step_rank, 1, 1 },
            ),
            .a = try self.require(layer, "ssm_a", .{ d.time_step_rank, 1, 1, 1 }),
            .norm = try self.require(layer, "ssm_norm.weight", .{ d.state_size, 1, 1, 1 }),
            .out = try self.require(layer, "ssm_out.weight", .{ d.value_dim, d.n_embd, 1, 1 }),
        };
        // nine tensors, no more
        assert(self.tensors_bound - before == tensor_field_count(Delta_net));
        assert(mixer.out.info.dimensions[1] == d.n_embd); // `out` writes back into the stream
        // `qkv` and `conv` agree on the channel count
        assert(mixer.qkv.info.dimensions[1] == mixer.conv.info.dimensions[1]);
        return mixer;
    }

    fn bind_attention(self: *Binder, layer: u32, d: *const Derived) Error!Attention {
        const before: u64 = self.tensors_bound;
        const mixer: Attention = .{
            .q = try self.require(layer, "attn_q.weight", .{ d.n_embd, d.attn_q_columns, 1, 1 }),
            .k = try self.require(layer, "attn_k.weight", .{ d.n_embd, d.attn_kv_columns, 1, 1 }),
            .v = try self.require(layer, "attn_v.weight", .{ d.n_embd, d.attn_v_columns, 1, 1 }),
            .out = try self.require(
                layer,
                "attn_output.weight",
                .{ d.attn_out_rows, d.n_embd, 1, 1 },
            ),
            .q_norm = try self.require(layer, "attn_q_norm.weight", .{ d.key_len, 1, 1, 1 }),
            .k_norm = try self.require(layer, "attn_k_norm.weight", .{ d.key_len, 1, 1, 1 }),
            .index_q = try self.require(
                layer,
                "indexer.q_proj.weight",
                .{ d.n_embd, d.index_q_columns, 1, 1 },
            ),
            .index_k = try self.require(
                layer,
                "indexer.k_proj.weight",
                .{ d.n_embd, d.index_key_len, 1, 1 },
            ),
            .index_q_norm = try self.require(
                layer,
                "indexer.q_norm.weight",
                .{ d.index_key_len, 1, 1, 1 },
            ),
            .index_k_norm = try self.require(
                layer,
                "indexer.k_norm.weight",
                .{ d.index_key_len, 1, 1, 1 },
            ),
        };
        // ten tensors, no more
        assert(self.tensors_bound - before == tensor_field_count(Attention));
        assert(mixer.q.info.dimensions[1] == mixer.out.info.dimensions[0] * 2); // `out` transposed
        // `q_proj` is one `index_key_len` table per indexer head
        assert(mixer.index_q.info.dimensions[1] == mixer.index_k.info.dimensions[1] *
            d.indexer_heads);
        return mixer;
    }

    fn bind_ffn(self: *Binder, layer: u32, d: *const Derived) Error!Ffn {
        const before: u64 = self.tensors_bound;
        const ffn: Ffn = .{
            .router = try self.require(
                layer,
                "ffn_gate_inp.weight",
                .{ d.n_embd, d.expert_count, 1, 1 },
            ),
            .gate_bias = try self.require(
                layer,
                "ffn_gate_inp_shexp.weight",
                .{ d.n_embd, 1, 1, 1 },
            ),
            .gate_exps = try self.require(
                layer,
                "ffn_gate_exps.weight",
                .{ d.n_embd, d.ff_expert, d.expert_count, 1 },
            ),
            .up_exps = try self.require(
                layer,
                "ffn_up_exps.weight",
                .{ d.n_embd, d.ff_expert, d.expert_count, 1 },
            ),
            .down_exps = try self.require(
                layer,
                "ffn_down_exps.weight",
                .{ d.ff_expert, d.n_embd, d.expert_count, 1 },
            ),
            .gate_shexp = try self.require(
                layer,
                "ffn_gate_shexp.weight",
                .{ d.n_embd, d.ff_shared, 1, 1 },
            ),
            .up_shexp = try self.require(
                layer,
                "ffn_up_shexp.weight",
                .{ d.n_embd, d.ff_shared, 1, 1 },
            ),
            .down_shexp = try self.require(
                layer,
                "ffn_down_shexp.weight",
                .{ d.ff_shared, d.n_embd, 1, 1 },
            ),
        };
        assert(self.tensors_bound - before == tensor_field_count(Ffn)); // eight tensors, no more
        assert(ffn.down_exps.info.dimensions[0] == d.ff_expert); // the stacked cube is transposed
        // and its `n_embd` face matches
        assert(ffn.gate_exps.info.dimensions[0] == ffn.down_exps.info.dimensions[1]);
        return ffn;
    }

    fn bind_ple_mix(self: *Binder, layer: u32, d: *const Derived) Error!Ple_mix {
        const before: u64 = self.tensors_bound;
        const mix: Ple_mix = .{
            .key = try self.require(layer, "ple_key.weight", .{ d.n_embd, d.hc_dim, 1, 1 }),
            .value = try self.require(layer, "ple_value.weight", .{ d.n_embd, d.n_embd, 1, 1 }),
            .norm_key = try self.require(layer, "ple_norm_key.weight", .{ d.hc_dim, 1, 1, 1 }),
            .norm_query = try self.require(layer, "ple_norm_query.weight", .{ d.hc_dim, 1, 1, 1 }),
            .norm_conv = try self.require(layer, "ple_norm_conv.weight", .{ d.hc_dim, 1, 1, 1 }),
            .conv = try self.require(
                layer,
                "ple_conv1d.weight",
                .{ d.ple_conv_kernel, d.hc_dim, 1, 1 },
            ),
        };
        assert(self.tensors_bound - before == tensor_field_count(Ple_mix)); // six tensors, no more
        // `value` is a square table over the stream, and the three norms price `key`'s width
        assert(mix.value.info.dimensions[1] == mix.value.info.dimensions[0]);
        assert(mix.norm_key.info.dimensions[0] == mix.key.info.dimensions[1]);
        return mix;
    }
};

/// A stored dimension must hold at least one element and no more than the element count
/// `gguf/tensor_info.zig` prices a tensor's bytes with. Units: elements.
fn dimension_range(value: u64) Error!u64 {
    if (value < 1 or value > gguf_tensor_info.element_count_max) return error.ShapeOutOfRange;
    return value;
}

/// The product of two config counts, refused when it leaves that range: a config whose derived
/// dimension cannot be a stored one prices a tensor no checkpoint can hold. Units: elements.
fn product(a: u64, b: u64) Error!u64 {
    const wide: u128 = @as(u128, a) * @as(u128, b);
    if (wide > gguf_tensor_info.element_count_max) return error.ShapeOutOfRange;
    return @intCast(wide);
}

/// The least number of rows `per_layer_token_embd.weight` can hold: the highest
/// `head_offsets[h] + head_vocab_sizes[h]` over the heads the config declares. Units: rows. The
/// reference takes its maximum over that same sum (`src/models/qwen4exp.cpp:175`). It prices no
/// error of its own: the caller has run `model/config.zig`'s `validate`, which bounds `head_count`
/// by the length of the two arrays walked here and each half of the pair, and their sum, by
/// `model_config.ple_head_range_max` -- the `comptime` block below is what makes that bound
/// sufficient for the addition.
fn ple_rows_min(config: *const Config) u64 {
    var least: u64 = 0;
    var head: u64 = 0;
    while (head < config.ple.head_count) : (head += 1) {
        const sum: u64 = config.ple.head_offsets[head] + config.ple.head_vocab_sizes[head];
        if (sum > least) least = sum;
    }
    return least;
}

comptime {
    // Two `ple_head_range_max` halves sum inside a `u64`, and the bound sits inside the range a
    // stored dimension may hold: what `model/config.zig`'s `validate` guarantees of every head is
    // what lets `ple_rows_min` add and price without a guard of its own.
    assert(2 * model_config.ple_head_range_max < std.math.maxInt(u64));
    assert(model_config.ple_head_range_max < gguf_tensor_info.element_count_max);
}

// --------------------------------------------------------------------------- fixtures

/// Test helper: one row of a fixture's tensor table: the name a shard stores, and the four
/// dimensions it stores. Every fixture tensor is `f32`, four bytes an element.
const Fix_row = struct {
    name: []const u8,
    dims: Dims,
};

/// Test helper: the `f32` byte count of one row's four dimensions. Units: bytes.
fn fix_row_bytes(dims: Dims) u64 {
    var elements: u64 = 1;
    for (dims) |dimension| elements *= dimension;
    return elements * 4;
}

/// Test helper: the fixture file's alignment. Units: bytes. `gguf/file.zig`'s default, and every
/// stored offset must be a multiple of it.
const fix_alignment: u64 = 32;

/// Test helper: `bytes` rounded up to a whole number of alignment units. Units: bytes.
fn fix_align_up(bytes: u64) u64 {
    return (bytes + fix_alignment - 1) / fix_alignment * fix_alignment;
}

/// Test helper: the four hyper-connection tensors of one mix, in the order `Hc_mix` declares its
/// fields. `fix_under` puts the block and the mix tag in the prefix and the leaf opens with the
/// underscore that joins them: `blk.0.hc_attn` plus `_norm.weight` is the checkpoint's
/// `blk.0.hc_attn_norm.weight`, the name `tests/golden/ops/README.md` records.
const fix_hc = [_]Fix_row{
    .{ .name = "_norm.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "_down.weight", .dims = .{ 16, 4, 1, 1 } },
    .{ .name = "_up.weight", .dims = .{ 4, 16, 1, 1 } },
    .{ .name = "_inject.weight", .dims = .{ 16, 2, 1, 1 } },
};

/// Test helper: the MoE FFN of one block, names below the block prefix, in the order `Ffn`
/// declares its fields.
const fix_ffn = [_]Fix_row{
    .{ .name = "ffn_gate_inp.weight", .dims = .{ 8, 3, 1, 1 } },
    .{ .name = "ffn_gate_inp_shexp.weight", .dims = .{ 8, 1, 1, 1 } },
    .{ .name = "ffn_gate_exps.weight", .dims = .{ 8, 5, 3, 1 } },
    .{ .name = "ffn_up_exps.weight", .dims = .{ 8, 5, 3, 1 } },
    .{ .name = "ffn_down_exps.weight", .dims = .{ 5, 8, 3, 1 } },
    .{ .name = "ffn_gate_shexp.weight", .dims = .{ 8, 5, 1, 1 } },
    .{ .name = "ffn_up_shexp.weight", .dims = .{ 8, 5, 1, 1 } },
    .{ .name = "ffn_down_shexp.weight", .dims = .{ 5, 8, 1, 1 } },
};

/// Test helper: the nine DeltaNet tensors of a recurrent block, in the order `Delta_net`
/// declares its fields.
const fix_delta = [_]Fix_row{
    .{ .name = "attn_qkv.weight", .dims = .{ 8, 14, 1, 1 } },
    .{ .name = "attn_gate.weight", .dims = .{ 8, 6, 1, 1 } },
    .{ .name = "ssm_conv1d.weight", .dims = .{ 2, 14, 1, 1 } },
    .{ .name = "ssm_dt.bias", .dims = .{ 3, 1, 1, 1 } },
    .{ .name = "ssm_alpha.weight", .dims = .{ 8, 3, 1, 1 } },
    .{ .name = "ssm_beta.weight", .dims = .{ 8, 3, 1, 1 } },
    .{ .name = "ssm_a", .dims = .{ 3, 1, 1, 1 } },
    .{ .name = "ssm_norm.weight", .dims = .{ 2, 1, 1, 1 } },
    .{ .name = "ssm_out.weight", .dims = .{ 6, 8, 1, 1 } },
};

/// Test helper: the ten attention and indexer tensors of a full-attention block, in the order
/// `Attention` declares its fields. `attn_v` is 6 columns to `attn_k`'s 4: the config prices a
/// wider value than key, which is what tells those two names apart.
const fix_attn = [_]Fix_row{
    .{ .name = "attn_q.weight", .dims = .{ 8, 24, 1, 1 } },
    .{ .name = "attn_k.weight", .dims = .{ 8, 4, 1, 1 } },
    .{ .name = "attn_v.weight", .dims = .{ 8, 6, 1, 1 } },
    .{ .name = "attn_output.weight", .dims = .{ 12, 8, 1, 1 } },
    .{ .name = "attn_q_norm.weight", .dims = .{ 4, 1, 1, 1 } },
    .{ .name = "attn_k_norm.weight", .dims = .{ 4, 1, 1, 1 } },
    .{ .name = "indexer.q_proj.weight", .dims = .{ 8, 4, 1, 1 } },
    .{ .name = "indexer.k_proj.weight", .dims = .{ 8, 2, 1, 1 } },
    .{ .name = "indexer.q_norm.weight", .dims = .{ 2, 1, 1, 1 } },
    .{ .name = "indexer.k_norm.weight", .dims = .{ 2, 1, 1, 1 } },
};

/// Test helper: the six PLE tensors of the one block the config injects at, in the order `Ple_mix`
/// declares its fields.
const fix_ple = [_]Fix_row{
    .{ .name = "ple_key.weight", .dims = .{ 8, 16, 1, 1 } },
    .{ .name = "ple_value.weight", .dims = .{ 8, 8, 1, 1 } },
    .{ .name = "ple_norm_key.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "ple_norm_query.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "ple_norm_conv.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "ple_conv1d.weight", .dims = .{ 2, 16, 1, 1 } },
};

/// Test helper: the tensors that are not inside a block. `token_embd` holds 12 rows and
/// `output.weight` the same 12: the vocabulary count the metadata does not carry.
const fix_model = [_]Fix_row{
    .{ .name = "token_embd.weight", .dims = .{ 8, 12, 1, 1 } },
    .{ .name = "output.weight", .dims = .{ 8, 12, 1, 1 } },
    .{ .name = "output_hc_norm.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "output_hc_down.weight", .dims = .{ 16, 4, 1, 1 } },
    .{ .name = "output_hc_up.weight", .dims = .{ 4, 16, 1, 1 } },
    .{ .name = "per_layer_token_embd.weight", .dims = .{ 4, 9, 1, 1 } },
};

/// Test helper: `rows` with `prefix` put in front of every name.
fn fix_under(comptime prefix: []const u8, comptime rows: []const Fix_row) [rows.len]Fix_row {
    var out: [rows.len]Fix_row = undefined;
    for (rows, 0..) |row, index| out[index] = .{ .name = prefix ++ row.name, .dims = row.dims };
    return out;
}

/// Test helper: the whole two-block model: block 0 recurrent and PLE-injected, block 1
/// full-attention, the interval of 2 deciding which is which. Units: tensors.
const fix_rows = fix_model ++
    fix_under("blk.0.hc_attn", &fix_hc) ++
    fix_under("blk.0.hc_ffn", &fix_hc) ++
    fix_under("blk.0.", &fix_delta) ++
    fix_under("blk.0.", &fix_ple) ++
    fix_under("blk.0.", &fix_ffn) ++
    fix_under("blk.1.hc_attn", &fix_hc) ++
    fix_under("blk.1.hc_ffn", &fix_hc) ++
    fix_under("blk.1.", &fix_attn) ++
    fix_under("blk.1.", &fix_ffn);

/// Test helper: the tensor count of the full fixture. Units: tensors. Six model-level, 16
/// hyper-connection and FFN for each of two blocks, nine DeltaNet and six PLE for block 0, ten
/// attention and indexer for block 1.
const fix_tensor_count: u64 =
    6 + 2 * (4 * 2 + fix_ffn.len) + fix_delta.len + fix_ple.len + fix_attn.len;

/// Test helper: the backwards-branch quota the three helpers that walk `fix_rows` comparing names
/// need at compile time: 63 rows times the length of the name each is matched against.
const fix_eval_branch_quota = 100_000;

/// Test helper: the fixture with one name left out of its tensor table. `count` is how many rows
/// survive; the rows past it are never handed to the builder.
const Fix_subset = struct {
    rows: [fix_rows.len]Fix_row = @splat(.{ .name = "", .dims = @splat(0) }),
    count: u64 = 0,
};

fn fix_without(comptime drop: []const u8) Fix_subset {
    @setEvalBranchQuota(fix_eval_branch_quota);
    var out: Fix_subset = .{};
    for (fix_rows) |row| {
        if (std.mem.eql(u8, row.name, drop)) continue;
        out.rows[out.count] = row;
        out.count += 1;
    }
    return out;
}

/// Test helper: the complete fixture table, no name dropped. No row of `fix_rows` has an empty
/// name, so dropping `""` removes nothing and the count stays `fix_rows.len`.
const fix_all: Fix_subset = fix_without("");

/// Test helper: the names the no-PLE fixture loses: the per-layer table, and the six rows of the
/// block's PLE mix. Seven names, all of them in `fix_rows` once.
const fix_no_ple_names = [_][]const u8{
    "per_layer_token_embd.weight",
    "blk.0.ple_key.weight",
    "blk.0.ple_value.weight",
    "blk.0.ple_norm_key.weight",
    "blk.0.ple_norm_query.weight",
    "blk.0.ple_norm_conv.weight",
    "blk.0.ple_conv1d.weight",
};

/// Test helper: the fixture with every name of `drops` left out — more than one name for a config
/// that declares no PLE, whose table loses its per-layer row with the six mix rows of the block.
fn fix_drop(comptime drops: []const []const u8) Fix_subset {
    @setEvalBranchQuota(fix_eval_branch_quota);
    var out: Fix_subset = .{};
    for (fix_rows) |row| {
        var listed: bool = false;
        for (drops) |name| listed = listed or std.mem.eql(u8, row.name, name);
        if (!listed) {
            out.rows[out.count] = row;
            out.count += 1;
        }
    }
    // Postcondition: each name listed took exactly one row out of the table.
    assert(out.count + drops.len == fix_rows.len);
    return out;
}

/// Test helper: the fixture with one row's stored dimensions replaced — the name stays, so the
/// lookup succeeds and only the shape guard can answer.
fn fix_patched(comptime name: []const u8, comptime dims: Dims) Fix_subset {
    @setEvalBranchQuota(fix_eval_branch_quota);
    var out: Fix_subset = .{};
    for (fix_rows) |row| {
        out.rows[out.count] = if (std.mem.eql(u8, row.name, name))
            .{ .name = row.name, .dims = dims }
        else
            row;
        out.count += 1;
    }
    return out;
}

/// Test helper: the room a fixture file needs: 60 bytes of info per tensor at most, the names all
/// shorter than that, and a data section past the largest offset any table reaches. Units: bytes.
const fix_buffer_bytes: u64 = 24 + 8192 + fix_data_bytes;
const fix_data_bytes: u64 = 16_384;

/// Test helper: one fixture model as the bytes `gguf/file.zig`'s `parse` takes. `rows` is the
/// tensor table; the offsets walk the data section in table order, each one a multiple of
/// `fix_alignment`.
fn fix_file(
    buffer: *[fix_buffer_bytes]u8,
    data: *[fix_data_bytes]u8,
    comptime rows: []const Fix_row,
) gguf_builder.Error![]const u8 {
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, rows.len, 0);
    var cursor: u64 = 0;
    for (rows) |row| {
        try builder.add_tensor(row.name, &row.dims, .f32, cursor);
        // the next tensor starts on an aligned byte
        cursor += fix_align_up(fix_row_bytes(row.dims));
    }
    assert(cursor <= fix_data_bytes); // Precondition: the data section holds the whole table
    // Precondition: the fixture's own arithmetic, checked before any of it is trusted below.
    assert(fix_row_bytes(.{ 8, 12, 1, 1 }) == 384); // the embedding table, 96 `f32`
    assert(fix_align_up(1) == fix_alignment); // one byte is a whole alignment unit
    assert(fix_align_up(33) == 64); // and 33 bytes are two units
    assert(fix_align_up(fix_row_bytes(.{ 2, 14, 1, 1 })) == 128); // the conv cube is padded up
    return builder.finish(fix_alignment, data);
}

/// Test helper: the config the fixture's shapes are priced from. Every count is small and distinct
/// from the counts it could be confused with, so a dimension priced from the wrong one cannot
/// match a tensor bound under another name: 8 streams wide, 2 hyper-connection streams of 4 low
/// rank, 3 attention heads of 4 with 1 KV head and a value length of 6, 2 indexer heads of 2, a
/// DeltaNet of 2 by 2 groups and a rank of 3, 3 experts of width 5, and a PLE of two heads holding
/// 5 and 4 rows.
fn fix_config() Config {
    var config: Config = std.mem.zeroes(Config);
    config.block_count = 2;
    config.context_length = 32;
    config.embedding_length = 8;
    config.head_count = 3;
    config.head_count_kv = 1;
    config.attention_key_length = 4;
    config.attention_value_length = 6;
    config.layer_norm_rms_epsilon = 0.00001;
    config.rope_dimension_count = 4;
    config.rope_freq_base = 10000.0;
    config.expert_count = 3;
    config.expert_used_count = 2;
    config.expert_feed_forward_length = 5;
    config.expert_shared_feed_forward_length = 5;
    config.full_attention_interval = 2;
    config.ssm_conv_kernel = 2;
    config.ssm_state_size = 2;
    config.ssm_group_count = 2;
    config.ssm_time_step_rank = 3;
    config.ssm_inner_size = 6;
    config.hyper_connection_count = 2;
    config.hyper_connection_low_rank = 4;
    config.indexer_head_count = 2;
    config.indexer_key_length = 2;
    config.indexer_top_k = 4;
    config.ple.ngram_size = 2;
    config.ple.heads_per_ngram = 2;
    config.ple.conv_kernel = 2;
    config.ple.embedding_length_per_layer_input = 4;
    config.ple.head_count = 2;
    config.ple.layers = 0; // block 0 is the PLE block, and block 1 is not
    config.ple.layer_multipliers = @splat(1);
    config.ple.head_offsets = @splat(0);
    config.ple.head_vocab_sizes = @splat(0);
    config.ple.head_offsets[1] = 5; // head 1 starts at row 5 ...
    config.ple.head_vocab_sizes[0] = 5; // ... and head 0 holds rows 0 .. 5
    config.ple.head_vocab_sizes[1] = 4; // so the table reaches row 9 at least
    // Precondition: the config prices the shapes the fixture's table stores, each pair an
    // expression `derived` computes, and every two counts a binding could trade places with a
    // different number here.
    assert(config.head_count * config.attention_key_length == 12); // `attn_output` is [12, 8]
    assert(config.ssm_group_count * config.ssm_state_size == 4); // `key` is 4 wide, not 8
    assert(config.ssm_group_count * config.ssm_state_size * 2 + config.ssm_state_size *
        config.ssm_time_step_rank == 14); // `qkv` is [8, 14]
    assert(config.hyper_connection_count * config.embedding_length == 16); // `down` is [16, 4]
    assert(config.indexer_key_length != config.attention_key_length); // the `q_proj` widths differ
    assert(config.head_count_kv * config.attention_value_length == 6); // `attn_v` is [8, 6]
    assert(config.attention_value_length != config.attention_key_length); // `k` and `v` differ
    assert(config.indexer_head_count * config.indexer_key_length == 4); // `q_proj` is [8, 4]
    assert(config.ple.head_offsets[1] + config.ple.head_vocab_sizes[1] == 9); // the table's 9 rows
    assert(config.expert_count != config.expert_used_count); // 3 stored against 2 used
    assert(config.expert_feed_forward_length != config.embedding_length); // 5 wide against 8
    return config;
}

/// Test helper: a `ModelFiles` of one parsed shard. The parsed file views `buffer`, which the
/// caller owns for as long as the binding lives; no bytes of `data` are ever read by a bind.
fn fix_files(files: *ModelFiles, file: *gguf_file.File) void {
    files.files[0] = file.*;
    files.shard_count = 1;
}

/// Test helper: the rows of `subset` written to a fixture file, parsed back, and assembled into
/// `files`. `buffer` and `data` belong to the caller and hold the bytes every view points at, and
/// the caller releases the two arrays the parse allocated with `gguf_file.deinit`.
fn fix_parse(
    buffer: *[fix_buffer_bytes]u8,
    data: *[fix_data_bytes]u8,
    file: *gguf_file.File,
    files: *ModelFiles,
    comptime subset: Fix_subset,
) !void {
    const bytes: []const u8 = try fix_file(buffer, data, subset.rows[0..subset.count]);
    file.* = try gguf_file.parse(std.testing.allocator, bytes);
    // Postcondition: the reader found the number of tensor infos the writer was told to write,
    // so a helper that dropped the wrong rows is caught before any binding reads the table.
    assert(file.*.tensors.len == subset.count);
    // Paired: the reader's first info answers the writer's first row, so a subset that wrote the
    // table in another order shows here rather than as a wrong lookup below.
    assert(std.mem.eql(u8, file.*.tensors[0].name, subset.rows[0].name));
    fix_files(files, file);
}

/// Test helper: what one fixture answered, and the trace it left behind. The parsed shard is
/// released before this returns, so only the refusal code and the trace's own copy of the refused
/// name outlive it: a test that wants a bound field parses the fixture itself with `fix_parse`.
const Fix_answer = struct {
    reason: ?Error, // null when the bind succeeded
    trace: Trace,
};

/// Test helper: `bind_model` over the fixture whose table is `subset`.
fn fix_bind_model(comptime subset: Fix_subset, config: *const Config) !Fix_answer {
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, subset);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, config);
    // The answer, kept as the reason it refused, or `null` when the bind succeeded.
    const answer: Error!Model = binder.bind_model();
    const reason: ?Error = if (answer) |_| null else |err| err;
    // Postcondition: every name `bind_model` asks for is a model-level one, so a trace filled by a
    // refusal names no block.
    assert(binder.trace.layer == layer_none);
    return .{ .reason = reason, .trace = binder.trace };
}

/// Test helper: `bind_layer` of block `layer` over the fixture whose table is `subset`.
fn fix_bind_layer(
    comptime subset: Fix_subset,
    config: *const Config,
    layer: u32,
) !Fix_answer {
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, subset);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, config);
    // The answer, kept as the reason it refused, or `null` when the bind succeeded.
    const answer: Error!Layer = binder.bind_layer(layer);
    const reason: ?Error = if (answer) |_| null else |err| err;
    // Postcondition: a refusal that named a tensor named one of the block this helper asked for;
    // the config-level refusals fill nothing and leave the trace at `layer_none`.
    assert(binder.trace.layer == layer or binder.trace.layer == layer_none);
    return .{ .reason = reason, .trace = binder.trace };
}

comptime {
    assert(fix_rows.len == fix_tensor_count); // the table is the count the tests assert
    assert(fix_under("blk.7.", &fix_hc).len == 4); // the prefix adds bytes, never a row
    assert(fix_row_bytes(.{ 8, 5, 3, 1 }) == 480); // the cube is 120 elements of four bytes, `f32`
    assert(fix_without("output.weight").count == fix_rows.len - 1); // one name out, one row gone
    assert(fix_all.count == fix_rows.len); // and the helper that drops nothing really drops nothing
    // The seven names the no-PLE fixture loses: the per-layer table and the six rows of the mix.
    assert(fix_drop(&fix_no_ple_names).count == fix_rows.len - 7);
    // Each table holds one row per `Tensor` field of the struct it names, in field order, which is
    // how the two whole-block tests pair a name with the field that must hold it.
    assert(fix_hc.len == tensor_field_count(Hc_mix));
    assert(fix_delta.len == tensor_field_count(Delta_net));
    assert(fix_attn.len == tensor_field_count(Attention));
    assert(fix_ffn.len == tensor_field_count(Ffn));
    assert(fix_ple.len == tensor_field_count(Ple_mix));
}

// --------------------------------------------------------------------------- tests

test "the model's own tensors bind, and the views are priced rather than read" {
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding below reads a byte of this
    var files_array: ModelFiles = .{};
    const config: Config = fix_config();
    const bytes: []const u8 = try fix_file(&buffer, &data, fix_rows[0..]);
    var file: gguf_file.File = try gguf_file.parse(std.testing.allocator, bytes);
    defer gguf_file.deinit(&file, std.testing.allocator);
    fix_files(&files_array, &file);
    var binder: Binder = Binder.init(&files_array, &config);

    const model: Model = try binder.bind_model();
    try std.testing.expectEqualStrings("token_embd.weight", model.token_embd.info.name);
    try std.testing.expectEqualStrings("output.weight", model.output.info.name);
    try std.testing.expectEqual(Dims{ 8, 12, 1, 1 }, model.token_embd.info.dimensions);
    try std.testing.expectEqualStrings("output_hc_down.weight", model.hc_head_down.info.name);
    try std.testing.expectEqualStrings("output_hc_up.weight", model.hc_head_up.info.name);
    try std.testing.expect(!model.output_tied); // this checkpoint holds its own output
    try std.testing.expect(model.per_layer_token_embd != null);
    try std.testing.expectEqualStrings(
        "per_layer_token_embd.weight",
        model.per_layer_token_embd.?.info.name,
    );
    // five fields plus the PLE table
    try std.testing.expectEqual(@as(u64, 6), binder.tensors_bound);
    // The view is the shard's own bytes: 8 * 12 `f32`, none of them read.

    try std.testing.expectEqual(@as(u64, 384), model.token_embd.data.len);
    try std.testing.expectEqual(@as(u64, 144), model.per_layer_token_embd.?.data.len);
}

test "a name the file does not hold is refused, and the trace names it" {
    var config: Config = fix_config();
    // An absent `output.weight` is the tied case a test below covers, not a refusal, so the
    // model-level name dropped here is one the binder has no fallback for.
    const hc_norm: Fix_answer = try fix_bind_model(fix_without("output_hc_norm.weight"), &config);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), hc_norm.reason);
    try std.testing.expectEqualStrings("output_hc_norm.weight", hc_norm.trace.name_of());
    try std.testing.expectEqual(layer_none, hc_norm.trace.layer); // no block owns a model name
    // A name the file does not hold has no stored shape, and the config's price is still kept.
    try std.testing.expectEqual(Dims{ 16, 1, 1, 1 }, hc_norm.trace.expected);
    try std.testing.expectEqual(Dims{ 0, 0, 0, 0 }, hc_norm.trace.found);

    // One case per struct below it: the hyper-connection mix, the DeltaNet, the indexer, the
    // stacked FFN cube, and the PLE mix.
    const hc_up: Fix_answer = try fix_bind_layer(fix_without("blk.0.hc_ffn_up.weight"), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), hc_up.reason);
    try std.testing.expectEqualStrings("blk.0.hc_ffn_up.weight", hc_up.trace.name_of());
    try std.testing.expectEqual(@as(u32, 0), hc_up.trace.layer);

    // `ssm_a` is the one name of the table that carries no `.weight` suffix.
    const ssm_a: Fix_answer = try fix_bind_layer(fix_without("blk.0.ssm_a"), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), ssm_a.reason);
    try std.testing.expectEqualStrings("blk.0.ssm_a", ssm_a.trace.name_of());
    try std.testing.expectEqual(@as(u32, 0), ssm_a.trace.layer);

    const index_norm: Fix_answer =
        try fix_bind_layer(fix_without("blk.1.indexer.k_norm.weight"), &config, 1);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), index_norm.reason);
    try std.testing.expectEqualStrings("blk.1.indexer.k_norm.weight", index_norm.trace.name_of());
    try std.testing.expectEqual(@as(u32, 1), index_norm.trace.layer); // block 1 was asked for

    const down_exps: Fix_answer =
        try fix_bind_layer(fix_without("blk.0.ffn_down_exps.weight"), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), down_exps.reason);
    try std.testing.expectEqualStrings("blk.0.ffn_down_exps.weight", down_exps.trace.name_of());
    try std.testing.expectEqual(@as(u32, 0), down_exps.trace.layer);

    const ple_norm: Fix_answer =
        try fix_bind_layer(fix_without("blk.0.ple_norm_conv.weight"), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), ple_norm.reason);
    try std.testing.expectEqualStrings("blk.0.ple_norm_conv.weight", ple_norm.trace.name_of());
    try std.testing.expectEqual(@as(u32, 0), ple_norm.trace.layer);
}

test "a stored shape that disagrees with the config's price is refused" {
    var config: Config = fix_config();
    // One case per family, each on a different dimension slot, so a comparison widened to the
    // neighbouring slots cannot pass: slots 0, 1, 0, 1, 2 and 1 of the six shapes below.
    const emb: Fix_answer =
        try fix_bind_model(fix_patched("token_embd.weight", .{ 7, 12, 1, 1 }), &config);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), emb.reason);
    // The config prices 8 rows of the stream; the file stores 7 of them.
    try std.testing.expectEqual(Dims{ 8, 1, 1, 1 }, emb.trace.expected);
    try std.testing.expectEqual(Dims{ 7, 12, 1, 1 }, emb.trace.found);

    // The stream count of a hyper-connection mix: 2 by the config, 3 as stored.
    const inject: Fix_answer = try fix_bind_layer(
        fix_patched("blk.0.hc_attn_inject.weight", .{ 16, 3, 1, 1 }),
        &config,
        0,
    );
    try std.testing.expectEqual(@as(?Error, error.WrongShape), inject.reason);
    try std.testing.expectEqual(Dims{ 16, 2, 1, 1 }, inject.trace.expected);
    try std.testing.expectEqual(Dims{ 16, 3, 1, 1 }, inject.trace.found);

    // The convolution window: 2 taps priced, 3 stored, and the channels agree.
    const conv: Fix_answer =
        try fix_bind_layer(fix_patched("blk.0.ssm_conv1d.weight", .{ 3, 14, 1, 1 }), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), conv.reason);
    try std.testing.expectEqual(Dims{ 2, 14, 1, 1 }, conv.trace.expected);
    try std.testing.expectEqual(Dims{ 3, 14, 1, 1 }, conv.trace.found);

    // The doubled columns of `attn_q`: half of them stored, a wrong width either way.
    const q: Fix_answer =
        try fix_bind_layer(fix_patched("blk.1.attn_q.weight", .{ 8, 12, 1, 1 }), &config, 1);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), q.reason);
    try std.testing.expectEqual(Dims{ 8, 24, 1, 1 }, q.trace.expected);
    try std.testing.expectEqual(Dims{ 8, 12, 1, 1 }, q.trace.found);

    // The depth of the stacked-expert cube: 3 experts by the config, 4 as stored.
    const gate_exps: Fix_answer =
        try fix_bind_layer(fix_patched("blk.0.ffn_gate_exps.weight", .{ 8, 5, 4, 1 }), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), gate_exps.reason);
    try std.testing.expectEqual(Dims{ 8, 5, 3, 1 }, gate_exps.trace.expected);
    try std.testing.expectEqual(Dims{ 8, 5, 4, 1 }, gate_exps.trace.found);

    // `ple_key`'s width, stored at `ple_dim` instead of the `hc * n_embd` the mix maps to.
    const ple_key: Fix_answer =
        try fix_bind_layer(fix_patched("blk.0.ple_key.weight", .{ 8, 4, 1, 1 }), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), ple_key.reason);
    try std.testing.expectEqual(Dims{ 8, 16, 1, 1 }, ple_key.trace.expected);
    try std.testing.expectEqual(Dims{ 8, 4, 1, 1 }, ple_key.trace.found);
}

test "a tied output binds token_embd twice and says so" {
    var config: Config = fix_config();
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_without("output.weight"));
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);

    const model: Model = try binder.bind_model();
    try std.testing.expect(model.output_tied); // the negative space of the first test's `false`
    try std.testing.expectEqualStrings("token_embd.weight", model.output.info.name);
    // The same view twice, not a copy: one run of bytes, one length.
    try std.testing.expectEqual(model.token_embd.data.ptr, model.output.data.ptr);
    try std.testing.expectEqual(Dims{ 8, 12, 1, 1 }, model.output.info.dimensions);
    // Five lookups rather than six: the tied `output` stands behind no lookup of its own.
    try std.testing.expectEqual(@as(u64, 5), binder.tensors_bound);
    // The absent name was refused and the trace kept it; the caller caught that refusal.
    try std.testing.expectEqualStrings("output.weight", binder.trace.name_of());
    try std.testing.expectEqual(layer_none, binder.trace.layer);
}

test "a config with no PLE heads binds no per-layer table" {
    var config: Config = fix_config();
    // A file with no `qwen4exp.ple.layers` key leaves the whole group at the zeros `read_ple`
    // returns before it reads a single PLE key, and `validate` reads that zero head count as the
    // marker for a model with no PLE block: `Ple`'s doc names it and `injects_ple` reads it.
    config.ple = std.mem.zeroes(model_config.Ple);
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_drop(&fix_no_ple_names));
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);

    const model: Model = try binder.bind_model();
    try std.testing.expect(model.per_layer_token_embd == null); // no table to price
    try std.testing.expectEqual(@as(u64, 5), binder.tensors_bound); // five lookups, no table

    const layer: Layer = try binder.bind_layer(0); // the other entry point, same config
    try std.testing.expectEqual(@as(u32, 0), layer.index);
    try std.testing.expectEqual(model_config.Layer_kind.delta_net, layer.kind);
    try std.testing.expect(layer.ple == null); // and this block injects nothing

    // The second block of the fixture, bound whole: the only test that reaches every name of the
    // full-attention block, whose indexer and attention tensors no refusal test gets past.
    const other: Layer = try binder.bind_layer(1);
    try std.testing.expectEqual(@as(u32, 1), other.index);
    try std.testing.expectEqual(model_config.Layer_kind.attention, other.kind);
    try std.testing.expect(other.ple == null);
    // Every name of the whole full-attention block, paired with the struct field that must hold
    // it. Among the pairs the fixture prices at the same four dimensions are
    // `attn_q_norm.weight`/`attn_k_norm.weight`, `indexer.q_norm.weight`/
    // `indexer.k_norm.weight`, `attn_k.weight`/`indexer.q_proj.weight` and
    // `ffn_gate_exps.weight`/`ffn_up_exps.weight`, so no shape comparison tells the two of a pair
    // apart. The fixture row at a field's index names the tensor that field holds, and 4 plus 4
    // plus 10 plus 8 covers every field of this block.
    inline for (@typeInfo(Hc_mix).@"struct".field_names, fix_hc) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.1.hc_attn" ++ row.name,
            @field(other.hc_attn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Hc_mix).@"struct".field_names, fix_hc) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.1.hc_ffn" ++ row.name,
            @field(other.hc_ffn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Attention).@"struct".field_names, fix_attn) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.1." ++ row.name,
            @field(other.mixer.attention, field_name).info.name,
        );
    }
    inline for (@typeInfo(Ffn).@"struct".field_names, fix_ffn) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.1." ++ row.name,
            @field(other.ffn, field_name).info.name,
        );
    }
}

test "PLE injected at a full-attention layer is refused before any name is looked up" {
    var config: Config = fix_config();
    config.ple.layers = 1; // the interval of 2 makes block 1 the full-attention block
    // The table is left complete, so a missing name cannot be what this config answers.
    const refused: Fix_answer = try fix_bind_layer(fix_all, &config, 1);
    try std.testing.expectEqual(@as(?Error, error.PleLayerIsAttention), refused.reason);
    // Nothing was looked up, so the trace names no tensor and no block.
    try std.testing.expectEqualStrings("", refused.trace.name_of());
    try std.testing.expectEqual(layer_none, refused.trace.layer);

    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_all);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);
    // The model level holds no PLE mix, so the contradictory config binds it whole.
    const model: Model = try binder.bind_model();
    try std.testing.expect(model.per_layer_token_embd != null);
    // And block 0, recurrent and not injected at, binds with its `ple` field null.
    const layer: Layer = try binder.bind_layer(0);
    try std.testing.expectEqual(@as(u32, 0), layer.index);
    try std.testing.expectEqual(model_config.Layer_kind.delta_net, layer.kind);
    try std.testing.expect(layer.ple == null);
}

test "the PLE mix of the injected block binds whole" {
    var config: Config = fix_config(); // two PLE heads, injected at block 0, which is recurrent
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_all);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);

    const layer: Layer = try binder.bind_layer(0);
    try std.testing.expect(layer.ple != null); // the config injects at this block
    const ple: Ple_mix = layer.ple.?;
    // The conv window is the config's two taps over the `hc_dim` channels the mix maps to.
    try std.testing.expectEqual(Dims{ 2, 16, 1, 1 }, ple.conv.info.dimensions);
    try std.testing.expectEqualStrings("blk.0.ple_conv1d.weight", ple.conv.info.name);
    // The two projections face the stream at both ends, and the three norms price its width.
    try std.testing.expectEqual(Dims{ 8, 16, 1, 1 }, ple.key.info.dimensions);
    try std.testing.expectEqual(Dims{ 8, 8, 1, 1 }, ple.value.info.dimensions);
    try std.testing.expectEqual(Dims{ 16, 1, 1, 1 }, ple.norm_conv.info.dimensions);
    // Eight hyper-connection, nine DeltaNet, eight FFN, and the six this mix holds.
    try std.testing.expectEqual(@as(u64, 31), binder.tensors_bound);
    // The 31 names behind that count, each paired with the field that must hold it. Among the
    // pairs of this block priced at the same four dimensions are `ssm_dt.bias`/`ssm_a`,
    // `ssm_alpha.weight`/`ssm_beta.weight`, `ffn_gate_shexp.weight`/`ffn_up_shexp.weight`, and all
    // three `ple_norm_*` — so a field holding one of its neighbours answers every shape comparison
    // of the binder with the right number.
    inline for (@typeInfo(Hc_mix).@"struct".field_names, fix_hc) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0.hc_attn" ++ row.name,
            @field(layer.hc_attn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Hc_mix).@"struct".field_names, fix_hc) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0.hc_ffn" ++ row.name,
            @field(layer.hc_ffn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Delta_net).@"struct".field_names, fix_delta) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0." ++ row.name,
            @field(layer.mixer.delta_net, field_name).info.name,
        );
    }
    inline for (@typeInfo(Ffn).@"struct".field_names, fix_ffn) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0." ++ row.name,
            @field(layer.ffn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Ple_mix).@"struct".field_names, fix_ple) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0." ++ row.name,
            @field(layer.ple.?, field_name).info.name,
        );
    }
}

test "a config that prices a dimension of no elements is refused" {
    // `dimension_range` answers for one config count at a time, before any name is looked up.
    var zero_rows: Config = fix_config();
    zero_rows.embedding_length = 0; // the factor every `hc_dim` product takes
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors
    var binder: Binder = Binder.init(&no_shards, &zero_rows);
    try std.testing.expectError(error.ShapeOutOfRange, binder.derived());

    var zero_window: Config = fix_config();
    zero_window.attention_key_length = 0; // the length `attn_output`'s rows multiply out from
    var other: Binder = Binder.init(&no_shards, &zero_window);
    try std.testing.expectError(error.ShapeOutOfRange, other.derived());
}

test "a config that prices a dimension no tensor can hold is refused" {
    var config: Config = fix_config();
    config.ssm_state_size = std.math.maxInt(u32);
    config.ssm_time_step_rank = std.math.maxInt(u32);
    // Each count is still a stored one — `element_count_max` is 35_184_372_088_832, past a `u32` —
    // while the `value_dim` they price, 18_446_744_065_119_617_025 elements, is not.
    try std.testing.expect(config.ssm_state_size < gguf_tensor_info.element_count_max);
    try std.testing.expect(config.ssm_time_step_rank < gguf_tensor_info.element_count_max);

    // Every name of the fixture is present, and the config is refused before one is looked up.
    const refused: Fix_answer = try fix_bind_layer(fix_all, &config, 0);
    try std.testing.expectEqual(@as(?Error, error.ShapeOutOfRange), refused.reason);
    try std.testing.expectEqualStrings("", refused.trace.name_of()); // no tensor was named
    // The same guard answers the pricing call itself, with no shard behind it at all.
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors
    var binder: Binder = Binder.init(&no_shards, &config);
    try std.testing.expectError(error.ShapeOutOfRange, binder.derived());

    // A product sitting exactly on `element_count_max` is priced, not refused: 2^23 streams of
    // 2^22 rows is 2^45, which is what a stored dimension may hold.
    var at_bound: Config = fix_config();
    at_bound.hyper_connection_count = 8_388_608; // 2^23
    at_bound.embedding_length = 4_194_304; // 2^22
    var bound_binder: Binder = Binder.init(&no_shards, &at_bound);
    const wide: Derived = try bound_binder.derived();
    try std.testing.expectEqual(@as(u64, gguf_tensor_info.element_count_max), wide.hc_dim);
    // One row more in the second factor passes the bound, and this time the config is refused.
    var past_bound: Config = at_bound;
    past_bound.embedding_length = 4_194_305;
    var past_binder: Binder = Binder.init(&no_shards, &past_bound);
    try std.testing.expectError(error.ShapeOutOfRange, past_binder.derived());

    // The same pair around a sum instead of a product. The conv columns are `2 × key_dim +
    // value_dim`, `key_dim` is `state_size × group_count` and `value_dim` is `state_size ×
    // time_step_rank`: at 2^22 states, 4_194_303 groups and a rank of 2 the sum is 2^45 exactly,
    // which is what one stored dimension may hold.
    var conv_at: Config = fix_config();
    conv_at.ssm_state_size = 4_194_304;
    conv_at.ssm_group_count = 4_194_303;
    conv_at.ssm_time_step_rank = 2;
    var conv_binder: Binder = Binder.init(&no_shards, &conv_at);
    const conv_wide: Derived = try conv_binder.derived();
    try std.testing.expectEqual(8_388_608, conv_wide.value_dim); // the addend the sum ends with
    try std.testing.expectEqual(gguf_tensor_info.element_count_max, conv_wide.conv_columns);
    // One state more, and the same groups and rank price the sum 8_388_608 elements past that
    // bound: every stored count and product before it stays inside the range, so this is the sum.
    var conv_past: Config = conv_at;
    conv_past.ssm_state_size = 4_194_305;
    var conv_past_binder: Binder = Binder.init(&no_shards, &conv_past);
    try std.testing.expectError(error.ShapeOutOfRange, conv_past_binder.derived());
}

test "a PLE block of no taps or no width is refused before it is priced at zero" {
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors

    // A PLE block with no conv window or no per-layer width is refused by `model/config.zig`'s
    // `validate`, naming the field that is zero, before either count is priced into a shape.
    var no_taps: Config = fix_config();
    no_taps.ple.conv_kernel = 0;
    var taps_binder: Binder = Binder.init(&no_shards, &no_taps);
    try std.testing.expectError(error.PleConvKernelZero, taps_binder.derived());

    var no_width: Config = fix_config();
    no_width.ple.embedding_length_per_layer_input = 0;
    var width_binder: Binder = Binder.init(&no_shards, &no_width);
    try std.testing.expectError(error.PleEmbeddingLengthZero, width_binder.derived());

    // Both counts now go through `dimension_range` with every other count, so the widest `u32` a
    // config can hold is priced as itself -- inside what a stored dimension can hold -- and a tap
    // count of 7 is 7 taps, not a number the price changed.
    var wide: Config = fix_config();
    wide.ple.embedding_length_per_layer_input = std.math.maxInt(u32);
    wide.ple.conv_kernel = 7;
    var wide_binder: Binder = Binder.init(&no_shards, &wide);
    const priced: Derived = try wide_binder.derived();
    try std.testing.expectEqual(@as(u64, std.math.maxInt(u32)), priced.ple_dim);
    try std.testing.expectEqual(@as(u64, 7), priced.ple_conv_kernel);
}

test "a PLE head table the config refuses is never priced" {
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors

    // `model/config.zig` stores the two arrays the sums come from at `ple_head_count_max` slots,
    // which `src/ops/ple_rows.zig:27` prices at 64, so 64 heads is the most the walk can read. Its
    // highest pair is the head starting at row 630 and holding 7, which reaches row 637. The two
    // factors derive that count: n-grams of 2 over 64 heads per n-gram.
    var full_heads: Config = fix_config();
    full_heads.ple.heads_per_ngram = 64;
    full_heads.ple.head_count = 64;
    for (0..64) |head| {
        full_heads.ple.head_offsets[head] = head * 10;
        full_heads.ple.head_vocab_sizes[head] = 7;
    }
    var full_binder: Binder = Binder.init(&no_shards, &full_heads);
    const priced: Derived = try full_binder.derived();
    try std.testing.expectEqual(@as(u64, 637), priced.ple_rows_min);

    // One head past those two arrays: the head walk in `ple_rows_min` would index a slot neither
    // array holds.
    // `model/config.zig`'s `validate` answers this one, and not `ShapeOutOfRange`, because the
    // count that indexes an array is the config's business, not the price's.
    var past_arrays: Config = full_heads;
    past_arrays.ple.head_count = 65;
    var past_binder: Binder = Binder.init(&no_shards, &past_arrays);
    try std.testing.expectError(error.PleHeadCountInvalid, past_binder.derived());

    // The same config through the binder's own entry point: the refusal arrives with the config's
    // name for it, and no tensor was named, so `derived` priced nothing.
    const refused: Fix_answer = try fix_bind_layer(fix_all, &past_arrays, 0);
    try std.testing.expectEqual(@as(?Error, error.PleHeadCountInvalid), refused.reason);
    try std.testing.expectEqualStrings("", refused.trace.name_of()); // no lookup happened

    // A `head_count` its two factors do not derive: 3 is what (2 - 1) * 3 gives and the config
    // names 2, so the count that indexes the two arrays matches no model. The config answers its
    // own name for it, through `derived` and through `bind_layer` alike.
    var no_shape: Config = fix_config();
    no_shape.ple.heads_per_ngram = 3;
    var shape_binder: Binder = Binder.init(&no_shards, &no_shape);
    try std.testing.expectError(error.PleHeadCountMismatch, shape_binder.derived());
    const refused_shape: Fix_answer = try fix_bind_layer(fix_all, &no_shape, 0);
    try std.testing.expectEqual(@as(?Error, error.PleHeadCountMismatch), refused_shape.reason);

    // A pair whose sum would overflow the `u64` it is added in: each half is bounded before the
    // sum is taken, in the config's own check, and that is the answer the binder passes on.
    var wrapped: Config = fix_config();
    wrapped.ple.heads_per_ngram = 1; // (2 - 1) * 1 = the one head the walk reads
    wrapped.ple.head_count = 1;
    wrapped.ple.head_offsets[0] = std.math.maxInt(u64);
    wrapped.ple.head_vocab_sizes[0] = 1;
    var wrapped_binder: Binder = Binder.init(&no_shards, &wrapped);
    try std.testing.expectError(error.PleHeadRangeInvalid, wrapped_binder.derived());

    // The same pair one row short of the row index the gather addresses, summing to exactly that
    // bound: a guard of `>=` there would refuse a config whose table is not one row too large.
    var at_rows: Config = fix_config();
    at_rows.ple.heads_per_ngram = 1; // (2 - 1) * 1 = the one head the walk reads
    at_rows.ple.head_count = 1;
    at_rows.ple.head_offsets[0] = model_config.ple_head_range_max - 1;
    at_rows.ple.head_vocab_sizes[0] = 1;
    var rows_binder: Binder = Binder.init(&no_shards, &at_rows);
    const rows: Derived = try rows_binder.derived();
    try std.testing.expectEqual(model_config.ple_head_range_max, rows.ple_rows_min);

    // One row past it, and the price is refused before the walk that would add it.
    var past_rows: Config = at_rows;
    past_rows.ple.head_offsets[0] = model_config.ple_head_range_max;
    var past_rows_binder: Binder = Binder.init(&no_shards, &past_rows);
    try std.testing.expectError(error.PleHeadRangeInvalid, past_rows_binder.derived());
}
```
