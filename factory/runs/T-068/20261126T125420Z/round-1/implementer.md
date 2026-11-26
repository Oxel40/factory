# T-068 round 1 — implementer

## Summary

The plan's whole edit is the pin T-060 proposal 1 asks for, and it is already in the tree from the
orchestrator's `plan_files_applied` commit (`git show --stat HEAD`: `src/gguf/model_files.zig | 48
++++++`). I read it, verified every citation and number in it, and changed no line of it: the only
product-tree change since the task base is that block.

```
$ git diff --numstat f48602443f131809a585f94022007fcd9966d98a -- src tests bench build.zig build.zig.zon
48	0	src/gguf/model_files.zig
```

The named-file mutation pass over the three files the task names was run twice in this session —
once on a pristine extraction of the task base, once on the tree I ship — and both kill everything,
so there is nothing to claim and `tests/equivalent_mutants.jsonl` gains no line (it is unchanged at
12 lines).

Shipped tree (`FACTORY_STATE="$TMPDIR/state" MUTATION_BUDGET_S=1200 timeout 860
fitness/mutate.sh . "$TMPDIR/m" f48602443f131809a585f94022007fcd9966d98a src/gguf/cursor.zig
src/gguf/header.zig src/gguf/tensor_type.zig`, exit 0, 13:51:30 → 13:59:44Z):

```
### Mutation: 46 of 46 mutants killed (all of `src/gguf/cursor.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig`)

7 did not compile and count for nothing; 492 s.

No mutant survived.
```

```
$ jq '.mutants_generated, .mutants_planted, .mutants_killed, .mutants_survived, .mutants_equivalent, .mutants_invalid, .seconds, .survivors' "$TMPDIR/m.json"
53
46
46
0
0
7
492
[]
```

Task base (`git archive f48602443f131809a585f94022007fcd9966d98a | tar -x -C "$TMPDIR/base"`, then
the same three named files against that project, exit 0; that copy's
`src/gguf/model_files.zig` is 1134 lines and `grep -c "the shared fixture shard is opened"` in it
prints `0`, so it does not hold this test):

```
### Mutation: 46 of 46 mutants killed (all of `src/gguf/cursor.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig`)

7 did not compile and count for nothing; 462 s.

No mutant survived.
```

`jq '.mutants_generated, .mutants_planted, .mutants_killed, .mutants_survived, .mutants_invalid,
.survivors' "$TMPDIR/m-base.json"` → `53`, `46`, `46`, `0`, `7`, `[]`. So the added test is not what
kills any of the 46: the suite already did, exactly as plan §2 claims, and no refusal test was
invented for the named files (§9).

The diff-shaped pass my prompt gives, run as written
(`MUTATION_BUDGET_S=600 timeout 300 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation"
f48602443f131809a585f94022007fcd9966d98a`, exit 0):

```
### Mutation: not applicable (no src/ or tests/ line changed since `f48602443f13` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
```

`.mutants_generated` is `0`. The round's `no-surviving-mutants` row therefore passes with nothing
planted; the evidence for acceptance 1 is the two named-file runs above (the T-055 shape, plan §8).

**Claims: none.** No mutant survived, so no line was added to `tests/equivalent_mutants.jsonl` and
no already-killed mutant is claimed.

Each §7 item was reproduced in this session by a temporary edit restored from a `$TMPDIR` copy (no
`git checkout`), and the tree is clean afterwards (`git status --short` prints nothing):

1. `.f32` → `.f16` at `src/gguf/testing.zig:34` — `zig build test` exit 1, one failing test:
   ```
   error: 'gguf.model_files.test.the shared fixture shard is opened as the one-shard F32 model it is' failed:
          expected 0, found 1
          .../worktrees/T-068/src/gguf/model_files.zig:1176:5: ... in test.the shared fixture shard is opened as the one-shard F32 model it is
               try std.testing.expectEqual(@as(u32, 0), @backingInt(tensor.info.tensor_type));
   Build Summary: 27/29 steps succeeded (1 failed); 577/578 tests passed (1 failed)
   ```
2. same `.f16` fixture with the assertions at `:1176`/`:1177` swapped, so the length is priced first
   — `expected 48, found 24`, again `577/578 tests passed (1 failed)`.
3. `src/gguf/file.zig:211` reading `file.bytes[0 .. size]` — this test fails at `:1181` with
   `slices differ. first difference occurs at index 0 (0x0)` while the `:1177` length pin above it
   passed; `561/578 tests passed (17 failed)` (the plan's 17).
4. `src/gguf/testing.zig:17` `fixture_row_elements` 12 → 10 — `expected 144, found 136` at
   `src/gguf/model_files.zig:1151` (see Deviation 3 for the failure count).
5. `find_tensor(&model, "t2")` at `:1171` instead of `gguf_testing.fixture_tensor_name` — the test
   fails at `:1172` with `return error.TestUnexpectedResult;`, `577/578 tests passed (1 failed)`.
6. Appendix C.5 variant `const first: u64 = info.offset;` at `src/gguf/file.zig:209` — this test
   `terminated with signal ABRT` at `src/gguf/file.zig:210:11: ... in tensor_data` (`panic: reached
   unreachable code`), so `:1181` is never reached; `556/578 tests passed (3 failed, 19 crashed)` =
   22 failing, the plan's number.

## Files changed

- `src/gguf/model_files.zig` — `+48 -0`, one `test` block appended after the base file's last line:
  `test "the shared fixture shard is opened as the one-shard F32 model it is"` at `:1136`, with the
  fixture-size pin at `:1151` and the three element-type pins at `:1176` (type id `0`), `:1177`
  (byte length `48`) and `:1181` (the 48 bytes themselves). This is Appendix A as the orchestrator
  wrote it; I changed nothing in it.
- Nothing else in `src/`, `tests/`, `bench/`, `build.zig` or `build.zig.zon`. `tests/` was not
  touched, `tests/equivalent_mutants.jsonl` is unchanged at 12 lines, and `src/gguf/cursor.zig`,
  `src/gguf/header.zig`, `src/gguf/tensor_type.zig` and `src/gguf/testing.zig` hold no change —
  the two probes that edited `testing.zig` and one that edited `file.zig` were reverted from
  `$TMPDIR` copies before the final build, and `git status --short` is empty.

## Deviations from the plan

1. **§6 step 1's base revision.** The step runs the named pass with `HEAD` as base "on the
   unmodified tree". In this round `HEAD` is `f049de3` ("T-068: the plan's code, applied by the
   orchestrator"), which already contains the block, so `HEAD` cannot name the unmodified tree. I
   used the task base `f48602443f131809a585f94022007fcd9966d98a` in both runs, and got the
   unmodified tree by extracting that commit into `$TMPDIR/base` with `git archive` (both runs pasted
   above). Same 46 mutants, same 46 kills.
2. **§6 step 5's revert.** The step says `git checkout src/gguf/testing.zig`; I restored from
   `$TMPDIR/testing.zig.orig` (a `cp`) instead, and verified the result with `git status --short`
   (empty) and a re-run of `zig build test` for exit 0.
3. **Appendix C.4's failure count.** The plan writes "19 tests fail in that run: the two other
   readers of this fixture see the same 136 bytes." My run of exactly that edit prints
   `Build Summary: 27/29 steps succeeded (1 failed); 575/578 tests passed (3 failed)` — 3, not 19:
   this test plus the two other readers, which is what the plan's own clause describes. The line the
   plan quotes reproduces: `expected 144, found 136` at `src/gguf/model_files.zig:1151`. §7 item 3's
   count (17) and C.5's count (22) did reproduce as written.
4. **The pin's file, inherited from plan §2 against task acceptance 2.** The task's acceptance
   allows `tests/`, the test blocks of the three named files and of `src/gguf/testing.zig`, and the
   claims file; the plan puts the block in `src/gguf/model_files.zig`. I kept the plan's placement
   and re-measured its justification in this session: appending to `src/gguf/testing.zig`
   ```
   test {
       const gguf_model_files = @import("model_files.zig"); // probe only: does this make a cycle?
       _ = gguf_model_files;
   }
   ```
   makes the fitness table print `| no-import-cycles | import_cycles | 2 | <= 0 | 0 | yes | **FAIL**
   |` and `run.sh` exit 1. That probe is reverted; the shipped table's row is
   `| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |`. `tests/` holds only the
   golden-data programs (`tests/golden/*_test.zig`, one module each in `build.zig`), so a gguf
   fixture test there would need a new module in `build.zig` (§9 forbids it) and would sit away from
   the fixture's area.

## Feedback addressed

Round 1 — no feedback file.

## Fitness

`zig build` exit 0; `zig build test` exit 0 (a passing run prints no counts; the passing runs of
this session exit 0, and the failing probes above show the counts); `zig fmt src build.zig` exit 0
and changes nothing; `zig fmt --check src tests build.zig` exit 0;
`awk 'length > 100 {...}'` over `find src tests -name '*.zig' build.zig` prints nothing.

`FACTORY_STATE="$TMPDIR/state2" FITNESS_MUTATION_BASE=f48602443f131809a585f94022007fcd9966d98a
MUTATION_BUDGET_S=600 timeout 880 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-final"` →
exit 0, 14:11:30 → 14:11:53:

```
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.04296875 | >= 2 | 2.04296875 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 460 | no_decrease - | 459 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | - | yes | pass |
| fuzz-coverage | fuzz_edges | 847 | track - | 846 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | vacuous: no mutant planted |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | vacuous: no mutant planted |
| equivalent-mutants | mutants_equivalent | 0 | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | 0 | track - | - | no | pass |
| size | loc | 24499 | track - | 24451 | no | pass |

### Mutation: not applicable (no src/ or tests/ line changed since `f48602443f13` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
```

`tests` moved 459 → 460, which is the one new declaration. `wc -l src/gguf/model_files.zig` is 1182
as §3 predicts, and the longest line the block adds is 99 columns
(`awk 'FNR>=1136 {print FNR": "length}' src/gguf/model_files.zig | sort -t: -k2 -n | tail -3` →
`1149: 97`, `1173: 97`, `1141: 99`), so the `line_length_max` row's 100 is not this block's.

Every citation and number in the shipped comment was checked here: `docs/GGUF.md:62` is
`| 0 | F32 | 1 | 4 |` and `:63` `| 1 | F16 | 1 | 2 |`; `src/cli/inspect.zig:245` is
`try std.testing.expectEqual(@as(u64, 144), @as(u64, shard_bytes.len));`; `src/gguf/file.zig:56` is
`pub const alignment_default: u32 = 32;`; `src/gguf/testing.zig:34` is the `add_tensor(..., .f32,
0)` line and `:17` `pub const fixture_row_elements: u64 = 12;`. The size arithmetic in that comment
is the fixture's: 24 header + one info of 8 + 1 + 4 + 4 * 8 + 4 + 8 = 57 → 81, padded to 96 for the
32-byte default, + 48 = 144, which probe 4 pins.

## Concerns

- **Acceptance 1 is not measured by the gate.** The round's `no-surviving-mutants` row reads `0`
  "vacuous: no mutant planted" because the diff changes only a test block, which the tool does not
  mutate. The real evidence is the named-file runs above (46 of 46 killed on both trees, exit 0).
  To reproduce: `FACTORY_STATE="$TMPDIR/state" MUTATION_BUDGET_S=1200 timeout 860
  fitness/mutate.sh . "$TMPDIR/m" f48602443f131809a585f94022007fcd9966d98a src/gguf/cursor.zig
  src/gguf/header.zig src/gguf/tensor_type.zig` (492 s in this session).
- This round adds no coverage for the three named files; their mutants die with the suite as it
  already stood. If any of that code changes later, those 46 mutants must be re-run — they are not
  protected by anything this diff writes.
- `fuzz_edges` moved 846 → 847 between the two fitness runs of this session; tracked, not gated, and
  not caused by a test-only diff that touches no fuzzed code.
- `line_length_max` (100) and `assert_density` (2.04296875, gate 2) both sit close to their gates
  before this change and are unmoved by it.
