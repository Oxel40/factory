# T-102 round 2 — implementer

## Summary

Round 1's `src/model/block.zig` and its CLI wiring stand; this round changed no product behaviour.
It fixed the three items of the round-1 fitness table.

**`tests-releasesafe` (round 1 FAIL).** `fixture_ffn` built every empty tensor table as
`&zero_tensor_bytes(n)` — the address of a call result, which the language ends at the end of the
enclosing statement — so the `data` view of the fixture's router, gate bias, expert stacks and
shared expert pointed at dead stack by the time the block stepped over it. The round-1 failure tail
is that: the residual, the ids and one refusal all came out differently under LLVM (`expected
error.TooManyExperts, found void`, `expected 1, found 2`, `expected 0, found
0.37290096282958984`). The tables are now file-scope consts (`ffn_zero_stack_bytes`,
`ffn_zero_square_bytes`, `ffn_zero_bias_bytes`, `identity_bytes`), and `zero_tensor_bytes` is gone.
The test then failed on its own pinned residual, which had been measured off that dangling fixture.
It is re-measured in this session from a probe print in a `$TMPDIR` copy, in both modes, identical:

```
MEASURED 4015dadc 408d0cd5 408ad01d 40cce8a4 ids 2 1 eps 0.000001     # Debug
MEASURED 4015dadc 408d0cd5 408ad01d 40cce8a4 ids 2 1 eps 0.000001     # ReleaseSafe
```

and those are the four literals the test now pins. A third probe printed the fixture's live values,
which is what the test's comment states about them:

```
FFNOUT 0.13568838 0.37169906 ATTNSTREAM 0.62560344 1.0122476 FFNSTREAM 0.6434157 1.0074035 INJECT 9.274099 10.227838
```

**`format` (round 1 FAIL).** `src/model/block.zig` ended in a line holding one space and no final
newline (`git diff` showed `- ` /\ No newline at end of file`). `zig fmt --check` is clean now.

**`no-surviving-mutants` (round 1: 4 survivors).** The live fixture is no longer a fixture whose
answer is zero: both mixes now take their own unsaturating `up` and `inject` tables
(`attn_inject_weights` = `1, 2, 3, 4, 4, 3, 2, 1`, `ffn_inject_weights` its reverse — the second
mix's injection answers 9.274099 and 10.227838, far from the `2 * sigmoid(0) = 1` of an unwritten
one), the shared expert's three 2-by-2 projections are the identity, and the router's three rows
read the first value, the second and their sum out of the row the FFN is handed, which is why the
test can pin `ids[0] == 2` and `ids[1] == 1`. With the residual pinned to four bit patterns and the
ids pinned, the three `block.zig` survivors — the injection `matvec`, the second `mix`, the second
`combine` — are killed: `mutate.sh` now reports all three killed and only one survivor left, which
is claimed. The new `src/model/block.zig` Tests section adds plan §7.5's
`a buffer that is not the whole carve is refused`.

Real model, same command as the plan's (`app forward --check`, ReleaseSafe, token 760, this final
tree) — measured this session, not carried over:

```
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10
layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2
layer 1 max_abs 2.4715515226125717e-1 rel_l2 4.4245398798302865e-1
layer 2 max_abs 2.467614896595478e-1 rel_l2 3.694771612947334e-1
layer 3 missing
```

`ffn_moe_topk-0.bin` reads, as `xxd -e -g4` prints it, `47 d7 20 11e 135 82 156 a0 2e e2` =
`71 215 32 286 309 130 342 160 46 226`: the same ten experts the report prints, with the nearly tied
pair 130/309 in the opposite order. Layer 0 is inside the tolerance the plan proposes for a human
(`max_abs 5e-3`, `rel_l2 2e-2`); layers 1 and 2 run and their numbers are above, and PLE (T-103) is
what separates them from the reference.

## Files changed

`git diff --numstat` (round 2, against `d863bd4 T-102: round 1 (REVISE)`):

```
72	33	src/cli/forward.zig
48	1	src/model/block.zig
1	0	tests/equivalent_mutants.jsonl
```

- `src/cli/forward.zig` — fixture byte tables moved to file scope; `fixture_hc_mix` takes
  `inject_bytes`; the live fixture's `up` and two `inject` tables; the router table; the live test's
  pinned residual bits, pinned ids and rewritten comment; the `fixture_ffn`, `fixture_ffn_live` and
  `fixture_hc_mix` doc comments rewritten to what those tables now hold. No product line changed.
- `src/model/block.zig` — trailing whitespace and missing final newline; three `std.testing` aliases;
  a Tests section with `small`, `small_shape` and the carve-refusal test (the eight views pinned at
  `4, 4, 1, 4, 2, 2, 2, 4` by literal widths, `total_elements` pinned at 23, and the two
  `BufferLengthMismatch` sides plus `NoMemory`).
- `tests/equivalent_mutants.jsonl` — one appended claim (round 1's survivor at `forward.zig:328`).

## Deviations from the plan

- **§7.1–§7.4's whole-block tests live in `src/cli/forward.zig`, not `src/model/block.zig`** (round
  1's deviation, kept). They drive `block.step` through `layer_diff` on the synthetic model
  `tiny_block_derived` — `n_embd = 2`, `hc = 2`, `hc_dim = 4`, `hc_lr = 1`, three experts — with a
  capture directory built by `write_capture`/`write_layer_residual`. `src/model/block.zig` holds
  §7.5's refusal test. Rebuilding the mixer and FFN fixtures inside `block.zig` would duplicate the
  tables those tests already write.
- **§7.3 asks for saturated gates ("the low rank and gate are saturated (104 and -104) so `silu` and
  `sigmoid` answer exactly") in the test that separates the two injections.** Saturated gates answer
  a gated mean of zero, which is what the *zero* fixture (`fixture_layer`, `mix_up_weights = -1024`)
  is for; a test in which the second mix, the injection and the second combine are all visible has
  to be unsaturated. The live tables are `down` all ones and `up` all ones (four rows of one weight,
  so each gate value answers the bottleneck itself) with the two injections above.
- **§7.4's "the ids of this fixture differ from those the boundary stream would give" is not met.**
  The fixture router does make the ids depend on the row the FFN reads, and the test pins `2, 1`;
  but over the pre-block wide residual `1, 2, 3, 4` the boundary row ranks the same pair in the same
  order (logits `1, 2, 3`), so no id set separates the FFN mix's row from the boundary row. What
  separates them is the pinned residual: deleting the second `mix` line is a killed mutant
  (`src/model/block.zig:200`, Mutation below). The ids pin the router's rows and their order.
- **§6 step 1's anchor `comptime { _ = &step; }` is kept** although `layer_diff` has called `step`
  since round 1; the plan says to delete it when the caller lands. Deleting it would take a
  `statement-delete` mutant off a line no test reads, which is the same reason it is harmless to
  keep: it changes nothing the tests run.

## Feedback addressed

The feedback is the fitness table only ("The evaluator did not run"), so its three failing rows are
the items:

1. `tests-releasesafe | test_releasesafe_ok | 0` → fixed as described in Summary; `zig build test
   -Doptimize=ReleaseSafe -j2 --summary all` now prints `Build Summary: 31/31 steps succeeded;
   480/480 tests passed` and exits 0. The `golden output[N] … differ` / `gdn_step case …` lines in
   round 1's tail are the golden harness's own output, not failures: the same lines print in this
   green ReleaseSafe run's log while every step succeeds.
2. `format | fmt_ok | 0` → `zig fmt src build.zig` applied; `zig fmt --check src build.zig` exits 0
   with no output.
3. `no-surviving-mutants | mutants_survived | 4` → the three `src/model/block.zig` survivors
   (`160` injection `matvec`, `200` second `mix`, `202` second `combine`) are killed by the
   strengthened live test: it pins the residual's four bit patterns, the two expert ids and the FFN
   answer row that only the second combine adds back. The `src/cli/forward.zig:328` survivor is
   claimed in `tests/equivalent_mutants.jsonl`: `walk_runs` holds only four `assert` calls and the
   `return` below that `errdefer`, an `assert` panics rather than returning an error, and
   `block_run_new` already owns the run up to that line with its own `errdefer` — so no input runs
   the free.

## Fitness

```
zig build                                            exit 0
zig build test --summary all                         31/31 steps succeeded; 480/480 tests passed
zig build test -Doptimize=ReleaseSafe -j2 --summary all
                                                     31/31 steps succeeded; 480/480 tests passed
zig fmt --check src build.zig                        no output
awk 'length > 100' src/cli/forward.zig src/model/block.zig      no output
zig build -Doptimize=ReleaseFast --prefix $TMPDIR/rf exit 0 (12 s)
zig build -Doptimize=ReleaseSmall --prefix $TMPDIR/rs exit 0 (3 s)
```

`fitness/run.sh . "$TMPDIR/fitness3"` → `### Fitness: all gates pass`, 44 rows all `pass`, no `FAIL`
row. The rows round 1 failed:

```
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
```

The rows that moved:

```
| tests-never-shrink | tests | 648 | no_decrease - | 646 | yes | pass |
| assertion-density | assert_density | 2.0209302325581397 | >= 2 | 2.014423076923077 | yes | pass |
| comment-ratio | comment_ratio | 0.305 | <= 0.315 | 0.305 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| size | loc | 33243 | track - | 32611 | no | pass |
```

The mutation pass, run against the task base as the prompt gives it
(`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 fitness/mutate.sh . "$TMPDIR/mutation4"
2215bc075fa7c07ac4c8355c7e399d4b5003abb3`), exit 0:

```
### Mutation: 19 of 21 mutants killed (lines changed since `2215bc075fa7`)

4 did not compile and count for nothing; 28 s.

No mutant survived.
```

Two claims stand, both `statement-delete` of an `errdefer`: round 1's entry, credited to
`src/cli/forward.zig:230`, and this round's, at `src/cli/forward.zig:328`. `run.sh` prints `-` for
the mutation metrics because the mutation step is not part of that pass; `mutate.sh` above is the
pass that ran it.

## Concerns

- **The inherited claim at `src/cli/forward.zig:230` describes a different function than the line it
  is credited to.** Its `original` text, `errdefer gpa.free(memory); // the carve is the last step,
  and nothing owns the run before it`, occurs three times in this file:

  ```
  204:    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
  230:    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
  268:    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
  ```

  `grep -c` prints `3`. The claim was written for `mixer_run` (`delta_net.Shape`, `row_elements`,
  `conv_taps`) and the tool credits it to `block_run_new`'s line. The same equivalence holds there
  with different names — `model_block.shape` sets `total_elements` to the sum of the same
  `parts_of` walk `Buffers.from_slice` asserts it equals, and for `embd, streams >= 1` that sum is
  the eight parts pinned at `4, 4, 1, 4, 2, 2, 2, 4` above, never zero and never of another length —
  but I did not edit an entry that is not mine to edit, and appending a second entry with the same
  `original` would only double-count one mutant.
- **The residual pin is measured in Debug and ReleaseSafe, not ReleaseFast.** Both modes print the
  same four bit patterns (the `MEASURED` lines above), and every gate runs those two. No gate
  compiles the test modules in ReleaseFast, and the probe that would have answered it did not start:
  `zig test -Doptimize=ReleaseFast src/cli/forward.zig` prints
  `error: import of file outside module path`. The bit pin is therefore unmeasured in ReleaseFast.
- `fitness/config.json`'s tolerance is unchanged and out of scope, so `app forward --check` still
  prints numbers without a verdict; the plan proposes `max_abs 5e-3`, `rel_l2 2e-2` for the blocks
  with no PLE injection, and layer 0's measured `1.3507455587387085e-3` / `1.0235526084745088e-2`
  sit inside that. The routing pair 130/309 stays in the opposite order from the reference, which is
  the tie the plan names.
- The fixture now holds two `up` tables and four `inject` tables at file scope. They are read by
  `fixture_layer` and `live_layer` only; a future fixture that wants another gate or injection row
  passes its own table, which is why `fixture_hc_mix` grew `inject_bytes` rather than a third
  module-level table.
