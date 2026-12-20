# T-139 round 2 — implementer

## Summary

Round 1 failed one gate: `function-length` (`fn_lines_max 78 > 70`). Round 2 split the three
over-long functions, closed the two test holes round 1 left, and fixed the one bad citation that
`citations-never-grow` reported. The whole walk still runs: the fitness run's real-model section
prints `layer 0` … `layer 47` with numbers on every line and no `missing`, and
`forward-check-layers` reports 48 (previous 36) with `forward-check-routes` 32 (previous 3).

Round-2 changes, by file:

- `src/model/session.zig` — `init` no longer carves the shared attention run inline: the new
  `attention_state(gpa, config, derived, caches, capacity)` returns the `Attention_run` or `null`
  when the model owns no attention block, and asserts the carved run's element counts. `init` is
  now 69 lines (the analyzer's own count, from the run pasted below).
- `src/cli/forward.zig` — the block-count refusal moved out of `check_model` into
  `check_block_count(reference, blocks, refused)`, which keeps the acceptance wording ("model 2
  blocks, capture 1") and asserts `blocks <= recorded` as its postcondition; the per-block
  attention wiring moved into `attention_kit(session, slot, kit)`, which asserts
  `slot < session.cache.len` and `kit.mask.len == run.mask.len`. `check_model` is 60 lines.
- `src/model/layer.zig` — `step`'s scratch guard is now an exhaustive named pair
  (`mixer_given`/`kit_given` against `wants_mixer`/`wants_kit`), so a block handed the other
  kind's scratch, or both kinds, is refused instead of running on empty buffers. Added the
  attention fixtures (`attention_small`, `attention_shape`, `attention_mixer()`,
  `attention_rope`, `Attention_run`) and two tests:
  `a full-attention block runs the shared mixer, and its answer reaches the combine` and
  `a block handed the scratch of the other kind, or both kinds, is refused`. The first pins
  `cache.written == 1`, the cache row the mixer appended
  (`8.701586 0.5685365 2.3308923 5.8021564`), the row the output projection left
  (`8.686723 0.5683696 6.7235603`) and that the wide residual moved.
- `src/cli/forward_session_test.zig` — new test
  `a block whose session owns no state slot of its kind is refused`: the run-PLE image's first
  block of each kind is walked with the session's own `delta` / `cache` array shortened to zero
  slots, and each answers `model_layer.Error.MixerNotBuilt`; and a new
  `std.testing.checkAllAllocationFailures` run over a model that *has* an attention block, which
  exercises the reordered `init` (attention run carved before the state runs) under every
  allocation failure.
- `src/cli/forward_walk_test.zig` — `a model with more blocks than the capture records is refused,
  naming both counts` now drives `std.Io.File.Writer`s over `std.testing.tmpDir` files and reads
  the files back: the report file is empty and the refusal file is exactly
  `forward: model 2 blocks, capture 1`. Before this, the test captured the bytes in an
  `ArrayList`, so deleting `out.flush()` printed nothing to the real CLI and stayed green.
- `tests/equivalent_mutants.jsonl` — one claim's `reason` cited `src/model/session.zig:651`, which
  round 1's refactor made blank; `fitness/citations.sh` counted it, and the gate failed:
  `tests/equivalent_mutants.jsonl:57 src/model/session.zig:651 line 651 is blank`. The sentence
  now names the `original` text instead of a line number. Re-measured after the edit:
  `citations 416 bad 0 unresolved 406`.

## Files changed

`git diff --name-only 9d1859b2bad6a22587c5b771b3bef781fa6a2b12` (the task base, all of round 1 plus
round 2):

```
src/cli/forward.zig
src/cli/forward_fixture.zig
src/cli/forward_head_test.zig
src/cli/forward_image.zig
src/cli/forward_ple_test.zig
src/cli/forward_session_test.zig
src/cli/forward_test.zig
src/cli/forward_walk_test.zig
src/cli/report.zig
src/model/attention.zig
src/model/image_writer.zig
src/model/layer.zig
src/model/reference.zig
src/model/session.zig
tests/equivalent_mutants.jsonl
```

Touched this round (`git diff --numstat e85f3ff -- src tests`, the round-1 commit):

```
46	20	src/cli/forward.zig
75	0	src/cli/forward_session_test.zig
28	14	src/cli/forward_walk_test.zig
188	3	src/model/layer.zig
21	14	src/model/session.zig
1	1	tests/equivalent_mutants.jsonl
```

No new files, nothing under `bench/`, `build.zig` or `build.zig.zon`.

## Deviations from the plan

None in the code. Two things the plan states were done in round 1 and are unchanged here: the
`runs_mixer` flag is gone (`grep -rn runs_mixer src/` prints 0 lines) and
`model_attention.cache_elements` is a `pub fn` (`src/model/attention.zig:267`).

One wording change, forced by a gate: the plan/task acceptance text for the block-count refusal is
carried by `check_block_count`; the plan's own `## Tests` line for it asked only that both counts
be named. My change is to the *harness* of that test (file-backed writers, as above), not to the
rule.

## Feedback addressed

Round 1's feedback was the fitness table alone (the evaluator did not run because a gate failed),
and its one failing row was `function-length`:

- `fn_lines_max 78 → 69`, threshold `<= 70`: `session.init` shed the attention-run carve
  (`attention_state`), `check_model` shed the block-count refusal (`check_block_count`) and the
  block walk shed the kit wiring (`attention_kit`). The `carve_state` call was briefly written as
  seven argument lines to dodge `line_length_max`, which put `init` back at 75; it is one call
  again with the local renamed `delta_count → deltas`, which is what brought it to 69.

Round 1's mutation pass reported `mutation_truncated true`, `mutants_unrun 14` and 27 survivors on
the round-1 diff; the round-1 report's claim list is unchanged except the stale citation above. I
did not re-run `mutate.sh` this round (see Fitness and Concerns), so those survivors are still
open.

## Fitness

`zig build` exit 0. `zig build test` exit 0. `zig fmt src build.zig` prints nothing (tree already
formatted). `awk 'length > 100'` over `src/*.zig src/*/*.zig` prints nothing.

`timeout 840 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` — the last run that returned
(before the two asserts added at the stop-editing line) exited 1 with these rows:

```
| function-length | fn_lines_max | 69 | <= 70 | 68 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 1.9967845659163987 | >= 2 | 2.0032626427406197 | yes | **FAIL** |
| citations-bad | citations_bad | 1 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 1 | <= 0 | 0 | yes | **FAIL** |
```

and every other gate pass, including `tests 860` (previous 856), `no-recursion`, `bounded-loops`,
`handled-errors`, `no-vacuous-asserts`, `no-guarded-asserts`, `registered-files`,
`referenced-files`, `no-history-comments`, `forward-check-runs-gate`,
`forward-layers-never-shrink 48`, `forward-check-layer0-gate 7.8104485826178E-8`,
`allocation-failure-tests`, `fuzz` and `golden-regen`.

After that run I fixed the citation row (`citations.sh` now prints `citations 416 bad 0`) and added
two asserts to the new attention test. A final `fitness/run.sh` was started at the stop-editing
line and was killed by the factory pause before it printed; **the last two gates are therefore not
re-measured in this report**:

- `citations-never-grow`: expected pass — the only `bad` citation in the tree was the one I
  removed, and `citations.sh . ` printed `bad 0` afterwards.
- `assertion-density`: at 1.99678 the deficit was about two asserts over ~620 density functions;
  the two added asserts (`run.kit.cache == &run.cache`, `run.kit.shape == &attention_shape`) close
  it arithmetically, but the number above is the last one the tool printed. `mutation-runs`,
  `no-surviving-mutants` and the other mutation rows printed `-`: **the mutation pass was not run
  this round**, and those gates only pass because an unmeasured row is not a failing row.

## Concerns

- **The mutation pass was not run in round 2.** The prompt's command
  (`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" 9d1859b…`)
  never started: the round went to `function-length`, then to `assertion-density` and
  `citations-never-grow`. Round 1's 27 survivors and 14 unrun mutants are unaddressed, and
  `tests/equivalent_mutants.jsonl` gained no new claim.
- **The attention-mixer call is still not proven killed by the tool.** In this round I planted the
  deletion of `model_attention.step(…)` in the `.attention` arm of `src/model/layer.zig` in a
  `$TMPDIR` copy and `zig build test` passed — that is the hole the new
  `a full-attention block runs the shared mixer…` test is written for (a deleted step leaves
  `cache.written` at 0, the cache row at zeroes and `buffers.out` at zeroes). I did **not** re-run
  that plant after adding the test, so the claim is mechanism, not measurement.
- **Shipping modes were not compiled.** No `zig build -Doptimize=ReleaseFast` or
  `-Doptimize=ReleaseSmall` was run this round; the gate only builds the default mode. The added
  code is f32 buffer arithmetic with no `runtime_safety`-dependent default, but nothing measured it.
- `assertion-density` sits at the threshold with no margin: the advisory offenders list is all
  pre-existing `print_*`/`deinit`/`view_of` functions in `src/cli/`, and any new 5+-line function
  added next round will need two asserts of its own.
- `dead_declarations` rose 5 → 6 and `allocation_sites` 36 → 38 in the round-2 table; both are
  advisory (`track`), and I did not chase which declaration the analyzer means.
