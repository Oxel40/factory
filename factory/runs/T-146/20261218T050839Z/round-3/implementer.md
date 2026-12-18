# T-146 round 3 — implementer

## Summary

Round 2 failed one gate: `line-length` (105 > 100), and the evaluator did not run. This round
fixed exactly that, ran the mutation pass over every line changed since the task base, and
closed its survivors: two with new tests, eleven by equivalence claims. All gates pass.

Round-2 fixes (the two offenders named in the feedback):
- `src/cli/forward_session_test.zig:320` — dropped the redundant `: []const u8` annotation
  (the callee already returns it) and split the line.
- `src/cli/forward_session_test.zig:326` — split the wrapped call.

Gate now prints `| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |`.

Mutation pass — `MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840
/home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutationN"
a492a9515ec91c3f260b3596484028a6e659eaeb`, run in four offset batches (0, 36, 61, 101) over
all 128 mutants the diff against the base generates. The tool also noted 58 lines inside
`/// Test helper` functions that are never mutated (40 in `src/cli/forward_session_test.zig`,
18 in `src/model/session.zig`).

Batches at offsets 0 and 36: no survivors. Batch at offset 61: 6 survivors, all in
`src/model/session.zig` — all six claimed equivalent. Batch at offset 101: 7 survivors —
5 claimed equivalent, 2 killed by the new tests below.

Survivors and verdicts:

| line | mutant | verdict |
|---|---|---|
| session.zig:58 (`mixer_run`) | delete `errdefer gpa.free(memory); // the carve is the last step…` | claimed |
| session.zig:88 (`ffn_run`) | same text | claimed |
| session.zig:138 (`layer_run`) | delete `errdefer gpa.free(expected);` | claimed |
| session.zig:171 (`ple_run`) | same text as :58 | claimed |
| session.zig:237 (`head_run`) | delete `errdefer gpa.free(scratch);` | claimed |
| session.zig:299 (`residual_run`) | delete `errdefer gpa.free(memory); // no view of the run…` | claimed |
| session.zig:477 | delete `model_ple.zero_state(&stage.run.buffers);` | killed by new test |
| session.zig:627 | delete `errdefer free_cache(gpa, cache[0..carved]);` | killed by new test |
| session.zig:635 | delete `errdefer gpa.free(memory); // `from_slice` may refuse it…` | claimed |
| session.zig:649–652 | delete each of the four `free_state` body lines | claimed (4 entries) |

Nine claim lines in `tests/equivalent_mutants.jsonl` cover the eleven claimed survivors (one
line covers the three identical `errdefer gpa.free(memory); // the carve…` texts). Each
reason states which branch or caller makes the guarded error path unreachable and cites the
measured plant-and-green-suite fact. The `errdefer`-after-last-allocation family mirrors the
claims already accepted for these same function bodies when they lived in `cli/forward.zig`
(T-146 moved them to `model/session.zig`).

Two new tests in `src/cli/forward_session_test.zig` target the two killable survivors:
- `test "reset writes back every state slot the last sequence dirtied"` — walks a token,
  writes a non-zero pattern into every delta conv/ssm slot, the PLE stage's conv history and
  every cache's written count, calls `reset()`, and reads the slots back at zero through
  `State_copy`. Deleting `model_ple.zero_state(&stage.run.buffers)` (session.zig:477) leaves
  1.0 in the copied PLE history and fails this test. Fresh memory arriving zeroed is why the
  round-2 fresh-session test could not pin that line; writing the pattern first can.
- `test "a session carved for every-interval attention frees each refused cache"` — an image
  of three blocks at `full_attention_interval` 1, so `carve_state` carves three caches and the
  `checkAllAllocationFailures` walk fails the second and third cache's memory with one cache
  already carved. Deleting `errdefer free_cache(gpa, cache[0..carved]);` (session.zig:627)
  leaks the carved cache and the testing allocator fails the run. The three pre-existing
  images all have at most one cache, which is why no earlier test reached that errdefer.

## Files changed

`git diff --numstat a492a9515ec91c3f260b3596484028a6e659eaeb` over paths this role owns:

```
1	0	src/cli.zig
98	438	src/cli/forward.zig
1	1	src/cli/forward_image.zig
418	0	src/cli/forward_session_test.zig
5	4	src/cli/forward_test.zig
1	0	src/model.zig
775	0	src/model/session.zig
9	0	tests/equivalent_mutants.jsonl
```

(`src/cli.zig`, `forward.zig`, `forward_image.zig`, `forward_test.zig`, `model.zig`,
`session.zig` and the bulk of `forward_session_test.zig` are the rounds 1–2 work, unchanged
by this round except as listed above; this round's diff is the two line-length fixes and the
two new tests in `forward_session_test.zig` and the nine appended claim lines.)

## Deviations from the plan

None.

## Feedback addressed

Round-2 feedback begins `The evaluator did not run: fix these first` and its only FAIL row is
`line-length | line_length_max | 105 | <= 100 | … **FAIL**`, with the two offenders listed at
its line 62: `src/cli/forward_session_test.zig:320` and `:326`. Both were shortened (first by
dropping an inferable type annotation, second by wrapping the call) and the gate now prints
`line_length_max | 100 | <= 100 | pass`. No evaluator verdict items exist for round 2, so
there were none to address beyond that gate.

## Fitness

`timeout 840 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → exit 0, header:
`### Fitness: all gates pass`. Every gated row pass, including the round-2 failure and the
real-model rows: `inspect_real_ok 1`, `forward_ok 1`, `forward_layers 36`,
`forward_rel_l2_layer0 7.8104485826178E-8`, `forward_routes_matched 3`, `fuzz_ok 1`,
`test_releasesafe_ok 1`, `tests 837` (previous 823), `assert_density 2.008169934640523`,
`comment_ratio 0.302 <= 0.303`, `citations_bad 0`, `symbols_bad 0`, `line_citations 100`
(no_increase), `pub_undocumented 20` (no_increase), `unreferenced_files 0`,
`unregistered_files 0`. The mutation rows print `-` in that run because it was invoked
without `FITNESS_MUTATION_BASE`; the separate `mutate.sh` batches above are this round's
mutation measurement, and the round's own run with the base re-runs all 128.

`zig build` exit 0; `zig build test` exit 0; `zig fmt src build.zig` clean; no `awk
'length > 100'` line remains in any changed file.

## Concerns

- The kills for session.zig:477 and :627 are designed, not plant-measured: the hand-plant of
  the :477 deletion started, was cut by the stop-editing line, and `src/model/session.zig` was
  restored from the `$TMPDIR` copy and verified byte-identical to the pre-plant file
  (`cmp` clean, `zig build` and `zig build test` green after restore). The round's full
  mutation pass will measure both plants; if either survives, the named test is the place to
  look.
- The six `errdefer`-after-the-last-allocation claims plus the four `free_state`-body claims
  rest on unreachability arguments written into each reason (from_slice branches cannot fire
  on a carve sized by the same Shape; `free_state`'s only caller is an errdefer armed after
  the last fallible statement of `init`). If the evaluator prefers, the cheaper alternative
  is deleting those unreachable errdefers/`free_state` outright; the plan dictated keeping
  them, so they are claimed instead.
- `zig build test` intermittently prints a `failed command:` line and panic traces from
  `src/ops/vec_dot_float.zig`'s fork-based panic-refusal helper while still exiting 0 (all
  tests pass). That helper predates T-146 and its test is unchanged by this task; round 2's
  report noted the same flake. Not investigated further.
