VERDICT: APPROVE

## Plan conformance

All nine §6 steps are done. The move is a move: I diffed `residual_run` and the other moved
declarations against `a492a95:src/cli/forward.zig` — bodies byte-identical except `pub` and a
`/// Test helper` wrapper (`residual_run_with_allocator`, session.zig:696, used by the
allocation-failure tests). `cli/forward.zig` is retargeted to one `Session` (§6 step 2),
`session.zig` is reached from `src/model.zig`, the test file from `src/cli.zig`.
Round-2's only feedback item — `forward_session_test.zig:320` at 105 columns — is fixed:
`line_length_max 100`, and I grepped every changed file for lines over 100 (none).

Deviation audit: the report says "Deviations from the plan: None" (grep -c of the heading found no
numbered items). I grepped the plan for every point where tree and plan differ:
- §4's sketch (plan.md:100,134–136: one `memory: [*]f32`, "the carve hands out consecutive slices
  and asserts the cursor ends at `capacity_elements`") contradicts §5 (plan.md:155) and §6 step 1,
  which order the per-`*_run` allocate-and-carve pattern moved out of `forward.zig`. The tree
  follows §5/§6. A plan-internal contradiction, not an unrecorded deviation.
- §4 item 6 (`ids.len == ffn_shape.used`) is false for the moved `Layer_run` (one flat list of
  `blocks * used` ids); the tree asserts window containment at session.zig:535 and `layer.step`
  refuses both PLE-mismatch directions (session.zig:538–543 comment is true — I read `layer.step`).
Both are the plan's sketch disagreeing with the code the plan itself orders moved.

## Correctness

- `begin_token` guard (session.zig:558) runs before any write to `given`, PLE history or a state
  slot; the full-session test pins refusal at `position == capacity` and checks state survives.
- `state_slot` arithmetic pinned: my hand plant `.slot = block - attention` → `.slot = attention`
  fails the session slot test and two head tests.
- `reset` covers every slot: my plant deleting `model_ple.zero_state(&stage.run.buffers)` fails the
  new reset test ("reset writes back every state slot the last sequence dirtied").
- `init`'s reset is pinned: replacing `session.reset()` (session.zig:449) with a no-op mutation
  fails "a new session holds its state at the start of its first sequence" — allocator memory is
  dirty at that point, so the test's comment claim is measured, not assumed.
- The embedding copy direction is pinned: swapping the `@memcpy` arguments in `begin_token` fails
  six head/PLE tests — the §7 test the implementer skipped ("session's walk prints what the command
  prints") is redundant: `print_tokens_model` now routes through `Session` and its rows are pinned
  by literal captures in `forward_head_test.zig`.
- The leaked-cache guard is live: deleting `errdefer free_cache(gpa, cache[0..carved]);`
  (session.zig:627) fails the refused-cache test with "1 leaks".
- `free_state` has exactly one call site — the errdefer at session.zig:428 — and between it and
  `return session` there is only asserts (panic, not error), a struct literal, and
  `session.reset()` (void). No error path reaches `free_state`: its four body-line equivalence
  claims are true by the code.

## Mutants (planted by me this session, in a copy under `$TMPDIR` with a reused cache)

Baseline green (31/31 steps, 663/663). Eleven plants, one build each:

- Kill claims verified: `:477` zero_state delete → claimed test fails; `:627` carve-errdefer delete
  → claimed test fails, 1 leak.
- Equivalence claims, each planted by line and confirmed green: `:58`/`:88`/`:171` (three carve
  errdefers, planted together), `:138` (`errdefer gpa.free(expected);` in `layer_run`),
  `:237` (`errdefer gpa.free(scratch);` in `head_run`), `:299` (residual errdefer),
  `:635` (per-cache `from_slice` errdefer), `:649` (`free_delta` in `free_state`).
  The other three `free_state` body claims rest on the single-unreachable-caller argument read
  above; deleting all four at once does not compile (unused parameters), matching the tool's
  per-line planting.
- Hand plants beyond the operators: `@memcpy` argument swap → killed (6+ tests); `state_slot`
  expression swap → killed; `session.reset()` no-op substitution → killed.
- Coverage: the gate's 51/51 covered offsets 0–58; the report's batches at 0/36/61/101 with the
  script's 59-wide window cover all 128 without gaps (the footer's "first 59 of 128" is the gate
  slice, not the round's).

All nine appended claim lines in `tests/equivalent_mutants.jsonl` were checked; reasons hold.

## Metric gaming

None found. The new tests assert real behaviour: state compared slot-by-slot against copies taken
before the operation, all-ones prefill so unwritten slots cannot match by luck, expectError on the
boundary, expectFatalSignals for capacity 0 and `cache_positions_max + 1`. `init`'s
`assert(total >= width)` (session.zig:432) duplicates `residual_run`'s (pre-existing, :296) rather
than restating a guard above it. `fn_lines_max 68` split (`carve_state`) is a real ownership
boundary, not a dodge.

## Nits (non-blocking)

- `src/model/session.zig:5-6`: the file's header doc says everything is "allocated once at `init`,
  sized for one positions". "one positions" is false for every session the CLI opens (capacity is
  `min(cache_positions_max, context_length)`, the whole subject of §2's capacity table) and
  ungrammatical. Re-word to "sized for `capacity` positions".

## Notes

- The gate's mutation row (51/51) covers only offsets 0–58; the implementer's four batches cover
  0–128. I verified the batch claim table against my own plants: 8 of 9 claim lines planted green,
  both kill claims fail as claimed.
- Pre-existing at the base: `assert(total >= width)` (session.zig:296) can never fire — `*` on u64
  traps on overflow first, and an untrapped `width * 3 ≥ width`. I did not order its deletion:
  `assert_density` is 2.0082 over a floor of 2.
- Theoretical ordering (pre-existing at the base, untestable): in `begin_token`, a `gather` failure
  after `row_indices`' `history.push` would leave the PLE history advanced while `position` is not.
  `gather`'s only error (`RowOutOfRange`) cannot occur for a binder-validated table, so no input
  reaches it.
- `tests/equivalent_mutants.jsonl` history entries from earlier rounds identify claims by original
  text; the two statements retired in round 2 (moved out of the diff) have no stale claim lines —
  round 2 added none.
