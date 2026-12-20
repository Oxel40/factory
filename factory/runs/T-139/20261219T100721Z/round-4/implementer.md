# T-139 round 4 — implementer

## Summary

Round 3 failed one gate, `no-surviving-mutants`, on four named survivors. All four are now
resolved — two by pins a mutant cannot pass, two claimed equivalent with measured reasons — and
the whole generated mutant set (89) was run this round, not a slice. The full fitness run after
my last edit prints:

```
### Fitness: all gates pass
```

(`$TMPDIR/fitness.md`, from `timeout 828 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`;
that run has `mutation_ok: null` — no `FITNESS_MUTATION_BASE` — so the mutation rows there are
unmeasured; the mutation pass below is the separate `mutate.sh` command the prompt gives.)

## Files changed

This round, three files changed over round 3's tree:

- `src/model/reference.zig` — two lines in the existing `comptime` block:
  ```zig
  const widest_name: []const u8 = std.fmt.comptimePrint("l_last-{d}.bin", .{block_number_max});
  assert(widest_name.len == residual_name_bytes_max); // the largest block number fills it exactly
  ```
  `block_number_max` is defined as the largest block number a residual name can carry, so raising
  it past the name buffer contradicts `residual_name_bytes_max` and now fails at compile time.
- `src/cli/forward_session_test.zig` — in the attention-run test, a pin of the score scale the
  session hands the mixer:
  ```zig
  // The score scale the run carries for a head of two elements: 1 over the square root of 2.
  try std.testing.expectEqual(@as(f32, 0x1.6a09e6p-1), intact.scale);
  ```
  (the literal is the measured f32 of 1/√2: a scratch probe printed `scale 0x1.6a09e6p-1`, and
  the mutant's `1.0 * @sqrt(…)` prints `0x1.6a09e6p0`.)
- `tests/equivalent_mutants.jsonl` — two claims appended (`cat >>`), for
  `src/model/reference.zig:208 boundary` and `src/cli/forward_fixture.zig:216 limit`; the
  printed reasons are below.

Task diff against the task base (`git diff --numstat 9d1859b2bad6a22587c5b771b3bef781fa6a2b12`,
product paths):

```
123     39      src/cli/forward.zig
45      22      src/cli/forward_fixture.zig
7       2       src/cli/forward_head_test.zig
67      16      src/cli/forward_image.zig
9       5       src/cli/forward_ple_test.zig
181     6       src/cli/forward_session_test.zig
1       5       src/cli/forward_test.zig
156     45      src/cli/forward_walk_test.zig
3       10      src/cli/report.zig
3       1       src/model/attention.zig
7       3       src/model/image_writer.zig
262     16      src/model/layer.zig
21      0       src/model/reference.zig
121     34      src/model/session.zig
3       1       tests/equivalent_mutants.jsonl
```

## Deviations from the plan

None. (Round 4's work is the round-3 feedback, which the plan does not contain.)

## Feedback addressed

Round 3's four named survivors:

1. `src/model/reference.zig:34 limit: pub const block_number_max: u64 = 99_999; → … = 100000;`
   — now cannot compile (the comptime assert above). This round's slice 1 planted it again: it is
   one of the pass's two `did not compile` mutants ("2 did not compile and count for nothing").
2. `src/cli/forward_session_test.zig` counterpart of
   `src/model/session.zig:128 arithmetic: .scale = 1.0 / @sqrt(…) → .scale = 1.0 * @sqrt(…)` —
   killed by the new `expectEqual` pin. In this round's ordering the mutant is number 30
   (reproduced with the tool's own `collect` + seed-shuffle) and slice 2 planted it: "33 of 34
   mutants killed… No mutant survived."
3. `src/cli/forward_fixture.zig:216 limit: const node_rows_max: u64 = 16; → 17;` — claimed
   equivalent, and the tool marked it `equivalent` this round:
   "node_rows_max only prices the two row buffers and guards write_node_capture's own
   precondition assert(rows.len <= node_rows_max); the widest table any test passes is 16 rows
   (src/cli/forward_walk_test.zig builds [3] and [16] tables). At rows.len 17 the written file
   answers a failed precondition assert before any capture byte exists, and at rows.len at most
   16 both spellings write identical bytes, so no call the original passes can tell them apart."
4. `src/model/reference.zig:208 boundary: while (block <= block_number_max) → while (block <
   block_number_max)` — claimed equivalent, marked `equivalent` this round:
   "The two spellings first disagree at block 99_999: recorded_blocks steps past it only if
   row_of finds l_last-99999.bin, after finding every l_last-N.bin for N < 99_999.
   Reference.open reads the digest list capped at checksum_list_bytes_max = 32_768 bytes, and the
   smallest well-formed row -- 64 digest bytes, two spaces, l_last-0.bin, a newline -- is 79
   bytes, so no list the parser accepts carries more than 405 consecutive residual rows (blocks
   0..404 fill 32_694 bytes; the next row does not fit). Every reachable list ends the loop at
   Error.MissingChecksum with a returned count of at most 405, where both spellings answer the
   same." (the 405/32_694 figures come from a measured enumeration of the consecutive-row case.)

Round 3's other sections were the gate table (all passing but the one above) and the advisory
real-model capture; nothing else was asked. The advisory numbers this round match round 3's:
`forward_ok 1`, `forward_layers 48`, `forward_rel_l2_layer0 7.8104485826178E-8`,
`forward_routes_matched 32`.

## Fitness

- `zig fmt --check src build.zig` → clean; `zig build` → exit 0; `zig build test` → exit 0.
- `timeout 828 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` after the last edit:
  `### Fitness: all gates pass` — every gate of the round-3 table passes again, including
  `line_length_max 100`, `assert_density 2.0032`, `tests 863`, `fn_lines_max 69`. Its mutation
  rows are unmeasured (`mutation_ok: null`, `mutation` JSON section `null`), by design: the
  mutation pass ran as the separate command below.
- Mutation, the whole set, three slices of
  `MUTANTS_OFFSET=… MUTATION_JOBS=3 MUTATION_BUDGET_S=700 timeout 828 /home/erik/factory/fitness/mutate.sh . … 9d1859b2bad6a22587c5b771b3bef781fa6a2b12`:
  - mutants 1–29: "27 of 27 mutants killed… 2 did not compile";
  - mutants 30–64: "33 of 34 mutants killed… 1 did not compile", `forward_fixture.zig:216`
    claimed equivalent;
  - mutants 65–89: "21 of 22 mutants killed… 3 did not compile", `reference.zig:208` claimed
    equivalent; last slice printed no `MUTANTS_OFFSET` continuation line — all 89 ran.
  Totals: 81 killed, 2 equivalent (claimed), 6 did not compile, **0 survived**.
- Gates: all pass (the mutating gates by the three `mutate.sh` passes above).

## Concerns

- One early `zig build test` invocation failed with `failed command: … test --listen=-` and did
  not reproduce; every later run, including this round's fitness `test_ok` and
  `test_releasesafe_ok`, exits 0. The `test_releasesafe` log inside `fitness.json` holds the
  `probe_aborts` children's expected panic traces plus CLI `usage:` output — noise, the step
  passed.
- The six `did not compile` mutants "count for nothing" (`mutants-invalid` is tracked, not
  gated); one of them is `reference.zig:34`, whose constant change the comptime assert makes
  uncompilable rather than test-refutable.
- The advisory `--check` capture is unchanged from round 3 in every tracked number; layers 0–2
  and the 48 numbered layer lines are as round 3 reported.
