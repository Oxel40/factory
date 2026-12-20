VERDICT: REVISE

The functional core is right and I could not shake it: the walk steps every block (48 layer lines,
none `missing`, `routes: 48` in the round-4 advisory), layers 0-2 keep their base numbers, the
block-count refusal names both counts and stops before the report starts, the scale is
`1 / sqrt(head_elements)`, the mask is `0.0` at rows at-or-below `position` and `-inf` above, and
all four round-3 survivors are resolved. What fails is comment truth: several test comments and one
product doc comment still narrate the old behavior this task deleted, and one test `plan.md` §7
promises was never written.

## Items

1. `src/model/layer.zig:91` — the doc comment on `Error.MixerNotBuilt` says "The block between the
   two mixes is a full-attention mixer, which this build does not run." False as of this change:
   the build runs it (that is the task). Restate what the error now means — a block handed the
   other kind's scratch, or both, or neither (as the accurate comment at `layer.zig:330-332`
   already says).
2. `src/cli/forward_walk_test.zig:231-241` — test name and comment are false of the tree they
   pin. Name: "the mixer prints numbers, the attention block says missing" — the expected string
   below prints numbers on both blocks (`layer 1 max_abs 0e0 rel_l2 0e0`); only block 1's *route*
   line says `missing`. Comment: "block 1 binds a full-attention mixer this build runs nowhere"
   (it runs it — that is this task); "block 1 saying `missing`" (its line prints `0e0`); "block
   1's says `missing` too: no FFN ran for it, so nothing was compared" (the FFN does run for the
   attention block now; the route line says `missing` because the capture holds no
   `ffn_moe_topk-1.bin`, as the adjacent test at :201 already explains). Fix the name and each
   sentence.
3. `src/cli/forward_walk_test.zig:169` — "The attention block after them answers `missing` twice."
   False: the expected string at :185-192 shows block 2's route line `match` and its layer line
   printing `max_abs 1.4790871143341064e0`. Restate: block 2 now runs, its route matches, and its
   capture record is deliberately not what its layer left (the fixture at :120-121 says so).
4. `src/cli/forward_ple_test.zig:176` — "block 2 binds a mixer this build runs nowhere" is false;
   the walk runs it. Reword to what the test actually needs: block 2 binds the attention mixer and
   only block 1 carries a PLE mix.
5. `src/cli/forward_test.zig:600` — test title "a block this build skips says missing": no block
   is skipped in this fixture — its expected output prints numbers on both `layer` lines and only
   `logits missing`. Fix the title (the report itself has no missing-layer case any more;
   `missing_checkpoint` is gone).
6. `plan.md:116-118` promises the rank pin and the tree never wrote it: "the rank itself is pinned
   in `image_writer.zig`'s own test on the parsed image's `dimension_count` for
   `attn_q_norm.weight`." No test anywhere reads back a declared `dimension_count` of 1 (grep: the
   only `dimension_count` asserts are config keys). The plan's premise that "a rank-4 write would
   leave the same bytes and the same numbers" is false — I measured: planting `.rank = 4` at
   `src/cli/forward_image.zig:226` fails many `cli.forward_head_test` tests, because the tensor-info
   record grows and the exact-size asserts (`image_file_bytes_max`, "The buffer is exact") fire. So
   the *fact* is pinned indirectly today; add the promised direct pin — in `image_writer.zig`'s own
   test, give one probe row `.rank = 1` and assert the parsed file's `info.dimension_count == 1`
   (and that slots past the rank read as 1), pinning `row.dims[0..row.rank]` at
   `src/model/image_writer.zig:145` and the guard at :97 directly, and one assert that the written
   image's `attn_q_norm.weight` parses with `dimension_count == 1`.

## Correctness (what I measured, all in a `$TMPDIR` copy)

- Plant `1.0 / @sqrt` → `1.0 * @sqrt` at `src/model/session.zig:128`: 688/689 tests pass, and the
  one failure is exactly the round-4 pin, "expected 0.70710677, found 1.4142135" in
  `a rope wider than the key head refuses the run...`. The round-3 arithmetic survivor is really dead.
- Plant `block_number_max = 100_000`: the tree no longer compiles —
  `assert(widest_name.len == residual_name_bytes_max)` at `reference.zig:687` fires at comptime.
  The new anchor works in both directions.
- Plant `.rank = 1` → `.rank = 4` at `forward_image.zig:226` (a fixture line the mutation tool
  skips): many head tests fail, as above.

## Mutation

- The round-4 pass ran only mutants 1-62 of 89 (footer: "Run the same command with
  `MUTANTS_OFFSET=62`"). I ran the complement this session: **24 of 25 killed, 2 did not compile,
  1 survivor — the claimed `forward_fixture.zig:216` limit**. So all 89 mutants over the task's
  changed lines have been run, and every survivor has a verdict here.
- Claim `reference.zig:208` (`while (block <= block_number_max)` → `<`): **accepted, on a stronger
  basis than the claim gives.** I measured that `readFileAlloc(..., .limited(n))` errors when the
  limit is *reached* (a 64-byte file read with `.limited(64)` answers an error), so `sums.len`
  never exceeds 32_767 and this guard cannot fire under either spelling, for any input. The claim's
  405-row bound is right; its parenthetical "blocks 0..404 fill 32_694 bytes" counts the last row
  without its newline — with a trailing newline it is 32_695. Conclusion unchanged either way.
- Claim `forward_fixture.zig:216` (`node_rows_max` 16 → 17): **accepted.** Measured: every caller
  passes at most 16 rows (`[3]` and `[16]` tables at `forward_walk_test.zig:586/627`), both
  spellings write identical bytes there, and a 17-row table differs only between a fired
  precondition assert (a panic, not a value any test consumes) and a success — an input no current
  test passes into a test-only helper.

## Notes (not items)

- The run journal never pastes the full *before* `app forward --check` output that the task's
  acceptance text asks for ("paste the full output, before and after"). The substance is
  corroborated: the gate pins `forward_rel_l2_layer0` unchanged at `7.8104485826178E-8`, the task
  text's own main figure for block 1 (1.194e-3) matches the printed `0.001194217504342637`, and
  reading the diff shows no arithmetic change on the layers 0-2 path (they sit before attention
  block 3). But the paste is missing from every implementer report in this run.
- `plan.md:114`'s negative space ("keeps printing `layer 1 missing`") is inconsistent with the
  plan's own §6 refusal rule — under it such a walk is refused, and the tree's test at
  `forward_walk_test.zig:419` implements the refusal. `plan.md:115` predicted the two-delta walk
  gains `layer 2 max_abs 0e0 rel_l2 0e0`; the tree prints `1.4790871143341064e0` instead because
  the fixture at `forward_walk_test.zig:120-121` deliberately records a residual that is *not*
  what the layer leaves. Both are plan fictions, not tree defects; the tree's choice pins a
  non-zero distance, which is the stronger test. No implementer report declares either difference.
- `plan.md:115` also says the config test "gains the key/value lengths";
  `forward_walk_test.zig:493-510` pins the rope sections `{1, 0, 0, 0}` but no `key_length`. The
  numbers are pinned through the tensor pricing (the binder's dimension check), but I did not plant
  a metadata-only `key_length` change to measure that, so this is an observation, not a finding.
- No metric gaming found: the scale pin asserts a literal bit pattern, the comptime assert relates
  two constants, and the 69-line functions hide no arbitrary split. `## Nits` is empty because
  everything I want changed is inside the six REVISE items.

## Nits (non-blocking)

- None
