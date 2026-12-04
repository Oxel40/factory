# T-103 round 3 — implementer

## Summary

The round-2 forward abort is fixed and the two §7 tests are written. `app forward --check` now runs
to completion against the M3 capture and PLE injection is visible in its numbers.

What changed this round (4 files):

1. `src/cli/forward.zig` — the walk hands the PLE stage only to a block whose weights carry a mix:

   ```zig
   const block_ple: ?*model_ple.Run = if (layer.ple != null) ple else null;
   ```

   Round 2 passed the stage to every block whenever the model declared PLE, and
   `src/model/layer.zig` asserts `(layer.ple != null) == (ple_run != null)`: the walk panicked at
   block 0, which injects nowhere. The three comment lines around that pair say why the two sides
   must agree.
2. `src/model/ple_test.zig` — the fixture's key-norm weight (`ple_norm_key.weight`) is now all
   twos where the query-norm weight stays all ones, so the stream cannot come out right without
   dequantizing `mix.norm_key`; expectations re-derived for that fixture (`scores[1] == 1`,
   `gate[1]` in `(0.731, 0.732)`, `gated[4]` in `(1.462, 1.463)`, `conv[4]`/`conv[7]`,
   `wide[4]`/`wide[7]`).
3. `src/model/testing.zig` — `tiny_ple`: `tiny_mixer` plus `hc = 4`, `hc_dim = 8`, `ple_dim = 2`,
   `ple_conv_kernel = 3`, `ple_rows_min = 7`. `tiny_mixer` leaves `hc`/`hc_dim` zero, and a shape
   with `hc_dim == 0` makes `Buffers.from_slice` panic on its `len > 0` postcondition, so the PLE
   fixture prices the streams itself.
4. `src/cli/forward_test.zig` — `ple_one_head` (a zeroed `Config` with `ple.head_count = 1`, the
   only PLE field `model_ple.shape` reads), `ple_run_with_allocator` +
   `test "every allocation of a PLE run failing is reported, and none of them leaks"`, and a third
   image table (`image_rows_ple`: the PLE table, the six PLE tensors at block 1, the PLE metadata
   specs and arrays) walked by `walk_ple_capture` +
   `test "the walk gathers the token's PLE rows and injects them"`. `Ple_run` and `ple_run` became
   `pub` so those tests can reach them. The PLE walk asserts the whole report:

   ```
   input max_abs 0e0 rel_l2 0e0
   ffn 0 route 1x0 x 2 match
   ffn 1 route 0x1 x 2 match
   ffn 2 route  x 0 missing
   layer 0 max_abs 0e0 rel_l2 0e0
   layer 1 max_abs 0e0 rel_l2 0e0
   layer 2 missing
   logits missing
   ```

   Block 1's own mix tensors are zeros, so its mixer and feed forward answer zero rows and the
   injected pair is the only thing that moves the wide row through it; the capture holds that row
   (`ple_after_1`), and a comptime block pins it to block 0's row moved by the gathered pair
   (`ple_after_1[0] == two_delta_after_0[0] + 4.0`, `!= two_delta_after_0[0]`, and every stream
   equal), which is what makes the zero-distance line mean something. The fixture image is pinned
   to 12 580 bytes.

The injection over the real model, same command, this tree against the task base
(`b6efc049`, measured this session by building that commit in `$TMPDIR/base` and running the same
command there — `diff` of the two `--json` layer records):

| layer | base `rel_l2` | round 3 `rel_l2` | base `max_abs` | round 3 `max_abs` |
|---|---|---|---|---|
| 0 | 7.955551070242233E-8 | 7.955551070242233E-8 | 1.4901161193847656E-8 | 1.4901161193847656E-8 |
| 1 | 0.44154735825959807 | 0.0011942177019980756 | 0.24712564889341593 | 0.000161806121468544 |
| 2 | 0.3699504237558603 | 0.0033145187907724985 | 0.24673720262944698 | 0.000526154413819313 |

Layer 0 (block 0, which injects nowhere) is bit-identical to the base; layers 1 and 2 — the PLE
block and the one after it — move by a factor of ~370 and ~110, and every later layer improves
(e.g. layer 46 `0.44127727445217324` → `0.32680701784728605`). Route verdicts by `--json` record:
base `match: 1, differ: 32, reordered: 3, missing: 12`; round 3 `match: 3, differ: 30,
reordered: 3, missing: 12`, with the matching records at layers 0, 1 and 2.

PLE shard bytes read per token, as §3 requires the plan to state and as this round re-measured from
the model metadata (`fitness/holistic/inspect-metadata.expected`): 16 heads
(`ple.head_offsets` and `ple.head_vocab_sizes` each `[u64; 16]`) × 90 bytes per row of the
160-value table (`qwen4exp.embedding_length_per_layer_input: u32 = 160`, one `.iq4_nl` row =
90 bytes) = **1440 bytes per token**, gathered once per walk, not once per injecting block.

## Files changed

`git diff --numstat` against the round-2 commit (`e3bf9a7`), plus `zig fmt` clean:

```
7	3	src/cli/forward.zig
244	0	src/cli/forward_test.zig
16	12	src/model/ple_test.zig
15	0	src/model/testing.zig
```

No file outside `src/` and this report was touched; `tests/equivalent_mutants.jsonl` was not edited
this round (the one claim in it, `src/cli/forward.zig:355`, predates it and the mutation pass still
accepts it).

## Deviations from the plan

1. §7 step 7 asks for "`PLE tensors and metadata in the walk fixture`, with the zero-weight case
   keeping every existing expected line and one non-zero case showing the layer line move." The
   zero-weight half is untouched: every pre-existing `forward_test.zig` expectation passed
   unchanged, and `tests` went 726 (base) → 739 (round 2) → 741 (this round). The non-zero case is a
   *separate* table (`image_rows_ple` + `walk_ple_capture`) rather than extra tensors inside
   `image_rows`, because `image_rows` is shared by the two-recurrent-block and MoE fixtures and
   adding a PLE mix there would move their expected lines — the §7 sentence forbids that.
2. §6 predicts the change is measured "by block 1's and block 2's numbers moving inside the README's
   2e-2 **and by the routes turning to `match`**". The first half holds (0.0011942 and 0.0033145,
   pasted above). The second half is true only for the two blocks PLE touches: their verdicts go
   `differ` → `match`, taking the tree from 1 matching route to 3; the other 45 routes stay
   `differ`/`reordered`/`missing` exactly as at the base. Those later verdicts are the drift of
   blocks 3 and up, which this task does not touch.
3. `forward_routes_matched` is `0` this round, the same value the base records, so no tracked value
   moved. The reason is not the walk: `fitness/run.sh` counts records with
   `.match == true or .match == "match"`, while the product's record spells the field `verdict` —
   the first route record of this tree is
   `{"checkpoint":"ffn","layer":0,"ids":[71,215,32,286,309,130,342,160,46,226],"count":10,"expected":[71,215,32,286,309,130,342,160,46,226],"verdict":"match"}`,
   and the base built from `b6efc049` records `{"routes":48,"matched":0}` with the same shape.
   `fitness/` is outside my allowed paths, so it is reported, not fixed.
4. §4/§7 name the derived fixture `tiny_ple` with only the three PLE counts; that shape panics in
   `Buffers.from_slice` because `tiny_mixer` leaves `hc` and `hc_dim` at zero (`hc_dim == embd *
   streams` holds trivially at 0, and `gate.len`/`conv.len` come out empty). `hc = 4` and
   `hc_dim = 8` were added, which is what `src/cli/forward_test.zig`'s image fixture declares for
   the same walk.

## Feedback addressed

Round 2's feedback is the fitness table only (the evaluator did not run: two gates failed), plus one
survivor.

1. `forward-check-runs-gate` (`forward_ok 0`, `exit status 134`) → **pass**: `forward_ok = 1`, the
   command exits 0 (this round's `fitness/run.sh`). Cause and fix in Summary item 1.
2. `forward-layers-never-shrink` (`forward_layers 0` against `36`) → **pass**: `forward_layers = 36`
   — equal to main's 36, and the same 36 the base records.
3. Survivor `src/model/ple.zig:289` `statement-delete:
   try quant_dequantize.dequantize_rows(mix.norm_key, 0, b.gamma);` → **killed** by the fixture
   change (Summary item 2). Hand plant in this session, deleting that line in the worktree:
   `+- run test 564 pass, 1 fail (565 total)`, `'model.ple_test.test.the injection leaves the exact
   stream at its hand-computed residual' failed`; restoring the line returns `zig build test` to
   exit 0.

## Fitness

`zig build` exit 0; `zig build test` exit 0; `zig fmt --check src build.zig` exit 0.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **exit 0, `pass: true`: no gate fails.**
Metrics this round (with the round-2 value where it differs):

| metric | round 3 | round 2 |
|---|---|---|
| forward_ok | 1 | 0 |
| forward_layers | 36 | 0 |
| forward_rel_l2_layer0 | 7.955551070242233E-8 | not reported |
| forward_routes_matched | 0 | 0 (base also 0) |
| tests | 741 | 739 |
| assert_density | 2.007782101167315 | — |
| comment_ratio | 0.306 | — |
| fn_lines_max | 69 | 69 |
| line_length_max | 100 | 100 |
| usize_count / todo_count / guarded_asserts / vacuous_asserts | 0 | 0 |
| fmt_ok / test_ok / test_releasesafe_ok / build_ok / fuzz_ok / golden_regen_ok | 1 | 1 |
| loc | 39305 | — |

Mutation pass, exactly as the prompt gives it, over the changed lines since `b6efc0496bec`:

```
### Mutation: 38 of 39 mutants killed (lines changed since `b6efc0496bec`)

12 did not compile and count for nothing; 545 s. 128 of the lines are in `/// Test helper`
functions, which are never mutated (`src/cli/forward_test.zig` 93, `src/model/layer.zig` 6,
`src/model/ple_test.zig` 28, `src/ops/ple_score.zig` 1): only a hand plant tests them. Only the
first 51 of 83 ran.

No mutant survived.
```

(I set `MUTATION_BUDGET_S=540` and `timeout 600` to stay inside the idle limit; that budget covered
51 of the 83 mutants.)

## Concerns

- Layers 1 and 2 are inside the 2e-2 bound §6 names but not the README's from-T-138 bound of 1e-3
  (`rel_l2 1.1942e-3` and `3.3145e-3`). The injection order is not what leaves that gap — layer 0 is
  bit-identical to the base and blocks 1 and 2 match their captured routes — so the residual
  distance is the PLE projections' arithmetic: `src/model/ple.zig` dequantizes `ple_key.weight` and
  `ple_value.weight` and dots exactly, where ggml quantizes `x` first (`fitness/holistic/m3/README.md`
  measures that gap at 2.7 %–9.4 % per row). Closing it is T-134..T-138-family work, not this task;
  the numbers above are what a follow-up would start from.
- 32 of the 83 generated mutants were never attempted because of the 540 s budget I chose; none of
  the 39 that ran survived. The round's own `FITNESS_MUTATION_BASE` run covers the rest.
- 128 of the changed lines sit in `/// Test helper` bodies and are never mutated by the tool,
  including all of the new walk fixture (`walk_ple_capture`, `image_ple_rows`, `image_ple_*_specs`).
  They are pinned by asserts and by the comptime block inside the fixture (`image.len ==
  image_ple_file_bytes_max`, `ple_after_1` against `two_delta_after_0`), which is how a wrong table
  row or a wrong captured residual still fails the test — but no planted mutant proves it.
- The pinned `image_ple_file_bytes_max: u64 = 12_580` is measured, not derived: it must be
  re-measured if the image fixture grows.
- `assert_density` is 2.0078, barely above the 2.0 gate; any later round that adds functions without
  asserts in `src/cli/forward_test.zig` will fail that gate.
