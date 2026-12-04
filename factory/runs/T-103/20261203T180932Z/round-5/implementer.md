# T-103 round 5 — implementer

## Summary

Round 5 changed **no file in the allowed product paths**. The worktree handed to this session is
byte-identical to its HEAD, and everything the round produced is measurement, kept in `$TMPDIR`
per the standing rule ("a diagnostic goes in a copy of the tree under `$TMPDIR`, never in the
worktree").

```
$ git status --short            (no output)
$ git rev-parse --short HEAD
9b98aed
```

Every round-4 feedback item that could be answered by measurement was answered, and item 4 — the
decisive probe — was run. Its answer: **the f64 end-to-end re-implementation of
`model_ple.inject` does not shrink the gap**, so the stage does not differ from the reference by
f32 rounding, and **no single sub-term scalar brings layers 1 or 2 inside `rel_l2 <= 1e-3`**. The
gap is a value difference, not a magnitude difference. Numbers under Fitness.

The item-1 type gate could not be applied to the tree at HEAD because the arm the round-4 feedback
quotes is not in it (see Deviations 1): in this tree the PLE table's tensor type is not checked at
all, and no fixture in `src/model/weights_test.zig` can express a typed table. Writing that
fixture (a `type` field on `Fix_row` plus a per-type byte count in `fix_row_bytes`) plus the gate
plus its tests, and then re-running the 36-layer forward check and the mutation pass, did not fit
in the remaining budget — at the stop-editing line I had one build, one `zig build test` and one
`fitness/run.sh` (≈4 min) left. I chose the gates and this report over an unverified product edit.

## Files changed

None. `git diff --numstat HEAD` is empty; `git diff --name-only b6efc0496bec..HEAD` is round 4's
diff, unchanged by this session.

Artifacts outside the worktree, all under `$TMPDIR` =
`/home/erik/.local/state/factory/tmp/implementer-20261204T013633Z`:

- `t103p/` — a copy of `src tests bench build.zig build.zig.zon` with the probe:
  `src/model/ple.zig` holds an `inject_f64` twin of the whole injection chain (gather → key/value
  → grouped norms → score → gate → conv → silu → add) plus a `scale_buf` hook on each sub-term, and
  `src/main.zig` passes `init.environ_map` to it (`PLE_F64`, `PLE_TERM`, `PLE_STEP`, `PLE_LAMBDA`).
- `probe_tail.zig` — the probe block before insertion.
- `fitness.md`, `fitness.json` — this session's fitness run (the gate table pasted below).

## Deviations from the plan

1. **The `.iq4_nl` arm that plan and round-4 feedback cite does not exist in this tree.**
   `round-4/feedback.md` and my own first read put a table-type check at
   `src/model/weights.zig:596-604`. What is at HEAD is:

   ```
   $ sed -n '476,485p' src/model/weights.zig
       /// `per_layer_token_embd.weight`, priced at the least row count a block's PLE heads ask for.
       fn bind_ple_table(self: *Binder, d: *const Derived) Error!?Tensor {
           if (self.config.ple.head_count == 0) return null; // the config says whether one exists
           return try self.require_rows(
               layer_none,
               "per_layer_token_embd.weight",
               .{ d.ple_dim, d.ple_rows_min, 1, 1 },
           );
       }
   ```

   and `lookup` (`src/model/weights.zig:241-267`) compares the name and the four stored dimensions
   and never reads `info.tensor_type`. `grep -rn "iq4_nl" src/model/` prints nothing; the whole-tree
   hits are `src/gguf/tensor_type.zig` (27 `iq4_nl = 20`, 99 `20 => .iq4_nl`, 121 `.iq4_nl => 32`,
   137 `.iq4_nl => 18`), `src/gguf/file.zig`, `src/gguf/model_files.zig` and
   `src/ops/vec_dot_iq.zig`. So the loose end round-4 item 1 names is real but takes a different
   form here: **the PLE table's type is not pinned anywhere in `src/model/`**, and the test fixture
   binds it as f32 (`src/model/weights_test.zig:112`
   `.{ .name = "per_layer_token_embd.weight", .dims = .{ 4, 9, 1, 1 } }`, every fixture row priced
   by `fix_row_bytes`, which is "the `f32` byte count of one row's four dimensions").
   The change I would make, and did not have time to land, is: a file-scope
   `ple_table_type: TensorType = .iq4_nl` with `comptime` pins
   `assert(@intFromEnum(ple_table_type) == 20)`,
   `assert(block_bytes(ple_table_type) == 18)` and
   `assert(block_elements(ple_table_type) == 32)` — all three read from
   `src/gguf/tensor_type.zig`'s size table — a refusal in `bind_ple_table` when
   `found.info.tensor_type != ple_table_type` before any row count is priced, and a `type` field on
   `Fix_row` so `weights_test.zig` can hand an `.f32` and an `.iq3_s` table to the binder and assert
   the refusal and that nothing was bound.

2. **`tests/golden/ops/pin.tsv` does not exist**, and the generated README does not contain the
   sentence the plan's correction quotes.

   ```
   $ ls tests/golden/ops
   README.md conv1d.bin dense_attn.bin gdn_step.bin hc_mix.bin matvec.bin mrope.bin
   ple_rows.bin rms_norm.bin router.bin
   $ grep -n "iq4_nl\|id of 20\|GGML_F32_TYPE\|pin.tsv" tests/golden/ops/README.md
   99:| matvec.bin | matvec | `blk.0.ffn_down_shexp.weight` | [0, 40960) | `2560` | `16` | `iq4_nl` | `ggml_mul_mat` |
   145:| matvec.bin | iq4_nl | `16` | `2560` | q8_0 | `0.0387928` |
   ```

   `tests/golden/ops/README.md` is generated — `tests/golden/gen/run.sh` prints it from heredocs —
   so a hand-edit is not a product change, it is a change that the next `golden-regen` reverts. I
   made one such edit, saw this, and reverted it; `git status --short` is empty. A correction to
   that document belongs in the generator's heredoc, and it would add a printed sentence that the
   needle test in `tests/golden/ops_test.zig` must then quote.

3. **`src/ops/ple_conv.zig` (plan.md:43, step 2 at plan.md:156, the fence at plan.md:211) is still
   not built**; the PLE conv lives in `src/ops/conv1d.zig`. This is round-4 item 5 and it stands
   unchanged: no file by that name exists in `src/ops/`, and this round added none.

## Feedback addressed (round 4)

1. *Route verdicts are a fact about this build; the 0 is the harness selector.* Accepted as stated
   by the evaluator and re-confirmed: this session's `fitness/run.sh` advisory section prints
   `routes: 48, matching the capture in order: 0`, and the same run's `fitness.json` records the
   row as a **track** metric, not a gate:

   ```
   {'id': 'forward-check-routes', 'metric': 'forward_routes_matched', 'op': 'track',
    'threshold': None, 'gate': False, 'value': 0, 'previous': 0, 'pass': True}
   {'id': 'forward-check-runs-gate', 'metric': 'forward_ok', 'op': '==', 'threshold': 1,
    'gate': True, 'value': 1, 'pass': True}
   {'id': 'forward-layers-never-shrink', 'metric': 'forward_layers', 'op': 'no_decrease',
    'gate': True, 'value': 36, 'previous': 36, 'pass': True}
   ```

   The product's own `"verdict"` field, read out of `--json` in this session's earlier probe, gives
   the evaluator's tally: 3 `match` (blocks 0, 1, 2), 30 `differ`, 3 `reordered`, 12 blocks with no
   record. Inside the task's acceptance range every walked route matches. There is no "largest
   remaining unknown" to carry.

2. *`full_attention_interval = 4` does not make layer 4 the first attention block; layer 3 is, and
   its `ffn` record is missing.* Accepted, and it is how the numbers are read in this report:
   layer 3 emits no record, layer 4's `0.16227196557151158` is the price of not walking block 3, and
   the acceptance failure is layer 1 `1.1942177019980756e-3` and layer 2
   `0.0033145187907724985` against `rel_l2 <= 1e-3` (M3 README).

3. *The bf16-projection candidate is refuted by layer 0.* Accepted as measured and rejected:
   layer 0 sends the model's own bf16 `blk.0.ffn_gate_inp.weight` through the same
   `src/ops/matvec.zig` bf16 path and answers `7.955551070242233e-08` with a `match` route, so no
   ~0.27 % bf16 projection error exists on that path.

4. *Narrow the gap by measurement: f64 re-implementation, then per-sub-term scalars.* Done in
   `$TMPDIR/t103p`; all outputs pasted under Fitness. Result: neither route closes it.
   - f64 chain, whole injection: layer 1 goes **up**, `0.0011942177019980756` →
     `0.002478720377045505`; layer 2 `0.0033145187907724985` → `0.003911007923994177`. Per the
     feedback's own decision rule, "it stays ~1.19e-3 → the stage computes a different value".
   - The whole PLE term, f32 chain against the f64 chain inside my own graph:
     `PROBE term32_vs_term64 rel_l2 0.0008939485350922348`,
     `max_abs 0.000111608395961596`, `term_norm 0.6889054490126325`,
     `wide_norm 1.4099289468055083`, `term_over_wide 0.4886100470335709` — the term is 0.489 of the
     wide row's norm (the feedback sized it at ~0.44) and the f32/f64 spread of that term is
     8.94e-4 of itself, i.e. of the same order as layer 1's total error but not the same sign
     everywhere, which is why removing it (f64) does not help.
   - Per-sub-term scalars, one factor `1.0009765625` (or its reciprocal) at a time, layer 1 / layer
     2 `rel_l2`:
     | scaled sub-term | layer 1 | layer 2 |
     | --- | --- | --- |
     | none (baseline) | 0.0011942177019980756 | 0.0033145187907724985 |
     | `key` ×1.0009765625 | 0.001194201560262165 | 0.0032730104442411103 |
     | `gate` ×1.0009765625 | 0.002095310154783855 | 0.003544959355214996 |
     | `value` ×1.0009765625 | 0.0020953113545290414 | 0.0035449595627971685 |
     | key-norm output ×1.0009765625 | 0.0030769665685638995 | 0.004715693295762416 |
     | key-norm output ×0.9990234375 | 0.0028706231087536264 | 0.004211020626846783 |
     | `conv`+silu output ×1.0009765625 | 0.002093222166276569 | 0.0036537505469544933 |
     | whole term (`PLE_LAMBDA`) ×0.998681 | 0.0022400066184309 | 0.003129543957979327 |
     Nothing reaches `1e-3`; only `key` moves layer 1 at all, and it moves it by 1.6e-8. So no
     sub-term carries the gap as a scale — the sensitivity that exists is on `value`/`gate`
     (a 0.1 % change costs 0.9e-3 at layer 1), which bounds how much of the gap those stages can
     explain rather than locating it.
   - Stage-by-stage f32-vs-f64 spread inside my own chain, which is where the next implementer
     should look: `key 0.0005081767855203647`, `value 0.0011600253215657604`,
     `query 0.00000005682090354787446`, `gated 0.0011597949127314328`,
     `normed_conv 0.0011041002070839218`, `conv_silu 0.00040916638445759947`.
     (`normed_key 1.1104987032499523` is a probe artifact: `b.normed` is one reused buffer, so that
     line compares different buffers and is not a measurement of the key norm.) The two largest
     spreads are the `value` projection and the gated product — `value`'s 1.160e-3 is the same size
     as layer 1's whole error, and it is the one stage whose arithmetic this repo deliberately
     narrows (matvec dequantizes to f32 and accumulates in f32, where ggml quantizes the input to
     the weight's `vec_dot_type` and accumulates the dot in `ggml_float`). That is a lead, not a
     proven cause: it was not tested, and the honest statement of round 5 is that the gap survives
     both probes the feedback ordered.

5. *Name `src/ops/ple_conv.zig` in Deviations.* Done, Deviations 3.

6. *Correct the mutation record.* Accepted: `round-4/fitness.md:48-54` records
   `mutation_score 1`, `mutation_ok 1 (== 1) pass`, `mutants_survived 0 (<= 0) pass`,
   `mutants_equivalent 1`, `mutants_invalid 16`, `mutants_planted 68`, `mutants_generated 84`, and
   `round-4/fitness.md:99` `### Mutation: 67 of 68 mutants killed (lines changed since
   b6efc0496bec)`, `:103 No mutant survived.` Round 4's report saying the pass "was never executed"
   was false; this round has no diff to mutate (see Fitness).

## Fitness

Gates on the tree as handed (identical to round 4's committed tree), run in this session with

```
ZIG_GLOBAL_CACHE_DIR=/home/erik/.local/state/factory/zig/global
ZIG_LOCAL_CACHE_DIR=/home/erik/.local/state/factory/zig/local-T-103
timeout 420 zig build test           -> TEST_EXIT=0   (prints the golden ulp lines; 745 tests)
timeout 760 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"
```

`fitness.json` opens `"pass": true` — **every gate passes**. The rows that are gates, pasted:

```
build 1 | tests 1 | tests-releasesafe 1 | format 1 | function-length 69 | line-length 100
assertion-density 2.0038910505836576 | no-recursion 0 | bounded-loops 0 | handled-errors 0
no-vacuous-asserts 0 | no-guarded-asserts 0 | zero-dependencies 0 | parse-errors 0
tests-never-shrink 745 | explicit-int-sizes 0 | layering 0 | no-import-cycles 0
forward-check-runs-gate forward_ok == 1 -> 1 pass
forward-layers-never-shrink forward_layers 36 (previous 36) pass
golden-regen golden_regen_ok == 1 -> 1 pass
```

The acceptance shortfall is in tracked, non-gate metrics, unchanged from round 4 because the tree
is unchanged:

```
layer 0 max_abs 1.4901161193847656E-8 rel_l2 7.955551070242233E-8
layer 1 max_abs 0.000161806121468544 rel_l2 0.0011942177019980756
layer 2 max_abs 0.000526154413819313 rel_l2 0.0033145187907724985
layer 4 max_abs 0.04275045916438103 rel_l2 0.16227196557151158
routes: 48, matching the capture in order: 0
```

`task.md`'s acceptance ("every layer up to the first attention layer" within the M3 README's
`rel_l2 <= 1e-3`) is therefore **not met**: layers 1 and 2 sit at 1.194e-3 and 3.315e-3.

**Mutation: not run this round, because the round's diff against the task base
(`b6efc0496bec2d8cf611bf20b8769b6ab9b41be4`, `factory: start T-103`) is empty.** `mutate.sh` plants
on lines changed since that base; with no change of my own the pass would re-judge round 4's diff,
whose result round 4 already recorded (`67 of 68 killed`, 0 survivors, 1 claimed equivalent in
`tests/equivalent_mutants.jsonl`). This session's `fitness/run.sh` had no
`FITNESS_MUTATION_BASE`, so it printed `mutation: None` and the `mutation-runs` gate came from the
committed `history.jsonl` value (1), not from a fresh pass.

## Concerns

- **The tree I was handed is not the tree round 4's feedback describes.** Feedback item 1 and the
  plan quote a `.iq4_nl` arm at `weights.zig:596-604`; the tree at HEAD has `bind_ple_table` at
  476-484 with no type check, `Ple_mix` at `weights.zig:114`, and `layer.zig` wiring
  `ple_run: ?*model_ple.Run` into `model_ple.inject(run, &layer.ple.?, wide, eps)`. Early in this
  session I read and edited the arm version and read the edit back; at the stop-editing line
  `git status --short` is empty, `grep -c "iq4_nl" src/model/weights.zig` prints `0`, and the copy
  rsynced at ~01:41Z is md5-identical to HEAD's file
  (`3b3a372a0e99c71d40a4f86eecaaeaa8`, 720 lines) — so the edit is not in the tree and I cannot say
  which of the two readings was wrong. Nothing was re-applied for that reason: a product change
  whose baseline is in question is worth more as a written specification (Deviations 1) than as an
  unverifiable diff. **Someone should establish which tree is canonical before round 6 (if any)
  edits `src/model/weights.zig`.**
- With `bind_ple_table` type-blind and its fixture f32-only, `dequantize_rows` on the gathered PLE
  rows is the first code that looks at the table's format. If the real checkpoint's
  `per_layer_token_embd.weight` is not `.iq4_nl`, the refusal happens per forward step, not at bind
  time. The pinned-id fix in Deviations 1 is small and I believe it is the right one; it is also
  what the plan's Appendix C puts out of scope for this task, which is a second reason it should be
  a planned task rather than a leftover in a last round.
- The gap that gates the task is now *bounded but unexplained*: f64 arithmetic does not remove it,
  and no sub-term scalar removes it. The two cheapest things the next round can try, both cheap to
  falsify: accumulate the PLE key/value dots the way `ggml_vec_dot_*` does (`ggml_float` sum over
  products of the `vec_dot_type`-quantized input) and re-derive the row gather
  (`ple_head_offsets` / `ple_head_vocab_sizes` → which rows of the table are read), because the
  stage spread says the `value` projection is where my chain and an f64 chain disagree most
  (1.160e-3), and the gather is the one input no probe this round checked against the capture.
- `tests/golden/ops/pin.tsv` does not exist in the tree, so any acceptance clause that cites it is
  unmeasurable as written; the same goes for a hand-edited generated README (Deviations 2).
- No product change means this round contributes nothing to `history.jsonl`; if the loop runs
  another round, it starts from round 4's tree with this report's measurements as its only new
  input.
