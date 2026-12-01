VERDICT: REVISE

Round 2 fixed the one failing gate: all eight unclaimed round-1 offenders die now, and both
equivalence claims reproduce. What is missing is the half of the task that is not the gate table:
plan §6 step 7 ("the real run … read layer 0/1/2's numbers and layer 0's route verdict; fix the
arithmetic before reporting") was not run, and the real run I did run shows acceptance item 2
failing.

1. **The real run was never performed, and acceptance item 2 fails.** `plan.md:156-157` (§6 step 7)
   orders `zig build run -- forward --check <reference>`, reading layer 0/1/2's numbers and block 0's
   route verdict; `round-2/implementer.md` contains no such measurement (its sections are Summary,
   Files changed, Deviations, Feedback addressed, Fitness, Concerns). I ran the installed build
   against `/home/erik/.local/share/factory/reference/m3/`: exit 0, 98 lines, ~70 s, 1.0 GB RSS.
   Paste these into the report (or re-measure and paste yours):
   `layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2`,
   `layer 1 max_abs 2.4715515226125717e-1 rel_l2 4.4245398798302865e-1`,
   `layer 2 max_abs 2.467614896595478e-1 rel_l2 3.694771612947334e-1`, `layer 3 missing`, and
   `input max_abs 0e0 rel_l2 0e0` / `logits missing`. `fitness/holistic/m3/README.md:50` says the
   humans fix the tolerance "once T-099 and T-102 have measured the product" — with no numbers in
   the record they cannot.

2. **Block 0's route line prints `differ`, so `task.md:18-19` ("equal the reference's routing dump")
   is not met.** Mine printed `ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 differ`; the
   capture `ffn_moe_topk-0.bin` holds `71 215 32 286 309 130 342 160 46 226`. The ten ids are the
   same set; positions 4 and 5 are transposed. Do not report that as passing and do not wave it
   away: `src/cli/forward.zig:526` (`std.mem.eql(u32, ids, expected)`) is order-sensitive, so decide
   which of the two it is. The discriminator is cheap — the dump's ten weights
   (`ffn_moe_weights-0.bin`, read with python3/xxd) are strictly descending, so the reference lists
   in descending weight, and positions 4/5 are 309 → 0.015031 and 130 → 0.014761, a 1.8 % gap
   (ln ratio 0.0181). With block 0's residual off by `rel_l2 1.02e-2` that is plausibly a
   near-boundary flip, not a rule difference. Confirm it from our own side: in a scratch build print
   the FFN gate's logits for experts 130 and 309 (`Ffn_run.buffers.logits`, `run.buffers.logits[130]`
   and `[309]`, `src/cli/forward.zig:277` says it is one logit per expert) and compare them with
   `ln(0.015031) = -4.198` and `ln(0.014761) = -4.216`. If our two logits reverse what the dump says
   by ~0.018, say so in the report and file `factory/questions/T-102.md` asking the humans whether
   set-equality of the ten ids is what acceptance means, and what tolerance to fix for layer 0/1/2.
   If they don't, `src/model/ffn/topk.zig`'s order or tie rule is wrong and that is the bug to fix.

3. **`error.BadRoutingId` contradicts plan §2 and is not in `## Deviations from the plan`.**
   `plan.md:21-23`: "It is read as u32 bit patterns: an id is never negative, and a negative one
   simply never equals ours." The tree instead refuses (`src/model/reference.zig` `routing`, and the
   test "a routing id that is negative is refused, naming the file"), which changes
   `forward --check` from a `differ` line to a failed command for a capture holding one negative id.
   The behaviour is defensible at a boundary, so either declare it in `## Deviations from the plan`
   with the reason and cite `plan.md:21-23`, or drop it and follow §2. If it stays, cover the
   behaviour the deviation actually changes: no test in `src/cli/forward.zig` shows the refusal
   reaching the report — only `reference.zig`'s direct call does.

4. **A hand plant on the layer comparison survives: no test pins which side `rel_l2` divides by.**
   `src/cli/forward.zig:521` `ops_compare.compare(captured, wide)` → `ops_compare.compare(wide,
   captured)` passes 495/495 in my copy, because every pinned `layer N` line in the fixtures compares
   a capture that equals what the build leaves (`0e0` on both sides). The block's doc comment claims
   `captured` is "the side `rel_l2` divides by", and the real run separates the two (`1.02e-2` one
   way, a different number the other), so this is not an equivalent mutant. Name the input: make one
   block of `image_rows_two_delta` capture (`two_delta_after_*`) differ from what the walk leaves —
   change one hex-float value, re-measure the line, and pin the resulting non-zero
   `layer 1 max_abs … rel_l2 …` text. Then the swap fails. The same fixture change also turns that
   line from a self-consistency check into a real distance check.

5. **Asserts that restate the line above them were added along with the tests.** `assert_density`
   reads 2.00897 = 896/446 against a floor of 2.0, so the tree has room for exactly four deletions;
   delete the four clearest and paste the new density: `src/cli/forward.zig:332`
   (`run.ids.len == slots`, four lines after `gpa.alloc(u32, @intCast(slots))`), `:333`
   (`run.ids.len == run.expected.len`, both lengths from the two allocations), `:645` (the same fact
   a third time) and `src/model/layer.zig:61` (`row_elements >= hc_dim and row_elements >= hc_lr`,
   where `:60` defines `row_elements` as `@max(hc_dim, hc_lr)`). State in the report how many more
   of the class exist and unread: `src/cli/forward.zig:165` (`checkpoints.len <= 48`, which
   `validate`'s one-record-per-block rule already gives), `:178` and `:187` (loop counters equal to
   the slice they iterate) — none can fire, and the floor is why they stay. Do not delete
   `src/model/reference.zig:164-165` or layer.zig's `total >= part` / `cursor.at == memory.len`
   family: those copy asserts that already exist at the base (`reference.zig` `residual`,
   `delta_net.zig`) and consistency is worth more there.

## What I measured (this session)

Copy: `src tests build.zig build.zig.zon` → `$TMPDIR/evaluator-T-102-…/t102eval`, one plant per
bash call, shared warm `ZIG_LOCAL_CACHE_DIR`. Baseline in the copy: `31/31 steps succeeded;
495/495 tests passed` (a comment-only edit prints `run test cached` and proves nothing; every plant
below is semantic and re-ran the suite).

13 hand plants — 8 killed, 2 compile errors, 3 survived (2 accepted, 1 real gap):

- `run.ids[block * used ..]` → `run.ids[block ..]` — killed ("two recurrent blocks walk…").
- `run.expected[block * used ..]` → `block / used` — killed (same test).
- `src/cli/forward.zig:451` `return false` → `return true` — killed (the new no-routing test).
- `read_route` guard tag `MissingChecksum` → `SizeMismatch` — killed, 3 tests.
- delete `model_delta_net.zero_state(blocks.mixer)` — killed, 1 test (clean tree).
- swap the two `mix(…)` calls' `hc` tensors in `src/model/layer.zig step` — killed, 2 tests.
- `matvec(b.gate, hc.up, 0, b.act …)` → `b.low` (skip silu) — killed, 3 tests.
- swap `.ids`/`.expected` in the `Route` literal at `block_checkpoint` — killed, 3 tests.
- delete `c.expert_feed_forward_length = 2;` — compile error: the `comptime` assert fires. So the
  round-1 pair at `layer.zig:297-298` lands in the "did not compile" bucket, not the killed one;
  either way it is not a survivor. Same plant for `expert_shared_feed_forward_length` — compile error.
- delete `errdefer gpa.free(expected);` — survived; claim accepted. `Buffers.from_slice` is the only
  fallible call after it, `NoMemory` needs a zero-length run (`shape` asserts the part-sum exceeds
  `row_elements`, so it is ≥ 1) and `BufferLengthMismatch` needs a length other than the one just
  allocated.
- delete `errdefer layer.deinit(gpa);` — survived; claim accepted. No `try` after it.
- `compare(captured, wide)` → `compare(wide, captured)` — survived, 495/495: item 4.

Aliasing check on `ops_hyper.combine(wide, wide, …)` in `step`: the loop writes `out[base+element]`
from `residual[base+element]` at the same index, so passing `wide` twice is safe. `Blocks`' three
wide buffers (`given`, `residual`, `captured`) are disjoint ranges of one allocation, so no layer
line is zero because of an alias (`src/cli/forward.zig:416`).

Deviations audited against `plan.md` by grep: the second image fixture (cites §7, no §7 text asks
for it — accurate), `recorded == null` (cites §7's `missing` line verbatim — present), the
`add_image_metadata`/`image_file`/`write_image_capture` parameters (cites
`config_rules.zig` `BlockCountNotMultiple` — present), the `block_one_logits` change, and the §3
file list (matches the diff). No deviation cites a plan anchor that does not exist. `BadRoutingId`
is the one plan statement the code contradicts and it is undeclared (item 3).

## Nits (non-blocking)

- None

## Notes

- §7 names eight layer tests; `src/model/layer.zig` has five plus the arm test. Nothing is missing:
  I planted the two folded properties by hand and both fail tests — "the mix's low rank goes through
  silu before the up projection" (act→low, 3 failures) and "a mix reads the wide residual, not one
  stream's row" (mix-tensor swap, 2 failures). Folding named cases cost nothing measurable here.
- `two_delta_after_0/1` are hex-float constants read off this build, and the doc comment at
  `src/cli/forward.zig:1908-1913` says so plainly. That is honest, and the mutants prove they bite;
  it is also why item 4 asks for one block's capture to disagree with the build.
- The `no-surviving-mutants` gate this round is not vacuous: 62 planted, 20 rejected by the build,
  60 killed, 2 claimed. My six re-plants of the round-1 offenders all reproduce its verdict.
- The real run reaches 48 blocks in ~70 s inside the session's memory and time limits (peak RSS
  1.03 GB). A round-3 implementer can run it in the foreground with a `timeout` under 900 s; there
  is no excuse for skipping it. Build with `zig build install --prefix "$TMPDIR/out"` and run the
  binary with `--check <reference>`; `zig build run --prefix … --` also works.
