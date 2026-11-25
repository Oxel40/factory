VERDICT: APPROVE

The op does what task.md and plan.md ask: `recurrent_step` reproduces the recorded graph bit for
bit, and the pin is real. I measured it rather than trusting it — 44 of 44 tool mutants killed
(footer: "8 did not compile and count for nothing", so the checked set is 44, not 0), no survivors
and no `equivalent_mutants.jsonl` entries to judge, plus 11 hand plants the tool cannot reach, each
of which makes a test fail. Scope is exactly the four files the plan names; the six unit tests and
the two golden tests are the ones §7 names; nothing else was added.

Diff reviewed against `133331b3e275`: `build.zig` (test module gains `ops`), `src/ops.zig`
(import, re-export, `_ = @import(...)` anchor in the area test block — the anchor is a `comptime`
reference, not a test), `src/ops/delta_net.zig` (+376), `tests/golden/gdn_step_test.zig` (+126).

## Nits (non-blocking)

- `src/ops/delta_net.zig:40` — the doc comment puts the state block layout at
  "`src/models/qwen4exp.cpp:916`". The 4-D reshape that lays the block out is **:917**
  (`state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);`); :916 is
  `build_rs`, which hands over the flat tensor and fixes no layout. The tree's own owners of this
  fact agree on :917 — `tests/golden/gen/gdn_step.c:201,357,366` and `tests/golden/ops/README.md:302,312`
  all say "the reshape at :917". Change `:916` to `:917`. (Implementer report, Deviation 7's
  defence "`:917` is the `cb(...)` line" is also off by one: :918 is `cb`.)
- `src/ops/delta_net.zig:25-27` — "the f32 exponential Zig lowers `@exp` to differs from that
  `expf` on **100** of the 1024 values, while the f64 `exp` narrowed to f32 agrees with it on every
  one of them" is false as written in the build the tests run in. Enumerating the generator's whole
  gate set (`g = -(k/256)`, `k = 0..1023`, `zig 0.17.0`, C `-O2` against glibc `expf`) gives **102**
  for `@exp(g)` in Debug — the mode `zig build test` and the fitness harness use — and `std.math.exp`
  gives 102 in Debug *and* ReleaseSafe. The plan is split on this number: plan.md:331 (Appendix A, the
  text being pasted) says 102, plan.md:104 (§4 prose) says 100; Deviation 1 picked 100 and its claimed
  re-measurement is not reproducible by any route I tried. Restore 102. And qualify the second
  clause by build mode: in Debug the f64 route agrees on all 1024, but in ReleaseSafe/ReleaseFast/
  ReleaseSmall `@exp(@as(f64, g))` narrowed disagrees with `expf` on **1** of them, the gate
  `g = -0.0` (`k = 0`). That gate is drawn by neither recorded case (case 0 `k` = 998, 5, 688, 800,
  297, 876; case 1 `k` = 636, 75, 301, 602, 581, 555), so the golden test does not break there, but
  "agrees on every one of them" is a Debug-only fact stated unconditionally — say "in the Debug
  build the tests run in", or drop both counts.

## Notes

- Hand plants (one scratch copy of `src tests build.zig build.zig.zon` under `$TMPDIR`, one shared
  `ZIG_LOCAL_CACHE_DIR`, each reverted after): state-block transpose (`row + column*h` ↔
  `column + row*h`), `q` for `k` in the first dot, `k` for `q` in the output sum, output sum reading
  the *decayed* rather than the updated state, `head % key_heads` → `head / key_heads`, dropped head
  base in the `out` index, `state_base = 0` (every head writes block 0), `bits_differing` index
  shifted, `bits_differing` accumulation removed, f32 accumulators, f32 `@exp`. **11 planted, 11
  killed** — `expectEqual` mismatches or bounds panics. Nothing was planted and left.
- The two numbers in the file's arithmetic paragraph that the plan does not carry are confirmed by
  those plants: f32 accumulators move **645** values in case 0 (645 of the 99 072) and 667 + 9841 =
  **10 508** in case 1; f32 `@exp` alone moves **0** in case 0 and 100 + 11 385 = **11 485** in case 1.
  So the f64 accumulator choice and the two-case design of the golden test are both pinned by real
  differences, and case 1 is what pins the f64 `exp`.
- The mutator deliberately skips `assert` lines (`fitness/analyzer/src/mutants.zig:11`: "Mutating an
  assert tests the assert, not the tests"), so `44 of 44` says nothing about the six shape asserts at
  `src/ops/delta_net.zig:69-76`: deleting **all six** leaves 387/387 green (measured — I ran it). No
  fixture hands the op a wrong length, so plan §4's claim that each is "killable because deleting it
  lets a fixture read past its operand" is false for this suite. Not filed as a nit: it is the tree's
  existing convention (`src/ops/conv1d.zig:63-65` is the same shape, also unpinned), the plan chooses
  assert-over-error for these deliberately ("Every other shape mismatch is an assert, because
  parse-style preconditions of a hand-assembled operand set are the caller's bug"), and no test can
  observe a Debug panic — so there is no in-scope change to name. Retro-relevant: the two error
  guards *are* pinned (deleting either fails §7.6's `expectError`s).
- All 11 `## Deviations from the plan` items audited by grepping plan.md for the literal each cites
  (plan.md:331, :327, :444, :398, :118/:403, :356/:410, :391, :352, :775, :762, :166/:168/:185): every
  citation is real — no phantom step or section. Ten are harmless or better than the plan (measured
  counts replacing remembered ones, the `:916`/`:359-361`/`:344-345` citations all verified against
  Strata and matching, the 376/726 line counts honest against the plan's 375/724 Checks). Only
  Deviation 1 (102 → 100, above) is one whose re-measurement I could not reproduce.
- Citations I checked line by line in the external sources: `vec.h:15` is `typedef double
  ggml_float;`; `ggml_vec_sum_f32` is `vec.h:1495-1505` and does accumulate in `ggml_float` and
  narrow once — the paragraph's mechanism is right, not just its test result; `ggml_compute_forward_sum_rows_f32`
  starts at `ops.cpp:1460` with the reduce at `:1480-1490` (the file cites `:1479-1488`, matching the
  base test file's pre-existing citation); `delta-net-base.cpp:339/340/344-345/347/359-361/365-366/368`
  and `qwen4exp.cpp:885,902,931,937,943` all say what the comments say. Only `:916` is off.
- `explicit-int-sizes` warn (`usize_count` 41 → 44): the three new tokens are the `bits_differing`
  signature (a case index and a byte offset), the same shape as the file's existing `input_at`/
  `aux_at`/`output_at` helpers. The op file itself contains no `usize`. No action.
- Gate fragility for the retro, not a defect here: `assertion-density` is 2.0223 against a 2.0 floor,
  so the next unasserted function in the tree flips it; and the plan dictates the same fact twice with
  two values (plan.md:104 and plan.md:331), which is what let the wrong count in.
