VERDICT: REVISE

The product tree at report time is byte-identical to `fcfea30` (`git diff fcfea30 -- src tests bench
build.zig build.zig.zon` is empty), so none of the task's three acceptance items is met. The
implementer's reason for shipping nothing — that §4's fix is inert — is **true and I reproduced it**,
but a fix does exist inside the plan's own two files and I measured it working in all three modes.
Every measurement below is mine, in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR`
with per-run `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`; nothing was built in the worktree.

1. **Ship the fix; do not report an empty diff.** `tests/golden/hc_mix_test.zig:325` reads the one
   operand that matters through `output_at(case_index, inject_at + stream)`, a load from the
   `@embedFile`d `hc_mix.bin` (`:28`) at an offset the compiler knows (`cases[]`, `inject_at` and the
   four `stream` values are all constants; the 4-iteration outer loop is completely unrolled), so the
   optimized builds evaluate `2.0 * sigmoid(inject/4)` in LLVM's constant folder and `Debug` calls
   Zig's runtime `@exp`. Reading that same value through `*volatile const [4]u8` (one helper,
   `at_rt`, used only at `:325`) makes the pinned distance come back: that module prints
   `golden output[8160] bdbf6000 is 8192 ulps from bdbf8000, 1900 of 10240 differ` and
   `Build Summary: 5/5 steps succeeded; 404/404 tests passed` in **Debug, ReleaseSafe and
   ReleaseFast**, with `measured_combine_ulp = 8_192` (`:91`), `hc_ulp_max`, `measured_ulp` and
   `hyper_measured_ulp` untouched. Do that (or the equivalent barrier), then paste the three mode
   runs. The reverted outside-path file was only `factory/runs/.../orchestrator.md`, a journal;
   nothing about the change depends on it.
2. **Do not carry the plan's 13 `@setFloatMode(.strict);` statements.** plan.md:59 — "the optimized
   build changed the arithmetic: it contracted `block * w` and the following `+ residual` into one
   fused multiply-add" — is false, and §3's/§4's remedy with it. Measured with the statement in the
   six `src/ops/hyper.zig` functions and the seven test helpers (§4's list, `derive_norm`/`derive_sums`
   being really `derive_xn`/`derive_mixed_divided_first`): `zig build test -Doptimize=ReleaseSafe`
   still prints `expected 8192, found 0`, `403/404 tests passed (1 failed)`, every pinned line
   unchanged. With the constant fold removed by item 1 the *optimized* reference reproduces the
   `Debug` runtime arithmetic bit for bit (same 8 192 ulps at element 8 160, same 1 900 of 10 240
   differing), so nothing is contracted and `.strict` has nothing to do. Ship no inert statement;
   if the report keeps any, it must name a measurement that shows it changes a number.
3. **Rewrite the report's cause.** Its probe says "with the operands handed to the probe at runtime,
   `@exp` and `std.math.exp` give the same bits in all three modes" and then concludes "That points
   at how the `@exp` of the embedded (constant) gate value is evaluated — folded in the optimized
   builds". Those contradict each other; the second half is right. State it as: the drift is
   compile-time evaluation of `exp` on a comptime-known operand, not the order of the multiply and
   add and not which library `exp` comes from at runtime, and cite the separating experiment — the
   identical bytes, read through `*volatile`, pin 8 192 in all three modes.
4. **Kill the Concerns' candidate before the next round repeats it.** "`std.math.exp` is std's" is
   not a second implementation: `/usr/lib/zig/std/math.zig:334` is
   `pub inline fn exp(value: anytype) @TypeOf(value) { return @exp(value); }`. Measured: replacing
   `@exp` with `std.math.exp` in the test's `sigmoid` (`:333`) and `derive_silu` (`:299`) leaves
   ReleaseSafe at `403/404`, `expected 8192, found 0`.
5. **`src/ops/hyper.zig` needs no change, and the report should say so with the numbers.** The op's
   own pins print identically in Debug, ReleaseSafe and ReleaseFast —
   `golden output[8] bd5dc847 is 2 ulps from bd5dc849, 90 of 320 differ`,
   `golden output[861] baca2e00 is 128 ulps from baca2e80, 207 of 2560 differ`,
   `golden output[8160] bdbf6000 is 8192 ulps from bdbf8000, 1900 of 10240 differ` — because its
   operands reach `@exp` only through runtime slices. If the next round touches that file, it owes a
   measurement showing a number there moves between modes.
6. **Get the ReleaseFast coverage per module instead of once for all thirteen.** The implementer's
   Deviation 4 is real: my own `zig build test -j6 -Doptimize=ReleaseFast` on a full copy was cut at
   800 s and again at a further 800 s (exit 124, 1 600 s total, `hc_mix_test` failing with
   `expected 8192, found 0` the whole time). In a scratch copy, put one path in `golden_roots`
   (`build.zig:72-85`) and run each module separately: `hc_mix_test` compiles in 11 s (ReleaseSafe)
   / 19 s (ReleaseFast) at `-j4`. Name every golden test that fails in ReleaseFast that way; "not
   run" for twelve modules is not the acceptance item.
7. **Pin the reference path, not one call site, or say why one is enough.** Every `@exp` argument in
   that file that comes from a comptime-known offset of `hc_mix_bin` can fold; measured today the
   combine is the only one that does (the `silu` pins 2/2 and the mixed pins 17 408/20 480 are
   unchanged in ReleaseSafe and ReleaseFast). Decide deliberately whether the barrier belongs in
   `at()` (`:179`), which every derive reads, and report the pins as measured after that choice —
   do not let a future edit at another site silently restore the fold.
8. **Acceptance evidence must be the optimized runs, and must say that no gate sees this fix.**
   `fitness/run.sh:311` runs `zig build test` with no `-Doptimize`, so every gate is Debug; plan.md:132
   ("a deleted `@setFloatMode` line is killed by the failing pin in modes the gate builds") is false
   for the same reason. Measured: deleting just the `volatile` from the working fix passes Debug
   `404/404 tests passed` and fails ReleaseSafe `403/404`, so the fix's one load-bearing keyword is
   invisible to `test_ok` and to the mutation pass. The report must paste, for the fixed tree, the
   `Build Summary:` line of Debug, ReleaseSafe and ReleaseFast and the before/after
   `golden output[8160] …` line, plus a `git diff` showing no `measured_*` or `*_ulp_max` line moved.

## Measurements (this evaluation)

| copy | mode | command | result |
|---|---|---|---|
| base `fcfea30`, one module | Debug | `zig build test -j4` | `5/5 steps; 404/404 passed`, exit 0 |
| base, one module | ReleaseSafe | `zig build test -j4 -Doptimize=ReleaseSafe` | `403/404 (1 failed)`, exit 1, `expected 8192, found 0` |
| base, one module | ReleaseFast | same `-Doptimize=ReleaseFast` | `403/404 (1 failed)`, exit 1, same |
| base, full tree | ReleaseSafe | `zig build test -j6 -Doptimize=ReleaseSafe` | `27/29 steps (1 failed); 682/683 passed` — the only failing test is `hc_mix_test.test.the combined streams add the scaled block output to each residual stream` (`:545`) |
| base, full tree | ReleaseFast | `zig build test -j6 -Doptimize=ReleaseFast` | cut at 800 s, cut again after a further 800 s (exit 124, 1 600 s total) |
| + 13 `@setFloatMode(.strict)` | ReleaseSafe | as above | unchanged failure, identical pinned lines — the plan's fix is inert |
| `@exp` → `std.math.exp` in `:299`, `:333` | ReleaseSafe | as above | unchanged failure |
| + volatile read at `:325` | Debug / ReleaseSafe / ReleaseFast | as above | `404/404 passed` in all three |
| same, `volatile` deleted | Debug / ReleaseSafe | as above | Debug `404/404` pass; ReleaseSafe `403/404` fail |

## Nits (non-blocking)

- None

## Notes

- Every gate in this round is vacuous rather than green: the diff is empty, so
  `Mutation: not applicable (no .zig file … changed)`, `mutants_planted 0`, and
  `no-surviving-mutants`/`mutation-score` report `vacuous: no mutant planted`. The table proves only
  that the base tree still builds.
- All five `## Deviations from the plan` items check out against plan.md: there is no Appendix A or
  B heading (§3 lines 29/33 and §6 step 81 cite them; the journal records "applying the appendices
  that parse — none parsed"); `derive_norm` and `derive_sums` name no function in
  `tests/golden/hc_mix_test.zig`; §4's contraction cause is refuted (my item 2); ReleaseFast does not
  finish (item 6); and §8's `fitness-prediction` `tests: 30` (plan.md:135) is not the base tree's
  count (538 in `fitness/manifest.json` terms).
- The reason the combine section is 8 192 ulps from the recorded bytes at all — Zig's runtime `@exp`
  one ulp away from the `expf` the generator used, amplified by the cancellation — is unchanged by
  the fix in item 1, and the report's own base run shows the same class elsewhere without failing a
  pin (swiglu 3 ulps, `gdn_step` worst 4 096). plan.md §9 makes that a separate task; this round
  should not absorb it, and the next round should record the distinction rather than let "0 ulps in
  ReleaseSafe" read as the reference agreeing with ggml by design.
- The fitness table's informational line `src/cli/inspect.zig:134 dual_hidden_size` is a hypothetical
  name in a comment ("a field added to `Config` later — `dual_hidden_size`, or an array key …"), not
  a claim that the name exists; nothing there to fix, and `citations-bad` correctly reports 0.
