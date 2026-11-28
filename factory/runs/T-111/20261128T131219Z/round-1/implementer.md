# T-111 round 1 — implementer

## Summary

The plan's fix does not work, and I could not find one that does inside the round. **The worktree at
report time is byte-identical to the task base** (`diff -q` against a pre-edit copy of both planned
files prints nothing for each; `timeout 240 zig build test -j8` → `exit=0`). I applied Appendix A/B's
change as §4 dictates (13 `@setFloatMode(.strict);` statements), measured it in `ReleaseSafe`, and
the failure is unchanged — so I reverted it rather than ship an inert diff with a false claim on it.

Reproduction at the base (`fcfea30`, copy in `$TMPDIR/t111base`, `ZIG_LOCAL_CACHE_DIR=$TMPDIR/zl-base`):

```
Debug        zig build test --summary all            exit=0
             Build Summary: 29/29 steps succeeded; 683/683 tests passed
ReleaseSafe  zig build test -Doptimize=ReleaseSafe   exit=1
             Build Summary: 27/29 steps succeeded (1 failed); 682/683 tests passed (1 failed)
             error: 'hc_mix_test.test.the combined streams add the scaled block output to each residual stream' failed:
                    expected 8192, found 0
ReleaseFast  zig build test -Doptimize=ReleaseFast   exit=124 (cut at 780 s, then at 820 s)
             +- run test 29 pass, 1 fail (30 total)
             error: 'hc_mix_test.test.the combined streams add the scaled block output to each residual stream' failed:
                    expected 8192, found 0
```

Every golden test that fails: **one**, in the `hc_mix_test` module —
`test.the combined streams add the scaled block output to each residual stream`, at
`try expectEqual(measured_combine_ulp, report.worst_ulp)`. In `ReleaseSafe` the whole suite ran, so
the 682/683 count is the full answer: no other golden test fails there. In `ReleaseFast` the build
never finished in 1 600 s of wall clock (the machine had 8 GB free of 61 GB), so only the
`hc_mix_test` binary reached a verdict — the other twelve golden binaries were still compiling when
I cut it, and I cannot name a failing test among them. `not run` for the rest of that suite.

What moves: the combine test's *own plain-f32 reference* (`derive_combine`), not the product op. In
`ReleaseSafe` its pinned distance to the recorded bytes becomes 0 — bit for bit against the recorded
section — where `Debug` measures 8 192. The product-op stage checks in the same binary print the
`Debug` pins unchanged in `ReleaseSafe`:
`golden output[8160] bdbf6000 is 8192 ulps from bdbf8000, 1900 of 10240 differ`.

Mechanism, measured at case 0 element 8 160 (stream 3, element 480) with a standalone probe in
`$TMPDIR/probe/probe.zig`, the operands read out of `tests/golden/ops/hc_mix.bin`
(inject `bf748fa9`, block `c42350bb`, residual `440fe1c5`):

```
Debug        exp@=3fa2878e expstd=3fa2878e w=3f619307 unfused=bdbf6000(-0.093444824) fused=bdbf65b3(-0.093455695)
ReleaseSafe  exp@=3fa2878e expstd=3fa2878e w=3f619307 unfused=bdbf6000(-0.093444824) fused=bdbf65b3(-0.093455695)
ReleaseFast  exp@=3fa2878e expstd=3fa2878e w=3f619307 unfused=bdbf6000(-0.093444824) fused=bdbf65b3(-0.093455695)
golden       bdbf8000 (-0.093505859375)
```

and the weight the recorded value implies, `(golden - residual) / block` narrowed to f32, is
`3f619308` — **one ulp above** the `3f619307` our expression gives. So the distance is one ulp in
`2.0 * (1.0 / (1.0 + @exp(-(inject / 4))))`, amplified to 8 192 ulps by the cancellation
(`575.5276 + (-653.2614 * 0.8811)` → a result of order `9.4e-2`). With the operands handed to the
probe at runtime, `@exp` and `std.math.exp` give the same bits in all three modes, and neither the
unfused nor the `@mulAdd` value is the recorded one. The `ReleaseSafe` test reference lands on the
recorded weight for all four streams; the `Debug` one lands one ulp off for all four. That points at
how the `@exp` of the embedded (constant) gate value is evaluated — folded in the optimized builds,
Zig's own `f32` implementation at runtime in `Debug` — not at the order of the multiply and the add.

Measured falsification of §4's causal claim: with the 13 `@setFloatMode(.strict);` statements in
place (`$TMPDIR/t111fix`, same cache dir), `zig build test -Doptimize=ReleaseSafe` prints the same
failure and the same numbers:

```
error: 'hc_mix_test.test.the combined streams add the scaled block output to each residual stream' failed:
       golden output[7786] bd7bc0e8 is 16 ulps from bd7bc0f8, 7680 of 10240 differ
       golden output[7778] 407d152d is 23 ulps from 407d1516, 8740 of 10240 differ
       golden output[8] bd5dc847 is 2 ulps from bd5dc849, 90 of 320 differ
       golden output[27] ba739161 is 2 ulps from ba739163, 87 of 320 differ
       golden output[2426] 39f75800 is 17408 ulps from 39f79c00, 2429 of 2560 differ
       golden output[1744] 3a712800 is 20480 ulps from 3a717800, 2488 of 2560 differ
       expected 8192, found 0
Build Summary: 27/29 steps succeeded (1 failed); 682/683 tests passed (1 failed)
```

and the fixed tree's `ReleaseFast` run reached the same `error: 'hc_mix_test.test.the combined
streams …' failed:` (one error line, `grep -n "error: 'hc_mix" fix-rf.log` → line 50) before it was
cut. So `.strict` at those 13 sites changes no pinned number in any mode I measured.

## Files changed

None. `src/ops/hyper.zig` and `tests/golden/hc_mix_test.zig` were edited to Appendix A/B's shape and
then restored; both are byte-identical to the task base at report time. The diagnostic probe lives in
`$TMPDIR/probe/probe.zig`, outside the tree.

## Deviations from the plan

1. **Appendix A and Appendix B do not exist in the plan.** `plan.md` is 150 lines and ends at §9; no
   heading in it holds an appendix (`grep -n "Appendix" plan.md` finds only the §3/§6 references).
   The orchestrator's journal records it: `15:03:21Z the plan has 3 document problem(s); applying the
   appendices that parse` — none parsed. I implemented from §4's site list.
2. **Two §4 site names name no function.** `tests/golden/hc_mix_test.zig` holds no `derive_norm` and
   no `derive_sums`; the corresponding functions are `derive_xn` and `derive_mixed_divided_first`. I
   used those, and added the file's `rms_scale` and `sigmoid` as well, since the plan's rule is "the
   functions that produce the pinned numbers" and `rms_scale`'s sum and `sigmoid`'s `exp` are inside
   them.
3. **§4's cause is wrong as measured** (the paste above): the drift is one ulp in the `exp`/weight of
   the combine, not a contracted `block*w` + `residual`. §4's "the only way … is that the optimized
   build changed the arithmetic: it contracted `block * w` and the following `+ residual`" is refuted
   by the probe: with the operands at runtime, `unfused=bdbf6000` and `fused=bdbf65b3` in all three
   modes, and the recorded value is `bdbf8000`, one ulp of the *weight* away from either.
4. **§6 step 5 is not reproducible in this environment.** `zig build test -Doptimize=ReleaseFast`
   did not finish: exit 124 at 780 s, exit 124 again after a further 820 s of resumed build. The
   `Build Summary:` line §6 asks to paste was never printed for that mode.
5. **§8's `fitness-prediction` is not a paste of the base tree** — `tests: 30` against the base's
   538, flagged by the orchestrator at 14:42:29Z and unchanged in attempt 2. I could not confirm any
   number in it; I ran no gate (see Fitness).

## Feedback addressed

Not applicable — round 1.

## Fitness

`not run`. The tree is byte-identical to `fcfea30` (the task base), so there is no diff for the gates
or the mutation pass to judge: `zig fmt --check src tests build.zig` printed nothing with the change
applied (`fmt=0`), and `zig build test` on the restored tree exits 0
(`timeout 240 zig build test -j8` → `debug exit=0`). `mutate.sh` was not run; it plants nothing on an
empty diff.

## Concerns

- The task's acceptance needs a fix I did not find. The next round should start where the probe
  stopped: which implementation of `@exp(f32)` answers in each mode, for the four recorded gate
  values, once they are constants reachable through `output_at`. The candidate measurements are (a)
  the same probe with the gate value as a comptime-known constant in each mode, and (b) the same
  probe with `std.math.exp` forced through an out-of-line call. If the fold is the difference, a fix
  that keeps every `Debug` pin is one that pins which `exp` runs — not `@setFloatMode`, which I
  measured to be inert here. §9 forbids a hand-rolled `expf`; `std.math.exp` is std's, and the probe
  shows it and `@exp` agree at runtime for these inputs.
- `zig build test -Doptimize=ReleaseFast` costs more wall clock than this round has (1 600 s and
  counting on a loaded machine, and the machine had 8 GB free). Any round that must quote all three
  modes needs that run started first and left running while everything else happens; and a
  `ReleaseFast`-only pass for the other twelve golden binaries has never been measured, so the task's
  "name every golden test that fails in either mode" is only half-answered by this round.
- The base `ReleaseSafe` informational lines show other golden areas drifting between modes without
  failing a pin (e.g. `golden output[585] 2fb6258c is 3 ulps from 2fb6258f, 12 of 640 differ` for
  swiglu, `gdn_step case 1: … worst 4096 ulps at 80049`). Plan §9 calls that a separate task; it is
  real and it is the same class of bug.
