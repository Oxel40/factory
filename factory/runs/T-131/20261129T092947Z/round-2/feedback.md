VERDICT: APPROVE

Round 2 closes all four round-1 items, and every one of them I re-measured myself this session
rather than reading. The change is the plan's: `src/ops/exp.zig` is bit-for-bit this host's
`expf`, the six scalar-`expf` sites use it, the `ggml_v_expf` sites stay on `@exp`, and the
golden tolerances moved to their new measured worsts.

## Plan conformance

Round 2's own diff (`git diff HEAD -- src tests`) is four files, 41 insertions, 5 deletions: the
three coefficient pins and one comment in `src/ops/exp.zig`, and one new pin test each in
`norm_gated.zig`, `ple_gate.zig`, `delta_net_gates.zig` (two there). Nothing outside `src/`
changed this round; no test was deleted or weakened; `tests/equivalent_mutants.jsonl` is
unchanged. That is exactly round-1's four items plus the round-1 Notes fix to the
`delta_net_gates.zig` header — no scope creep.

Deviations, all three grepped against `plan.md` before weighing:

1. Real. `plan.md:115-117` does say step 3 sweeps "against `extern fn expf`", quoted verbatim in
   the report, and the hazard it cites is real: I built `extern "c" fn expf` in
   `$TMPDIR/t131eval2/bind.zig` with `-lc` and compared it with a `dlsym`'d `libm` `expf` —
   `extern expf vs dlsym libm expf: differing 2196 of 77882`, and `objdump -d` shows
   `call 1077a80 <compiler_rt.exp.expf`. The `dlopen`/`dlsym` + `dladdr` replacement is required,
   not stylistic.
2. Real. `plan.md:164-165` asks only for "the descending order of the three polynomial
   coefficients"; §7 item 6 names no bit patterns for them, so the three new asserts are the
   feedback, on top of the order assert which is kept.
3. Real. `plan.md` §7 names tests only in `src/ops/exp.zig`; the four new `src/ops/` tests are
   feedback item 2.

## Feedback items, re-measured

1. **The exhaustive sweep.** I wrote my own harness (`$TMPDIR/t131eval2/sweep.zig`, the shipped
   `src/ops/exp.zig` copied beside it, reference from `dlopen("/usr/lib/libm.so.6", RTLD_NOW)` +
   `dlsym`, printed by `dladdr`, iteration count and checksum folded in):
   `reference expf from /usr/lib/libm.so.6` /
   `differing inputs = 0 of 4294967296; iterations = 4294967296; checksum = 9adb09ae0365410b`
   in `-OReleaseFast` (14 s) **and in `-ODebug`** (62 s, asserts live — so no assert in `expf`,
   `poly` or `outside` fires for any of the 2^32 inputs). Non-vacuity: `scaled_bits << 47` →
   `<< 46` prints `differing inputs = 220102557 of 4294967296`.
2. **The three unpinned sites.** With the plant `sigmoid` → `@exp` in a `$TMPDIR` copy, each new
   test fails and nothing else does: `norm_gated` `4/6 … expected 1056964692, found 1056964693`,
   `ple_gate` and `delta_net_gates` likewise; the `softplus` branch plant fails its own test
   `expected 1060205136, found 1060205134`. The expected patterns are the reference's, not
   `ops.expf`'s: my own C run against `/usr/lib/libm.so.6` gives
   `sigmoid(37A8C017) -> 3f000054`, `softplus(36D9FFE0) -> 3f317250`. And they run inside the
   gated suite: the `ple_gate` revert makes `zig build test` exit `1` with
   `error: 'ops.ple_gate.test.the gate's exponential is the reference's expf, not the compiler's' failed`.
   The in-test comments naming what `@exp` answers (`0x3F00_0055`, `0x3F31_724E`) are the numbers
   my plants printed.
3. **Coefficient pins.** `0x1.c6af84b912394p-20` → `…86b9…`, `0x1.ebfce50fac4f3p-13` → `…4f4p-13`
   and `0x1.62e42ff0c52d6p-6` → `0x1.62e42ef0c52d6p-6` each fail the build with
   `error: reached unreachable code` at the corresponding comptime assert. The literals match the
   reference: `/usr/lib/zig/libc/musl/src/math/exp2f_data.c:33` holds
   `0x1.c6af84b912394p-5/N/N/N, 0x1.ebfce50fac4f3p-3/N/N, 0x1.62e42ff0c52d6p-1/N` with `N = 32`.
4. **Table comment.** Entry formula `tab[i] + (i << 47) == bits(2^(i/32))` holds for all 32
   entries, and the table is byte-identical to musl's `tab` (`entries 32`, `entries failing …: []`,
   `musl entries 32 identical to the file: True`).

## Correctness and mutants

Mutation gate not vacuous: 41 planted, 38 killed, 3 did not compile, 0 unclaimed survivors. I
checked that the `/// … Test helper: …` phrasing on `poly` and `outside` does **not** shield them:
`fitness/analyzer/src/mutants.zig:474-481` excludes only a declaration whose doc comment *first
line* begins with `/// Test helper`, and both first lines start with prose — which is why the tool
planted the statement-deletes at `exp.zig:78` and `:102` inside those two functions.

Hand plants the operators cannot reach, each in a writable copy, one bash call each: inside `poly`
and `outside`, `scaled_bits << 47 → << 46` (pins test: `expf(3e748fa9) = 3f8c8466, the reference
gives 3fa2878d`, 3 of 5 fail), `poly_linear, tail, 1.0 → 2.0` (pins fail, then ABRT),
`@truncate(scaled_bits) → @truncate(scaled_bits >> 1)` (1 fail), `x > overflow_threshold → >=`
(2 fail). All killed by the tree's own tests.

The three equivalence claims (`exp.zig:68`, `:78`, `:102`, `@setFloatMode(.strict);` deleted) are
accepted: with **all three** deleted in my sweep copy, the full 2^32 sweep prints
`differing inputs = 0 of 4294967296 … checksum = 9adb09ae0365410b` in both ReleaseFast and Debug —
identical to the unmutated run. Since removing all three gives strictly more contraction freedom
than removing any one, each individual delete is equivalent too.

Golden tolerances are pinned by equality, not slack: `tests/golden/hc_mix_test.zig:487`
`try expectEqual(measured_combine_ulp, report.worst_ulp)` with `measured_combine_ulp = 0`, and
`:587-589` pinning worst ulp, differing count and worst index per stage. That 0 is live: a copy
whose `hc_mix_test.zig` derivation goes back to `@exp` fails with `expected 0, found 93` and
`expected 2434, found 2429`, exit 1. `zig build test -Doptimize=ReleaseSafe` in a copy is green —
the same 11 informational `failed command:` lines and only the three pre-existing assertion
prints.

Reference claims in the rewritten comments, re-grepped in the Strata checkout: `op_softplus` is
`(x > 20.0f) ? x : logf(1.0f + expf(x))` (`ggml-cpu/unary-ops.cpp:80-82`),
`ggml_vec_sigmoid_f32` is `1.f / (1.f + expf(-x[i]))` (`ggml-cpu/vec.h:936`), and
`ggml_vec_silu_f32` / `ggml_vec_swiglu_f32` / `ggml_vec_soft_max_f32` take their `__SSE2__` branch
through `ggml_v_silu`/`ggml_v_expf` (`ggml-cpu/vec.cpp:380-392, 417-430, 531-551`) — so leaving
`silu`, `swiglu`, the router and the softmax on `@exp` is right, and `delta_net.zig`'s new header
matches the generator: `g_t = ggml_exp(ctx, g_t)` (`tests/golden/gen/gdn_step.c:248`).
`grep -rn '@exp' src` prints 17 lines and the report's verdict list covers all of them (9 calls,
8 prose); `ple_rows.bin` records row indices, not a PLE gate, so `ple_gate.zig`'s "no golden
records a PLE gate" and `norm_gated.zig`'s "record no gated norm" hold. The rewritten header's
"`@log` … disagrees with [`logf`] on a fraction of f32 inputs" is true, measured: `@log` differs
from `libm`'s `logf` on 13 575 147 of the 2 139 095 040 non-negative finite f32 inputs.

## Nits (non-blocking)

- `tests/golden/hc_mix_test.zig:133-135` states something false about a boundary now that the
  derivation calls `ops.expf`: "an optimized build otherwise folds the derive it feeds, and its
  `exp` of a recorded gate answers bits the `Debug` run of the same source does not -- the pinned
  distances of the `measured_ulp` tables move with it". It does not hold for the shipped code.
  In a copy, deleting `volatile` at `:140` (`const bytes: *const volatile [4]u8` →
  `const bytes: *const [4]u8`) and re-running `zig build test -Doptimize=ReleaseSafe` leaves every
  pinned distance identical to the baseline (`16`/`23`/`17408`/`20480` ulps,
  `7680`/`8740`/`2434`/`2487` differing), exit 0, no new assertion prints; the Debug run with the
  same plant is identical too. The claim is a leftover of the `@exp` derivation: with `volatile`
  removed *and* `sigmoid` back to `@exp`, the same ReleaseSafe run fails
  (`expected 2434, found 2429`, `expected 0, found 93`, exit 1). Do instead: keep the `volatile`
  and reword the sentence to what a measurement supports — the load keeps the embedded sections
  from being constant-folded into the derive — or, if the bit-moving claim is to be kept, re-run
  the plant and paste the mode and numbers that show it. (`zig build test -Doptimize=ReleaseFast`
  did not finish inside my 840 s budget: `not run`; that is the one mode where the claim might
  still hold.)

## Notes (for the retro; nothing else queued)

- `factory/runs/T-131/.../round-2/implementer.md` ("Feedback addressed" 3) says the coefficient
  patterns were "read from `ggml-cpu/vec.h`'s `GGML_exp_f32` as `expf`'s doc comment states". Both
  halves are wrong: no `GGML_exp_f32` exists in the reference (`ggml-cpu/vec.h` has
  `ggml_vec_exp_f32` and `ggml_v_expf`), and `src/ops/exp.zig`'s doc comment names glibc's
  `e_expf.c` and musl's `exp2f_data.c` — which is where the three literals are, at
  `/usr/lib/zig/libc/musl/src/math/exp2f_data.c:33`. The pins themselves are right; the report's
  provenance sentence is not.
- Gate sanity, for anyone reading the `tests` row: the base `7ff270e` and this tree both print 11
  `failed command:` lines plus `expected error.TooManyExperts, found void`, `expected 1, found 2`
  and the `61 a`/`62 b` slice while `zig build test` exits 0 (measured in two cold-cache copies,
  51 s each, `failed=11` and `EXIT=0` for both). A real failure does reach the exit code — the
  `ple_gate` revert and the hc_mix control plant both exit 1 — so the gate discriminates and the
  11 prints are noise from other steps, exactly as the report's Concerns says. Pre-existing at the
  base; not this task's.
- The `/// … Test helper: reached only through `expf`.` phrasing in `src/ops/exp.zig` (the plan's
  own fence wrote it) reads as if two product functions were test-only, and the mutation analyzer
  *does* treat a doc comment starting with `Test helper` as an exclusion marker
  (`fitness/analyzer/src/mutants.zig:474-481`). Here it is harmless — the marker is only checked
  at the first line, and those two first lines start with prose, so the tool planted inside both —
  but moving that clause to the start of a doc comment would silently exempt product arithmetic.
- `plan.md` §8 lists `line-citations | 15` as the base; the gate's metric is `line_citations` at
  100 before and 100 after (`no_increase`, pass). No new citation either way; the plan's number is
  a plan-side error, not a claim about this diff.
