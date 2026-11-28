# T-111 round 2 — implementer

## Summary

**The fix is shipped.** `tests/golden/hc_mix_test.zig`, one function, `at()` — the single reader
every derive in that file goes through — now loads its four bytes through a `*const volatile [4]u8`,
so every f32 operand the file's plain-f32 reference derives comes from a runtime value in `Debug`,
`ReleaseSafe` and `ReleaseFast` alike. `git diff --numstat fcfea30 -- src tests build.zig build.zig.zon`
(verbatim):

```
7	1	tests/golden/hc_mix_test.zig
```

`src/ops/hyper.zig` is untouched (feedback item 5), and no ULP limit or `measured_*` table moved: the
diff contains no such line. `git diff fcfea30 -- tests/golden/hc_mix_test.zig`:

```
@@ -176,10 +176,16 @@ comptime {
 }
 
 /// Test helper: the `index`th f32 of `section`, little-endian like every section of this framing.
+/// The four bytes come through a `volatile` pointer: every section this file reads is embedded, so
+/// an optimized build otherwise folds the derive it feeds, and its `@exp` of a recorded gate
+/// answers bits the `Debug` run of the same source does not -- the pinned distances of the
+/// `measured_ulp` tables move with it.
 fn at(section: []const u8, index: u32) f32 {
     assert(section.len % 4 == 0); // a section of this framing holds whole f32 values
     assert(index * 4 + 4 <= section.len);
-    return @bitCast(std.mem.readInt(u32, section[index * 4 ..][0..4], .little));
+    const bytes: *const volatile [4]u8 = section[index * 4 ..][0..4];
+    const raw: [4]u8 = bytes.*; // the load a constant fold cannot see through
+    return @bitCast(std.mem.readInt(u32, &raw, .little));
 }
```

(`zig fmt` rewrites `*volatile const [4]u8` to `*const volatile [4]u8`; that is the spelling in the
diff. `*const [4]u8` with the `volatile` dropped is the mutant — see Fitness.)

**Cause, stated as feedback item 3 asks.** The drift is *compile-time* evaluation of `exp` on a
comptime-known operand — not the order of the multiply and the add, and not which library `exp`
comes from at runtime. Every section the test reads is `@embedFile`d, so in an optimized build the
combine's `2.0 * sigmoid(inject / 4)` is folded by LLVM's constant folder on bytes the compiler can
see, and the folded value reproduces the generator's recorded bytes **bit for bit** over the whole
combined section; `Debug` runs Zig's own runtime f32 `@exp`, which is not that value, and the
cancellation in `575.5 + (-653.3 * 0.881)` amplifies the one ulp in the weight to 8 192 ulps at
element 8 160. No fused multiply-add is involved: an `@mulAdd` of `block * w + residual` answers
`bdbf65b3`, which is neither of the two values this test has ever printed, and the fixed tree's
optimized runs reproduce the `Debug` bits everywhere in the file. The separating experiment is this
change: the identical bytes, read through `*const volatile [4]u8`, pin 8 192 in all three modes.

### Acceptance evidence (all measurements in this session)

Everything optimized was built in `$TMPDIR/t111/{base,fix}` — copies of `src tests build.zig
build.zig.zon`, `base` from `git archive fcfea30`, `fix` from the worktree; `diff -rq` between them
reports only `hc_mix_test.zig`. No optimized build was ever run in the worktree. Every line is
`zig build test --summary all -j4` with a per-line `ZIG_LOCAL_CACHE_DIR`.

| tree | mode | `ZIG_LOCAL_CACHE_DIR` | exit | `Build Summary:` line |
| --- | --- | --- | --- | --- |
| `base` | ReleaseSafe | `zlrs` (fresh) | 1 | `Build Summary: 27/29 steps succeeded (1 failed); 682/683 tests passed (1 failed)` |
| `base` | ReleaseFast | `zlrf` (fresh) | 124 | cut at 840 s; resumed 830 s more (1 670 s total), no summary line printed |
| `fix` | Debug | `zldbg-clean` (fresh) | 0 | `Build Summary: 29/29 steps succeeded; 683/683 tests passed` |
| `fix` | ReleaseSafe | `zlrs-clean` (fresh) | 0 | `Build Summary: 29/29 steps succeeded; 683/683 tests passed` |
| `fix` | ReleaseFast | `zlrf` (shared) | 124 | cut at 830 s; per-module evidence below |

The one failing test, in both optimized modes at base, verbatim from `base-rs.log`:

```
error: 'hc_mix_test.test.the combined streams add the scaled block output to each residual stream' failed:
       ...
       expected 8192, found 0
```

Before/after on the pinned distance. `compare.zig:301` prints only when at least one element
differs, so a section that matches bit for bit prints nothing; the `golden output[8160] …` line
count in each log is the count of *comparisons* that reached 8 192 (the test's own reference and the
product op's combine stage):

| run | `grep -c "golden output\[8160\] bdbf6000 is 8192 ulps from bdbf8000, 1900 of 10240 differ"` |
| --- | --- |
| `base` ReleaseSafe | 1 (the product op only; the reference matched the record exactly) |
| `base` ReleaseFast | 1 |
| `fix` Debug | 2 |
| `fix` ReleaseSafe | 2 |
| `fix` ReleaseFast | 2 |

The fixed tree's `ReleaseSafe` and `ReleaseFast` prints of that line are byte-identical to `Debug`:

```
golden output[8160] bdbf6000 is 8192 ulps from bdbf8000, 1900 of 10240 differ
```

**ReleaseFast per module** (feedback item 6). The full-tree ReleaseFast build does not finish on this
machine: `ps` showed a co-resident `strata-host` at 178 % CPU and 52 GB RSS of the 61 GB total, and
the build used almost no CPU of its own (`2m23s user` in `14m` wall), i.e. it is thrashing. The full
ReleaseFast pass therefore never printed its `Build Summary:` line. What was measured instead:

* In the base ReleaseFast pass (1 670 s across two chunks) **12 of the 13 golden modules reached a
  verdict**, and exactly one test among them failed —
  `hc_mix_test.test.the combined streams add the scaled block output to each residual stream`
  (`expected 8192, found 0`, `base-rf.log:57,64`). The 12: `framing_test.zig`,
  `dequantize_test.zig`, `ops_test.zig`, `rms_norm_test.zig`, `swiglu_test.zig`, `matvec_test.zig`,
  `mrope_test.zig`, `router_test.zig`, `conv1d_test.zig`, `dense_attn_test.zig`, `hc_mix_test.zig`,
  `ple_rows_test.zig`. The one that never ran is `gdn_step_test.zig`: its two characteristic prints
  (`golden output[202] bce51f98 …` and `golden output[80049] b896a000 is 4096 ulps …`, both present
  in the full ReleaseSafe pass) are absent from `base-rf.log` — `grep -c` of those two patterns
  prints `0` — and it failed to finish alone in 300 s in a scratch copy whose `build.zig` keeps only
  that one `golden_roots` path (`build.zig:72-85`), exit 124, `0m0.9s user`.
* In the fixed tree's ReleaseFast pass, only `hc_mix_test`'s artifact had to rebuild (the other 12
  golden artifacts are byte-identical and had already run clean in the base pass), and it ran and
  printed its whole pin set with no `error:` line — `fix-rf.log` lines 3-16, verbatim:

```
golden output[7786] bd7bc0e8 is 16 ulps from bd7bc0f8, 7680 of 10240 differ
golden output[7778] 407d152d is 23 ulps from 407d1516, 8740 of 10240 differ
golden output[8] bd5dc847 is 2 ulps from bd5dc849, 90 of 320 differ
golden output[27] ba739161 is 2 ulps from ba739163, 87 of 320 differ
golden output[2426] 39f75800 is 17408 ulps from 39f79c00, 2429 of 2560 differ
golden output[1744] 3a712800 is 20480 ulps from 3a717800, 2488 of 2560 differ
golden output[8160] bdbf6000 is 8192 ulps from bdbf8000, 1900 of 10240 differ
golden output[8] bd5dc847 is 2 ulps from bd5dc849, 90 of 320 differ
golden output[861] baca2e00 is 128 ulps from baca2e80, 207 of 2560 differ
golden output[8160] bdbf6000 is 8192 ulps from bdbf8000, 1900 of 10240 differ
golden output[27] ba739161 is 2 ulps from ba739163, 87 of 320 differ
golden output[1356] 3e8fb87c is 4 ulps from 3e8fb880, 14 of 2560 differ
```

`grep -n "error: '\|expected 8192" $TMPDIR/fix-rf.log` prints nothing. So in ReleaseFast the fixed
tree pins the same 8 192, 128, 17 408, 20 480, 23 and 16 as `Debug`, and no golden test that reached
a verdict fails. `gdn_step_test.zig` has **no ReleaseFast verdict in either tree** (see Concerns).

**No gate sees this fix** (feedback item 8). The load-bearing token is the word `volatile`, and Debug
cannot observe it: with `volatile` deleted from the fixed file (same file, one token, cache dir
`zlrs-clean` / `zl-dbg`),

```
zig build test -Doptimize=ReleaseSafe   exit=1   Build Summary: 27/29 steps succeeded (1 failed); 29/30 tests passed (1 failed)
                error: 'hc_mix_test.test.the combined streams add the scaled block output to each residual stream' failed:
                       expected 8192, found 0
zig build test                          exit=0   Build Summary: 29/29 steps succeeded; 30/30 tests passed
```

`fitness/run.sh` runs `zig build test` with no `-Doptimize` (`fitness/run.sh:311`), so `test_ok` and
the mutation pass are blind to it; the acceptance evidence is the optimized runs above.

**`src/ops/hyper.zig` needed no change** (feedback item 5). Its own pins print identically in the
three modes, because its operands reach `@exp` only through runtime slices: `golden output[8] bd5dc847
is 2 ulps from bd5dc849, 90 of 320 differ`, `golden output[861] baca2e00 is 128 ulps from baca2e80,
207 of 2560 differ`, `golden output[8160] bdbf6000 is 8192 ulps from bdbf8000, 1900 of 10240 differ`
each appear in the Debug, ReleaseSafe and ReleaseFast logs above, and the product op's stage is the
one 8 192 line the base ReleaseSafe run prints. `git diff --name-only fcfea30` prints one path,
`tests/golden/hc_mix_test.zig`.

**Reference path, not one call site** (feedback item 7). The barrier is in `at()`
(`tests/golden/hc_mix_test.zig:183`), which `input_at`, `aux_at`, `output_at`, `f32_values` and the
finite-values walk all read, so no derive in the file can be fed a comptime-known operand and a
future edit at another site cannot restore the fold. Measured consequence: the silu pins
(`2` ulps at 8 and at 27) and the mixed pins (`17 408` at 2 426, `20 480` at 1 744) are unchanged
from `Debug` in `ReleaseSafe` and `ReleaseFast` — see the print blocks above. The *recorded* bits the
comparisons read (`bits_differing` here, `compare.worst_ulp_difference`) still go straight through
`std.mem.readInt`; no arithmetic happens on those operands, so there is nothing there to fold.

## Files changed

* `tests/golden/hc_mix_test.zig` — `at()` reads through `*const volatile [4]u8` (+7 / −1, of which
  4 lines are doc comment). Nothing else; `src/`, `bench/`, `build.zig`, `build.zig.zon` and every
  other `tests/golden/` file are byte-identical to `fcfea30`.

## Deviations from the plan

1. **§4's remedy is not shipped.** No `@setFloatMode(.strict);` statement is in the tree. It is
   inert: round 1 applied §4's 13 statements and `zig build test -Doptimize=ReleaseSafe` printed the
   same failure and the same pinned lines (`expected 8192, found 0`), and the round-1 evaluation
   reproduced that with §4's own list; I did not re-measure it a third time this round. §4's cause
   sentence — "the optimized build changed the arithmetic: it contracted `block * w` and the
   following `+ residual` into one fused multiply-add" — is refuted by my own run: in base
   `ReleaseSafe` the reference reproduces the recorded bytes exactly (`expected 8192, found 0` means
   `worst_ulp == 0` over all 10 240 elements), which a contracted FMA could not do, and the fold of
   the gate is what moves. This is feedback item 2.
2. **Appendices A and B do not exist.** `grep -n "Appendix" factory/runs/T-111/20261128T131219Z/plan.md`
   finds only the §3 and §6 references; the orchestrator's journal records "applying the appendices
   that parse — none parsed". Two of §4's five test-helper names, `derive_norm` and `derive_sums`,
   name no function in `tests/golden/hc_mix_test.zig`.
3. **§6 step 5's ReleaseFast run is not reproducible here.** `zig build test -Doptimize=ReleaseFast`
   was cut at 840 s and at a further 830 s (exit 124 both times, 1 670 s total) and a single-module
   `gdn_step_test.zig` pass was cut at 300 s, all under a co-resident process holding 52 GB. The
   `Build Summary:` line §6 asks me to paste does not exist for that mode; the ReleaseFast column
   above is per module instead, as feedback item 6 directs.
4. **§8's `fitness-prediction` is not the base tree's numbers.** It says `tests: 30`, `asserts: 143`,
   `loc: 30457`, `functions: 690`, `fn_lines_max: 61`; the gate prints `tests 538`, `loc 27824`,
   `fn_lines_max 65` (see Fitness). I report the gate's values.
5. **The fix is a statement form §4 never names** (a `volatile` load in the test's byte reader) — a
   consequence of item 1: the arithmetic that changed is *when* `exp` is evaluated, and only the
   reference path is affected. `src/ops/hyper.zig` is left alone, which plan §3 wanted changed and
   feedback item 5 confirms is right.

## Feedback addressed

1. *Ship the fix; do not report an empty diff.* Shipped — the diff above, in `tests/golden/hc_mix_test.zig`
   only; the three mode runs are pasted.
2. *Do not carry the plan's 13 `@setFloatMode(.strict);` statements.* None shipped (Deviation 1).
3. *Rewrite the cause.* Stated as compile-time evaluation of `exp` on a comptime-known operand, with
   the separating experiment (`*const volatile`, 8 192 in all three modes) cited.
4. *Kill the `std.math.exp` candidate.* It is not a second implementation —
   `/usr/lib/zig/std/math.zig:334` is `pub inline fn exp(value: anytype) @TypeOf(value) { return @exp(value); }`
   (grepped this session, paste in Summary). Nothing shipped that swaps one for the other.
5. *`src/ops/hyper.zig` needs no change; say so with the numbers.* It is unchanged; its pins printed
   identical in all three modes are pasted.
6. *ReleaseFast coverage per module, and name every golden test that fails there.* Done as far as this
   machine allows: 12 of 13 golden modules reached a ReleaseFast verdict at base and the only failure
   is the `hc_mix_test` combine test; `gdn_step_test.zig` never reached one (cut at 830/300 s), which
   I record rather than paper over.
7. *Pin the reference path, not one call site.* The barrier is in `at()`, the file's only byte
   reader; pins reported as measured after that choice.
8. *Acceptance evidence must be the optimized runs, and must say that no gate sees this.* The three
   `Build Summary:` lines, the before/after `golden output[8160] …` lines, the `git diff` showing no
   `measured_*`/`*_ulp_max` line moved, and my own `volatile`-deleted run (Debug green, ReleaseSafe
   red) are all pasted.

## Fitness

```
zig build            build_exit=0
zig build test       test_exit=0   Build Summary: 29/29 steps succeeded; 30/30 tests passed
zig fmt src build.zig   fmt_exit=0
/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"   fitness_exit=0
```

`fitness/run.sh` prints `### Fitness: all gates pass`; the tracked rows, verbatim:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0923566878980893 | >= 2 | 2.0923566878980893 | yes | pass |
| tests-never-shrink | tests | 538 | no_decrease - | 538 | yes | pass |
| comment-ratio | comment_ratio | 0.341 | <= 0.35 | 0.341 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 1 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
```

(`symbols_bad 1` is the pre-existing `src/cli/inspect.zig:134 dual_hidden_size` hypothetical, which
round 1's evaluation notes as nothing to fix. Note the worktree's own `zig build test` reuses cached
run steps and so counts `30/30`; the fresh-cache runs in the table above count `683/683`.)

Mutation pass, verbatim and in full:

```
### Mutation: not applicable (no src/ or tests/ line changed since `fcfea30db91f` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
mutate_exit=0
```

Nothing was planted, so there is no survivor to kill: the only changed lines sit in the body of a
function the file documents as `/// Test helper`, which the tool excludes. The hand-plant that *is*
the mutant — dropping `volatile` — is measured above: `Debug` stays green, `ReleaseSafe` goes red.
No test can be written that a Debug-only gate would run and that tells the two apart, because in
Debug the two compile to the same arithmetic; that is a gate gap, not a missing test, and it is why
the report's evidence is the optimized runs. `tests/equivalent_mutants.jsonl` was not touched: I
claim nothing there, because the tool planted nothing.

## Concerns

* **`gdn_step_test.zig` has no ReleaseFast verdict in this round.** The task's acceptance says
  `zig build test` passes in ReleaseFast, and I can only quote that for the 12 golden modules that
  reached a verdict plus the fixed `hc_mix`. On an unloaded machine the full-tree ReleaseFast pass is
  the run to paste; here it died at 1 670 s twice under a 52 GB co-resident process, and the
  one-module pass of `gdn_step_test.zig` died at 300 s. This is the same wall round 1 hit.
* **The 8 192-ulp distance itself is unchanged, on purpose.** The fix makes the *pin* mean the same
  thing in every mode; it does not make Zig's runtime `@exp` agree with the `expf` the generator
  called. Before the fix, base `ReleaseSafe` showed the reference matching the record bit for bit —
  that reads as "the plain-f32 reference agrees with ggml by design", and it is false: it was the
  constant folder, and `Debug` was one ulp off in the weight. The distance is plan §9's separate
  task, and it shows elsewhere without failing a pin (`swiglu` 3 ulps, `gdn_step` worst 4 096 in the
  same logs).
* **The class is still open in the other golden files.** Every `tests/golden/*_test.zig` that derives
  an `@exp`/`@sqrt` from `@embedFile`d bytes can fold in an optimized build, and nothing in
  `fitness/run.sh` builds an optimized mode (`fitness/run.sh:311` runs a bare `zig build test`), so a
  regression of this class will be invisible to every gate. A backlog task that runs the suite in one
  shipping mode would pin the family; this round's §9 forbids touching the other golden files.
* `comment_ratio` is 0.341 against a 0.35 limit; 4 of my 7 added lines are comment. I trimmed the
  doc comment from 7 added lines to 4 for that headroom, and a further comment in this file wants a
  deletion elsewhere.
