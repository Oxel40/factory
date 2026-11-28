VERDICT: APPROVE

The change is the three-line body of `at()` plus four doc-comment lines in
`tests/golden/hc_mix_test.zig:179-188`. It does what the task and plan §1 ask: the pinned ulp
distances of that file answer the same bits in Debug, ReleaseSafe and ReleaseFast, no ULP limit and
no `measured_*` table moves, and the product op is untouched. Every measurement below is mine, in
copies of `src tests build.zig build.zig.zon` under `$TMPDIR` (`base` = `git archive fcfea30`, `fix`
= this worktree; `diff -rq base fix` reports only `tests/golden/hc_mix_test.zig`), one fresh
`ZIG_LOCAL_CACHE_DIR` per run. Nothing was built in the worktree.

## Plan conformance

- §6 steps 3, 4, 7 done as pasted; step 5 (whole-tree ReleaseFast) is the one step not reproducible
  on this machine, and I got much closer than the implementer did (below). §7 adds no test: none was
  added. §9 holds: `git diff fcfea30 -- src tests bench build.zig` moves no
  `measured_*`/`*_ulp_max` line (its only match for those words is the doc comment at `:182`), no
  other `tests/golden/` file changes, no `@mulAdd`, no new file.
- All five `## Deviations from the plan` items audit true against the plan text: §4 (`plan.md:37-59`,
  statement at `:43`, cause sentence at `:59`) does order `@setFloatMode(.strict);` and none is in
  the tree (`grep -rn setFloatMode src tests build.zig` → 0 hits); Appendix A and B are cited at
  `plan.md:29,33,46,81` and exist nowhere (the implementer's "only the §3 and §6 references" missed
  §4:46 — harmless); §6 step 5 is `plan.md:87`; §8's `fitness-prediction` (`plan.md:134-136`) is not
  this tree's numbers. `factory/questions/T-111.md` predates this round — it is the orchestrator's
  block note from the failed planner attempt (`git log`: `511a7ba`, answered in `c5963dc`), so §9's
  "do not write it" is not violated.
- §4's remedy being *inert* is round 1's measurement, which I did not re-run. This round's own
  evidence is consistent with it: with only `at()` changed, ReleaseSafe and ReleaseFast pass
  (404/404, exit 0), and my `volatile`-deleted plant fails them, so no float-mode statement is
  needed for the fix to hold.
- §4's site list is fiction in part: `derive_norm` and `derive_sums` name no function in that file
  (it holds `derive_xn`, `derive_silu`, `derive_mixed`, `derive_mixed_divided_first`,
  `derive_combine`). So does §7's test list (see Notes).

## Correctness (my matrix, this session)

| tree | scope | mode | result |
|---|---|---|---|
| `base` | full tree | Debug | exit 0, `29/29 steps succeeded; 683/683 tests passed` |
| `base` | full tree | ReleaseSafe | exit 1, `27/29 steps (1 failed); 682/683 tests passed (1 failed)`; the only failure is `hc_mix_test.test.the combined streams add the scaled block output to each residual stream`, `expected 8192, found 0` |
| `base` | `hc_mix` module | ReleaseFast | exit 1, `403/404 (1 failed)`, same test, same `expected 8192, found 0` |
| `fix` | `hc_mix` module | Debug / ReleaseSafe / ReleaseFast | exit 0, `404/404 tests passed` in all three |
| `fix` | full tree | ReleaseSafe | exit 0, `29/29 steps succeeded; 683/683 tests passed` (48 s wall) |
| `fix` | full tree **minus** `gdn_step_test.zig` from `golden_roots` | ReleaseFast | exit 0, `27/27 steps succeeded; 655/655 tests passed` (50 s wall) |
| `fix` | `gdn_step_test.zig` alone | ReleaseSafe | exit 0, `402/402 tests passed` (compile 15 s + 9 s) |
| `fix` | `gdn_step_test.zig` alone | ReleaseFast | no verdict: 820 s at -j2 (19 s user), 800 s at -j4 (68 s user), 300 s at -j1 with one `zig` at 99.7 % CPU and 449 MB RSS still running at the cut |

So the task's ReleaseFast acceptance item is verified for every golden module except
`gdn_step_test.zig`, and that gap is one file's ReleaseFast *compile*, byte-identical at base (the
`diff -rq` above), not this change. In that same ReleaseFast run every other golden module compiled
in 9-18 s, so the whole-tree pass is blocked by one pathological compile, not by the co-resident
`strata-host`.

Which distance actually moves, measured across the whole tree: base Debug prints 54
`golden output[...]` lines and base ReleaseSafe 53, and the only difference between the two sorted
sets is the missing `golden output[8160] bdbf6000 is 8192 ulps from bdbf8000, 1900 of 10240 differ`.
`measured_ulp`'s `{16, 2, 17408}` / `{23, 2, 20480}` and every `hyper_measured_ulp` line print
identically in both modes; only `measured_combine_ulp` moves (8 192 runtime → 0 folded). In the
fixed tree the ReleaseSafe and ReleaseFast `golden output` line sets are byte-identical to Debug's.
No fold is observable in any other golden file today.

The barrier is placed where §7/feedback item 7 asked: `at()` is the file's only byte reader, so
every `@exp` input in it (the combine's inject operand, `derive_silu`, both `sigmoid` callers) and
every operand handed to `src/ops` through `f32_values` is a runtime load. The two statements are in
the right order — both asserts precede the load — and the coercion `*const volatile [4]u8` of a
`*[4]u8` slice has no alignment hazard, with `readInt` on a local `[4]u8`.

## Mutants

The Mutation section of `round-2/fitness.md` planted nothing (`no src/ or tests/ line changed … is
mutable: only … /// Test helper bodies …`), so `mutants_planted 0`,
`no-surviving-mutants 0/0` and `mutation-score` are **vacuous**, not evidence. Two hand plants,
both inside that helper body where the operators cannot reach:

1. `tests/golden/hc_mix_test.zig:186` `*const volatile [4]u8` → `*const [4]u8` (the exact fix
   removed): ReleaseSafe exit 1 `403/404 (1 failed)` with `expected 8192, found 0`; Debug exit 0
   `404/404`. Killed in the optimized modes, invisible in Debug — the load-bearing token is one
   word, and `fitness/run.sh:311` runs a bare `zig build test`, so no gate sees it.
2. `tests/golden/hc_mix_test.zig:188` `.little` → `.big`: Debug exit 1, `395/404 tests passed (3
   failed, 6 crashed)`. Killed.

2 planted by hand, 2 killed. Nothing else about the change is reachable by an operator (no operand,
shift, mask or guard was added), and `tests/equivalent_mutants.jsonl` was correctly left untouched
— claiming an equivalence for a mutant that was never planted would be a fiction.

## TigerStyle

One `/// Test helper` doc comment extended by four why-lines, no new assert, no new name, no
function split, no narration, no task history, no line-number citation, comment ratio 0.341 under
the 0.35 limit. The last clause of the comment is the one false fact in the diff (nit 3). Checklist:
loops bounded as before; the asserts in `at()` remain preconditions, not restatements; the negative
space is untouched and still pinned by the existing little-endian and checksum tests, which my plant
2 shows they do catch.

## Nits (non-blocking)

- `tests/golden/gdn_step_test.zig` has no terminating ReleaseFast compile, so
  `zig build test -Doptimize=ReleaseFast` can never print a `Build Summary:` for the tree and every
  future round burns 30+ minutes rediscovering it. Measured this session: that file alone was cut at
  820 s (-j2, 19 s user), 800 s (-j4, 68 s user) and 300 s at -j1 with one `zig` process at 99.7 %
  CPU and 449 MB RSS (running, not swapping) at the cut, while in the same ReleaseFast run the other
  twelve golden modules each compiled in 9-18 s and the whole tree minus that one root passed
  `655/655 tests passed` in 50 s. Bisect it in a scratch copy by keeping halves of the file's
  test/derive blocks (`rederive_head:152`, `rederive_case:203`, the `operands_into:578` tests at
  `:623` and `:667`, the count-limit tests at `:480` and `:512`) with
  `zig build test -Doptimize=ReleaseFast`, then split or shrink the offending block so its ReleaseFast
  compile lands in the same 20 s band as the other golden files, pins unchanged.
- `fitness/run.sh:311` (`test_ok=$(run_step test … zig build test --summary failures)`) runs only
  Debug, so the whole class this task was opened for is invisible to every gate: my plant
  `tests/golden/hc_mix_test.zig:186` `*const volatile [4]u8` → `*const [4]u8` passes Debug
  `404/404 tests passed` (exit 0) and fails ReleaseSafe `403/404 (1 failed)` (exit 1). Add a
  ReleaseSafe test step and gate it: measured cost is 48 s wall for the full tree in ReleaseSafe
  (29/29 steps, 683/683) against a Debug full-tree run of the same order, in the same warm global
  cache.
- `tests/golden/hc_mix_test.zig:182` — "`the pinned distances of the `measured_ulp` tables move with
  it`" names the wrong table: `measured_ulp` (`:85`) is exactly the table that does *not* move, and
  `measured_combine_ulp` (`:91`) is the only one that does. Measured: base Debug vs base ReleaseSafe
  full tree differ in one `golden output` line only (the missing
  `golden output[8160] bdbf6000 is 8192 ulps from bdbf8000, 1900 of 10240 differ`); the
  `measured_ulp` distances 16, 23, 2, 2, 17408, 20480 print identically in both modes. Say
  `measured_combine_ulp` moves (8 192 at runtime, 0 folded) and that `measured_ulp`'s pins do not,
  and name the folded operand as the inject row (`output_at(case_index, inject_at + stream)`,
  `:332`), not "a recorded gate" — the gate rows are `gate_at`, and their `sigmoid` does not move
  today.

## Notes

- The report's explanation for the missing ReleaseFast run — "the build used almost no CPU of its
  own (`2m23s user` in `14m` wall), i.e. it is thrashing" — is not the cause for the one module that
  has no verdict: at -j1 that compile holds 99.7 % of a core for 300 s at 449 MB RSS. The
  implementer's honest "no verdict" is right; its attribution is wrong, and the record should not
  carry "machine too loaded" as the reason.
- Two report numbers to correct in the merged record: Deviation 4 says the gate prints `loc 27824`;
  `round-2/fitness.md` prints `loc 27822` (previous 27816, +6 for this diff). And the implementer's
  `grep -n Appendix` claim omits `plan.md:46`.
- plan.md §7 names six test names that do not exist in `tests/golden/hc_mix_test.zig`
  (`grouped_norm matches the recorded bytes for the norm step`, `low_rank_activation matches the
  recorded silu of the low rank output`, `the mixed streams match the recorded bytes`, `every op
  agrees with what the test itself derives`, `every recorded value the test reads is finite and
  inside the strict gates`, `the README states the largest distance and the ulp limit`); the file's
  actual names are `the normed streams are the grouped rms norm times the recorded gamma row`,
  `the recorded silu is the silu of the down-projection's result divided by the streams`, `the mixed
  stream is the gated mean of the four streams in the graph's own order`, `the four ops of
  src/ops/hyper.zig reproduce every recorded stage of both cases`, `every recorded value of both
  cases is finite and inside the ranges the README records`, `the README's hyper-connection section
  states the counts, the order and the cost`. The behaviour those items meant is pinned by the real
  tests, which all pass in the three modes; the plan's list is fiction, like its §4 helper names.
- Residual risk the barrier does not cover: a future derive that feeds `@exp` from a slice taken
  straight out of `hc_mix_bin` (the walk test's `found.input`, `:362-367,418`) rather than through `at()`
  would re-open the fold, and no gate would notice (Debug cannot see it). Not actionable this round;
  it is the reason nit 2 matters.
- `symbols-never-grow`'s `src/cli/inspect.zig:134 dual_hidden_size` remains a hypothetical name in a
  comment, `citations_bad 0`; nothing to fix.
