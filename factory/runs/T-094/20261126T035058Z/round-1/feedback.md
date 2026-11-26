# T-094 evaluation — round 1

VERDICT: APPROVE

Base `d03f1f76038ed4d8767f5d76c0ad7fd79bbd1a57`, measured in writable copies under
`$TMPDIR/evaluator-T-094-20261126T035058Z-1` (`t094` = this tree, `t094base` = base with the
three files restored), each with a fresh `ZIG_LOCAL_CACHE_DIR` per run.

## 1. Plan conformance — proven mechanically

I extracted the plan's three ```diff fences (`plan.md` Appendix A/B/C, 689/393/420 patch lines),
applied them with `git apply` to a fresh export of the base tree, and diffed that against the
landed tree:

```
diff -r $TMPDIR/plan/tests/golden <worktree>/tests/golden
357,359c357,359   (the three expectEqual casts in hc's "each case declares how much room it takes")
538c538           (head case 4 records its own output count)
```

So the landed tree is **exactly** the plan's code plus the four lines the implementer declared —
no scope creep, nothing unaccounted for. Only the three §3 files are touched (`git diff --numstat
… -- src tests bench build.zig build.zig.zon` gives 152/128, 91/69, 95/77; line counts 1021, 703,
827 = §3's predictions). `git diff --stat -- 'tests/golden/*.bin' 'tests/golden/gen'` is empty:
the golden data did not move.

Deviation audit — all four audited against `plan.md` by grep, all four real:

1. `plan.md:145` §4.3: "Inert casts are **deleted**, not kept: 8 sites read `@as(u32,
   @intCast(x))` where `x` is already a `u32` constant after the change (5 in
   `dense_attn_test.zig`, 3 in `gdn_step_test.zig`)". The base actually holds 5 + 3 + 5 = 13 such
   casts, so the list is wrong and the implementer applied the *rule* to the four remaining
   `hc_mix_test.zig` sites. I proved those four are inert: restoring them all compiles and passes
   549/549 (plant 7 below). In scope — `hc_mix_test.zig` is a §3 file.
2. `plan.md:168,220` (§6 step 6, §7 item 1) predict `53/53 tests passed`. Measured in both copies
   with cold caches: base `Build Summary: 27/27 steps succeeded; 549/549 tests passed`, this tree
   identical. Real plan error, no code effect.
3. §3's `@intCast` counts: I counted base→now 12→47 (dense, plan 46), 3→26 (gdn, plan 26),
   10→27 (hc, plan 30). Real, no code effect.
4. `plan.md:168,270,284` print `assert_density = 2.080971659919029`; the analyzer prints
   `2.080971659919028`. Real, no code effect.

Acceptance: `grep -rn '\busize\b' tests/ src/ build.zig bench/ | wc -l` → **0** (first branch of
the task's acceptance clause; the base was 183). Test count did not shrink: the metric holds at
439, and per file the `test "…"` declarations are 15/14/16 and the `assert(` counts 60/75/86, both
identical to base. "No value, bound or expected result changed" I verified independently of the
tests: the multiset of numeric literals per file is identical to base, and so is the multiset of
`for` iterables (`for (` counts 60/38/35 unchanged) — no loop bound or expected number moved.

## 2. Correctness

`usize` here only ever indexed the fixtures, whose totals are ≤ 1 589 376 bytes, so every new
`@intCast` operand is far inside `u32`; the runs show no truncation panic. The width rule also
aligns these harnesses with the shared code they read: `tests/golden/sample.zig` has
`element_count: u32` and `walked: u32` (so `expectEqual(@as(u32, 2), cut.walked)` matches the
field), and `tests/golden/compare.zig` has `first_byte/last_byte/file_bytes: u64` (so
`item.first_byte + @intCast(n) * 4` and `@as(u64, 0)` against `cut.rest.len` are the widths the
shared framing already uses). No product file changed, so no product trust boundary moved: the
negative-space tests (`error.TruncatedOpCase`/`UnknownOpId`/`OpCountTooLarge`/`CaseCountTooLarge`)
are untouched in kind.

## 3. Hand plants (10, one bash call each; the mutation gate could not reach these)

| # | plant | result |
|---|---|---|
| 1 | `dense_attn_test.zig:300` `@intCast(e)` → `@intCast(e + 1)` | **killed**, 4 tests fail |
| 2 | `gdn_step_test.zig:180` `@intCast(c)` → `@intCast(c + 1)` | **killed**, `panic: index out of bounds array length 128 index 128` |
| 3 | `hc_mix_test.zig:443` `@intCast(s)` → `@intCast(s + 1)` | **killed**, panic + 1 crashed step |
| 4 | `hc_mix_test.zig:196` `@intCast(index)` → `@intCast(index + 1)` (`f32_values`) | **killed**, `reached unreachable code`, 6 steps |
| 5 | `dense_attn_test.zig:386` `@as(u64, 0)` → `@as(u64, 4)` (`cut.rest.len`) | **killed**, 1 test fails |
| 6 | `gdn_step_test.zig:261` `case_bytes * 2 - 1` → `case_bytes * 2` (the truncation guard, `u64`) | **killed**, `the second framing's fourth kind walks two cases that cover the file exactly` fails |
| 7 | restore the implementer's 4 deleted hc casts | compiles, 549/549 — proves Deviation 1 inert |
| 8 | `hc_mix_test.zig:594` drop `@as(u32, @intCast(…))` | survives (see Notes) |
| 9 | `dense_attn_test.zig:41` `head_count: u32 = 24` → `25` | compile error `reached unreachable code` — the comptime layout blocks catch it |
| 10 | `gdn_step_test.zig:57` `case_bytes: u64` → `u32` | survives (see Notes) |

The casts are load-bearing wherever an index reaches data (plants 1–4), and the `u32`/`u64`
widths the tests compare against are pinned where the framing hands back a count (plants 5–6, 9).

## 4. TigerStyle

`zig fmt --check` clean on all three; no line > 100 columns in `tests/golden/*.zig`; explicitly
sized integers everywhere (`docs/TIGER_STYLE.md:16`); no function split to dodge `fn_lines_max`
(`fn` counts 16/12/18 unchanged); comments are unchanged in kind and count (210/125/176) and the
new ones ("the helpers of this file take a u32 case index", "the readers of this file take a u32
element index") are true at the sites they annotate — I checked each of those ~30 sites feeds a
`u32` helper parameter (`input_at`, `aux_at`, `output_at`, `at`, `section_of`, `rederive_*`,
`derive_xn`, `key_head_recorded`, `case_n_kv`). No assertion was added or removed, so none could
be a restatement written for the density metric.

## Nits (non-blocking)

- None

## Notes

- **The mutation gate carried almost no information on this diff, and says so honestly.**
  `fitness.json`: `mutants_generated 17, mutants_planted 4, 4 of 4 killed, 13 invalid ("did not
  compile")`. `fitness/mutate.sh` plants only outside test blocks, `comptime` blocks,
  `/// Test helper` bodies and lines holding `assert(` — in these three files that leaves only the
  container-scope constants, i.e. 4 plants against 338 changed lines. The 13 "did not compile"
  are the comptime layout blocks doing their job: plant 9 (`head_count = 25`) fails with
  `error: reached unreachable code`, exit 1, so §7 item 3's anchor claim holds. The 10 hand plants
  above are the evidence for the changed lines themselves.
- **Plant 8 survives, and the implementer's wording overstates it.** `hc_mix_test.zig:594`
  `expectEqual(@as(u32, @intCast((file_bytes - 32) / 4)), finite)` keeps working with the wrapper
  removed (`expectEqual` widens the `u32` `finite`), so no compile or test *needs* that cast; Deviation
  1's "that operand is a `u64` the narrowing needs and the line stays" is too strong as written.
  No code change follows: the cast is not an identity cast (its operand is `u64`), and keeping it is
  what §4.1's "counts of values are `u32`" rule asks for.
- **Plant 4 survives — measured gap, judged not worth a cycle.** `dense_attn_test.zig:513`
  `@intCast(k_at + element)` → `@intCast(v_at + element)` passes 549/549: that sweep's index
  expression pins nothing, since it only asks `isFinite`. It is redundant by construction: every
  input value feeds the re-derive tests, which assert `isFinite` on every written output slot and
  pin ulp and differing-value counts, so a non-finite K value cannot pass the suite either way. I
  filed no nit because the property is covered; the same holds for the whole K/V sweep family.
- **Width is a convention, unpinned by any test, as §2 states.** Plant 10 (`case_bytes: u64` →
  `u32` in `gdn_step_test.zig:57`) compiles and passes 549/549; byte totals here are ≤ 1 589 376.
- **Plan prose I discounted, all grep-verified (the conclusion survived each).** §7 item 2
  (`plan.md:226-227`) cites "dense's per-case `input_checksum`" and calls `readme_worst_ulp`
  "FNV-1a": `tests/golden/dense_attn_test.zig` contains no occurrence of `checksum` at all (gdn
  and hc have 19 each), and `readme_worst_ulp: u32 = 3984` (`:140`) is a ulp count matched against
  the generated README's text (`:1014-1018`). §5 calls `conv1d_test.zig` the template for "`u32`
  for element counts", but conv1d uses `u64` for counts and helper indices (`window_values: u64`,
  `fn value(bytes, index: u64)`); the landed rule instead matches `sample.zig`/`compare.zig`, which
  is the better anchor. None of this changes the outcome — I proved "no value moved" from the
  literal multisets, not from those citations.
