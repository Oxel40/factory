VERDICT: APPROVE

The refactor is what the task and plan ask for, it is correct, and the golden tests are still
load-bearing. Nits are two small prose/dead-line items, below.

## Plan conformance

- Diff touches only the seven files the plan's §3 names (`compare.zig` plus the six golden op
  tests): 266 insertions, 411 deletions. Nothing in `src/`, `bench/`, `build.zig`, `build.zig.zon`.
  No scope creep.
- `grep -n 'fn ulp_order\|fn ulp_difference\|fn worst_ulp_difference' tests/golden/` prints exactly
  the three `pub` lines of `tests/golden/compare.zig` (197, 207, 229) — the acceptance line. No
  other golden test file (`conv1d`, `dequantize`, `framing`, `matvec`, `rms_norm`, `ops_test`) ever
  held a copy, so the six are the whole set.
- Appendices applied as dictated: Appendix A is the shipped `compare.zig` except the one comment
  rewrite of Deviation 1; Appendices B–G applied to the base tree reproduce the other six files.
- Deviations audited against `plan.md`, all five:
  1. Real and forced. `plan.md:588` and `plan.md:1236` dictate comments holding the literal `T-091`;
     those are the only two `T-09` hits in the plan's dictated text, and `no-history-comments`
     failed with `history_refs 2`. The shipped rewrites are true (see Correctness).
  2. True. `compare.zig` exists at the base (188 lines); `diff` base→Appendix A adds only the two
     `std.testing` aliases and the appended block, and changes no header line, so §6 step 5's
     "header sentence" wording is the plan's loose prose, not a missed step.
  3. True. `grep -c add_weight tests/golden/router_test.zig` prints 3 (`:665`, `:680` prose, `:696`);
     the plan's expected 2 is wrong, the code is Appendix D verbatim.
  4. True, and it is a plan error not a code error. In `compare_weights` the shared scan (and its
     print) runs first, then `add_weight`'s `assert(apart <= router_ulp_max)`; the `router.bin` flip
     ends in `panic: reached unreachable code`. The shipped doc comment (`router_test.zig:677-682`)
     claims only what the three asserts *are*, so the tree does not repeat §7's false "fires in the
     flipped-bit case".
  5. Arithmetic predictions differ as reported (`usize_count` 183 vs ~186, `assert_density`
     2.08097 vs ~2.06, `loc` 23150 vs 23250); both gate conditions ("≤ 189", "no decrease") hold.

## Correctness

- **One measured literal moved, as predicted.** Comparing the number sets on the `-` and `+` sides
  of the diff, the only expectation that changed is `mirrored_worst_ulp`: `2_179_754_182` →
  `2_179_754_183` (`dense_attn_test.zig:105`); the other numbers appearing on one side are comment
  prose (`4 278 190 079`, the deleted tie comment's `585`). This is arithmetically necessary, not a
  re-measurement: under the base's `minInt - signed` order a negative value's key is `-m`, under the
  surviving XOR order it is `-m - 1`, so every zero-straddling pair moves by exactly 1 and every
  same-sign pair is unchanged. The three files that already used the XOR order at the base (base
  `ulp_difference(0.0, -0.0) == 1` in mrope, router, swiglu) are unaffected; `padded_worst_ulp`
  (both operands positive) and the small per-op worstes are unchanged. Verified against the
  artifact: `golden output[4416] c0f69f9e is 2179754183 ulps from 40f5c928`, i.e. a negative made
  against a positive golden, which is what the rewritten comment at `dense_attn_test.zig:101-104`
  says, and its tail ("which the comptime block checks") is true at `:199`.
- **Bounds survive where they were.** Base `gdn`/`hc` judged `within_ulp_bound(report.worst_ulp)` at
  the call site, not per element, so replacing it with `report.worst_ulp <= <op>_ulp_max` loses
  nothing; `dense_attn` already compared directly. Every `<op>_ulp_max` is still a per-file constant
  and still compared after the call (swiglu `:45-46`, gdn `:372`, hc ×5, dense `:582/667/794`, mrope
  by `mrope_ulp_max == measured worst`, router per weight).
- **A golden bit flip still fails, and the harness names an element.** Fresh-cache copy of the after
  tree (`$TMPDIR/flipgdn`, own `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`, no `.zig-cache`):
  flipping one mantissa bit of `tests/golden/ops/gdn_step.bin` at byte 398_800 (case 0 output
  element 100, a 1-ulp change *inside* `gdn_ulp_max = 4096`) → `539/542 tests passed (3 failed)`,
  failing `measured_differing[case_index] == report.differing_elements` and
  `bits_differing(...) == 0`, with the shared print on the way: `golden output[202] bce51f98 is
  8 ulps from bce51fa0, 644 of 99072 differ`. Earlier in this session the same held for
  `mrope.bin` and `router.bin` (after tree fails; the after tree prints the named-element line the
  base did not).
- Tests assert real behaviour: compare.zig's three tests pin both directions of a distance, the two
  zeros at 1, the sign change at 2_130_706_433, `unwritten` at 2_147_483_648 and 3_212_836_864, the
  tie's `worst_index`, the fixture's own shape, and the bound-refusal pair (`<=` at 2, `!(<=)` at 3
  style). None restates a guard above it; `no-vacuous-asserts` is 0 and I found no new vacuous
  assert.

## Mutants (counts from this session only)

- Tool: `4 of 4 killed`, `0 did not compile`, no survivors, and `tests/equivalent_mutants.jsonl` is
  not in the diff, so **no equivalence claim was added and there is nothing to judge**. The four are
  all `limit` mutants on the only changed lines outside test blocks (dense_attn's four pinned
  constants), each killed by the pin beside it.
- Hand plants, since the tool plants nothing inside `/// Test helper` bodies (the whole harness):
  `apart > worst` → `>=` KILLED (compare tie test plus mrope/dense ties); mask `0x7FFF_FFFF` →
  `0xFFFF_FFFF` KILLED; delete the `apart != 0` guard so `differing_elements += 1` runs every time
  KILLED; print guard `if (report.differing_elements != 0)` → `if (false)` **SURVIVED** (438/438,
  exit 0, no `golden output[` lines). 4 planted, 3 killed, 1 survived — see Notes.

## TigerStyle

One harness where six existed, names kept, `<op>_ulp_max` stays a property of the op in the caller,
`Report` fields all read, no recursion, no new `usize`, `zig fmt` clean, nothing over 100 columns,
and `fn_lines_max` unchanged at 65 — the density rise (2.0386 → 2.0810) comes from deleting ~25
one-assert functions, not from splitting anything at arbitrary points.

## Nits (non-blocking)

- `tests/golden/compare.zig:194-195, 203-206, 272-273`: three comments state distances that are
  false as written. `ulp_difference`'s doc says "A quiet NaN carries the key of a huge negative,
  which puts it over two billion steps from any finite value", and the test comment repeats it for
  `unwritten`. Counter-input: `unwritten` (0xFFFF_FFFF, key -2_147_483_648) is **8 388 608** steps
  from `-std.math.floatMax(f32)` (0xFF7F_FFFF, key -2_139_095_040), and the negative quiet NaN
  0xFF80_0000 (key -2_139_095_041) is **1** step from it. `ulp_order`'s "the most negative float is
  the most negative key" has the same hole. Rewrite the claim to what holds and is used: `unwritten`
  is 2 147 483_648 steps from +0.0 and never closer than 8 388_608 steps to a *finite* value, which
  is outside the widest bound the area names (`hc_mix_test.zig:80`, `hc_ulp_max = 20_480`), and
  `ulp_order` orders the *finite* values that way. (Pre-existing wording at the base, in three
  copies — this change makes it one, so fix it once here.)
- Dead aliases, three lines, all plan-dictated "aliases the shared three" in files that use two:
  `tests/golden/compare.zig:11` `const expect = std.testing.expect;` (0 uses in the file; all 16
  checks are `expectEqual`), `tests/golden/swiglu_test.zig:21` `const Report = compare.Report;`
  (0 uses), `tests/golden/hc_mix_test.zig:24` `const ulp_difference = compare.ulp_difference;`
  (0 plain uses; its six calls are all `worst_ulp_difference`). Delete the three lines; the alias
  comment in hc_mix ("the three the shared harness holds") should then say two.

## Notes

- The `no-surviving-mutants` gate was informative but thin here (4 mutants, all on dense_attn's
  constants); the coverage the task hinges on is what the hand plants and the flipped-bit sweep
  above establish, not the gate table.
- The print statement itself is unpinnable by any test in this design: `if (false)` for its guard
  leaves 438/438 green (measured this session), because `std.debug.print` writes the process's real
  stderr and no test in the tree inspects a test binary's stderr. The task dictates the signature
  (`pub fn worst_ulp_difference(made, golden) Report`) and print-before-assert, so the only pin for
  it is the manual flipped-bit sweep in §6 step 10 — which I reproduced independently. A future
  round that wants a test to own it would need the harness to print through something injectable.
- `router_test.zig`'s three new tie asserts and `add_weight`'s bound assert are unreachable by any
  fixture (Deviation 4's measurement matches my reading of the control flow); they are
  cross-implementation consistency checks between the shared scan and this file's own scan. The
  false claim about them lives in plan §7, not in the tree.
- `dense_attn_test.zig:266-269`'s `exact_values(report, made)` now derives `exact = made.len -
  differing` behind `assert(report.differing_elements <= made.len)` (a precondition no fixture in the
  suite can trip), so the base's independent `exact + differing == made.len` postcondition is true by
  construction. The independence moved to where the shared function is pinned (compare.zig's tie
  test, `differing_elements == 2` of 3) and to the per-file count pins, which the 1-ulp
  `gdn_step.bin` flip above shows do fire.
- The text quoted in implementer Deviation 1 is not the sentence that shipped in
  `dense_attn_test.zig`; the shipped sentence is the true one (verified against the log line and
  the comptime assert). The record's quote is stale, nothing in the tree is.
- `compare.zig:263-266`'s key-monotonicity checks are compound `assert(a and b and c)`, against
  TigerStyle 2's "split compound assertions"; the plan dictated them and the tree already used that
  shape elsewhere (including in two harnesses this change deletes), so this is not worth a cycle on
  its own.
