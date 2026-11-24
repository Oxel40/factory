VERDICT: APPROVE

Measured in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR/tree` (the read-only worktree
is not evidence: its filesystem tests cannot run there). `zig build test` in the copy: 25/25 steps,
exit 0. A standalone probe (`$TMPDIR/tree/probe_eval.zig`, `@embedFile` of `router.bin`, calls
`ops.route`) printed per case: ids exact against the `aux` section for both cases; case 0 weights
differing at slots 1, 3, 4, 7, 9 with worst 1 ulp at slot 1 (expert 35, made `0x3E12_60CE` against
golden `0x3E12_60CD`), made sum `1.000000014901`, 0 pairs of equal logits out of 512; case 1
differing at slots 0, 1, 3, 4, 7, 9 with worst 2 ulps at slot 1 (expert 1), made sum
`0.999999960884`, exactly 1 pair of equal logits (experts 9 and 10). Every pinned number in
`tests/golden/moe_router_test.zig:116-141` and both doc comments' slot lists match those
measurements, and case 0 slot 0's weight is bits `0x3E28_19DA`.

## 1. Plan conformance

All eleven §7 tests are present under the plan's names, and seven of the eight unit tests of
`src/ops/router.zig` are byte-identical to Appendix A; the two that differ are exactly disclosed
deviations 3(b) (the seven-equal-logit case inside 7.1) and 3(c) (the literal `511` inside 7.3), and
the four golden tests are byte-identical to Appendix B. `route`, `soft_max`, `normalize` match
Appendix A (plan.md:533-567) as written. `wc -l`: `src/ops/ops.zig` 43, `build.zig` 210 with
`router_gate_tests` at 190, 197, 198, 199 as §6 step 5 predicted;
`grep -c 'ops.route' tests/golden/moe_router_test.zig` is 8 as step 3 predicted; step 1's `wc -l
src/ops/router.zig -> 288` is 314, which follows from deviations 1 and 3. No golden file, generator,
framing test, or `tests/equivalent_mutants.jsonl` touched. Nothing beyond the plan is in the diff:
the one added test is a mutant killer (verified below), not scope creep.

Every `## Deviations from the plan` item grepped against `plan.md`, all five, not from memory:

1. **real.** plan.md:443 does dictate "because dropping either moves the golden's bits". Planting
   `total += @as(f64, first) + …` at `src/ops/router.zig:88` fails *only*
   `ops.router.test.a group of four exponentials reaches the denominator as an f32 sum`: both golden
   tests pass, so the fixture is blind to that step and the rewritten comment
   (`src/ops/router.zig:18-27`) is true.
2. **real.** plan.md:448 cites `vec.cpp:549` for `ggml_v_expf`; :44, :89, :493 cite `547-563`; :495
   cites `592-597`; :471 cites `8478-8485`. In the checkout, `ggml_v_expf`'s `__m128` definition is
   `vec.h:1278`, `#elif defined(__SSE2__)` is at `vec.cpp:552`, `cmp_argsort` runs 8478-8487. The
   corrected numbers shipped in `src/` — but not in the test header, see nit 2.
3. **real and load-bearing.** Planting `experts: u32 = 513` is KILLED, by
   `expectEqual(@as(u32, 511), ids[0])`; the plan's `want == experts - 1 - slot` alone moves with the
   constant. Planting the f64 group sum (above) is killed only by the added test.
4. **real.** plan.md:579 writes `test { _ = &route; }`. Dropping it is safe here: `src/ops.zig:34`
   re-exports `route` in the same change, and seven tests call it, so the copy compiles and every
   function of the op is analyzed (the golden tests ran in my copy).
5. **real.** plan.md §4.4's prose says "all three stated as asserts" while its own listing
   (plan.md:479-482) and Appendix A write four, including `assert(logits.len > 0)`. The shipped code
   matches the listing, and the assert has the house precedent `src/ops/rope.zig:61`
   (`assert(x.len > 0); // an operand with no dimension has no head to rotate`).

## 2. Correctness

Traced by hand and by probe, not by the build. `soft_max`: `top` over all logits, `exp(logit - top)`,
each group of four summed in f32 then widened into an f64 accumulator (`total += @floatCast((first +
second) + (third + fourth))`, `src/ops/router.zig:88`), tail one at a time — the SSE2 branch's shape;
`1.0 / total` computed in f64 and narrowed once, matching `sum = 1.0/sum` then `ggml_vec_scale_f32`.
The four-at-a-time bound `index + 3 < count` is right: `index + 3` is in range whenever the guard
holds, and the tail covers `count % 4`. `top_k`: strict `>` so the lowest index of equal probabilities
wins, and the picked slot is spent with `-inf` (a value no probability holds), so `ids` cannot repeat
an expert; with `ids.len == logits.len` the last pass always has one live slot left, so
`assert(value >= 0.0)` cannot fire in contract. `normalize`: f64 accumulation narrowed once, then
`@max(sum, sum_minimum)`, then one f32 division per weight; `divisor >= total >= each weight >= 0`, so
`assert(normalized <= 1.0)` is a postcondition, not a coin flip. `route` with `ids.len == 0` writes
nothing and leaves `scratch` to the softmax, pinned by the `unwritten` prefill. No allocation, no
unbounded loop, no state carried between calls (`scratch` is re-written in full by `soft_max` before
`top_k` reads it, which is what makes 7.10's three `route` calls on one operand independent).

The tests assert behaviour, not themselves: ids compared element by element against the `aux` section
read with `.little`; weights through `ulp_difference` and `add_weight`, which asserts the bound for
every weight before folding it into a report pinned by count, slot mask, worst slot and worst
distance; the unwritten-slot prefill is a NaN (`0xFFFF_FFFF`) no weight can produce.

## 3. TigerStyle

`route` 12 lines, `soft_max` 28, `top_k` 21, `normalize` 11 — split at ggml's own steps, not at the
70-line ceiling. No recursion, no `catch {}`, no ignored error union, no dynamic allocation, positive
state invariants (`index + 3 < count`, `ids.len <= logits.len`). Asserts at each step's postcondition,
split per predicate except one (`assert(scaled >= 0.0 and scaled <= 1.0)`, `router.zig:104`). The
out-of-contract lengths are asserted rather than errored, which §9 of the plan rules explicitly and
`src/ops/rope.zig:60-72` precedent supports. No task ids, mutants or review history in `src/`
(`grep -niE 'mutant|evaluator|T-0[0-9]{2}|the plan|retro'` over both new files: no hits). Names:
`sum_minimum`, `router_ulp_max`, `expert_count`, `experts_used` put unit and qualifier last; the one
loose name is `experts` (a count) in the unit-test fixtures, which the plan dictates at §4.5 and
which never reads as an index next to the loops' `expert`. Four false or dead prose/code items remain,
listed as nits.

## 4. Mutants

The round's pass (`round-1/fitness.json`, 135 s): 61 generated, 58 planted, **58 of 58 killed**, 0
survived, 0 claimed equivalent, 3 did not compile. The footer is `3 did not compile and count for
nothing`, not the "none compiled" case, so `no-surviving-mutants` carries information. Nothing was
added to `tests/equivalent_mutants.jsonl` (its 8 entries are all from earlier tasks), so there was no
equivalence claim for me to judge; `fitness.md`'s `equivalent-mutants | 0 | track - | 2` is that
absence.

What the tool cannot reach, I planted by hand in the copy — 14 distinct mutants, one build each, 13
killed as the tree stands:

| plant | result |
|---|---|
| `src/ops/router.zig:118` `probability > value` → `>=` (tie rule) | KILLED (`ids[9] == 9`, 7.5 and 7.9) |
| `src/ops/router.zig:88` f32 pairwise group sum → four f64 adds | KILLED (only the added test) |
| `src/ops/router.zig:79` `index + 3 < count` → `<=` | KILLED (the seven-logit case, index 7 of 7) |
| `src/ops/router.zig:143` `@max(sum, sum_minimum)` → `sum` | KILLED (7.6) |
| `src/ops/router.zig:128` delete `probabilities[best] = -inf` | KILLED (`assert(kept != expert.*)`) |
| `src/ops/router.zig:63` delete `normalize(weights)` | KILLED (weights left as probabilities) |
| `tests/golden/moe_router_test.zig:98` `readInt(…, .little)` → `.big` | KILLED (panic inside `add_weight`) |
| `tests/golden/moe_router_test.zig:64` `bits ^ 0x7FFF_FFFF` → `^ 0x8000_0000` | KILLED (7.11) |
| `tests/golden/moe_router_test.zig:87` `apart > report.worst_ulp` → `>=` | KILLED (`worst_slot`) |
| `tests/golden/moe_router_test.zig:86` delete `moved_slots |=` | KILLED (the two masks) |
| `tests/golden/moe_router_test.zig:107` swap `slot`/`apart` args of `add_weight` | KILLED (shift out of range) |
| `src/ops/router.zig:159` `experts: u32 = 512` → `513` | KILLED (the added literal) |
| `tests/golden/moe_router_test.zig:20` `router_ulp_max = 2` → `3` | KILLED (7.8 and 7.11) |
| `tests/golden/moe_router_test.zig:170` `ids[experts_used - 1]` → `ids[0]` | **SURVIVED**, then KILLED by the one-line pin in nit 5 |

No golden file changed in this diff, so there were no `golden-byte` mutants to flip.

## 5. Metric gaming

None found. `assertion-density` 2.0095 is the plan's predicted value against a 2.0 floor and no
assert is a restatement of a guard a few lines above it; the two new asserts that look close
(`divisor > 0.0`, `normalized <= 1.0`) each judge a value the line above computes rather than the
guard's own operands. `function-length` 65 unchanged, so nothing was split to dodge it. `tests` 345 →
357 with the `test { _ = &route; }` anchor dropped rather than kept as a fake declaration. The
`sums` pin (`expectApproxEqAbs(…, 1e-9)`) is 12 and 120 parts per trillion off my independent
measurement of the op's sums — tight, and nothing in it restates a guard.

## Nits (non-blocking)

- `src/ops/router.zig:15-16` — "and its `expert_groups` is 1 (`tests/golden/gen/ops.c:820`)" is
  false: `tests/golden/gen/ops.c:809` sets `router->expert_groups = 0;` and :820 asserts `<= 1u`, and
  `tests/golden/ops/README.md:162` records `expert_group_count: 0` (no metadata key, read as 0). Write
  0 as the value and keep :820 as the `<= 1` bound that keeps `build_moe_ffn`'s group path out of
  these bytes.
- `tests/golden/moe_router_test.zig:11` — "`ggml_v_expf` (`ggml-cpu/vec.cpp:549`, the `__SSE2__`
  branch of `ggml_vec_soft_max_f32`)" points at the wrong branch: `vec.cpp:549` sits inside
  `#elif defined(__AVX2__) && defined(__FMA__)` (541-550), which `tests/golden/gen/run.sh:26` refuses
  outright; the SSE2 branch starts at 552 and `ggml_v_expf`'s `__m128` definition is `vec.h:1278` —
  the two numbers already used at `src/ops/router.zig:20` and `:25`. Fix both copies in one edit
  (`src/` was corrected, this one was not).
- `tests/golden/moe_router_test.zig:109-115` — dead code: `add_weight` asserts
  `within_ulp_bound(apart)` at :82, so `report.worst_ulp > router_ulp_max` is never true and this
  `std.debug.print` never runs. Measured: flipping the golden's read to `.little` → `.big` at :98
  fails as `panic: reached unreachable code` from `add_weight`, and the diagnostic the block exists to
  print is silent. Either delete the block, or move the print into `add_weight` before its assert (or
  report and then assert) so an out-of-bound weight names its slot and bits.
- `tests/golden/moe_router_test.zig:271` — the comment claims "the model case's first weight, bits
  0x3E28_5107"; that pattern is `0.16437160`, a different f32. Case 0 slot 0 is `0.164161116` = bits
  `0x3E28_19DA` (read from `router.bin`). Put the real bits, or drop the hex.
- `tests/golden/moe_router_test.zig:170` — the pin that the kept set outranks every dropped expert
  reads `logit_at(case.input, ids[experts_used - 1])`, and planting that index to `ids[0]` survived
  all 357 tests: the loop silently degrades to comparing against the *strongest* kept logit.
  `try std.testing.expect(tenth < logit_at(case.input, ids[0])); // `tenth` is the weakest kept`
  added after :170 keeps the copy green (measured) and kills that plant (measured).

## Notes

- `plan.md` contradicts itself in four places and the implementation followed Appendix A each time;
  only two are disclosed. Undisclosed: §4.2's algorithm (a `left` front with a swap, and
  `top_k(probabilities, ids, weights)`) is not what Appendix A writes (plan.md:533, the full scan with
  the `-inf` spend and the argument order that shipped); §4.3's asserts
  (`divisor >= sum_minimum`, `value >= 0.0 and value <= 1.0`) are not Appendix A's (plan.md:563, 567,
  which shipped); §7.5's "the fixture's own shape is asserted: `logits[9] == logits[10]`,
  `logits[8] > logits[9]`, `logits[10] > logits[11]`" (plan.md:311-312) is absent from Appendix A
  (plan.md:661-679) and from the shipped test. The last is not a gap in practice: `ids[9] == 9` plus
  "no kept id names expert 10" plus the ladder's formula fix the tie at the boundary, and the `>=`
  tie mutant dies there. The plan, not the code, is wrong.
- §6 step 1's Check `wc -l src/ops/router.zig -> 288` was copied from a pre-final Appendix A; the
  actual 314 follows from deviations 1 and 3.
- The report's Concerns bullet "the longest line this change added is 98 columns (`awk 'length > 98'`
  prints those 16 pre-existing lines and none of mine)" is wrong: `awk 'length > 98'` prints 7 lines
  of `src/ops/router.zig` and 20 of `tests/golden/moe_router_test.zig`, both new files, max exactly
  100. The `line-length` ceiling of 100 is now set by this change's own prose, so a later edit to
  those headers has no headroom — which is what the bullet was trying to say.
- Neutralizing `top_k`'s postcondition loop (`for (ids[0..0], 0..)`) is unkillable for the reason the
  report gives: the loop body holds only asserts, so an implementation whose asserts never fire is
  observationally identical. Those asserts are not decorative — deleting the `-inf` spend makes
  `assert(kept != expert.*)` fire — but their deletion alone cannot be pinned by any input, and the
  tool does not plant assertion deletions, so `tests/equivalent_mutants.jsonl` correctly stays empty.
- The `@exp`-against-`ggml_v_expf` gap is the one place where the pinned measurements
  (`worst_ulp`, `worst_slot`, both slot masks, both sums) are the only defence against a different
  libm or CPU. That is the plan's §4.6 choice, and the pins are tight enough (1 and 2 ulps, named
  slots) that such a move fails loudly rather than inside a bound.
