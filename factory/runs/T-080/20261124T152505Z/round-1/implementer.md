# T-080 round 1 — implementer

## Summary

The MoE router top-k reference op is in `src/ops/router.zig`, and the two cases of
`tests/golden/ops/router.bin` are gated against it in `tests/golden/moe_router_test.zig`, registered
as its own test module in `build.zig` and re-exported from the `ops` area root in `src/ops.zig`.

What the op does, in the order `build_moe_ffn` performs it: softmax over all 512 logits, top-k
selection with `ggml_argsort_top_k`'s tie rule (a tie keeps the lower expert index), the sum of the
kept weights, that sum clamped to a minimum of `sum_minimum = 6.103515625e-5` (`2**-14`), and each
kept weight divided by the clamped sum. `route` allocates nothing: `k = ids.len`, and the caller's
`scratch` (at least `logits.len` long) holds the probabilities.

Golden acceptance, as the test pins it (`gate_case` and the first golden test):

- both cases: `element_count == 512`, `aux_count == 10`, `output_count == 10`, section lengths
  2048/40/40 bytes, `output_count < element_count`, and the walk ends with `rest.len == 0` after
  `sample.op_case_count` cases;
- the ten ids of each case equal the recorded `aux` bytes **exactly**, and the ten ids are pairwise
  distinct experts below 512, each of which outranks every dropped expert when read off the operand
  section rather than off the ids;
- the weights are compared with the recorded bits through a bound of `router_ulp_max = 2` ulps, and
  the measurement is pinned: case 0 (`model`) moves 5 of 10 weights with worst 1 ulp at slot 1, case
  1 (`crafted`) moves 6 of 10 with worst 2 ulps at slot 1, and the worst of the two equals the
  bound exactly. The moved slots are pinned as masks: `model_moved_slots` = bits 1,3,4,7,9 and
  `crafted_moved_slots` = those plus bit 0;
- the written sum of each case's ten weights is `1.000000015` / `0.999999961` to 1e-9;
- the tie: `test "the crafted case's tie is decided by the op the way the file records it"` keeps
  expert 9 and drops expert 10, the choice `tests/golden/ops/README.md:206-212` records ("experts
  `9` and `10` both hold the logit" 7.75, "this run kept expert `9` in the last slot and dropped
  expert `10`").

§7's eleven named tests are all present under the plan's names — seven in `src/ops/router.zig`
(7.1–7.7) and four in `tests/golden/moe_router_test.zig` (7.8–7.11) — and the three cases the task
names by hand are among them: `k` equal to the expert count (all 512 kept, in probability order,
`ids[0] == 511`), all logits equal (one seventh of the total for a seven-logit input, and one over
their count for the one-logit input), and one dominant logit kept alone.

`src/ops/rope.zig`'s and `rms_norm.zig`'s shape is the template: container-scope guards, `assert`
on the operand contract, one pass per ggml op, no allocation, no recursion.

## Files changed

`git diff --numstat` for the tracked files; `wc -l` for the two new ones:

```
15	0	build.zig
3	0	src/ops.zig
  314 src/ops/router.zig
  280 tests/golden/moe_router_test.zig
```

- `src/ops/router.zig` (new, 314 lines): `route`, `soft_max`, `top_k`, `normalize`,
  `sum_minimum`, `experts`, the `unwritten` test prefills, and the seven unit tests.
- `tests/golden/moe_router_test.zig` (new, 280 lines): the golden walk of `router.bin`, the ulp
  comparison, and the four golden tests. It reaches the area through the `ops` module (`@import
  "compare.zig"` for the shared harness helpers, as `tests/golden/README.md` requires).
- `build.zig` (+15, Appendix C verbatim after base line 185): the `router golden tests` step
  (`standard.test_step.dependOn`), the `router_test_module` (`root_source_file =
  tests/golden/moe_router_test.zig`, target, optimize), and its two imports — `ops` →
  `ops_module`, `quant` → `ops_module` (the golden area's rule: a test module outside `src/ops/`
  gets the area root as its `ops` module, and `quant` is reachable only through that root;
  `src/gguf/rope.zig` and the existing `mrope golden tests` module do the same — there is no
  standalone `quant_module` variable in `build.zig`).
- `src/ops.zig` (+3): `const router_module = @import("ops/router.zig");`,
  `pub const route = router_module.route;`, and `_ = @import("ops/router.zig");` in the area's test
  block (`registered-files` / `referenced-files`).

Nothing else in the tree is touched: `git status --porcelain` at report time prints only

```
 M build.zig
 M src/ops.zig
?? src/ops/router.zig
?? tests/golden/moe_router_test.zig
```

and `tests/golden/ops/router.bin`, `tests/golden/gen/ops.c`, `tests/golden/compare.zig`,
`tests/golden/sample.zig`, `tests/equivalent_mutants.jsonl` and the `build.zig` test step named in
`task.md` §5 (`mrope golden tests`) are unchanged — the run added no golden file and regenerated
nothing, and the two `.bin` cases were already in the base.

## Deviations from the plan

1. **Appendix A's module comment claimed something the fixture refutes, so it is rewritten.** The
   plan's header says the two wider-precision roundings "are kept here because dropping either moves
   the golden's bits". It does not: with the four exponentials of each group widened to `f64` before
   they are added — the shape the mutation tool later planted at line 88 — every probability and
   every kept weight of both golden cases is bit-identical. Measured on this tree
   (`zig run $TMPDIR/probe/x.zig`, in the worktree so it reads the real fixture):

   ```
   case 0: group-sum shape moves 0 of 512 probabilities, 0 of 10 kept weights, worst 0 ulp
   case 1: group-sum shape moves 0 of 512 probabilities, 0 of 10 kept weights, worst 0 ulp
   ```

   The comment now states that instead — the golden cannot see that step, and the four-logit softmax
   test is what pins it — and the test carries the two bit patterns the two shapes give, which this
   run re-measured (`zig run $TMPDIR/probe/y.zig`):

   ```
   slot 0: f32 group 3e331325 (0.17487772)  f64 group 3e331324 (0.1748777)
   slot 3: f32 group 3ef3634b (0.47536692)  f64 group 3ef3634a (0.4753669)
   ```

2. **Five ggml line citations in Appendix A point somewhere else in the reference checkout; they now
   carry the numbers `grep -n` prints here.** Under
   `/home/erik/Documents/gits/Strata/third_party/llama.cpp`:

   ```
   ggml/src/ggml-cpu/ops.cpp:5682:                sum = 1.0/sum;      (in ggml_compute_sum_rows)
   ggml/src/ggml-cpu/vec.h:1278:inline static __m128 ggml_v_expf(__m128 x) {
   ggml/src/ggml-cpu/vec.h:15:typedef double ggml_float;
   ggml/src/ggml-cpu/vec.cpp:552:#elif defined(__SSE2__) … 566:        sum += (ggml_float)_mm_cvtss_f32(val);
   ggml/src/ggml-cpu/vec.cpp:594-598: the scalar tail of ggml_vec_soft_max_f32
   ggml/src/ggml-cpu/ops.cpp:8478: struct cmp_argsort {
   ```

   The plan's `vec.cpp:549` for `ggml_v_expf` is not that function's definition (it is a use inside
   `ggml_vec_soft_max_f32`), so the header names `vec.h:1278`, the `__m128` overload; the SSE2 branch
   is 552-566, not 547-563; the scalar tail is 594-598, not 592-597; `cmp_argsort` runs to 8487. The
   clamp constant stays cited as `llama-graph.cpp:2141` (`6.103515625e-5`), and
   `ggml_vec_scale_f32`'s scalar loop as `vec.h:763`.

3. **Three test additions beyond Appendix A, each to kill a mutant the tool planted on the new
   lines.** (a) `test "a group of four exponentials reaches the denominator as an f32 sum"` — the
   four-logit input above; it is what kills the `src/ops/router.zig:88` operand mutant
   (`total += @floatCast((first + second) + (third + fourth));` →
   `total += @as(f64, first) + @as(f64, second) + @as(f64, third) + @as(f64, fourth);`), which the
   whole golden fixture cannot see. Before this test the hand-plant of that shape printed `SURVIVED`,
   after it the same plant prints `KILLED src/ops/router.zig:88`. (b) the seven-equal-logit case
   inside 7.1 — with only 1, 4 and 512 logits, every `soft_max` input in the plan leaves the
   four-at-a-time loop's bound `index + 3 < count` interchangeable with `index + 3 <= count` (that
   mutant survived the first pass); 7 reaches the loop and the tail and leaves seven of the
   probabilities, and one seventh of the total is not what an extra iteration gives. (c)
   `expectEqual(@as(u32, 511), ids[0])` inside 7.3 — the plan pins only `want == experts - 1 - slot`,
   which is a formula that moves with the `experts: u32 = 512` constant the tool mutated to 513; the
   literal id is what kills that mutant.
4. **Appendix A's `test { _ = &route; }` anchor is dropped.** It asserts nothing, and it is inert:
   `src/ops.zig` re-exports `route` in the same change that defines it, and seven tests call it, so
   the function is analyzed with or without it; no other file of `src/ops/` carries such an anchor
   (`grep -n "_ = &" src/ops/*.zig` prints this one line only). Dropping it takes the `tests` metric
   from 358 to 357.
5. **§4.4 lists three operand guards, Appendix A writes four.** The fourth,
   `assert(logits.len > 0)` in `route`, is kept (Appendix A is the code) because a call with no
   logits and an empty `ids` would otherwise leave the softmax's `assert(value >= 0.0)` in `top_k`
   with nothing to check. No fixture reaches it — see Concerns.

Nothing else in the plan was changed: `route`, `soft_max`, `top_k`, `normalize`, `sum_minimum`,
`experts`, the helper names, the mask constants, the printed sums, the ulp bound of 2 and every §7
test name are the plan's.

## Feedback addressed

Round 1 — no feedback file was passed with this task.

## Fitness

```
zig build                       # ok
zig fmt src build.zig           # no changes after the last format
zig build test --summary all
  Build Summary: 25/25 steps succeeded; 427/427 tests passed
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness4"` → `### Fitness: all gates pass`
(`$TMPDIR/fitness4.md`; 31 functions, every gate `pass`), the numbers that move:

| function | metric | value | threshold | previous |
|---|---|---|---|---|
| tests-never-shrink | tests | 357 | no_decrease | 345 |
| function-length | fn_lines_max | 65 | <= 70 | 65 |
| line-length | line_length_max | 100 | <= 100 | 100 |
| assertion-density | assert_density | 2.0095238095238095 | >= 2 | 2.02 |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 |
| no-history-comments | history_refs | 0 | <= 0 | 0 |
| allocation-sites | allocation_sites | 3 | track | 3 |
| layering / import-cycles | layer_violations, import_cycles | 0, 0 | <= 0 | 0, 0 |
| referenced-files / registered-files | unreferenced_files, unregistered_files | 0, 0 | <= 0 | 0, 0 |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 |
| fuzz / fuzz-coverage | fuzz_ok, fuzz_edges | 1, 887 | == 1 / track | 1, 844 |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 |
| size | loc | 18951 | track | 18352 |

`mutation-score`, `mutation-runs` and `no-surviving-mutants` print `-` in that table (run.sh does
not run the mutation pass); the separate pass required by the prompt ran after the last edit:

```
MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation4" 6048587fa471851d01c3f93eada767ac8eb1e41f

### Mutation: 58 of 58 mutants killed (lines changed since `6048587fa471`)

3 did not compile and count for nothing; 168 s.

No mutant survived.
```

`mutants_planted 58, mutants_killed 58, mutants_survived 0, mutants_equivalent 0,
mutation_score 1` (`$TMPDIR/mutation4.json`). Nothing was added to
`tests/equivalent_mutants.jsonl`: no mutant survived, so there is nothing to claim. The earlier pass
of the same command on the pre-fix tree was `56 of 58` — the two survivors were the `index + 3 <=
count` loop bound and `experts: u32 = 513`, and they are what deviation 3 (b) and (c) were written
for.

Beyond the tool's operators, three hand-plants on lines the tool's set reaches differently, in a copy
of the tree under `$TMPDIR/tree` (`$TMPDIR/plant.sh`, which restores from a `$TMPDIR` copy of the
file, not `git checkout`):

```
KILLED	src/ops/router.zig:88    f32 pairwise group sum -> each exponential widened to f64
KILLED	src/ops/router.zig:128   probabilities[best] = -inf -> +inf (the spent-slot sentinel)
KILLED	src/ops/router.zig:143   divisor: @max(sum, sum_minimum) -> sum (the clamp dropped)
```

## Concerns

- **The ulp bound is a measurement, not a proof.** The two answers differ because the exponential
  differs — the reference's SIMD branches take ggml's polynomial `ggml_v_expf`, this op takes
  `@exp` — so `router_ulp_max = 2` holds for the libm and CPU this build ran on. A different `@exp`
  could push a weight past 2 ulps and fail the pinned mask, `worst_ulp` and `worst_slot` values, not
  just the bound. That is deliberate per §4.6; the three pinned measurements make any such move
  loud rather than silently accepted.
- **`assert(logits.len > 0)` has no fixture.** It states the op's contract; no test can reach it,
  because an input with no logits and an empty `ids` completes without writing anything rather than
  failing, and Zig's test runner cannot assert on a panic. The other three guards each have a
  refusal-free case in 7.7 (`an empty k writes nothing`, which pins `scratch` untouched through the
  `unwritten` prefill).
- **`line_length_max` sits exactly on its ceiling (100 = 100)** and the value comes from Appendix A's
  prose in `src/ops.zig` and the golden test, not from the new lines: the longest line this change
  added is 98 columns (`awk 'length > 98'` prints those 16 pre-existing lines and none of mine). Any
  later prose edit to those files needs the same care.
- **The clamp is unreachable from both golden cases.** The sum of ten softmax probabilities cannot
  fall below `6.103515625e-5` for a 512-expert softmax, so only the synthetic case in 7.6 exercises
  the minimum; that is what the reference's `ggml_clamp` is for at larger `k` and flatter logits.
- Neutralizing `top_k`'s postcondition loop (planting `for (ids[0..0], 0..)` for
  `for (ids[0..slot], 0..)`) survived a hand-plant, by construction: the loop body holds only
  assertions, so a version of the file whose assertions never fire is observationally identical for
  every input, and no test can tell the two apart. It is not in `tests/equivalent_mutants.jsonl`
  because the tool does not plant assertion deletions (nor anything inside test bodies) and its pass
  reported zero survivors.
