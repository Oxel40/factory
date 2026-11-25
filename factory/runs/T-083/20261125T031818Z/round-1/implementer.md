# T-083 round 1 — implementer

## Summary

`src/ops/delta_net.zig` is Appendix A, and `tests/golden/gdn_step_test.zig` is Appendices B.1 and
B.2 — byte for byte except the comments listed under Deviations. The wiring is Appendix C.

- `pub fn recurrent_step(out, state, q, k, v, g, beta, head_size) !void` in `src/ops/delta_net.zig`:
  one token of the gated delta rule over every value head, in place, no allocation. `q` and `k`
  carry `head_size` elements per key head and `key_heads` is derived as `q.len / head_size`; value
  head `h` uses key head `h % key_heads`. Both row sums are `f64` narrowed once; the decay is
  `@floatCast(@exp(@as(f64, g[head])))`.
- `src/ops.zig`: `const delta_net = @import("ops/delta_net.zig");`,
  `pub const recurrent_step = delta_net.recurrent_step;`, and `ops/delta_net.zig` listed in the
  area's file block.
- `tests/golden/gdn_step_test.zig`: `const ops = @import("ops");` plus `unwritten`,
  `operands_into`, `bits_differing` and the two golden tests —
  `the op of src/ops writes both cases' o and state bit for bit` (§7.7) and
  `the op reads its value head's own key head, and the swapped pair moves every output` (§7.8).
- `build.zig`: `gdn_step_test.zig` moved to `.takes_ops = true`.

The two golden tests compare bits, not ULPs: zero of the 99 072 recorded output values of each case
differs, and with the key vectors swapped all 768 outputs and all 98 304 state cells differ. Six new
unit tests in the op file, two new golden tests: `tests` 379 → 387.

## Files changed

`git status --short` and `git diff --numstat` at report time:

```
 M build.zig
 M src/ops.zig
 M tests/golden/gdn_step_test.zig
?? src/ops/delta_net.zig
1	1	build.zig
3	0	src/ops.zig
126	0	tests/golden/gdn_step_test.zig
```

```
$ wc -l src/ops/delta_net.zig src/ops.zig tests/golden/gdn_step_test.zig build.zig
   376 src/ops/delta_net.zig
    49 src/ops.zig
   726 tests/golden/gdn_step_test.zig
   105 build.zig
```

## Deviations from the plan

Appendices A, B and C are otherwise verbatim: `diff` of Appendix A's fenced block (plan lines
306–680, 375 lines) against `src/ops/delta_net.zig` prints 10 hunks (`21,23c21,23`, `26c26`,
`39,42c39,42`, `46,48c46,49`, `51,52c52,53`, `86c87`, `93,94c94,95`, `98c99`, `108,109c109,110`,
`139,140c140,141`), every one of them a comment; `diff` of Appendix B.2 (plan lines 698–820)
against the appended block prints 2 hunks (`65c64`, `78,79c77,80`), both comments. No literal,
assertion, test name or line of code differs. Every deviation below is a plan statement the tree
refutes, and each was re-derived here.

1. **`expf` count** — Appendix A line 26: "`differs from that `expf` on 102 of the 1024 values`".
   Plan §4 line 104 says 100 and Appendix D.1 prints `zig_f32_exp_vs_glibc_expf=100`. My own
   enumeration of the whole gate set (`g = -(k/256)`, `k = 0..1023`, in
   `$TMPDIR/variant.zig`) agrees with 100. The comment now reads 100.
2. **The f32-accumulator numbers** — Appendix A line 21: "`An f32 accumulator is a different answer
   -- over the two recorded cases it moves 645 and 20 918 of the 99 072 recorded values`". Those
   are Appendix D.2's `mode 32` rows, which change the accumulators *and* the exponential together.
   Measured here, per change: `acc=f32, exp=f64` moves 645 (case 0) and 10 508 (case 1);
   `acc=f32, exp=f32` moves 645 and 20 918; `acc=f64, exp=f32` moves 0 and 11 485; and
   `acc=f64, exp=f64` (this op) moves `0 of 99072` in both cases, which independently confirms
   §7.7's bit-for-bit claim. The comment now states both measurements with their operands.
3. **`column 0 holds rows 1 and 2`** (Appendix A, test 1's comment) — at `head_size` 2 the rows are
   0 and 1; the cells are 1 and 2. Now "`column 0 holds the cells 1 and 2, column 1 the cells 3 and
   4`".
4. **Graph citations** — Appendix A body: "`add(s, mul(k, d))` at :359-361" and
   "`sum_rows(mul(mul(s, exp(g)), k)) of :344-345`". `delta-net-base.cpp:358-361` is
   `k = ggml_repeat(ctx0, k, s); kd = ggml_mul(ctx0, k, d_t); s = ggml_add(ctx0, s, kd);`, so the
   comment now says "`add(s, kd)` of :358-361"; the composite spans :339-345, the wording
   `tests/golden/gdn_step_test.zig:188` already uses ("… of delta-net-base.cpp:339-345").
   `// :359-361` on the update line is now `// :359, :361`.
5. **Bare `:365-366` in the function doc** named no file. Now "`in `delta-net-base.cpp`,
   `:365-366` sums the block that `:359-361` wrote`".
6. **"`the fold of the README`"** — no README is named in the file. The doc now names
   `tests/golden/ops/README.md`, which says it in those words: line 282 `value head h of the file
   reads key head h mod 2`, line 289 `so value head `h` is key head `h mod 2``. The inline comment
   is `// README's "h mod 2" fold`.
7. **"`the shapes the views at `src/models/qwen4exp.cpp:931,937,943,885,902` lay out`"** — :885 and
   :902 are `ggml_reshape_4d` of `beta` and `gate`, not views (`sed -n '885p;902p'` prints the two
   reshapes). Split into "the views at …931,937,943" and "the gate reshapes at :885,:902". The state
   paragraph now cites the reshape, `qwen4exp.cpp:916`:
   `state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);` — which
   gives exactly the flat order `row + column * head_size + head * head_size * head_size`.
   (`tests/golden/gen/gdn_step.c` cites that reshape as ":917"; :917 is the `cb(...)` line. Not my
   line, left alone.)
8. **"`both cases carry non-zero gates, so the decay alone moves every cell of a drawn block`"**
   (§7.7's comment, appended block) — false for case 0, whose starting state is all zeros: that
   file's own test `case 0's starting state is all zeros and case 1's is drawn`
   (`tests/golden/gdn_step_test.zig:336`) pins it. The comment now names case 1 and says why case 0
   is skipped by the `changed == 98 304` assert.
9. **"`six distinct gates, one pair per head`"** on `assert(g[0] != g[1] and beta[0] != beta[1])` —
   the assert compares heads 0 and 1 only. Comment now says that.
10. **§6 Check line counts** — `wc -l src/ops/delta_net.zig` is 376, not 375, and
    `wc -l tests/golden/gdn_step_test.zig` is 726, not 724: items 1–9 re-wrap comments and the new
    citations add two lines. Every other §6 Check matches: `src/ops.zig` 49, `build.zig` 105,
    `grep -c 'takes_ops = true' build.zig` 7, `grep -c 'takes_ops = false' build.zig` 3,
    `grep -c '^test ' src/ops/delta_net.zig` 6, `grep -c '^test ' tests/golden/gdn_step_test.zig`
    14, and `grep -c 'gdn_step case' <test log>` 2 with the two T-082 diagnostics unchanged:

```
gdn_step case 0: 645 of 99072 elements differ, worst 8 ulps at 202
gdn_step case 1: 20918 of 99072 elements differ, worst 4096 ulps at 80049
```

11. **§6 step 7 says no mutation pass.** My prompt ordered the scoped pass, so I ran it (below); it
    is the same tree the round will diff, and it costs 137 s.

## Fitness

```
$ zig fmt --check src build.zig ; echo $?      -> 0
$ zig build                                  -> exit 0
$ zig build test                             -> exit 0
```

(`zig build test` prints `failed command: … --listen=-` next to those two T-082 diagnostics because
test binaries write to stderr; the exit code is 0, per AGENTS.md/lessons.)

```
$ /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness4"
### Fitness: all gates pass
…
| tests-never-shrink | tests | 387 | no_decrease - | 379 | yes | pass |
| explicit-int-sizes | usize_count | 44 | no_increase - | 41 | no | warn |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| assertion-density | assert_density | 2.0223214285714284 | >= 2 | 2 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 867 | track - | 843 | no | pass |
| size | loc | 20429 | track - | 19923 | no | pass |
```

Exit 0, every gate `pass`; the only non-pass row is the advisory `explicit-int-sizes` warn, which
§8 predicts at exactly 44. `mutation_*` rows print `-` in that run because it had no
`FITNESS_MUTATION_BASE`.

**Mutation** (my prompt's command, task base `133331b3e275e3df1300cedda6169b7082f4687c`):

```
$ MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation4" 133331b3e275e3df1300cedda6169b7082f4687c
### Mutation: 44 of 44 mutants killed (lines changed since `133331b3e275`)

8 did not compile and count for nothing; 137 s.

No mutant survived.
```

`{"mutants_generated":52,"mutants_planted":44,"mutants_killed":44,"mutants_survived":0,"mutants_equivalent":0,"mutants_invalid":8,"mutation_score":1}`.
No equivalent mutant is claimed, and `tests/equivalent_mutants.jsonl` is untouched.

One plant the operators do not reach — a transposed state layout, the layout claim the op's doc
makes: `first = state_base + column_elements * head_elements` became
`state_base + column_elements` with `row_elements * head_elements` as the stride (restored from
`$TMPDIR/delta_net.backup.zig`, not `git checkout`). `zig build test` exits 1:

```
error: 'gdn_step_test.test.the op of src/ops writes both cases' o and state bit for bit' failed:
       expected 0, found 97536
       …/tests/golden/gdn_step_test.zig:678:9: in test.the op of src/ops writes both cases' o and state bit for bit
error: 'ops.delta_net.test.beta of zero leaves the state decayed and adds nothing to it' failed:
```

## Concerns

- `assert_density` is 2.0223 against a floor of 2: 0.02 of headroom. The next change that adds
  production functions in `src/ops/` without asserts fails the gate.
- §8's "`line_length_max` stays 100 (the tree's pre-existing offenders, none of them mine)" is wrong
  as applied to Appendix A: `awk 'length>98' src/ops/delta_net.zig` prints
  `src/ops/delta_net.zig:342 len=100` — a comment line in my new file sits exactly on the threshold.
  It passes, and ~100 pre-existing lines sit there too, but the row is now partly mine.
- `key_heads` is derived from `q.len / head_size`, as §4 chose. A caller that hands over a `q` with
  the wrong head count gets a silently different fold rather than an error; the metadata fields
  (`qwen4exp.ssm.group_count`, `…value_head_count`) are the caller's to check when the model layer
  lands.
