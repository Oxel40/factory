VERDICT: REVISE

1. `src/ops/l2_norm.zig:106-107` — the counterfactual comment states three numbers that are not
   what the code it describes produces. "a scale of 0.4 and a last element of 0.8
   (0x3F4C_CCCC), not the pinned 0x3FE4_F92E": planted in a copy (`sum_squares / @as(f64, 5.0)` at
   `:51`, `epsilon / n` and `row_scale` left at `n = 4`) and run on the row `{1,2,3,4}` with
   `epsilon = 1e-6`, that variant answers scale `0.40824828` (0x3ED1_05EB) and last element
   `0x81649655` (0x3F51_05EB); the mean is 6.0 (0x40C0_0000). And the test pins `0x3F3A_F4BA`
   (`:104`, asserted through `:110`) — `0x3FE4_F92E` appears nowhere in the file, so the sentence
   points a reader at a pin that does not exist. Write the measured patterns instead. Do not copy
   the plan either: plan.md:414 says `0x3F2D_166C, 0.6776` (also wrong), and the "probe" paste in
   `implementer.md:77` is self-contradictory (`1/sqrt(6.0000002)` is 0.408, not the 0.4 it prints),
   which is how 0.4 reached the comment. Print the values from the tree.
2. `src/ops/l2_norm.zig:58` — the order of the two multiplies, which the header (`:14-17`) makes a
   point of, is not pinned by any test. Plant `out[index] = (value * row_scale) * scale;` in a copy
   of `src tests build.zig build.zig.zon` with a fresh `ZIG_LOCAL_CACHE_DIR`: `zig build test` still
   reports `523/523 steps succeeded`. The fixtures use element values where the two associations
   agree. Add a row that separates them: `l2_norm(&out, &.{ 2, 3, 6 }, 1e-6)` answers
   0x3E92_4924, 0x3EDB_6DB7, 0x3F5B_6DB7 on this tree, and 0x3E92_4924, 0x3EDB_6DB6, 0x3F5B_6DB6
   with the swap planted (both measured by running the function). One extra row in the test at `:96`
   (or one more row in that same test) pins both the order and the non-fusion the header claims; the
   `{3,4,5}` row separates only the fused form (0x3F35_04F4 fused, 0x3F35_04F3 not).
3. `src/ops/ple_gate.zig:46` — "`ggml_sign` of zero is `0`" names a symbol the reference does not
   have: `grep -rn 'ggml_sign' /home/erik/Documents/gits/Strata/third_party/llama.cpp` returns
   nothing, and the graph line the sentence rests on (`src/models/qwen4exp.cpp:1231`) calls
   `ggml_sgn`. The same file already cites it correctly (`op_sgn` of `unary-ops.cpp:7-9` at `:13`
   and at the `sign` doc comment), so change this one token to `ggml_sgn`.

## Plan conformance

All five §4 functions and all 22 §7 tests are present with §7's names (`tests` 501 → 523 = +22).
Product code is byte-equal to the Appendix A–D fences except: the two `comptime assert` blocks
Appendix A carried (deleted per §8's own instruction), `.{ 7 }` → `.{7}` (fmt), the decay_gate
`const biased` temp with its two asserts replaced by `assert(alpha.len > 0)` — which is what §4's
assert table for `decay_gate` lists (4 asserts: three length, one non-empty), so the committed file
carries exactly §4's 21 product asserts. Citations in the Appendix fences were wrong and the
implementer corrected them; I re-checked every cited line in the two reference checkouts:
`models.h:14-18` (`:15` the `n`, `:17` the expression), `qwen4exp.cpp:954`, `:956-957`, `:476-485`
(`:482`, `:483`, `:485`), `:975`, `:861`, `:884`, `:888`, `:891-899` (`:895`, `:896`, `:899` and its
literal `// -A_log.exp() * softplus`), `:233-234` with `n_v_heads == hparams.ssm_dt_rank` at `:201`
and `:871` (so "one value per value head" is true), `:1219`, `:1226-1228`, `:1230`, `:1231`, `:1238`;
`ops.cpp:3949/3960/3963/3964/3967/3978`, `:5821`, `:5903`; `vec.h:15`, `:703`, `:896`, `:936`;
`unary-ops.cpp:3-5`, `7-9`, `31-33`, `51-53`, `80-82`, `:266`, `:305-306`; `binary-ops.cpp:9-11`,
`:140-142`. Every numeric claim in the comments of the four files that I could check is true
(`0x3F19_9999`/`0x3F4C_CCCC` and their "one ulp below" explanation, `0x3EB5_04F3` and `0x3E64_F92E`
for the epsilon placement, `0x3F59_3923`/`0x3F90_D0C2` for `rms_norm`, `0x3ED9_3924`/`0x3F10_D0C3`
for epsilon 0, `0x3FAC_9C92` for the gate as addend, `0x4198_696F`/`0xC19E_EDDC` for the swapped
slices, `0x3231_0D3E` one ulp away, `0x3F64_F92E` as l2_norm's scale, `4.54177e-05` = 0x383E_7EE4,
`0xC12B_1722`, `0x0000_001B` for `@exp(-100)`, `0x7F80_0000` for `@exp(89)`/`@exp(100)`,
sigmoid(-2) = 0.11920292) — except item 1.

Deviations: I grepped every plan citation in the report. Appendix E's fence is the base 78-line
`ops.zig` with none of the twelve added lines (plan.md:45, :132, :142 place them, and §5's
placement matches); `19.05148100` at plan.md:184 and :630; `0x3F2D_166C` at plan.md:414; "no
`_ = &fn` anchor" at plan.md:145; the vacuous `comptime assert` instruction at plan.md:246-251. All
real. One imprecision, in the journal only: Deviation 3 calls §8's "`citations_bad 0` prediction"
wrong, but plan.md contains no `citations_bad` prediction (§8 :272-273 only mentions the advisory
citation count). Scope is clean: the diff touches only the four new `src/ops/` files, `src/ops.zig`
and one appended line in `tests/equivalent_mutants.jsonl`, which is the contract's route for a
claimed-equivalent mutant.

## Correctness

Traced `l2_norm({3,4}, 1e-6)`: mean 12.5, scale 0.28284267, row scale 0.70710677 → 0x3F19_9999,
0x3F4C_CCCC, matching the pins and one ulp under the exact 3/5, 4/5, which the test explains.
Traced `decay_gate(alpha {0,-10}, dt_bias {10,0}, a {-1,1})`: softplus is applied to the sum
(`:84`-`:86` guard then `@log(1+@exp(x))`), and pinning out[0] to `-softplus(10)` while
`softplus(alpha)`-then-bias answers 0xC12B_1722 separates the two. `ple_gate` takes the sign of
`s`, not of the clamped magnitude, and the `{-4, 4}` fixture separates the two (a clamped-value sign
would give 0x3F61_7BEA for both). No allocation in any of the five functions, so no new
allocation-failure obligation; all refusals are `assert` on caller-supplied lengths, matching §9's
instruction not to add an error set, and `epsilon > 0.0` is asserted before `@sqrt` so no divide by
zero or NaN route is left. `softplus_linear_min` is 20.0 exactly as the reference's `x > 20.0f`.

## TigerStyle

Headers state what the op is and cite the graph nodes; each function documents units, preconditions
and what the ports are; tests are named by behaviour, not by function; no `usize`, no recursion, no
unbounded loop, longest function 70 lines or under, ≤ 100 columns. The `unwritten` NaN sentinel is
prefilled so an unwritten slot cannot match a pin by luck — good. `assert(row_scale <= 1.0)`
(`:56`) cannot fire once `x.len > 0` is asserted two lines above; it reads as the invariant the op
never grows a value, so I am not asking for its removal (and `assert_density` at 2.0066 against a
threshold of 2 leaves no room to delete asserts anyway).

## Mutation and plants

The round's pass: 36 planted on changed `src`/`tests` lines, 35 killed, 0 survived, 8 invalid (did
not compile), so the gate is informative here, not vacuous. The single equivalence claim
(`delta_net_gates.zig:84`, `>` → `>=` at 20) holds: both forms pick the same branch for every
`x != 20`, and at `x = 20` the tree gives `@log(1.0 + @exp(20.0))` = 0x41A0_0000, the same bits the
linear branch returns. I strengthened the claim's evidence: sweeping every `f32` bit pattern from
20.0 to 88.0 (16.7 M values, not 20 000 samples), `@log(1.0 + @exp(x)) != x` for 0 of them.

Six hand plants in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with a fresh
`ZIG_LOCAL_CACHE_DIR` (the read-only worktree's `zig build test` is not evidence: it prints
`failed command: … --listen=-` from `model_files.zig`'s tmpDir tests while exiting 0):
weight/gate order in `norm_gated` killed; `@max`/`@min` order in the PLE clamp killed; sign of the
clamped magnitude instead of the score killed; softplus-before-bias in `decay_gate` killed;
`dt_bias`/`a` argument swap in `decay_gate` killed; the multiply-order swap in `l2_norm` **survived**
(item 2).

## Nits (non-blocking)

- None

## Notes

- The round's gates are all pass, but `zig build test` exit status and the fitness table say nothing
  about the false comment in item 1; the mutation operators do not touch a comment's digits, and
  the tool skips lines holding an `assert(`, so counterfactual comment numbers are only ever caught
  by reading. The plan (plan.md:414) and then this change's "fix" of it (l2_norm.zig:106) both
  produced a wrong value for the same counterfactual; the cheap guard is to run the variant and
  paste what the run prints, which is what Deviation 6 claims was done but whose paste
  (`implementer.md:77`) does not reproduce.
- plan.md §8's base figures (`loc` 7199, `tests` 394+22, `asserts` 423+87) do not describe this
  tree (base 27 735 loc, 501 tests), and the block is labelled "Not measured as of this writing", so
  the §8 predictions in the plan are unusable as predictions; the actual run (28 438 loc, 523 tests,
  density 2.0066) passed the gates regardless.
- `tests` 523 counts container-scope test blocks; `no-vacuous-asserts` reported 0 and the two
  restatement asserts the plan ordered deleted are gone, so density came down to 2.0066 against a
  threshold of 2 — a future task that deletes asserts anywhere in `src/` fails that gate on this
  margin. Worth the retro's attention, not this change's.
