# T-112 round 1 — implementer

Task base `9af7d5f766b648af9f487767feee69b1998bff31`; the plan's seven appendices were already
applied by the orchestrator as `07eb26a`, so this round copied them (verified below), repaired the
few comments they left wrong or uncitable, and killed the one mutant the pass found.

## Summary

All seven files now hold no `path:N` citation, their code is byte-identical to the task base once
comments are stripped, and comment-only lines across them fell from 735 to 352 — past the task's
floor of 367 (`(735+1)/2`), short of the plan's 320 (§7.3), which the plan's own fences cannot
reach; that gap is the first item under Deviations.

| file | lines base→now | comment-only base→now | `path:N` base→now | stripped-code diff vs base |
| --- | --- | --- | --- | --- |
| `src/ops/attention.zig` | 474 → 414 | 121 → 61 | 17 → 0 | empty |
| `src/ops/conv1d.zig` | 209 → 170 | 80 → 41 | 8 → 0 | empty |
| `src/ops/delta_net.zig` | 376 → 327 | 104 → 55 | 9 → 0 | empty |
| `src/ops/delta_net_gates.zig` | 183 → 137 | 86 → 40 | 12 → 0 | empty |
| `src/ops/hyper.zig` | 429 → 332 | 166 → 69 | 9 → 0 | empty |
| `src/ops/l2_norm.zig` | 181 → 133 | 86 → 38 | 19 → 0 | empty |
| `src/ops/norm_gated.zig` | 181 → 137 | 92 → 48 | 21 → 0 | empty |
| **total** | 2033 → 1650 | **735 → 352** | **95 → 0** | empty in all seven |

The §7 checks, pasted:

```
=== §7.1 verbatim ===
0 0 0 0 0 0 0
=== §7.4 verbatim ===
symbols 1113 bad 2
src/cli/inspect.zig:134	dual_hidden_size
src/model/testing.zig:248	ple_n_head
=== §7.5 verbatim ===
citations 559 bad 0 unresolved 4
citations exit: 0
```

§7.4 is unchanged from the base (the same two names, both outside `src/ops/`), and §7.5 prints no
per-file line at all, so no citation left in these files fails to resolve. §7.2 ran per file as
`diff <(git show $base:$p | sed -E 's#[[:space:]]*//.*##' | grep .) <(sed -E 's#[[:space:]]*//.*##' $p | grep .)`,
which printed `0` lines for each of the seven (the `idiff 0` column above).

§6 step 4: the second grep
`grep -nE '(^|[^[:alnum:]._/-]):[0-9]{2,}([:-][0-9]+)?' src/ops/{attention,conv1d,delta_net,delta_net_gates,hyper,l2_norm,norm_gated}.zig | wc -l`
now prints `0`. It printed 11 before this round's edits — the fences left eleven bare `:NNNN`
citations (Attention's `// scale, then the mask: :5647, :5655`; ten in DeltaNet: `:339`, `:350`,
`:339-345`, `:349`, `:350`, `:365-366`, `:340`, `:359, :361`, `:321, :366`, `:366`). Neither
§7.1's grep nor `fitness/citations.sh` (pattern `[A-Za-z0-9_./-]+\.(c|cc|cpp|h|hpp|zig|py|cu|cuh|sh|metal):[0-9]+`)
matches a bare `:NNNN`, so the plan's own checks pass with them in place; AGENTS.md and
`docs/TIGER_STYLE.md` do not, so they are gone. `grep -c 'path:[0-9]'` over the seven files also
prints 0.

Every function named in a new comment was grepped in the reference checkout
(`/home/erik/Documents/gits/Strata`, which holds the files twice, `third_party/strata-llama/…` and
`third_party/llama.cpp/…` — both copies agree on every line number checked):
`ggml_compute_forward_ssm_conv_f32`, `ggml_compute_forward_rms_norm_back_f32`, `op_softplus`,
`op_unary` and `op_sigmoid` (`ggml-cpu/unary-ops.cpp`), `build_gdn_l2_norm` (`src/models/models.h`),
`ggml_rms_norm` and `ggml_sum_rows` (`ggml-cpu/ops.cpp`), `ggml_vec_sum_f32` (`ggml-cpu/vec.h`),
`ggml_vec_silu_f32` (`ggml-cpu/vec.cpp:380`, whose `__SSE2__` arm calls `ggml_v_silu`),
`ggml_silu_f32` (`ggml-cpu/vec.h:1046`), `ggml_vec_soft_max_f32` (`ggml-cpu/vec.cpp:531`),
`build_attn_out` (`ggml-cpu/flash-attn.cpp:96`), `build_layer_attn`, `build_conv_state_at`,
`build_hc_mix`, `build_hc_combine` (`src/models/qwen4exp.cpp`), `build_delta_net_autoregressive`
(`src/models/delta-net-base.cpp:289`).

The four §4.1 rows that decide comment content were confirmed against that checkout, not taken from
the plan: l2_norm's `eps/n` and `1/sqrtf(n)` are `build_gdn_l2_norm`'s body, verbatim
(`return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n));`, `src/models/models.h`), and
the graph passes `eps_norm = hparams.f_norm_rms_eps` to both recorded calls
(`qwen4exp.cpp:954, 956-957`); `build_hc_mix` scales before the `silu`
(`lo = ggml_silu(ctx0, ggml_scale(ctx0, lo, 1.0f / (float) hc));`, `:286`) and scales the sum once
after adding streams 1..hc-1 (`:308`), so an un-scaled `lo` does differ from the recorded bytes;
`recurrent_step`'s `ggml_sum_rows` calls (`delta-net-base.cpp:345, 366`) accumulate in `ggml_float`
(`ggml_vec_sum_f32`, `ggml-cpu/vec.h:1495-1501`) and `g = ggml_exp(ctx0, g)` precedes
`s = ggml_mul(ctx0, s, g)` (`:339-342`), as the header says; `decay_gate`'s three nodes are
`ggml_add(alpha, ssm_dt)`, `ggml_softplus(alpha_biased)`, `ggml_mul(alpha_softplus, ssm_a)` with the
reference's own comment `// -A_log.exp() * softplus` on the last (`qwen4exp.cpp:895-899`). Two more
comment facts were checked by value: `kq_scale` really is `1.0f / sqrtf(float(n_embd_head))`
(`qwen4exp.cpp:838`) — the plan's "the scale the graph uses" — and conv1d's `float sumf` loop carries
ggml's own note "not using ggml_vec_dot_f32, because its sum is in double precision", which is why
that op's doc says the sum is f32 from the start.

Mutation: one survivor, claimed equivalent with a measurement; the second pass reports none.

## Files changed

`git diff --numstat 9af7d5f766b648af9f487767feee69b1998bff31 -- src tests`:

```
55	115	src/ops/attention.zig
35	74	src/ops/conv1d.zig
46	95	src/ops/delta_net.zig
37	83	src/ops/delta_net_gates.zig
57	154	src/ops/hyper.zig
37	85	src/ops/l2_norm.zig
51	95	src/ops/norm_gated.zig
1	0	tests/equivalent_mutants.jsonl
```

* The seven `src/ops/` files: Appendices A–G as written, plus six comment-only repairs listed below.
  No test declaration was added, deleted, renamed or re-asserted — `tests: 538` in the base run and
  in this one, and `git diff` over `tests/` is the single appended line.
* `tests/equivalent_mutants.jsonl`: one appended line (`cat >>`, the file was not rewritten), the
  claim for the `delta_net_gates.zig:57` boundary mutant.

`git status --short tests/golden/` prints nothing after the fitness run, so `golden-regen` still
reproduces the committed `.bin` files and the README byte for byte.

## Deviations from the plan

1. **§3's two comment-line targets are unfilled placeholders, and §7.3's caps contradict §3.**
   `plan.md:37` reads `| src/ops/attention.zig | 17 citations -> 0; comment-only lines 121 -> SEEATTN |`
   and `plan.md:41` `… 166 -> SEEHYP`. Measured: attention 61, hyper 69. For the other five, §3's
   numbers are exactly what the fences produce — except `conv1d` (`plan.md:38` says `80 -> 38`, the
   fence produces 41). `plan.md:179` (§7.3) instead demands "at most 52, 38, 48, 36, 70, 38, 38 …
   total at most 320", which conflicts with §3 for three files (delta_net 55 vs 48, delta_net_gates
   40 vs 36, norm_gated 48 vs 38) and is unreachable from the fences: copying Appendices A–G
   verbatim gives 61, 41, 55, 40, 69, 38, 48 = 352. §8.1's own paste confirms the fences are 32
   comment lines longer than what §8 counted — it predicts `loc 28669` and `comment_ratio 0.363`, and
   this tree measures `loc 28701` (29084 − 383) with `comment_ratio 0.363`. I kept the fences rather
   than delete 32 comments to hit a number no fence of this plan produces; every comment I kept I
   verified true first. The task's own acceptance clause ("fall by at least half", `task.md`) is met:
   352 ≤ 367, 15 lines of slack.
2. **Six comment edits beyond the fences**, all of them the same family the task is about — a comment
   that cites a line number, or states something the reference does not:
   * `attention.zig` `// scale, then the mask: :5647, :5655` → `// the scale before the mask is added`.
   * `delta_net.zig` ten bare `:NNN` citations dropped; two of those lines now read
     `// the graph's sum_rows(mul(mul(s, exp(g)), k))` and `// sum_rows(mul(s, q)) over the block the
     update just wrote`, and three carry no comment at all.
   * `delta_net.zig` "One column at a time, because a column is the unit `d` prices: the decay,
     update the output of a column read and write only that column's cells." — a sentence with no
     verb — now "One column at a time: a column is the unit `d` prices, and its decay, update and
     output touch only that column's cells, so the recorded graph's two passes over it fit in one."
   * `conv1d.zig` header said the depthwise conv "that build_conv_state_at of
     `src/models/qwen4exp.cpp` wraps around ggml_ssm_conv". It does not: `build_conv_state_at`
     builds the window (`:913`) and `ggml_ssm_conv` is applied to its result in the layer graph
     (`:920`). Now "the depthwise conv ggml_ssm_conv runs over the window build_conv_state_at of
     `src/models/qwen4exp.cpp` lays out".
   * `delta_net_gates.zig` test comment claimed "19 takes the logarithm branch and 20 the guard".
     The guard is `x > softplus_linear_min`, so 20 takes the *logarithm* branch — the very behaviour
     the two asserts record. Now "The guard is strict, so 20 takes the logarithm branch; at 89 only
     the guard answers 89."
   * `l2_norm.zig`'s `epsilon_large` doc said the model's `1e-06` "lies far below the f32 ulp of any
     mean below"; the comparison is between `eps/width` and `mean`, so it now reads "An epsilon large
     enough that dividing it by the row length moves an answer below; the model's `1e-06` is far
     smaller."
   Comment-only line counts are unchanged by all six (`git show HEAD:<file> | grep -cE '^[[:space:]]*//'`
   equals the current count for all seven files), which is why the table above is also what the
   fences produce.
3. **`tests/equivalent_mutants.jsonl` changed, and §3 ("No other file may change: not `build.zig`,
   not `tests/`") and §9 put `tests/` out of scope.** The mutation contract in my prompt requires the
   claim to live in that file; the append was the only way to clear `no-surviving-mutants` without
   editing code, which §4.3 forbids. No test declaration moved: `tests` is 538 in both runs.
4. **§8 predicted the mutation row would be vacuous; it is not.** `plan.md:214`: "A comment-only diff
   plants no mutants: `mutants_planted` 0 of 0, so the row is marked vacuous". On this tree
   `fitness/mutate.sh` diffed the changed line ranges, found them inside function bodies, and planted
   53 mutants: 66 generated, 13 did not compile, 52 killed, 0 survived, 1 claimed equivalent. The
   row's pasted header is under Fitness.

## Fitness

```
run exit: 0
### Fitness: all gates pass
```

40 rows, all `pass`; the rows this task moves:

```
| size | loc | 28701 | track - | 29084 | no | pass |
| comment-ratio | comment_ratio | 0.363 | <= 0.38 | 0.372 | yes | pass |
| line-citations-never-grow | line_citations | 251 | no_increase - | 347 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| function-length | fn_lines_max | 66 | <= 70 | 66 | yes | pass |
| assertion-density | assert_density | 2.0923566878980893 | >= 2 | 2.0923566878980893 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 538 | no_decrease - | 538 | yes | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
```

The rest of the §6 list, run in order and pasted from this session:

* `timeout 300 zig build` → `zig build exit: 0`.
* `timeout 300 zig fmt --check src build.zig` → `zig fmt --check exit: 0` (and `zig fmt src build.zig`
  changed nothing: the fences' new lines are all ≤ 98 columns, `awk 'length > 100'` over `src/ops/*.zig`
  prints nothing).
* `timeout 880 zig build test` → `test exit: 0`; its log holds 11 `failed command:` lines, and
  `diff` of the sorted non-`failed command` lines against the base tree's run prints nothing —
  `SAME DIAGNOSTICS, 11 failing steps in both` (see Concerns).
* `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness3"` → `run exit: 0`, `### Fitness: all gates pass`.
* `MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh .
  "$TMPDIR/mutation2" 9af7d5f766b648af9f487767feee69b1998bff31` → `mutate exit: 0`:

```
### Mutation: 52 of 53 mutants killed (lines changed since `9af7d5f766b6`)

13 did not compile and count for nothing; 270 s.

No mutant survived.
```

  The first pass (before the claim) named one survivor,
  `src/ops/delta_net_gates.zig:57` boundary: `if (x > softplus_linear_min) return x;` →
  `if (x >= softplus_linear_min) return x;`. The two forms choose different branches at one input
  only, `x` exactly 20.0, and there both return the same f32 — measured this session in
  `$TMPDIR/sp/sp.zig`:

```
log 20 bits 41a00000
guard 20 bits 41a00000
equal true
```

  and the file's own test `the threshold at 20 and one below it both answer the value itself` already
  pins `0x41A0_0000` for that input. So it is claimed, not tested; the second pass reports
  `No mutant survived.` with that claim listed as
  `{"generated": 66, "planted": 53, "killed": 52, "survived": 0, "equivalent": 1, "invalid": 13,
  "survivors": []}`.

## Concerns

* **11 test steps fail at the task base and this diff neither fixes nor worsens them**: the golden
  ulp drift (`gdn_step case 0: 645 of 99072 elements differ, worst 8 ulps at 202`,
  `gdn_step case 1: 20918 of 99072 elements differ, worst 4096 ulps at 80049`, the hc-mix
  `golden output[585] … 12 of 640 differ`, `expected error.TooManyExperts, found void`,
  `slices differ … at index 0`) is identical in the base run and in this one, and `zig build test`
  exits 0 either way as AGENTS.md warns. The `tests` gate tracks declarations, so a red step is
  invisible to it. Nothing comment-only can change it, but the round cannot claim those steps green.
* **`assert_density` did not move** (2.0923566878980893 in both runs): deleting a comment deletes no
  assert, so the 2.0 floor keeps its base margin.
* **`line_length_max` is exactly at the gate's 100.** It was 100 at the base too, but a future edit
  to one of these files can cross it while the file's own comments are being rewritten.
* **The `softplus_linear_min` guard is unpinned by construction.** Because
  `@log(1.0 + @exp(20.0))` is bit-identical to `20.0` in f32, no input can tell `>` from `>=` there;
  if the constant is ever lowered, the mutant family at that line becomes killable and the claim in
  `tests/equivalent_mutants.jsonl` goes stale. A second claim for the same line already sits in that
  file from an earlier task, written against the base text (`// unary-ops.cpp:81`); it no longer
  matches the line, and my appended line does — `mutate.sh` counted 1 equivalent, not 2, which is how
  I know the old one is now unmatched rather than duplicated.
* **`softplus_linear_min`'s doc comment says the constant is "shared with the test that crosses it";
  the test crosses 88, not 20.** The sentence is true in that 20 is what the guard and the
  threshold test name, but it reads as if the crossing were at 20. Left as the fence wrote it.
* I verified the reference claims in both Strata copies because the checkout holds them twice
  (`third_party/strata-llama/src/models/…` and `third_party/llama.cpp/src/models/…`, identical line
  numbers for every file cited). If those trees ever diverge, `citations.sh` resolves either, but the
  function-name claims would need re-checking in both.
