VERDICT: REVISE

1. `tests/golden/router_test.zig:499-513` — the README test drops the four value-bearing needles
   plan §7.9 (line 288-294 of `plan.md`) dictates: `512` for `qwen4exp.expert_count`, `10` for
   `qwen4exp.expert_used_count`, `expert_weights_scale is held by no metadata key`, and
   `expert_group_count` read as `0`. Measured, not argued: in a scratch copy I edited
   `tests/golden/ops/README.md` to (a) `expert_count: \`qwen4exp.expert_count\`` (the `512` gone),
   (b) delete the whole `scale:` line (`README.md:155`) and (c) delete the whole
   `expert_group_count:` line (`README.md:156`) — all 9 test binaries still passed (router module
   25/25). The README is the only record of the parameters the task's second acceptance item asks
   for, it is generator output (`ops.c`'s `print_router_readme`, :1008, prints it, including the
   conditional sentence at :1040), and nothing pins those three records. Add to the needle list the four strings as
   they appear in the generated file: `` "`512`, `qwen4exp.expert_count`" ``,
   `` "`10`, `qwen4exp.expert_used_count`" ``, `"expert_weights_scale is held by no metadata key"`
   and `` "`expert_group_count`: `0`" ``.
2. Same file, same test — Deviation 1 (`round-2/implementer.md`) says "§7 … the cases are all
   present under round 1's names", mapping §7.9, §7.12 and §7.13 to single halves. That is not
   accurate: item 1 above is a dropped half of §7.9, §7.12's header holding `0x01000000`
   (the id read the other way) is gone, and §7.13's `aux_count = 0` and `output_count = 0`
   headers are gone. Fix the record: state what was dropped and why it is safe — `mrope_test.zig`
   already pins the shared reader (`:386-399` zeroing each of the three count fields answers
   `EmptyOpCase`; `:401-419` each named maximum plus one) — and keep the halves that are not
   duplicated elsewhere.
3. `tests/golden/router_test.zig:25-26` — `id_bytes` is named and documented as "An `i32` of the
   position section", but it prices the two f32 sections too: `logit_at` (:109), `weight_at`
   (:121), `recorded_weight_sum` (:149), the `comptime` byte map (:171), :206, :352 and :416. Its
   comment's second claim, "`sample.zig` keeps its own copy private", is false for the f32 size:
   `sample.zig:26` exports `pub const f32_bytes_per_element: u64 = 4`, and only
   `i32_bytes_per_value` (`sample.zig:291`) is private. Use `sample.f32_bytes_per_element` at the
   f32 sites and leave `id_bytes` to the i32 section (TigerStyle checklist 5: names and units),
   and drop the false half of the comment.
4. `tests/golden/router_test.zig:300` — the comment "Two experts a quarter of a step apart in the
   tail are not equal: 274 and 276 of this ladder" is false for the ladder the same test pins:
   experts 274 and 276 are two **tail** indices apart, i.e. `2 × ladder_tail_step` = 0.02 apart
   (`ladder_tail_step = 0.01`, :38); a quarter of `ladder_step` would be 0.0625, and neither is
   what the pair holds. State the gap the bytes hold (0.02, two tail steps) or delete the pair —
   the loop at :295-298 already pins every tail value to `ladder_low - back * ladder_tail_step`.

## Nits (non-blocking)

- None

## Notes

- Gate evidence, this session, all in a scratch copy of `src tests build.zig build.zig.zon` under
  `$TMPDIR` (the read-only worktree's `zig build test` prints `run test cached` and runs nothing):
  the router module runs 25 tests (18 of `router_test.zig` + 7 of `sample.zig`), exit 0, and all
  9 test binaries of `zig build test` pass.
- Mutation gate was not vacuous: `fitness.json` records 47 generated, 31 planted, 31 killed, 0
  survived, 0 equivalent claims, 16 that did not compile — "16 did not compile and count for
  nothing", not "none compiled". `tests/equivalent_mutants.jsonl` is untouched by this diff, so
  there was no claim to judge.
- Hand plants the operators cannot reach, each its own build, tree restored after every one.
  Golden bytes: one exponent bit of case 0's first weight (`0x3E2819DA` → `0x3D2819DA`) fails 4
  router tests; case 0's tenth id `417` → `7` fails 5, including the abort of
  `the kept experts are the ten highest logits of their own case` (so the top-10 selection is
  pinned by a live assert, not only by the id table); one low bit of the crafted case's expert-10
  logit (the tie broken) fails 4. Shared reader `tests/golden/sample.zig`, whose guard lines this
  task does not change and so cannot mutate: `consumed > bytes.len` → `>=` fails 8 router tests;
  `walked == op_case_count_max` → `>` fails the router and mrope binaries; `output_count >=
  op_output_count_max` fails the mrope binary (which is what makes Deviation 2 — the at-bound
  header using `output_count = 10` instead of 24 576 — harmless).
- Acceptance item 1 measured here, not taken on the report: `tests/golden/gen/run.sh` run in the
  scratch copy (its own `ops.c`) exits 0 in 22 s with no compiler or generator output, and
  `cmp` finds every one of the 25 files under `tests/golden/` — all `ops/*.bin` including
  `router.bin`, all `quant/*.bin` and grids, and both READMEs — byte-identical to the committed
  tree. Note that plan §8's "the golden-reproduction row" and "`golden_reproduction`" name no gate:
  `fitness/manifest.json` has 31 functions and none of them reproduces a golden, so this round's
  green board says nothing about that item and only the run above does.
- Acceptance item 2 checked against the reference checkout, line by line, not by trust:
  `llama-graph.cpp` 2043 `ggml_soft_max`, 2083 the `n_expert_groups > 1` group path, 2104 its
  closing brace, 2109 `ggml_argsort_top_k`, 2123 `ggml_get_rows`, 2137 `ggml_sum_rows`, 2141
  `ggml_clamp(…, 6.103515625e-5, INFINITY)`, 2144 `ggml_div`, 2149-2151 the `w_scale` scale;
  1471-1472 the graph's `n_expert`/`n_expert_used`; `qwen4exp.cpp:992-1005` the call, `:998` the
  two counts, `:999` `norm_w` true, `:1000` `hparams.expert_weights_scale`, `:1001` the softmax
  gating; `llama-model.cpp:1263` expert count, `:1266` group count and no read of
  `LLM_KV_EXPERT_WEIGHTS_SCALE` anywhere in that file; `glm4-moe.cpp:11` and
  `llama-hparams.h:124` as the README says. The generator derives the scale sentence from key
  presence (`ops.c:814`, printed at `:1040`), as the plan requires, and `run.sh:70-72` passes
  `-UNDEBUG`, so `check_router_case`'s assertions are live.
- Scope: the diff is the 8 files plan §3 lists; nothing under `src/`, no first-framing change, and
  the five framing limits are untouched as §9 requires. `## Deviations from the plan` items 2, 3
  and 4 all check out against `plan.md` (grep of §7.14, §7.17 and the four citation fixes, quoted
  above); item 1 is the one that overstates, and it is REVISE item 2.
- One report claim is backwards and worth correcting in the journal (no code change, so not a
  nit): `round-2/implementer.md`'s Concerns says that a regeneration flipping the tie would still
  pass `the crafted case's tie: …`. `router_test.zig:315` asserts `ids[9] == tied_first`, so that
  test fails on a flip; it is the *weights* that are the same bytes either way, which is what
  `keeping the other tied expert of the crafted case would give the same last weight` (:349)
  measures.
