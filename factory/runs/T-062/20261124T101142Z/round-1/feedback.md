VERDICT: APPROVE

## Plan conformance

Every step of §4 (§4.1–§4.7) and every appendix shipped. I diffed each changed file's `+`/`-` lines
against its appendix (`Appendix J` vs `src/gguf/fuzz.zig`, and A–I, K for the rest): all byte-identical
except two places, both accounted for by the report's Deviations —

- `tests/golden/swiglu_test.zig`: the new tie-breaking test (18 added lines beyond Appendix B) plus a
  reworded comment. Necessary: plan §7.2's claim that the `worst_index == 585` pin kills
  `if (apart > report.worst_ulp)` → `>=` is false (I reproduced it — with `>=` the report still answers
  585, because this case has exactly one element at 3 ulps). The added test is what makes the nit's
  `>`/`>=` requirement real.
- `tests/golden/ops_test.zig`: one needle's trailing comment wording.

Nothing else was added; no new file, no `build.zig` change, no hand-edit of the generated README
(`tests/golden/gen/run.sh` in a copy reproduced the committed `tests/golden/ops/README.md` byte for
byte, and `md5sum -c` over all 19 golden `.bin` files came out `OK`, so no golden byte moved).
Deviation 4 is correct and greppable: `plan.md:141-142` does say line 824 is `n_rot, n_head, n_min,
…`, and in the pinned Strata tree (`c775728…`) `third_party/strata-llama/src/models/qwen4exp.cpp:824`
is the line passing `n_rot`.

## Correctness and plants (all run this session, in a copy of `src tests build.zig build.zig.zon`)

Baseline in the copy: `zig build test` exit 0. Ten hand plants, ten killed:

1. `>` → `>=` in `worst_ulp_difference` → the new tie test fails (`expected 0, found 1`).
2. `rms_norm_epsilon = 1.0e-4` → only the new epsilon test fails; the bit-for-bit output test passes,
   so the pin really is the only check on the parameter.
3. README record `Epsilon: `9.99999997e-07`` → `1.0001e-06` (fresh `.zig-cache` *and* fresh
   `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`, because the README is `@embedFile`d) → the epsilon test
   fails, so the pin reads the record, not the constant. Control: spelling the same f32 as `1e-06`
   correctly stays green — the assert is on bits.
4. `walked == op_case_count_max - 1` in `tests/golden/sample.zig` → 4 test failures including the new
   three-case mrope input; the accepted side is pinned.
5. README `the third the 128 values ggml wrote` → `512` (fresh caches) → conv1d needle test fails.
6. `compare_u64` neutered to `expectEqual(expected, expected)` → the helper pin raises as planned.
7. `compare_bytes` neutered the same way → killed (the second half of the T-061 nit).
8. `compare_data`'s byte-loop body emptied (the T-061 nit's own plant) → fuzz fails with
   `data bytes: never compared`.
9. `corpus_alignment_word = 16` → compile error from the `comptime` block's `& 1 == 1`.
10. corpus entry lengths `7 + index` → `40 + index` → compile error from the read-back `<=
    string_bytes_max`, so that assert walks the real buffer.

Claims I re-measured rather than trusted: the row's `epsilon / mean` is `2.97e-12` with the normalized
vector reaching 999.06 (`## Model metadata and inputs` record vs `rms_norm.bin`), so
`tests/golden/rms_norm_test.zig:49-50`'s "around 3e-12 against values around a thousand" is true; the
matvec comment's guard order is true (`row_elements == 0` returns at `src/ops/matvec.zig:46`, the length
comparison is at `:53`, and `short_x` is the 7-element `x` of the zero-row case at `:320`); the README's
`vec.h` ranges for the three `ggml_v_expf` overloads (1172/1190, 1215-1262, 1278-1306, `MADD128`
1267-1271) and "the same eight hex coefficients in the same order" hold against the pinned checkout.
No surviving mutant, and `tests/equivalent_mutants.jsonl` adds no claim this round, so there was nothing
to judge as equivalent.

## Nits (non-blocking)

- `tests/golden/rms_norm_test.zig:50` — the comment says "four variants of it measured in the plan",
  but the plan records exactly one plant (`1.0e-4`, `plan.md:98`), so the provenance is false and points
  at a document no reader has. State the boundary the fixture itself gives instead: that row's mean of
  squares is 336 225, whose f32 ulp is 0.03125, so any `epsilon` below ~0.0156 cannot change
  `mean + epsilon` at all — which is why a 100× change leaves the output bits identical.

## Notes

- The `no-surviving-mutants` gate was **vacuous** this round: `fitness.md:40` reads "None of the 1
  mutants compiled, so no test was checked", i.e. `mutants_planted 0`, `0 of 0 killed`. All mutation
  evidence above is mine, not the tool's. The diff is comment/needle-heavy, which is why the analyzer's
  single candidate was rejected by the build.
- Plan §7.2 (and the T-057 nit it implements) asserts a kill that does not exist: the `585` pin cannot
  separate `>` from `>=` because only one element of the single SwiGLU case is 3 ulps out, so the scan
  order is invisible there. The plan authorises no test of `worst_ulp_difference` itself; the
  implementer's extra test is the right call and is not scope creep.
- Of the report's five `## Deviations from the plan`, only 1 and 4 are deviations from `plan.md` (both
  verified). Deviation 2 ("plan §4.7/Appendix J dictate `error.TestExpectedEqualSlices`") is a fiction
  against the plan — `plan.md:33, 205, 729` already dictate `error.TestExpectedEqual` and record the
  measurement; the *task* text holds the wrong name. Deviation 3 likewise: `plan.md:153` cites no
  `sample.zig` line number; the `:390` in the report is the task's. No out-of-scope change slipped in
  through either, so I record it as a report error, not a REVISE item. The report's per-file `+/-`
  column is also off in three rows (numstat: `fuzz.zig` 46/9 — matching Appendix J — `run.sh` 11/6,
  `conv1d_test.zig` 18/4).
- `recorded_epsilon`'s heading assert (`tests/golden/rms_norm_test.zig:41`) detects the `Epsilon:` line
  moving *above* `## Model metadata and inputs`, not into a later section (`## Matvec accuracy` at
  README:104 would still satisfy it). The shipped comments state this as a fact about the README rather
  than as a guarantee, so nothing in the tree is false; the plan's §4.1 prose overstates it. Noted for
  the retro, not queued.
- `fuzz_edges` fell 848 → 843 (track only) because the corpus entry now declares an alignment entry and
  so takes a different path through the writer. The no-alignment arm stays pinned by the sweep
  (`expect_shape`'s empty shape and `sweep_shapes`'s alignment range), so no arm became unpinned.
