VERDICT: APPROVE

## What was checked, with the command that shows it

Base `643ec50dbb146307b20c5b6f6ff12973ace98cd9`; the only file touched under the reviewed paths is
`tests/golden/dense_attn_test.zig` (`git diff --stat` → `1 file changed, 113 insertions(+), 222 deletions(-)`).

1. **No code moved.** A string-aware comment stripper (`//` inside a string literal is not a comment)
   gives byte-identical code for base and after: `STRICT_CODE_IDENTICAL`, 783 lines of code each. The
   acceptance `sed -E 's#[[:space:]]*//.*##' | grep .` diff is likewise empty.
2. **Citations.** After blanking string literals,
   `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'` → `0` (base `7`). The raw unblanked grep prints 2
   lines, both needle literals: `:900` `"ggml_sigmoid(gate)` at src/models/qwen4exp.cpp:849"` and
   `:915` `"third_party/strata-llama/src/llama-context.cpp:3732-3738"`. No comment line matches the
   raw pattern.
3. **Needles.** The 23 table literals were compared in order against the base: identical, same order.
   `grep -c '^        "'` → 23 both.
4. **Counts the task is judged on.** Comment-only lines `211 → 102` (a 109-line fall, 51.7%, at least
   half); file `1033 → 924`; `test "` declarations 15/15; `^fn ` 16/16; `zig fmt --check` exit 0;
   `awk 'length > 100'` prints nothing (base also 0). Trailing comments 237 → 136; numeric glosses
   (`// 4`, `// 6 144`) 12 → 0; the most-duplicated comment now appears 3 times where the base had a
   4-fold and 3-fold narration pair.
5. **The cited names exist.** `5584:static void ggml_compute_forward_soft_max_f32(` in
   `third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp` and
   `775:ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(` in
   `third_party/strata-llama/src/models/qwen4exp.cpp`. Both `Ported from` doc citations resolve, and
   the steps `rederive_head`'s doc lists are that function's: `const float slope = ... : 1.0f`,
   `ggml_vec_scale_f32(ne00, wp, scale)`, `wp[i] += slope*mp_f32[i]`, `ggml_float sum = ...`,
   `sum = 1.0/sum; ggml_vec_scale_f32(ne00, dp, sum)`. The header's "one thread at the SSE2 baseline"
   is what `tests/golden/gen/run.sh` pins (`__SSE2__` and no wider macro) and what the README records.
   `kq_scale` = `1.0f / sqrtf(n_embd_head)` at `qwen4exp.cpp:838` → `0.0625`.
6. **The tests are not vacuous.** In a copy of `src tests build.zig build.zig.zon` under `$TMPDIR`
   with fresh `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`: `zig build test` →
   `29/29 steps succeeded; 683/683 tests passed`, exit 0, and the log carries this file's prints
   (`dense attention case 0: 5910 of 6144 values exact, worst 3 ulps at element 240`, and the
   `dense attention op case ...` lines), so the swept file is compiled and its tests run. Control
   plant in that copy — `case_exact_values` `5_910` → `5_911` — fails 3 tests
   (`the whole case is recomputed...`, `the area's attention answers each case...`,
   `the op reads the rows a case declares...`), exit 1.
7. **Every comment block resolves** in the shipped file: the block-ending-period `awk` prints nothing
   (base: 1 dangling block at its line 319, which the sweep also fixed).

## Deviations, audited against plan.md

- **Deviation 1 is real.** `plan.md:147-148` does read `6. *Every comment block resolves.* ... Measured
  clean.`; extracted Appendix A from the plan (924 lines) and ran the block check over the fence: it
  flags exactly the six lines in the implementer's table (28, 100, 360, 428, 449, 494). The plan's own
  invariant at `plan.md:90` (`Every comment block ends its last line with a period`) is what they
  break, so the fix serves the plan. `diff fence file` shows 6 changed comment lines and nothing else —
  no code, no line-count change (924 both).
- **Deviation 2 is real.** `plan.md` §7 item 3 says the raw grep "prints exactly the three needle lines
  of §2", and names as its third item "the four `:2660`-style bare-`:N` needles" — which hold no path
  and cannot match `\.(c|cc|cpp|h|hpp|zig|py):[0-9]+`. My raw grep printed 2 lines (pasted above). The
  plan's "three" is its own error; the needles are byte-identical to the base, which is the guard that
  matters.
- Nothing outside `tests/golden/dense_attn_test.zig` changed, so §9's exclusions hold, including the
  `src/cli/inspect.zig:134` `dual_hidden_size` symbol the fitness table still lists as bad.

## Mutation

The gate was vacuous and I do not count it as evidence: `fitness.md` reads
`Mutation: not applicable (no src/ or tests/ line changed since 643ec50dbb14 is mutable...)`,
`mutants_planted 0`, `mutation_score -`, `no-surviving-mutants` → `vacuous: no mutant planted`. That
is correct for a diff whose every changed line is a comment — the tool plants nothing in comments — and
no mutant was claimed in `tests/equivalent_mutants.jsonl`, so there was no claim to judge. The load of
this round therefore rests on items 1-7 above, in particular the strict code-identity diff (no edit
inside a statement) and the control plant at item 6 (the swept file is analyzed and its assertions
fail on a wrong measurement).

## Nits (non-blocking)

- `tests/golden/dense_attn_test.zig:742` — `var kept: [kv_values]f32 = undefined; // one KV head's
  worth, to exchange the two with` is false by a factor of two: `kv_values == 3_584` is *both* KV heads
  (`kv_head_count * rows * head_elements`, and the comptime block asserts `kv_values == 3_584`), which
  is exactly what the next line pins with `expectEqual(kv_values, held)` and what `@memcpy(&kept, &k)`
  copies. Base text, but the task orders false comments corrected, not kept: delete the trailing
  comment, or write `// a copy of both KV heads, to exchange the two with`.
- `tests/golden/dense_attn_test.zig:78` — `/// Each case's own worst difference, and the output element
  where it was measured. Units: ulps.` documents two constants (`case_worst_ulp` at :79 and the
  undocumented `case_worst_index` at :80) but now names only ulps, so the element counts read as ulps.
  The base said `Units: ulps and elements`; restore that ending — no new line, same sentence.
- `tests/golden/dense_attn_test.zig:70` and `:75` — `Units: ulps; the head test keeps the two equal`
  and `Units: ulps; the gate test keeps the two equal` lost their referent when the sweep deleted the
  one-line docs over `mirrored_worst_index` (:71) and `shifted_gate_worst_index` (:76): read alone,
  "keeps the two equal" says `2_179_754_183 == 4_416`. Reword in place to name both, e.g. `keeps this
  and the constant below equal to what the head test measures`, without adding a line.
- `tests/golden/dense_attn_test.zig:437` — `// Every recorded operand is finite, and so is everything
  the op wrote.` overstates the loop below it: it walks `k_at` and `v_at` only, and nothing in this
  file checks `Q` or the gate section for finiteness. Base text, and the task owns false quantifiers:
  drop `Every recorded operand` to `The `K` and `V` the case records are finite, and so is everything
  the op wrote.`

## Notes

- The `Ported from ggml-cpu/ops.cpp, ggml_compute_forward_soft_max_f32:` doc at :218-221 lists "the dot
  scaled by `kq_scale`" among that function's steps. The scale genuinely is there
  (`ggml_vec_scale_f32(ne00, wp, scale)`); the dot is not — it is the generator's `ggml_mul_mat(k, q)`,
  which this helper recomputes itself. The plan dictates the wording (§4's table defends it with that
  same `ggml_vec_scale_f32` grep), and a reader who checks the citation finds the scale, so I left it
  unfiled rather than queue a wording cycle the plan forbids.
- Most numeric claims in this file are compile-checked, not just prose: the `comptime` block asserts
  `attn_bin.len == 307_380`, `case_bytes == 102_460`, `q_at/gate_at/k_at/v_at == 0/6144/12288/15872`,
  `ratio == 12`, `99_585 == op_element_count_max + 1`, `513 == op_aux_count_max + 1`,
  `99_073 == op_output_count_max + 1` (measured: 99_584, 512, 99_072 in `tests/golden/sample.zig`), and
  the three "outside the bound" pins. `readme_worst_ulp = 3984` is pinned to the generated document by
  the README test (`ops/README.md:438`: "reference measures against ggml over the three cases is
  `3984`").
- `zig build test` prints `failed command: …/test --cache-dir=…` for each test step and still exits 0
  with `29/29 steps succeeded; 683/683 tests passed`. Read the summary line and the exit code, not the
  `failed command` noise.
