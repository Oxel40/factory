# T-081 round 1 — implementer

## Summary

All four files of the plan's §3 are in place, taken from Appendices A–D as bytes (`sed -n` of the
plan's fenced blocks into files, then `cp`; nothing retyped), with the two false comment claims of
§Deviations fixed. `zig build`, `zig build test` (exit 0, 0 `^error:` lines), `zig fmt --check`,
`fitness/run.sh` (`### Fitness: all gates pass`, exit 0) and the mutation pass
(`30 of 30 mutants killed … No mutant survived.`, exit 0) all pass. Nine new `test` declarations
are present: five in `src/ops/conv1d.zig` (§7 items 1–5) and four in
`tests/golden/conv1d_test.zig` (items 6–9); that file now holds 22 of them.

Step checks the plan names, run in this tree:

```
$ wc -l src/ops/conv1d.zig src/ops.zig build.zig tests/golden/conv1d_test.zig
  209 src/ops/conv1d.zig
   46 src/ops.zig
  216 build.zig
  681 tests/golden/conv1d_test.zig
$ grep -c 'ops/conv1d.zig' src/ops.zig
2
$ grep -c '^test ' tests/golden/conv1d_test.zig
22
$ grep -n 'conv1d_tests.root_module.addImport' build.zig
213:    conv1d_tests.root_module.addImport("ops", ops_module);
214:    conv1d_tests.root_module.addImport("quant", ops_module);
$ zig fmt --check src tests build.zig; echo $?
0
$ zig build test > log 2>&1; echo $?
0
$ grep -c '^error:' log
0
```

`git diff --numstat` (pasted, not typed; `src/ops/conv1d.zig` is new so it is untracked and absent
from the numstat — 209 lines by `wc -l` above):

```
7	1	build.zig
3	0	src/ops.zig
150	1	tests/golden/conv1d_test.zig
```

Every citation and number the plan dictated into the new prose was re-derived here, not accepted:

- `ggml/src/ggml-cpu/ops.cpp` (`/home/erik/Documents/gits/Strata/third_party/llama.cpp`) lines
  9741–9750 hold the loop, and the lines the header cites are the lines that hold the text it
  quotes: 9743 the `ggml_vec_dot_f32` NOTE, 9744 `float sumf = 0.0f;`, 9748
  `sumf += s[i0 + i1*ncs] * c[i0 + i1*nc];`, 9750 `x[i1] = sumf;`. The enclosing function is
  `ggml_compute_forward_ssm_conv_f32`, declared at :9703.
  ```
  9741:            for (int i1 = 0; i1 < ir; ++i1) {
  9742:                // rowwise dot product
  9743:                // NOTE: not using ggml_vec_dot_f32, because its sum is in double precision
  9744:                float sumf = 0.0f;
  9745:
  9746:                // d_conv
  9747:                for (int i0 = 0; i0 < nc; ++i0) {
  9748:                    sumf += s[i0 + i1*ncs] * c[i0 + i1*nc];
  ```
- `qwen4exp.cpp` :33 is `ml.get_key(LLM_KV_SSM_CONV_KERNEL, hparams.ssm_d_conv);`, :920 the
  `ggml_ssm_conv` call and :923 the `ggml_silu` of it (three lines later), :1131–1183
  `build_conv_state_at`, and the tail copy spans :1167 (`s_idx`) through :1179
  (`ggml_cpy(ctx0, ggml_cont(ctx0, tail), dst)`), with `ggml_view_3d` at :1169.
- `tests/golden/ops/README.md` records `conv_kernel: \`4\`, \`qwen4exp.ssm.conv_kernel\`` and ne
  `{\`4\`, \`10240\`, 1, 1}` for `blk.0.ssm_conv1d.weight`, so `taps_model` = 4 and the tap count
  being ne[0] are the README's facts too.
- Test arithmetic re-derived: 49/26 then 64/41 (§7 item 1), 124 = 1+…+15+4 and 12 = 4×3 (item 4),
  10 = 1+2+3+4 (item 5), and the f32 chain of item 3 step by step (1e8+10 → 100000008, +10 →
  100000016, +10 → 100000024 = `0x4CBE_BC23`; the f64 path narrows 100000030 to 100000032 =
  `0x4CBE_BC24`, exactly one ulp of 1e8 = 8 away).
- The `unwritten` doc claim ("every window, kernel and output value of both cases is a small finite
  number") was measured over the 1 024 f32 section values of `conv1d.bin`: 0 of them non-finite or
  ≥ 1e30, largest |value| 0.9991610050201416, and 0 of the 256 output words carries the
  `0xFFFF_FFFF` pattern — so the prefill of item 6 counts as a difference.

## Files changed

- `src/ops/conv1d.zig` — new, 209 lines. `pub const kernel_taps_max: u32 = 16`,
  `pub fn conv1d(out, state, token, kernel, taps) !void` (guard, three length `assert`s, the f32
  tap-order dot, the in-place state roll), the `// Tests` divider and the 5 tests of §7 items 1–5.
  Appendix A verbatim except Deviation 1.
- `src/ops.zig` — `+3 −0`: `const conv1d_module = @import("ops/conv1d.zig");`,
  `pub const conv1d = conv1d_module.conv1d;`, and `_ = @import("ops/conv1d.zig");` in the area
  `test` block.
- `tests/golden/conv1d_test.zig` — `+150 −1`: header sentence, `compare.zig`/`ops` imports,
  `state_values`, two `comptime` asserts, `split`/`recorded`/`unwritten`, and the 4 tests of §7
  items 6–9 at lines 373–487. Appendix B verbatim except Deviation 2; the 18 existing tests keep
  every assertion they had.
- `build.zig` — `+7 −1`: the five comment lines above `const conv1d_tests = b.addTest(.{`, and
  its `addImport("quant", quant_module)` replaced by the two `ops_module` lines (213–214).

Nothing else in `src/`, `tests/`, `bench/`, `build.zig` or `build.zig.zon` changed;
`tests/golden/ops/conv1d.bin`, `ops/README.md` and `gen/ops.c` are byte-identical
(`git status --short` lists exactly the four paths above).

## Deviations from the plan

Two plan-dictated comments state something the code does not do; both are comments, no assertion or
literal was touched, and `diff` against the appendix copies prints exactly these two lines:

1. `src/ops/conv1d.zig` (Appendix A line 16). The plan dictates

   ```
   //! `x[i1] = sumf` at :9750. The line above that loop says why the kernel does not use
   ```

   The comment that names `ggml_vec_dot_f32` sits at ops.cpp:9743 (pasted in §Summary). That line
   is *below* the outer loop `for (int i1 = 0; i1 < ir; ++i1) {` at :9741 and two lines above the
   inner `for (int i0 = 0; i0 < nc; ++i0) {` at :9747, so "the line above that loop" describes no
   loop it is above. Written instead as "The comment above that sum says why the kernel does not
   use", which is the true relation: it is the line above `float sumf = 0.0f;` at :9744.
2. `tests/golden/conv1d_test.zig` (Appendix B line 9). The plan dictates

   ```
   //! here too, and the last four tests hand the same two cases to `src/ops/conv1d.zig` and
   ```

   The four op tests are not the file's last four — they are the 9th to 12th of its 22
   `test ` declarations, with ten record- and refusal-tests after them:

   ```
   373:test "the op writes every output the two cases record, bit for bit" {
   394:test "the state the op leaves is every channel's window without its oldest column" {
   438:test "a state read one column late answers nothing the record holds" {
   463:test "a kernel row read in the other tap order answers nothing the record holds" {
   489:test "a case header shorter than its 16 bytes is refused" {
   ```

   Written instead as "and four of its tests hand the same two cases to `src/ops/conv1d.zig`".

Everything else in Appendices A–D went in unchanged; the plan's own §3 `+/-` column matches the
pasted `git diff --numstat`, so nothing else needed correcting.

## Fitness

Gates: all pass (`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`, exit 0, run after the
last edit):

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.018867924528302 | >= 2 | 2.0095238095238095 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 366 | no_decrease - | 357 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 842 | track - | 842 | no | pass |
| size | loc | 19313 | track - | 18951 | no | pass |
```

Every one of those values equals the plan's §8 prediction (the mutation rows read `-` here because
this run had no `FITNESS_MUTATION_BASE`; the pass below is what ran them).

Mutation pass, run twice — first on the appendix bytes, then again after the two comment fixes, so
the numbers below are from the tree as it stands:

```
$ date -u; MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation2" b4739ebe2b69214f9983014b610610528d0011d3; echo $?
Tue Nov 24 19:00:13 UTC 2026
### Mutation: 30 of 30 mutants killed (lines changed since `b4739ebe2b69`)

3 did not compile and count for nothing; 105 s.

No mutant survived.
exit 0
```

`mutation2.json`: `mutants_generated 33, mutants_planted 30, mutants_killed 30, mutants_survived 0,
mutants_equivalent 0, mutants_invalid 3, mutation_score 1, zig_files_changed 3`. No survivors, so
`tests/equivalent_mutants.jsonl` gained no line, as §9 says. The earlier pass over the same diff
before the comment fixes printed the same counts in 77 s.

## Concerns

- The cited `src/models/qwen4exp.cpp` is not a path in this tree: that file exists in the reference
  implementation (`…/Strata/third_party/llama.cpp/src/models/qwen4exp.cpp`, which is what I grepped
  for every line number above). The tree already cites it that way — `src/ops/rope.zig:19`
  (`src/models/qwen4exp.cpp:31`), `src/ops/router.zig:3` (`…:1001`) and the generated
  `tests/golden/ops/README.md` — so the new file matches the house style rather than spelling the
  reference path out.
- `kernel_taps_max` is `pub` for a caller that does not exist yet (no model/CLI wiring, §9); today
  its only reader is the guard in `conv1d`, so nothing about it is unanchored, and the pass planted
  mutants on it (test 4's literal `16`/`17` pair is what kills them).
- `unwritten` and `taps_model` sit at container scope after the `// Tests` divider of the op file.
  They are test-only, and `referenced-files`/`registered-files` stay 0, but they are lines the
  mutation tool can plant on — the 30 planted include them, all killed.
- `tests/golden/conv1d_test.zig` still prints the pre-existing `expected 1, found 2` / `failed
  command: … --listen=-` pair at exit 0 (from `tests/golden/sample.zig`); the plan says not to
  "fix" it, and `grep -c '^error:'` over the build log prints 0.
- Test 5 is the only input in the suite with `channels == 0`; every other conv input in the tree
  has 1 or 128 channels, so a future change to the entry guard should keep that case.
