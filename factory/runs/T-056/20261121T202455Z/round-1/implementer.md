# T-056 round 1 — implementer

## Summary

The plan is implemented as written: the `ops` area is placed (`src/ops.zig`,
`src/ops/rms_norm.zig`), `src/main.zig` names the new root, `build.zig` hands an `ops_module` to
`ops_tests`, and `tests/golden/ops_test.zig` runs the RMSNorm case of `tests/golden/ops/rms_norm.bin`
through `rms_norm` and compares every value bit for bit. The op is a direct port of
`ggml_compute_forward_rms_norm_f32` (f64 `ggml_float` accumulator, f32 squares, mean rounded once,
`1/sqrtf(mean + eps)`, `(x*scale)*weight`) and matches the golden with no tolerance.

`Appendix A` and `Appendix B` were pasted from the plan and diffed against the plan text: the only
differences are the two ggml line numbers corrected below. `Appendix C`'s three hunks applied
cleanly, and the resulting `git diff` reproduces the plan's own blob hashes, which is the check that
the content is byte-identical:

```
diff --git a/build.zig b/build.zig
index 702d16e..4e9a4c5 100644
diff --git a/src/main.zig b/src/main.zig
index 310bfa2..5337d61 100644
diff --git a/tests/golden/ops_test.zig b/tests/golden/ops_test.zig
index 0ca00e1..5cf7374 100644
```

§6's Checks, run in the worktree:

| Check | Plan says | Measured |
| --- | --- | --- |
| `wc -l < src/ops/rms_norm.zig` | 84 | `84` (5193 bytes, the plan's count) |
| `grep -c "^test \|^pub fn \|^const \|^//! \|^/// " src/ops/rms_norm.zig` | 31 | `31` |
| `wc -l < src/ops.zig` | 20 | `20` |
| `grep -n "pub const rms_norm" src/ops.zig` | `16:...` | `16:pub const rms_norm = rms_norm_module.rms_norm;` |
| `grep -n "ops_module" build.zig` | 82 and 97 | `82:` and `97:` |
| `wc -l < tests/golden/ops_test.zig` | 686 | `686` |
| `git diff --numstat` | 12/0, 1/0, 88/1 | `12 0 build.zig`, `1 0 src/main.zig`, `88 1 tests/golden/ops_test.zig` |
| `zig build test 2>&1 \| grep -c "output\["` | 0 | `0` (and `test_exit=0`; the `failed command: … --listen=-` line is the pre-existing stderr of the CLI usage tests) |

The claim in the op's doc comment that swapping the two multiplies moves 919 values, and the numbers
in the three unit-test comments, were measured with a probe under `$TMPDIR` (nothing written in the
worktree) that called the real `src/ops.zig` against `tests/golden/ops/rms_norm.bin`:

```
epsilon bits 358637bd
op vs golden: 0 of 2560
f32 accumulator: 2560 differ
epsilon dropped: 0 differ
swapped multiply: 919 differ
epsilon 3727c5ac: 0 differ
epsilon 3627c5ac: 0 differ
epsilon 38d1b717: 0 differ
epsilon 358637be: 0 differ
zero row: scale 999.99994 bits 4479ffff, out bits 00000000
one element: scale 0.49999994 bits 3efffffe, out 2.9999995 bits 403ffffe, weight 1.0 out bits 3f7ffffe, eps bits 358637bd
row of 1000.0: 0 of 2560 differ from 1.0; bits 3f800000
```

so `0 of 2560` bit-for-bit for the golden, and the f32-accumulator porting mistake moves all 2 560 of
both the golden row and test 3's row (there: sum `2.559905e9` bits `4f18950d`, mean `999963.0`,
output bits `3f80009c` — the comment's `2 559 905 000`, `999 962.9` and `0x3f80_009c`).

## Files changed

| File | Change |
| --- | --- |
| `src/ops.zig` | new, 20 lines: area root, re-exports `rms_norm`, `test { _ = @import("ops/rms_norm.zig"); }` |
| `src/ops/rms_norm.zig` | new, 84 lines (5193 bytes): the op plus its three unit tests |
| `src/main.zig` | +1: `_ = @import("ops.zig");` between `model.zig` and `quant.zig` |
| `build.zig` | +12: `ops_module` (line 82) and `ops_tests.root_module.addImport("ops", ops_module);` (line 97) |
| `tests/golden/ops_test.zig` | +88 −1: the doc-comment sentence, `const rms_norm = @import("ops").rms_norm;`, the `rms_norm_epsilon` and `unwritten` constants, the two `/// Test helper:` readers, and the golden comparison test (file now 686 lines) |

Nothing else in the tree moved: no golden file, no `tests/golden/gen/`, no `fitness/`, no
`tests/equivalent_mutants.jsonl` (no survivor was claimed).

## Deviations from the plan

Two false line numbers in Appendix B's porting note, corrected to what `grep -n` prints in the ggml
the goldens were built from (`/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src`):

```
$ grep -n "sum += (ggml_float)(x\[i00\] \* x\[i00\]);\|const float mean\|const float scale = 1.0f/sqrtf(mean + eps)\|y\[i00\] = x\[i00\] \* scale \* w\[i00\];\|assert(scale > 0.0f)" ggml-cpu/ops.cpp
3960:                    sum += (ggml_float)(x[i00] * x[i00]);
3963:                const float mean  = sum/ne00;
3964:                const float scale = 1.0f/sqrtf(mean + eps);
3967:                assert(scale > 0.0f);
3978:                        y[i00] = x[i00] * scale * w[i00];
```

The plan dictated `ops.cpp:3959` for the sum and `ops.cpp:3977` for the fused write; both are one
line early, so the file says `3960` and `3978`. Every other citation in the comment was checked and
is right: `ops.cpp:3924` (`static void ggml_compute_forward_rms_norm_f32(`), `vec.h:15`
(`typedef double ggml_float;`), `vec.h:127` (`ggml_vec_mul_f32 … z[i] = x[i]*y[i]`),
`tests/golden/gen/run.sh:12` (`ggml=$strata/third_party/llama.cpp/ggml`) and `gen/ops.c:59`
(`#define hidden_size 2560u`).

One plan-prose number in §7 is off by one ulp, in text that exists only in the plan (no code carries
it, so nothing changed): §7 item 2 says test 2 "with `weight = 1.0` the answer would be
`0x3f7f_ffff`"; measured, that value is `0x3f7f_fffe` (probe line above). The assertion the plan
dictates for the test itself, `0x403f_fffe`, is correct as measured.

Nothing else deviates: Appendices A, B and C were pasted as they stand, including Appendix A's
two-line wrap (`//! It is` on its own line) and the `assert(epsilon > 0.0)` that is stricter than
ggml's own `GGML_ASSERT(eps >= 0.0f)` — `task.md` asks for a *positive* epsilon.

## Fitness

`zig build` → exit 0; `zig build test` → exit 0; `zig fmt src build.zig` changed nothing
(`fmt_ok = 1`).

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` and then
`FITNESS_MUTATION_BASE=630fdc40a689fb0f00b9621e6fca631eba20ca5e /home/erik/factory/fitness/run.sh .
"$TMPDIR/fitness-mut"` both ended with:

```
### Fitness: all gates pass
```

with every gate row `pass`. The rows that move, from the mutation run's table:

```
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.136986301369863 | >= 2 | 2.125874125874126 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 257 | no_decrease - | 252 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| mutation-score | mutation_score | 1 | track - | - | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 0 | track - | 0 | no | pass |
| size | loc | 13483 | track - | 13289 | no | pass |

### Mutation: 9 of 9 mutants killed (lines changed since `630fdc40a689`)

2 did not compile and count for nothing; 6 s.

No mutant survived.
```

`$TMPDIR/fitness-mut.json` / `$TMPDIR/m.json` for the same pass:

```json
{
  "base": "630fdc40a689fb0f00b9621e6fca631eba20ca5e",
  "mutants_generated": 11,
  "mutants_truncated": false,
  "mutants_planted": 9,
  "mutants_killed": 9,
  "mutants_survived": 0,
  "mutants_equivalent": 0,
  "mutants_invalid": 2,
  "seconds": 7,
  "mutation_score": 1
}
```

That is the plan's §7 prediction exactly (11 generated, 2 invalid, 9 planted, 9 killed, 0
equivalent), so no survivor needed killing and no equivalent mutant was claimed. Every fitness number
the plan predicted in §8 matches the measured table (`assert_density`, `asserts`-derived density,
`tests 257`, `loc 13483`, `line_length_max 100`, `usize_count 0`, `vacuous_asserts 0`). No
whole-tree mutation pass was run, and no probe file was written inside the worktree.

## Concerns

- `line_length_max` stays 100, and four new lines sit exactly at that bound —
  `tests/golden/ops_test.zig` lines 10, 650, 665 and 666, all of them the text Appendix C dictates
  (`… bit for bit; \`matvec.bin\` and \`swiglu.bin\``, `… inside the limit that makes the three`, and
  the two `f32_values(file.bytes[…][0[…]], …[…]);` calls). Nothing new is past it. The plan's §8 says
  the 100-column line is the pre-existing `src/cli/dequantize.zig:26`; that understates it —
  `awk 'length($0)==100'` over `find src tests -name '*.zig'` finds eighteen such lines already in
  the tree, in `src/cli/dequantize.zig` (26, 73, 151), `src/cli/run.zig` (3, 8),
  `src/quant/iq3_xxs.zig` (78, 149, 150, 152, 169, 229, 255), `src/quant/iq2_s.zig` (294),
  `tests/golden/sample.zig` (233, 317), `tests/golden/dequantize_test.zig` (33, 161) and
  `tests/golden/ops_test.zig` (10 in the base). A later task that lengthens any of the four new ones
  has to re-wrap it.
- `src/ops.zig`'s doc comment keeps Appendix A's awkward wrap (`//! It is` alone on a line, `` //!
  `quant` `` alone on a line). It is byte-identical to the plan and reads oddly; worth re-flowing if
  the evaluator calls it a nit.
- The op's five preconditions and the `scale > 0.0` postcondition are asserts with no test, as the
  plan says (§4.1, §7 item 5): an assert failure is a panic the test binary cannot observe. They are
  what `model` (T-062+) will be checked against, and `epsilon > 0` is stricter than ggml's `>= 0`,
  so a model file carrying epsilon 0 would panic rather than run.
- The golden test hardcodes `rms_norm_epsilon` in `tests/golden/ops_test.zig` because an op case
  header carries no epsilon; if T-059 adds cases with another epsilon, that constant becomes a
  per-case field.
