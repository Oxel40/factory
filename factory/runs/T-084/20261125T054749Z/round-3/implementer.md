# T-084 round 3 — implementer

## Summary

Round 3 changes one file, `tests/golden/dense_attn_test.zig`, and clears the four round-2 gate
failures. The golden data itself (`tests/golden/ops/dense_attn.bin`, its generator
`tests/golden/gen/dense_attn.c`, `tests/golden/ops/README.md`, `tests/golden/sample.zig`,
`build.zig`) is untouched this round and still reproduces byte for byte.

1. **`fmt_ok`.** `zig fmt --check` named the whole file; the one line it wanted reformatted was
   line 429, `@memcpy(four[attn_bin.len ..][0..case_bytes], attn_bin[0..case_bytes]);` →
   `@memcpy(four[attn_bin.len..][0..case_bytes], attn_bin[0..case_bytes]);`. `zig fmt --check src
   tests build.zig` now exits 0 with no output (pasted under Fitness).
2. **`line_length_max`.** Eleven lines were 101–110 columns (the offender the round-2 table names
   is `:519 is 110`, the padding-row `expectEqual(@as(f32, 0), input_at(0, k_at + (kv * rows +
   row) * head_elements + element))`). Each was re-wrapped as a comment line or given a named local
   (`k_row`, `v_row`, `neighbour`, `sections`) — no string, needle or number changed. `awk
   'length > 100'` over every Zig file the diff touches now prints nothing, and the gate reads
   `line_length_max 100` (threshold `<= 100`).
3. **`vacuous_asserts` 6 → 0.** The six `own_definition` asserts (`:124`, `:137`, `:138`, `:140`,
   `:158`, `:159`) each compared a name to its own definition two lines above (`assert(rows == 7)`
   where `const rows: usize = 7;`). They are replaced by asserts the code cannot restate: the
   operand widths and offsets as the literal numbers the generated README records for them, and the
   two negative-control distances compared against the ulp bounds. Detail under Feedback addressed.
4. **`mutants_survived` 1 → 0.** The survivor was the `limit` mutant of
   `const wrong_mapping_ulp_min: u32 = 20_000;` → `20001`, which no input could see because both
   negative controls land ~10^8 ulps out: the guard `expect(mirrored.worst_ulp >
   wrong_mapping_ulp_min)` answers the same for any bound below 2 179 754 182. That loose constant
   is gone. The two negative controls now name their own measurements and are held to them by
   equality — `mirrored_worst_ulp = 2_179_754_182` at element `4_416` and
   `shifted_gate_worst_ulp = 97_125_661` at element `1_921` — as are each case's own worst and its
   element (`case_worst_ulp = {3, 3_760, 3_985}`, `case_worst_index = {240, 4_814, 3_179}`). The
   tool's pass on the final tree: **12 of 12 mutants killed, 0 survived** (pasted below), and
   `tests/equivalent_mutants.jsonl` — which holds other tasks' claims — is untouched this round.

Two test-only strengthening changes came out of hand-planting the shapes the tool does not generate
(a widened maximum scan, and a first-vs-last winner in the report helper); both survived at first
and are now killed. They are listed under Deviations and Concerns.

The measurements the pins hold, from the run that set them — the print of the recompute test plus
the `expectEqual` failure after I moved one pin off its value:

```
dense attention case 0: 5910 of 6144 values exact, worst 3 ulps at element 240
dense attention case 1: 3653 of 6144 values exact, worst 3760 ulps at element 4814
dense attention case 2: 4115 of 6144 values exact, worst 3985 ulps at element 3179
       expected 0, found 3179
Build Summary: 23/25 steps succeeded (1 failed); 18/19 tests passed (1 failed)
```

That pin was restored; the tree this report describes is the one whose `zig build test` exits 0
(pasted under Fitness).

## Files changed

`git diff --numstat` against the round-2 commit (`1847f7d T-084: round 2 (REVISE)`), run after the
last edit:

```
87	37	tests/golden/dense_attn_test.zig
```

One file, in `tests/`. Nothing under `src/`, `bench/`, `build.zig` or `build.zig.zon` changed this
round; `git status --porcelain` shows ` M tests/golden/dense_attn_test.zig` and no untracked file.

What is in those 87 lines:

- Container scope: `wrong_mapping_ulp_min` replaced by `mirrored_worst_ulp`,
  `mirrored_worst_index`, `shifted_gate_worst_ulp`, `shifted_gate_worst_index`, `case_worst_ulp`
  and `case_worst_index`, each with a `///` comment naming what measures it and its unit.
- The `comptime` block: the six `own_definition` asserts replaced (same count, all still compile);
  the two `wrong_mapping_ulp_min >` checks now compare the measured control distances to the
  bounds, so a bound grown wide enough to swallow a wrong mapping is a build error.
- The head test and the gate test: `> wrong_mapping_ulp_min` became
  `expectEqual(mirrored_worst_ulp, mirrored.worst_ulp)` and the matching index pin; the gate test
  additionally pins `case_worst_index[1]` as the element its own worst sits at, which is the
  element the whole-case bound already names for case 1.
- The recompute test: each case's own worst and element pinned by equality to `case_worst_ulp` and
  `case_worst_index`, alongside the existing print and the `dense_attn_ulp_max == max` pin.
- New test `"the report names the first element of a tie for the worst distance"`: a two-value pair
  one ulp each from its recorded value, asserting `worst_ulp == 1`, `exact_values == 0`,
  `differing_values == 2` and `worst_index == 0`.
- `rederive_head`: the rows a case never reads now hold `std.math.inf(f32)` instead of `0`.
- Comment re-wrapping only elsewhere.

## Deviations from the plan

1. **`wrong_mapping_ulp_min` is not the plan's.** `grep -n wrong_mapping
   factory/runs/T-084/20261125T054749Z/plan.md` prints nothing — the plan never names that
   constant; round 2's code introduced it, and round 2's feedback is what quotes it
   (`tests/golden/dense_attn_test.zig:96 limit survives`). The plan's own requirement for the head
   mapping, §7 item 6, is a comparison, not a constant:
   `"query head h reads kv head h/12, for every element"` … "and is more than
   `dense_attn_ulp_max` away from the value recomputed from kv head `attn_kv_head_count - 1 -
   h / attn_ratio`". That still holds: 2 179 754 182 > 3 985, and the comptime block keeps it so.
   Replacing the loose threshold with the measured value pinned by equality follows the plan's own
   §6 step 4 method: "Set `dense_attn_ulp_max` to that number, keep `assert(worst ==
   dense_attn_ulp_max)`" — read the number off the failure message, then assert equality to it.
   The numbers in the constants' comments are those prints, not hand-computed ones.
2. **A test the plan's §Tests does not name:** `"the report names the first element of a tie for
   the worst distance"`. A hand-plant of the tool's own `boundary` operator on the report helper
   line `if (apart > report.worst_ulp) {` → `if (apart >= report.worst_ulp) {` survived: no fixture
   reaches its worst at two elements, so
   first-vs-last is invisible and the pinned indices stayed put. The new test ties two elements
   deliberately. The tool's own pass did not plant that mutant (it planted 12, all killed), so this
   is a hardening addition, not a survivor fix.
3. **A helper line the plan does not change:** `for (n_kv..rows) |row| score[row] = 0;` became
   `score[row] = std.math.inf(f32)`, with a comment saying why. A hand-plant widening the maximum
   scan `for (0..n_kv) |row| largest = @max(largest, score[row]);` to `for (0..rows)` survived with
   the `0` fill: softmax weights are invariant to a constant shift of the scores, so a 0 among the
   rows the case never reads changes nothing observable. With an unreachable score such a scan
   makes `sum` 0 and the existing `assert(sum > 0.0)` fires. The line is inert in the correct code
   (see Concerns).
4. **Pins beyond the plan's §7 item 8.** The plan dictates
   `assert(worst == dense_attn_ulp_max)` per case; the round-2 code added `assert(worst_i ==
   case_worst_i)`-style pins. This round adds the *index* pins (`case_worst_index`,
   `mirrored_worst_index`, `shifted_gate_worst_index`), which the plan's §7 item 8 does not ask
   for, because the file quotes each bound at an element ("reached by case 2 at element 3 179 of
   its output") and an unpinned index made that prose unfalsifiable and the `>=` hand-plant above
   invisible.

Nothing else in the plan was skipped. Plan §6 steps 1–3 and 5 (the generator, `run.sh ops`, the
README's citations) were satisfied in earlier rounds; this round re-verified them — see Fitness.

## Feedback addressed (round 2)

1. **`format` / `fmt_ok = 0`.** The single line the formatter wanted is fixed (Summary item 1);
   final `zig fmt --check src tests build.zig` output is empty and exits 0 (pasted).
2. **`line-length` / `line_length_max 110`.** The offender `tests/golden/dense_attn_test.zig:519
   is 110 columns` and the ten other long lines (`:9`, `:46`, `:83`, `:145`, `:256`, `:370`,
   `:373`, `:470`, `:520`, `:624` at their round-2 numbers) are wrapped or split with named locals.
   Re-check over the files this diff touches, run after the last edit:
   ```
   $ awk 'length > 100 {printf "%d:%d\n", NR, length}' tests/golden/dense_attn_test.zig
   no long lines above
   ```
   Gate: `| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |`.
3. **`no-vacuous-asserts` / 6 offenders.** Each named line was a name compared to its own
   definition: `assert(attn_op_id == sample.op_id_dense_attn)` (the alias's definition),
   `assert(q_at == 0)`, `assert(gate_at == q_values)`, `assert(v_at == k_at + kv_values)` (the
   three offsets' definitions, one line each above), `assert(kv_values == kv_head_count * rows *
   head_elements)` and `assert(rows == 7)`. They are replaced, one for one, by asserts of the same
   facts against a number the surrounding code cannot restate — `assert(q_values == 6_144)`,
   `assert(gate_at == 6_144)`, `assert(k_at == 12_288)`, `assert(v_at == 15_872)`,
   `assert(kv_values == 3_584)`, `assert(aux_values == 11)`, `assert(output_values == 6_144)` and
   `assert(attn_op_id == 4)` — each literal being the number the generated README records for that
   operand (`README.md:402-410`: "`Q` at 0, `24` heads x `256` elements; the output gate at 6144
   …; `K` at 12288 and `V` at 15872", "Aux section, `11` f32", "Output section, `6144` f32"), and
   each comment stating what it means rather than re-reading the definition. `assert(rows == 7)`
   and `assert(kv_values == kv_head_count * rows * head_elements)` are gone: `rows` is a fixture
   width nothing in the file can move, and the second fact is arithmetic on the two other
   constants, so an input cannot make either false. Gate now:
   `| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |`.
4. **`no-surviving-mutants` / `:96 limit survives`.** Killed by deleting the threshold: the two
   comparisons that used it now assert equality to the measured distance and its element, so a
   `limit` mutant of either constant moves the expected value and fails. The final pass plants 12
   mutants on the lines changed since `3aa3e3e0c33a`, kills 12, and reports no survivor (pasted).
   `tests/equivalent_mutants.jsonl` is not needed and was not written.

## Fitness

All three commands first, then the gates and the mutation pass, each run on the final tree (the
last edit was the `comptime` byte-map comment, after which everything below was re-run).

```
$ zig build; echo "build exit=$?"
build exit=0
$ zig fmt src build.zig; echo "fmt exit=$?"
fmt exit=0
$ zig fmt --check src tests build.zig; echo "fmt --check exit=$?"
fmt --check exit=0
$ zig build test >/dev/null 2>&1; echo "test exit=$?"
test exit=0
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` — `### Fitness: all gates pass`, 31 rows,
the ones round 2 failed and the ones that move:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0084745762711864 | >= 2 | 2.0223214285714284 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 399 | no_decrease - | 387 | yes | pass |
| explicit-int-sizes | usize_count | 123 | no_increase - | 44 | no | warn |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 821 | no | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| size | loc | 21208 | track - | 20429 | no | pass |
```

The full table is at `$TMPDIR/fitness.out`; no row reads `FAIL` and no offender list follows it.
(`mutants_survived -` here only means this run did not itself mutate: the gates that matter for
mutation were run by the command below, and the round runs them again.)

The mutation pass, run after the gates and again after the last edit:

```
$ MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" 3aa3e3e0c33a7c56ca4a501c06a3b4f1e946818d
### Mutation: 12 of 12 mutants killed (lines changed since `3aa3e3e0c33a`)

8 did not compile and count for nothing; 8 s.

No mutant survived.
mutate exit=0
```

`$TMPDIR/mutation.json`:

```json
{"zig_files_changed": 2, "mutants_generated": 20, "mutants_truncated": false,
 "mutants_planted": 12, "mutants_killed": 12, "mutants_survived": 0,
 "mutants_equivalent": 0, "mutants_invalid": 8, "seconds": 8, "survivors": [],
 "equivalents": [], "mutation_score": 1}
```

The two Zig files it counts are `tests/golden/dense_attn_test.zig` and
`tests/golden/sample.zig` — `git diff --name-only --diff-filter=AM <base> -- 'src/*.zig'
'tests/*.zig'` prints exactly those two. `tests/golden/ops/dense_attn.bin` also changed since the
base, and mutate.sh's header says a changed golden file is mutated too (`golden-byte`).

The task's other two standing requirements, re-checked this round — the file reproduces from its
generator, and the README still matches:

```
$ sha256sum tests/golden/ops/dense_attn.bin && bash tests/golden/gen/run.sh ops >/dev/null && sha256sum tests/golden/ops/dense_attn.bin && git status --porcelain
5362331961edba3df24e358defe9482712dd5c9f13c1a6a60d429936b13a426a  tests/golden/ops/dense_attn.bin
5362331961edba3df24e358defe9482712dd5c9f13c1a6a60d429936b13a426a  tests/golden/ops/dense_attn.bin
 M tests/golden/dense_attn_test.zig
```

Regenerating leaves the `.bin` and the generated `ops/README.md` byte-identical (neither appears in
`git status`), so the README needles the test file asserts on still name the numbers it records.

## Concerns

- **Hand-planted survivors, and their verdicts.** The tool's pass found none. I planted the shapes
  its operators do not produce, on container-scope helper code, with the file copied to `$TMPDIR`
  as the restore point (never `git checkout`):

  | plant | result |
  |---|---|
  | `rederive_head(…, kv_of_head(head), …)` → `mirrored_head(head)` in the per-head loop | killed |
  | gate read at a constant element across a head | killed |
  | mask term dropped from the score | killed |
  | `kq_scale` dropped from the score | killed |
  | `@exp(score[row] - largest)` → `@exp(score[row])` | killed |
  | `k_at + kv_of * rows * head_elements` → `k_at + kv_of * head_elements` | killed |
  | max scan `0..n_kv` → `0..rows` | killed after the `inf` sentinel (survived before: softmax weights are shift-invariant) |
  | report winner `apart > worst_ulp` → `>=` | killed by the new tie test (survived before) |
  | dot-score loop `0..n_kv` → `0..rows` | **no observable difference**: the extra rows' scores are computed and then discarded by every loop that reads `score` |
  | `score[row] = std.math.inf(f32)` → `= 0` for the unread rows | **no observable difference**: with the scan bounded by `n_kv`, that fill is never read; it earns its place only against the widened-scan plant above |

  The two "no observable difference" lines are equivalent for every input this file can build; I
  did not claim them in `tests/equivalent_mutants.jsonl` because the tool planted no such mutant,
  and that file's entries are judged as claims about the tool's survivors.
- **`usize_count 123` (`warn`, previous 44).** Round 2 was 119, so this round adds 4: the two
  `usize` index constants, the `[_]usize` array, and one `@as(usize, 0)` the new tie test needs for
  a typed comparison. Not a gate; lowering it means retyping index locals across the file, which
  the lesson warns costs more than it buys.
- **`assert_density 2.0085`, gate `>= 2`.** Unchanged from round 2 (round 1's merged value 2.0223),
  i.e. this test-only change neither helps nor hurts: the metric is diluted by the test file's
  functions. This round adds ~10 net asserts, so the margin improved slightly within that; a task
  that adds unasserted `src/` functions will breach it.
- **The pins are measurements of the current bytes.** `case_worst_ulp`, `case_worst_index`,
  `mirrored_worst_ulp`/`_index` and `shifted_gate_worst_ulp`/`_index` describe what *this*
  recompute measures against *this* golden file. If `run.sh ops` is ever re-run with a different
  ggml (wider SIMD, another kernel), all six and the README's `worst ulp difference` table move
  together: `readme_worst_ulp` is already pinned to the generated document, so the failure will be
  loud rather than silent, but the fix is a re-measure of six constants, not a code change.
- **The negative-control ulp distances are huge** (2 179 754 182 and 97 125 661, against a bound of
  3 985) because a mirrored head or a shifted gate differs from the recorded value in magnitude,
  not in low bits — some pair straddles near zero. They are pinned by equality because they are the
  measurement, and the comptime block only checks that they stay outside the bounds.
