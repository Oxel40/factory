# T-135 round 2 — implementer report

## Summary

The product of the plan is in the tree: `quantize_q8_k` in `src/quant/q8_k.zig`,
`quantize_q8_0` beside the dequantizer in `src/quant/q8_0.zig`, both re-exported by `src/quant.zig`
and `src/ops.zig`, and one golden test in `tests/golden/matvec_test.zig` that writes the Q8_K and
Q8_0 operand rows of the ten Q8 cases of `matvec.bin` with the quantizers and asserts the written
bytes bit for bit against the recorded `vec_dot` halves. No SIMD, no allocation, no new error tag,
no C, no generator edit.

Round 1's code was already byte-exact (round 1's report shows ggml's own reference C, built from
the tree at `b5d6759` and run over the same inputs, printing the same `d`, quants and sums for every
Q8 row). Round 2's work is the one feedback item, and the truth of every sentence the diff ships:
six comment sentences were false or imprecise and are rewritten, and ten test names are set to plan
§7's literals.

Checks, run on the final tree:

```
$ timeout 120 zig fmt --check src build.zig; echo $?
zig fmt --check exit=0
$ timeout 840 zig build test; echo $?
zig build test exit=0
$ timeout 120 zig build; echo $?
zig build exit=0
$ timeout 840 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-final"; echo $?
### Fitness: all gates pass
run.sh exit=0 elapsed=106
$ grep -c FAIL "$TMPDIR/fitness-final.stdout"
0
```

The mutation pass, which is what round 1 could not run, ran to completion twice against the task
base (both under 840 s):

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . \
    "$TMPDIR/mutation" 8d4822ffcee81b36b6db54fd6e9918b96754cd40
### Mutation: 74 of 75 mutants killed (lines changed since `8d4822ffcee8`)

15 did not compile and count for nothing; 600 s. Only the first 90 of 95 ran.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/quant/q8_0.zig:94` boundary: `if (magnitude > largest) largest = magnitude;` →
  `if (magnitude >= largest) largest = magnitude;`: [the claim in
  `tests/equivalent_mutants.jsonl`, reproduced by the tool — the plant was found and survived, so
  the claim's own sentence "the tool planted the swap at that line and `zig build test` on the copy
  passed" is measured in this session]
exit=0
```

That pass stopped at the budget with 5 of the 95 mutants unrun, so a second pass covered them:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=700 timeout 840 /home/erik/factory/fitness/mutate.sh . \
    "$TMPDIR/mutation-tail" 8d4822ffcee81b36b6db54fd6e9918b96754cd40 src/quant/q8_k.zig
### Mutation: 51 of 51 mutants killed (all of `src/quant/q8_k.zig`)

15 did not compile and count for nothing; 414 s.

No mutant survived.
exit=0
```

Which 5 the first pass left, and why the two passes together are the whole diff — the analyzer's
per-file counts in the order `changed_files` walks them:

```
src/ops.zig: 0 (cumulative 0)
src/quant.zig: 0 (cumulative 0)
src/quant/q8_0.zig: 29 (cumulative 29)
src/quant/q8_k.zig: 66 (cumulative 95)
tests/golden/matvec_test.zig: 0 (cumulative 95)
```

90 of 95 is therefore all of `q8_0.zig` plus mutants 1–61 of `q8_k.zig`; the unreached 5 are
`q8_k.zig` statement-deletes at lines 105, 110, 113, 115 and 121 — `var sum: i32 = 0;`, the sums
accumulator, the sums `writeInt`, the `write_scale` call and `write_scale`'s own `writeInt`. Pass 2
planted all 51 valid mutants of that file, including those 5, and killed every one.

## Files changed

Round 2's delta, pasted from `git diff --numstat HEAD` (HEAD `a29aef2` = round 1):

```
8	8	src/quant/q8_0.zig
22	19	src/quant/q8_k.zig
4	2	tests/golden/matvec_test.zig
```

Whole task diff, pasted from `git diff --numstat 8d4822ffcee81b36b6db54fd6e9918b96754cd40`, the
paths this round is allowed to change:

```
4	0	src/ops.zig
5	0	src/quant.zig
193	0	src/quant/q8_0.zig
334	0	src/quant/q8_k.zig
1	0	tests/equivalent_mutants.jsonl
53	0	tests/golden/matvec_test.zig
```

- `src/quant/q8_k.zig` (+334; round 2 rewrote 22 lines). New area file: `quantize_q8_k` plus the
  private `nearest_int`, `write_scale`, the four `block_*`/`scale_limit` consts and seven tests. The
  ten Q8 rows of `matvec.bin`'s `vec_dot` half are re-derived byte for byte from the same
  `f16_at(scale) * value` arithmetic that `src/ops/vec_dot.zig` reads back. Round 2 fixed six
  sentences: the header no longer says a half "always rounds away from zero" against `roundf` (the
  two agree at ±1.5 and differ at ±0.5 and ±2.5, which the tests below pin); "each 16-sum group" →
  "the sum of one run of 16 quants, kept as a signed 16-bit value"; "largest value" → "widest value"
  where the code compares signed values; the all-zero test's fixture count (the test writes 510
  values — 512 minus the two it replaces — of which 508 are zero); the `ScaleNotFinite` doc, whose
  checked f32 is `-scale_limit / signed_max` itself and not its reciprocal; and five test names set
  to plan §7's strings.
- `src/quant/q8_0.zig` (+193; round 2 rewrote 8 lines). `quantize_q8_0` next to the T-034
  dequantizer, plus `scale_limit` and six new tests. Round 2 fixed the header's "the two roundings
  disagree at every half of a magnitude" (true of the two halves present in the fixture, not of the
  functions) and its "the block's scale stays a finite f16, so its reciprocal too" (what the code
  does is compute `1.0 / scale` and refuse when that is not finite); fixed the half test's fixture
  comment (it holds two values of ±0.5 and two of ±2.5, not three and two); six test names set to
  plan §7's strings.
- `tests/golden/matvec_test.zig` (+53; round 2 rewrote 4 lines). The round-1 test stays: the
  `quant` import now resolves through `build.zig`'s test module, the section helpers, the buffer
  sizing consts and the test that writes each Q8 case's operand row and asserts it against the
  exact recorded half. Round 2 replaced the false comment "any other width answers the error this
  call does not assert" — that call answers `SizeMismatch`, which the test does assert, and the two
  other guards answer `NotBlockAligned`/`NotFinite` — with the widths `compare.zig`'s pinned case
  table actually prices for these rows (7 rows at `vec_dot_bytes = 2_920`, 3 at `2_720`).
- `src/ops.zig` (+4), `src/quant.zig` (+5): the two re-exports. Unchanged in round 2.
- `tests/equivalent_mutants.jsonl` (+1): round 1's claim, unchanged; the tool reproduced the plant
  this round and still reports it as claimed-equivalent (paste above).

## Deviations from the plan

1. **`src/ops.zig` gained the two re-exports.** §4 line 130: "`src/ops.zig` needs no new import or
   re-export: the test already holds `const quant = @import("quant")` (`matvec_test.zig:8`), and
   `quantize_q8_k`/`quantize_q8_0` reach it through `src/quant.zig`." The import is
   `const quant = @import("quant"); // the re-exports of the area this test uses` — the test module
   roots `quant` at `src/ops.zig`, not at `src/quant.zig`, so line 130 is wrong about which module
   the name resolves to. Appendix A's own comment on the new hunk says so: "the re-exports come from
   `src/ops.zig`: `build.zig` roots this test module at `src/ops.zig`, and the test module has no
   module named `quant` that reaches `src/quant.zig`." Both re-exports are shipped. `src/ops.zig`
   already re-exports `TensorType` (line 41 of the base file) and quant-area value types, so these
   two names are the pattern, not an exception.
2. **The golden test's name, and no refusal assert inside it.** §8's `matvec.zig:750` "Add this
   test" line names `a Q8_K/Q8_0 vec_dot row is exactly the golden row`; the plan then revises that
   literal twice — §8 line 750 itself ("*Revised during the build:* the plan's `a Q8_K/Q8_0
   vec_dot row is exactly the golden row` becomes …") and Appendix A's comment ("that is the name §7
   dictates") — and Appendix A ships the shorter `test "the Q8_K and Q8_0 vec_dot row is written by
   the quantizer"`, which is what the tree holds. §7's own note ("Assert every byte … Assert also
   that the refusal still answers `SizeMismatch` for one of the Q8 vec_dot cases when the row is
   `vec_dot_bytes + 8`") is satisfied by the two area tests' `SizeMismatch` arms, as §7 itself
   allows ("one refusal assert lives in the golden test **or** the two area tests, not both").
3. **No plan §7 test name was left out.** Round 1 shipped ten of §7's names paraphrased; round 2
   renamed them to §7's literals — `a Q8_K block prices its own largest magnitude and writes d, 256
   quants and 16 sums`, `a Q8_K block whose largest magnitude is negative prices it with a signed
   max`, `nearest_int breaks a half to even, where roundf breaks it away from zero`, `Q8_K refuses
   an input that is not a whole block, and a row of the wrong width`, `Q8_K refuses a value that is
   not finite, and a block too small to price`, `a Q8_0 block is an f16 scale and 32 quants priced
   by the block's own maximum`, `a Q8_0 block that is all zero gets scale 0 and 32 zero quants`,
   `Q8_0 rounds a half away from zero`, `Q8_0 refuses an input that is not a whole block, and a row
   of the wrong width`, `Q8_0 refuses a value that is not finite, and a block too small to price`,
   `the Q8_0 quantizer and dequantizer round-trip the same block`. §7's other named case, "a Q8
   input vector of all zeros", is the two all-zero cases.
4. **The two Q8_0 dequantizer tests §4's Appendix B left as comments are present.** `grep -c
   '^test ' src/quant/q8_0.zig` answers 10 at the task base and 16 now; §6's step 6 ("Keep them; the
   plan does not touch them") and Appendix B's paste are inconsistent, and the appended paste is
   what the tree follows.

## Feedback addressed

Round 1's feedback is one item: `mutation_ok` — "`fitness/mutate.sh . "$TMPDIR/mutation"
8d4822ffcee8…` did not run (round 1: 'Could not run the build/test suite'), so the round was
judged on a diff no mutant ever touched. This round must run the mutation pass from the prompt, on
every changed file, and either kill every survivor or claim equivalents in
`tests/equivalent_mutants.jsonl`."

What this round did:

- **Ran the pass.** Both pastes above, exit 0. 95 mutants exist on the diff, 90 ran in the
  diff-scoped pass and all 66 of the file holding the remaining 5 ran in the second pass. No
  survivor. One equivalent claim, reproduced by the tool (it appears under "Claimed equivalent",
  which means the tool found the claimed plant on that line and `zig build test` passed with it —
  the claim's last sentence is therefore measured in this session, not inherited).
- **Why round 1 could not run it — evidence, not a verdict.** Round 1's report records its own
  command returning "Could not run the build/test suite". That sentence exists once in the tool:
  `grep -n "Could not run the build/test suite" -B4 /home/erik/factory/fitness/mutate.sh` prints it
  under `if ! timeout 840 env ZIG_GLOBAL_CACHE_DIR=… ZIG_LOCAL_CACHE_DIR="$run/mutation-cache" \
    zig build test > "$run/build.log" 2>&1; then` — i.e. the *cold* `zig build test` in the copied
  tree, with a fresh `mutation-cache`, failed. Round 1's `fitness.json` agrees:
  `"mutation_runs": null`, `"mutants_planted": null`, `"mutants_generated": 95`, `"mutation_ok": 0`.
  The orchestrator's journal logs `disk low (6 GB free on /)` at `07:11:19Z` and again at
  `07:44:31Z`, bracketing that fitness run (its `mutate:` journal line is `07:15:15Z`), and
  `/home/erik/.local/state/factory/zig` now measures 28 GB (`du -sh`), with `df -h /` printing
  `/dev/sdc2 916G 863G 7.0G 100% /`. Disk pressure is a plausible cause; I did not reproduce the
  failure and do not claim it as the cause. Nothing here is inside the paths I may change.
- **The other five sentences of my own round-1 report that the diff states as fact** were re-read
  against the code and fixed, as listed under Files changed.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-final"` — `### Fitness: all gates pass`,
exit 0, 106 s, `grep -c FAIL` = 0. The gated rows:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0065359477124183 | >= 2 | 2.008771929824561 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 688 | no_decrease - | 675 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | no_increase - | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.302 | <= 0.307 | 0.302 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
```

The `mutation-*` rows in that table print `-`: my invocation did not set `FITNESS_MUTATION_BASE`,
so those gates did not run there. They ran as the two `mutate.sh` passes above, with the base the
prompt gives. Every `## Deviations` and `## Summary` claim above was re-checked after the last edit:
`git status --short` prints only `src/quant/q8_0.zig`, `src/quant/q8_k.zig` and
`tests/golden/matvec_test.zig`.

The delta between the tree the two mutation passes ran on and the reported tree is comment-only in
`src/quant/q8_k.zig` — `diff` of the saved copy against the file printed only the two doc-comment
sentences quoted under Files changed — and then ten `test "…"` name lines in the two area files.
`fitness/analyzer/bin/analyzer --mutants` still counts the same 29 + 66 = 95 mutants on the changed
lines, which is the set both passes planted.

`zig build -Doptimize=ReleaseFast` and `-Doptimize=ReleaseSmall`: **not run.** The gates compile
Debug and ReleaseSafe (`tests-releasesafe` above passes) and the plan's §8 acceptance asks for
nothing else; the round's remaining time went to the mutation passes, which round 1 never ran.

## Concerns

- **Disk headroom for the round's own fitness run.** `df -h /` now prints `7.0G` available and
  `/home/erik/.local/state/factory/zig` measures 28 GB. The round's fitness run will start a cold
  `zig build test` in a copied tree with its own `mutation-cache`; that is what round 1's mutation
  step died on (see Feedback). Pruning old per-task caches under `factory/zig/` is a human or
  orchestrator call, not mine.
- **`nearest_int`'s range assert is a contract, not a reachable failure.**
  `assert(@as(f32, @abs(x)) <= 8_388_608.0);` can only fire if a caller hands over an out-of-range
  value, and every caller is inside `quantize_q8_k`, which bounds `x` by its scale. The plan dictates
  it (§4, and Appendix A pastes it); an input the function accepts cannot trip it, so no test does.
- **`assert_density` is at 2.0065** against a gate of 2.0. Any test deleted elsewhere in the tree
  puts the whole tree under the gate; this diff adds 121 asserts over 587 lines.
- **The op-level refusal gap the plan itself records.** §7: "There is no `VecDotError` for a row of
  the wrong width: `vec_dot.zig:62-66` checks only element counts, and a Q8 row whose byte width is
  wrong fails later inside `dequantize_q8_k`'s own bounds. The size refusal therefore belongs in the
  quantizer's test, not an op test." §8's `vec_dot.zig:723` "No change to this test" line then asks
  for a refusal assert "through the op" that cannot be written; the shipped `SizeMismatch` asserts
  are in the two area tests.
- **The Q8_0 scale can round to an f16 that is not exactly the product's scale.** The reference
  divides by the f16-rounded scale it stored (`quantize_row_q8_0_ref`), and so does the test's
  expected bytes; the golden rows match, so this is the reference's behaviour, not a difference from
  it.
- One equivalent-mutant claim is on the record and judged by the evaluator: the Q8_0 scan's
  `>` → `>=`. Its reason says the two differ in no accepted input, and the tool reproduced the plant
  and survived it.
