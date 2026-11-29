# T-116 round 1 — implementer

## Summary

The four appendices were already in the tree at `a3319ad` (the orchestrator's commit); I did not
rewrite them. I verified them against the task's acceptance checks, found that their comment counts
miss both the task's half and the plan's own target, and deleted 33 more comment-only lines in the
same five deletion classes `plan.md` §4 lists. Nothing else changed: no test, no assert, no literal,
no line of code.

Per-file comment-only lines (`grep -c '^[[:space:]]*//'`) and file lengths, task base `a1a5094`
against the working tree now:

| file | base lines | base comment-only | now lines | now comment-only |
|---|---|---|---|---|
| `tests/golden/router_test.zig` | 867 | 141 | 787 | 62 |
| `tests/golden/hc_mix_test.zig` | 830 | 182 | 717 | 70 |
| `tests/golden/swiglu_test.zig` | 96 | 31 | 77 | 12 |
| `tests/golden/rms_norm_test.zig` | 96 | 29 | 83 | 16 |
| **sum** | **1889** | **383** | **1664** | **160** |

383 → 160 is a fall of 223 lines, 58%: below the task's half (≤191) and below the plan §3 target of
≤175. `rms_norm_test.zig` is byte-identical to what Appendix D delivered.

No comment cites a line number. The task's own acceptance grep, run on all four files:

```
$ for f in tests/golden/router_test.zig tests/golden/hc_mix_test.zig tests/golden/swiglu_test.zig tests/golden/rms_norm_test.zig; do printf "%s %s\n" "$f" "$(sed -E 's#"([^"\\]|\\.)*"#""#g' $f | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+')"; done
tests/golden/router_test.zig 0
tests/golden/hc_mix_test.zig 0
tests/golden/swiglu_test.zig 0
tests/golden/rms_norm_test.zig 0
```

The only `path:N` left anywhere in the four files is inside a string literal — the README needle
that the needle-table test greps for:

```
$ grep -nE '[A-Za-z0-9_./-]+\.(zig|cpp|c|h|py|md):[0-9]+' tests/golden/router_test.zig tests/golden/hc_mix_test.zig tests/golden/swiglu_test.zig tests/golden/rms_norm_test.zig
tests/golden/router_test.zig:525:        "src/llama-graph.cpp:2043-2144",
```

No code changed. Per file, the task's sed (`sed -E 's#[[:space:]]*//.*##' <file> | grep .`) diffs
empty against the base — all four print `code IDENTICAL`:

```
tests/golden/router_test.zig base=141 now=62  code IDENTICAL
tests/golden/hc_mix_test.zig base=182 now=70  code IDENTICAL
tests/golden/swiglu_test.zig base=31 now=12  code IDENTICAL
tests/golden/rms_norm_test.zig base=29 now=16  code IDENTICAL
```

Counting the changed lines of the whole diff since the task base instead:

```
$ git diff a1a5094 -- <the four files> | grep -E '^[-+]' | grep -vE '^[-+]{3}' | sed -E 's/^[-+]//'   # then classified
changed lines total: 279
comment-only:        257
holding code:        22
```

Those 22 are 11 pairs of the *same* line with its trailing comment gone
(`const sample = @import("sample.zig");`, `const compare = @import("compare.zig");`,
`const files = compare.files;`, `const f32_values = compare.f32_values;`,
`const ulp_difference = compare.ulp_difference;`,
`const ops_readme: []const u8 = @embedFile("ops/README.md");`,
`assert(report.worst_ulp <= swiglu_ulp_max);`); `IDENTICAL` above is what proves the stripped code
matches the base. Test blocks are unchanged in count and name: 23, 16, 2 and 2 per file at base and
now.

The one reference citation the sweep wrote is true in the checkout:

```
$ grep -rn "build_hc_mix\|build_hc_combine" third_party/strata-llama/src/models/qwen4exp.cpp | head -2
267:ggml_tensor * llama_model_qwen4exp::graph::build_hc_mix(
323:ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
$ grep -n "2\*sigmoid centres" third_party/strata-llama/src/models/qwen4exp.cpp
331:    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
```

## Files changed

```
$ git diff --numstat a1a5094
6	119	tests/golden/hc_mix_test.zig
7	20	tests/golden/rms_norm_test.zig
8	88	tests/golden/router_test.zig
7	26	tests/golden/swiglu_test.zig
```

No product file (`src/`, `bench/`, `build.zig`, `build.zig.zon`) and no other test file changed:
`git diff --name-only a1a5094` lists only those four, plus the run's own `task.md`, `plan.md` and
`orchestrator.md`, which the orchestrator committed before I started.

The 33 comment-only lines I deleted beyond the appendices (`git diff a3319ad`, in the §4 classes),
with the line they sit against:

- Class 2, restated guard or assert (`router_test.zig`, 8 lines): the two-line lead-in over
  `for ([_]u64{ 8, 16, 200, 2064, 2104 }) |end|`; the two lines over the
  `router_bin[0..2_143]` refusal, whose call already carries the trailing comment "the first case
  without its last weight"; the one line over `sample.OpCases.init("", op_id_router)`; the one line
  over the three README-tie `assert`s; the one line over `var extra: [2 * case_bytes + 16]u8`;
  the two lines over `expect(case.output_count < case.element_count)`; the two lines over the
  distinctness loop of `gate_case`; the two lines over `for (weights) |weight| …isFinite(weight)`,
  whose `@splat(unwritten)` already says it at the declaration.
- Class 2, restated assert (`hc_mix_test.zig`, 3 lines): the one line over
  `expectError(…, sample.OpCases.init(&.{}, hc_op_id))`; the two epsilons/fifth-value lines over
  `expectEqual(mix.epsilon, head.epsilon)` and `assert(aux_at(0, 4) != aux_at(1, 4))` (the second
  keeps its own trailing comment "1.0 and 0.0, the flag the two cases differ by"); the one line
  over `assert(output_at(0, inject_at) != output_at(0, inject_at + streams - 1))`.
- Class 1, narration of the next line or a divider (`hc_mix_test.zig`, 6 lines): the two-line
  "byte map" lead-in over the `comptime` offset asserts, each of which already carries its own
  trailing comment; the two lines over `assert(mixed_at + width == head.case.output.len / 4)`,
  which repeats the trailing comment of the next assert; the divider
  `// The product ops of `src/ops/hyper.zig` against these bytes`, whose words the doc comment of
  `hyper_measured_ulp` under it repeats.
- Class 3, cross-file narration (`hc_mix_test.zig` and `router_test.zig`, 8 lines): the two lines
  naming `gdn_step.bin`'s test as the owner of the count limits; the two lines about
  `run.sh`'s loop ordering the README's two sections; the two lines about what `sample.zig` leaves
  this file to pin; the two lines "the two comparisons above" about the distinctness of the ids.
- Class 4, measurement prose the file does not pin (8 lines): the two lines on the gamma row's
  `1 + w` folding in the generator (no assert in the file reads the converter); the two lines on
  the top-k count inequality; `swiglu_test.zig`'s two lines restating the four `ulp_difference`
  expects of 0, 1, 4 and 5, and its three lines on `files[2]`, the f32 widths and the equal lengths.

After the deletions I re-read every kept comment next to a deletion for a sentence left dangling,
and every kept `Units:` clause for the declaration still under it. One comment-only line begins in
lower case, `hc_mix_test.zig:472` `// for the four inject values, …`; it is base text and continues
the trailing comment of the `assert(inject_at == head_output_elements)` above it.

## Deviations from the plan

1. **§6 step 3 was not met by the appendices, so I deleted more comment lines.** The four fences as
   committed at `a3319ad` hold 75 + 85 + 17 + 16 = 193 comment-only lines. The task requires the
   sum to fall by at least half, and half of the base's 383 is 191, so the delivered tree failed the
   task by 2 lines; §6 step 3 also requires "at or below 175 (this plan's target)". I deleted 33
   further comment-only lines, in the §4 classes only, and the sum is now 160. Every line I removed
   is listed above and is `git diff a3319ad`'s whole diff.
2. **§6 step 2's identity command cannot show what it claims.** Its
   `sed 's://[^"]*::g; s/[[:space:]]*$//' | grep -vE '^[[:space:]]*//'` leaves the emptied comment
   line as a blank line, and blank lines survive its `grep -vE`, so it reports blank-line
   differences for any comment-only change — run on the plan's own delivered file against the base
   (`git show a1a5094` against `git show a3319ad`, both through that command), it prints only blank
   lines:
   ```
   26,28d25
   <
   <
   <
   42,44d38
   <
   <
   <
   ```
   I used the task's command instead — `sed -E 's#[[:space:]]*//.*##' <file> | grep .` per file,
   diffed against the base file, empty for all four (pasted in the Summary) — and classified every
   changed line of `git diff a1a5094` as comment-only or code-holding.
3. **§8's predicted `comment_ratio` is not the measured one.** §8's provisional block says
   `"comment_ratio": 0.307`; the run on the finished tree prints `0.319` (base 0.326). The
   prediction assumed ~200 comment lines removed; the tree's own total fell 27 338 → 27 113 lines.
   Its `line_citations: 108` is what the run prints. The row is advisory-tracked, not a gate; the
   gate is `<= 0.33` and it passes.
4. **Plan §4's two citation instructions were followed as written**, so two blocks the §4 classes
   would otherwise reach stayed: `hc_mix_test.zig` keeps "…before any count of the sections is
   measured." with only `(sample.zig:355)` deleted, and the `hyper_plain_add_*` doc comment keeps
   the `build_hc_combine` citation. Both are §4's explicit "the sentence kept" instructions, so I
   left them rather than apply the deletion classes over them.

## Feedback addressed

Not applicable — round 1.

## Fitness

`zig build` exit 0, `zig build test` exit 0 (`Build Summary: 29/29 steps succeeded; 683/683 tests
passed` on a fresh `ZIG_LOCAL_CACHE_DIR`; the log also prints `failed command: … test --listen=-`
lines, which are the golden harnesses' own `golden output[…]` prints, and the exit code is 0),
`zig fmt src build.zig` with nothing to change and `zig fmt --check` clean on the four files.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit-final"` → `### Fitness: all gates pass`. Rows
that moved or matter:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0923566878980893 | >= 2 | 2.0923566878980893 | yes | pass |
| tests-never-shrink | tests | 538 | no_decrease - | 538 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 1 | yes | pass |
| line-citations-never-grow | line_citations | 108 | no_increase - | 110 | yes | pass |
| comment-ratio | comment_ratio | 0.319 | <= 0.33 | 0.326 | yes | pass |
| size | loc | 27113 | track - | 27338 | no | pass |
```

`fitness/symbols.sh` and `fitness/citations.sh` (§6 step 7), against the Strata checkout:

```
symbols 863 bad 1
src/cli/inspect.zig:134	dual_hidden_size
---
citations 416 bad 0 unresolved 0
```

The one bad symbol is outside the four files, and `symbols_bad` is `no_increase` against a previous
of 1. `line_citations` fell 110 → 108 and no comment in these files cites a line number.

Mutation pass, as the prompt gives it:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation2" a1a509423463ef290ccba814e8a2525f7276f76d
### Mutation: not applicable (no src/ or tests/ line changed since `a1a509423463` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
exit=0
```

Every line this round changed is a comment line, so the tool plants nothing and there is no
survivor to kill; nothing was added to `tests/equivalent_mutants.jsonl`.

## Concerns

- A comment-only diff gives the mutation gate nothing: the fitness table prints
  `mutation_runs -`, `mutation_score -` and `mutants_survived -` for this round and still says
  `all gates pass`. Any mutation evidence for this task can only come from the evaluator planting
  on the base's code around the swept comments.
- `rms_norm_test.zig` is left exactly as Appendix D delivered it (16 comment-only lines): its
  remaining comments are the file header, the epsilon note, the `recorded_epsilon` doc, and two why
  comments — "Bits, not values, …" and "The weight vector is operand `a` and the vector being
  normalized operand `b`, the order `rms_norm.c` writes them in. All three sections are f32, so
  each costs 4 bytes per element." The last one's third sentence is narration; its first two are the
  only note anywhere in the file that `rms_norm(made, vector, weight, eps)` takes its operands in
  the non-alphabetical order the record uses, so I kept the block whole rather than cut one
  sentence out of it.
- Kept-but-unverified base sentences in these files that no assert in the file pins: the `at`
  comments' arithmetic (`2 x `ladder_tail_step` = 0.02` is gone with its block;
  `hc_mix_test.zig`'s "stream 0 first, then 1, 2 and 3" for `build_hc_mix`, and the `volatile`-load
  and ulp-bound notes §4 names as must-stay, are base text I carried unchanged). If the evaluator
  wants them pinned, they belong to the next part of the sweep.
- The four files still hold 160 comment-only lines, and the other golden test files, `compare.zig`,
  `sample.zig`, `ops_table.zig` and `tests/golden/gen/*` are untouched as §9 says; the next task of
  the pair owns them.
