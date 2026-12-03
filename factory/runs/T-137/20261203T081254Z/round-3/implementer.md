# T-137 round 3 — implementer

## Summary

Round 2 failed two gates, so the evaluator never ran. Both are fixed, and the mutation pass now
runs.

**1. `tests` (`test_ok 0`).** The crash is the `assert` at round 2's `src/ops/vec_dot_iq.zig:818` —
`round-2/feedback.md:126` prints that frame, in the test *"sub-block 3 is priced by its own code
bytes, scale fields, qh byte and sign bytes"*. Its IQ4_XS fixture wrote `xs_l[3] = 63`.
`iq4.scale_code` (`src/quant/iq4.zig:128`) reads `scales_l[index / 2]` at nibble
`scale_low_bits * (index % 2)`, so byte 3's **low** nibble is sub-block **6**'s low half, not
sub-block 3's: sub-block 3 kept scale code 0 and the dot answered a different number than the
asserted `786_429.0`. The fixture now sets what that test's own comment states ("sub-block 3 is the
high nibble of the 2nd byte and bits 6 and 7") — `xs_l[1] = 0xF0` and `xs_h: u16 = 0x00C0`, which
`scale_code` turns into code 63 (scale `63 - 32 = 31`) for sub-block 3 and code 0 (scale `-32`) for
the other seven. The test's later 127-case pair still answers `0x8000_0000`: every sub-block's code
is 0 or 63 there, and the sub-block sums cancel.

Measured in a `$TMPDIR` copy with a cold cache, one `zig build test` each (`--summary all`):

```
HEAD's vec_dot_iq.zig:  Build Summary: 29/31 steps succeeded (1 failed); 874/875 tests passed (1 crashed)   EXIT 1
round 3's vec_dot_iq.zig: Build Summary: 31/31 steps succeeded; 875/875 tests passed                        EXIT 0
```

**2. `line-length` (`line_length_max 102`).** HEAD's `src/ops/vec_dot_iq.zig` held 13 lines over 100
columns (`git show HEAD:src/ops/vec_dot_iq.zig | awk 'length>100 {c++} END {print "count "c}'` →
`count 13`; the longest is line 746 at 102, which `round-2/feedback.md:61` names). They are
re-wrapped by hand, no text changed: `awk 'length>100' src/ops/vec_dot_iq.zig` prints nothing and
the file's max is `100`. The gate now reports `line_length_max 100` against `<= 100`.

**3. `pub-documented`.** `pub const Dot` in `src/ops/vec_dot_k_quants.zig` became `pub` in this task
with no doc comment; it now has one, and `pub_undocumented` is back at the base value `20`.

**4. Mutation** was never run in rounds 1-2. Numbers below.

## Files changed

Whole task (rounds 1-3) against the task base:

```
7	0	src/ops.zig
893	0	src/ops/vec_dot_iq.zig
7	5	src/ops/vec_dot_k_quants.zig
3	3	src/ops/vec_dot_q8_0.zig
4	4	src/quant/iq4.zig
2	0	tests/equivalent_mutants.jsonl
17	5	tests/golden/matvec_test.zig
```

Round 3 alone (`git diff --numstat HEAD`):

```
38	32	src/ops/vec_dot_iq.zig
2	0	src/ops/vec_dot_k_quants.zig
2	0	tests/equivalent_mutants.jsonl
```

## Deviations from the plan

- The IQ4_XS fixture bytes above came from the plan's Appendix A paste, which the orchestrator
  applied in round 1; that paste is not in the tree
  (`grep -rn "xs_l\[3\]" factory/runs/T-137/20261203T081254Z/` prints nothing), so the deviation is
  recorded against the shipped code rather than a plan line. Case name, expected value and comment
  are kept; only the two fixture bytes changed.
- The same paste carried the 13 lines over 100 columns, which the `line-length` gate refuses. They
  are re-wrapped; no token changed.
- Round 2 already recorded, and this round keeps: Appendix A's `dot_iq4_xs_q8_K` body read
  `row[at + iq4_xs_quants_at + index]`, which prices every sub-block from sub-block 0's 16 code
  bytes. The shipped code keeps ggml's `qs += 16` stride,
  `row[at + iq4_xs_quants_at + iq4_quant_bytes * sub + index]` (`src/ops/vec_dot_iq.zig:365`).

## Feedback addressed

Round-2 feedback is "The evaluator did not run: fix these first" plus the fitness table. Its two
failing gates are both fixed, with the measurements in *Summary* above:

- `tests | test_ok | 0` → `1` (`875/875 tests passed`, cold cache, exit 0)
- `line-length | line_length_max | 102` → `100`

Round 1's feedback also listed 21 surviving mutants; this round is the first to run the pass, so
they are covered under *Mutation* below.

## Fitness

```
### Fitness: all gates pass
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.028747433264887 | >= 2 | 2.0020964360587 | yes | pass |
| tests-never-shrink | tests | 723 | no_decrease - | 713 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
```

`zig fmt --check src build.zig tests` → `FMT_CLEAN`. `zig build test` → exit 0.
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` → exit 0, `### Fitness: all gates pass`,
51 rows `pass`, no `FAIL`.

## Mutation

The pass named in the prompt, against the task base
(`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 fitness/mutate.sh . "$TMPDIR/mutation" 03889632…`):

```
### Mutation: 36 of 38 mutants killed (lines changed since `038896326ad7`)

20 did not compile and count for nothing; 604 s. Only the first 58 of 300 ran.
```

Both survivors are at `src/ops/vec_dot_iq.zig:314` (`weight_scale`), and both are claimed as
equivalent in `tests/equivalent_mutants.jsonl` (appended, 41 → 43 lines):

- arithmetic: `row[at + d_at ..]` → `row[at - d_at ..]`
- operand: `row[at + d_at ..]` → `row[at ..]`

`d_at` is the declared field offset `const d_at: u32 = 0;` (`src/ops/vec_dot_iq.zig:67`), so the
three spellings denote the same byte index for every row and `at`; a script matched both claims'
`original`/`mutated` text against the run's own survivor records
(`claim match … arithmetic`, `claim match … operand`). The same pair is round 1's survivor at its
line 275.

The 600 s budget stopped inside `vec_dot_iq.zig` at line 314, so 242 of the 300 mutants — all in
the five dot bodies, lines 315-530 — were never planted. I planted 34 representatives by hand in a
`$TMPDIR` copy (warm cache, one `zig build test` per plant, restore after each): 30 in
`vec_dot_iq.zig` lines 326-527 and the 4 mutants on the changed lines of
`vec_dot_k_quants.zig`, `vec_dot_q8_0.zig` and `iq4.zig`. All 34 were killed:

```
KILLED control: block index not scaled            line  326 operand
KILLED IQ4_NL drops the quants offset             line  331 operand
KILLED IQ4_XS scales_h read big-endian            line  356 endian
KILLED IQ4_XS quant stride without sub            line  365 operand
KILLED IQ4_XS input stride without index          line  368 operand
KILLED IQ3_XXS aux read big-endian                line  396 endian
KILLED IQ3_XXS scale field shifted left           line  397 shift
KILLED IQ3_XXS sign code shifted left             line  401 shift
KILLED IQ3_XXS code stride without pair count     line  403 operand
KILLED IQ3_XXS second grid byte off by one        line  407 operand
KILLED IQ3_XXS scale loses the +1                 line  415 operand
KILLED IQ3_S scale byte per sub-block, not pair   line  438 operand
KILLED IQ3_S high nibble shifted left             line  440 shift
KILLED IQ3_S qh always sub 0                      line  442 operand
KILLED IQ3_S code stride without pair count       line  445 operand
KILLED IQ3_S second code byte dropped             line  450 operand
KILLED IQ3_S first code byte dropped              line  457 operand
KILLED IQ3_S qh bit for the second pair           line  459 operand
KILLED IQ3_S sign stride without pair count       line  465 operand
KILLED IQ3_S drops the per-sub-block scale        line  469 operand
KILLED IQ2_S qh always sub 0                      line  493 operand
KILLED IQ2_S scales always sub 0                  line  494 operand
KILLED IQ2_S code index stride dropped            line  498 operand
KILLED IQ2_S code read at block start             line  501 operand
KILLED IQ2_S signs read at block start            line  512 operand
KILLED IQ2_S jrange boundary weakened             line  514 boundary
KILLED IQ2_S first scale formula                  line  518 operand
KILLED IQ2_S second scale shifted left            line  519 shift
KILLED IQ2_S second sum dropped                   line  522 operand
KILLED IQ2_S drops the row sum                    line  527 operand
KILLED other changed file                         line   40 limit   (vec_dot_k_quants.zig)
KILLED other changed file                         line   19 limit   (vec_dot_q8_0.zig)
KILLED other changed file                         line   59 limit   (src/quant/iq4.zig)
KILLED other changed file                         line   62 limit   (src/quant/iq4.zig)
elapsed 402 s
```

The three other test files' changed lines generate no mutants: `analyzer --mutants` over the
changed lines of `src/ops.zig` and `tests/golden/matvec_test.zig` prints 0 for each.

## Concerns

- 242 mutants in the five dot bodies remain unplanted by the tool at a 600 s budget (the 300
  generated would need roughly 3 000 s). My hand batch samples each family there, but not every
  site: e.g. `const y_at: u64 = block * q8_k_block_bytes;` at 350/391/434/489 and
  `weight_scale(row, at) * q8_k.q8k_scale(input, y_at)` at 351/392/435/490 are shapes I killed only
  at their IQ4_NL twin (326, 331). The round's own pass with a larger budget may name one.
- `zig build test` prints `failed command:` plus a panic trace even when the tree is green: a green
  cold run printed 36 `panic: reached unreachable code` traces, all from `dot_refuses`' forked child
  dying, and ended `Build Summary: 31/31 steps succeeded; 875/875 tests passed` with exit 0. That
  shape predates this task (`src/ops/vec_dot_float.zig:119` has its own `dot_refuses`), and it is
  why the round-2 report read the tests as passing: the summary line, not the traces, is the verdict.
