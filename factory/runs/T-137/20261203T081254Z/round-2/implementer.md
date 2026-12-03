# T-137 round 2 — implementer report

Stopped at the orchestrator's stop-editing line (3603 s). Two gates fail; the product work is
done and the golden bit-for-bit test passes. Everything below is measured in this session.

## Summary

**The IQ dot ports are complete and bit-exact against ggml.** The blocker from round 1 was a real
product bug, found and fixed: `dot_iq4_xs_q8_K` read the *first* 16 code bytes of the block for
every one of its eight sub-blocks, where ggml's
`ggml_vec_dot_iq4_xs_q8_K_generic` (`ggml-cpu/quants.c`) advances `qs += 16` per sub-block. The fix
(`src/ops/vec_dot_iq.zig`) is one index term:

```zig
row[at + iq4_xs_quants_at + iq4_quant_bytes * sub + index]  // was: row[at + iq4_xs_quants_at + index]
```

After that, `the thirteen vec_dot ports write ggml's half of their matvec cases bit for bit` in
`tests/golden/matvec_test.zig` passes: all five IQ ports (`iq4_nl`, `iq4_xs`, `iq3_xxs`, `iq3_s`,
`iq2_s`) reproduce ggml's half of every `tests/golden/ops/matvec.bin` case, and the previously
mismatching `iq4_xs` rows now answer ggml's bits (row 0 `bed9f3de`, row 1 `3ec2abfc`,
row 2 `bde156e2`).

Also done this round, all of it from round 1's feedback:

- Integer-bound constants corrected from measured grid maxima instead of the round-1 guess
  (`iq3xxs_byte_max = 62`, `iq3s_byte_max = 15`, `iq2_byte_max = 43`; the round-1
  `iq3_byte_max = 49` was both too small for `iq3xxs_grid` and wrong for `iq3s_grid`), and each
  group-sum bound now includes the input quant magnitude (`input_quant_max`).
- Those maxima are pinned at comptime by scans of `tables.iq3xxs_grid`, `tables.iq3s_grid`,
  `tables.iq2s_grid` and `iq4.kvalues_iq4nl`, plus
  `assert(input_quant_max == @as(i32, std.math.maxInt(i8)))`. The scans need
  `@setEvalBranchQuota(100_000)` (without it: `evaluation exceeded 1000 backwards branches`).
- Extra mutation-killing tests: sub-block 3 is priced by its own code bytes, scale fields, `qh`
  byte and sign bytes (IQ4_XS with an asymmetric scale code so the byte cannot be read at
  sub-block 0 for the same answer); the two-block row test now doubles the *second input block's*
  quants (`twos_nl`, `twos_k`) so a dot that read block 0's input twice answers half.
- Test-helper builders in `src/ops/vec_dot_iq.zig` shortened to the analyzer's density floor;
  over-long lines wrapped.

Not done: two fitness gates (below), and the mutation pass, which I did not reach.

## Files changed

`git diff --numstat 038896326ad712a2bf8f9045256303bb2b6f9a41` (the task base, which precedes round
1's product files, so it also counts round 1's work; pasted output):

```
7	0	src/ops.zig
887	0	src/ops/vec_dot_iq.zig
5	5	src/ops/vec_dot_k_quants.zig
3	3	src/ops/vec_dot_q8_0.zig
4	4	src/quant/iq4.zig
17	5	tests/golden/matvec_test.zig
```

The two files this round's edits fell on are `src/ops/vec_dot_iq.zig` and
`tests/golden/matvec_test.zig` — `git status --porcelain` shows exactly those two as modified, plus
the untracked `factory/runs/T-137/20261203T081254Z/round-2/` holding this report. No probe or
scratch file was left in the worktree; every diagnostic ran in `$TMPDIR` or was removed from the
file before the final `zig fmt`.

## Deviations from the plan

None. (Round 1's deviations stand; this round changed no plan instruction.)

## Feedback addressed

Round 1's feedback items, as far as I got:

1. **`iq4_xs` golden mismatch / the matvec port test failing** — fixed at the root cause above;
   the test passes.
2. **IQ3 bound constants asserted too small** — replaced with measured grid maxima, pinned by
   comptime scans of the grids themselves.
3. **`assert_density` below 2** — now `2.028747433264887` (threshold `>= 2`, previous
   `2.0020964360587`): passes.
4. **`fmt_ok`** — passes (`zig fmt src build.zig tests` exit 0, `fmt_ok 1 == 1 pass`).
5. **Mutation survivors** — see Fitness: the pass never ran this round.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → exit 1, header
`### Fitness: GATES FAILING`. The two failing rows:

```
| tests | test_ok | 0 | == 1 | 1 | yes | **FAIL** |
| line-length | line_length_max | 102 | <= 100 | 100 | yes | **FAIL** |
```

Passing rows (measured, same run): `build` ok; `format` `fmt_ok 1 == 1`;
`assertion-density` `2.028747433264887 >= 2`; `tests-never-shrink` `tests 723` vs previous `713`;
`tests-releasesafe` ok; `explicit-int-sizes` `usize_count 0`; `function-length`
(`fn_lines_max` within threshold); layering / import-cycle / `referenced-files` /
`registered-files` ok; `allocation-failure-tests` `alloc_untested_files 0`;
`fuzz-tests-never-shrink` `fuzz_tests 6`; `forward-check` ok (the layer-by-layer table against
the capture, `routes: 48, matching the capture in order: 0`);
`no-surviving-mutants` `mutants_survived -` — the dash means the mutation pass did not run (the
prompt's `mutate.sh` line was never reached; see Concerns).

`zig build` exit 0. `zig fmt src build.zig tests` exit 0. `zig build test` exit 1:

```
Build Summary: 29/31 steps succeeded (1 failed); 874/875 tests passed (1 crashed)
error: 'ops.vec_dot_iq.test.sub-block 3 is priced by its own code bytes, scale fields, qh byte and
sign bytes' terminated with signal ABRT
```

**Diagnosis, measured, not inferred:** running that same compiled test binary by itself answers
`bin=0` (all 875 tests pass, no abort). The ABRT traces the runner attributes to my test are the
fork children of `dot_refuses` in `vec_dot_float.zig:119` and `vec_dot_k_quants.zig:553` — their
panics (`assert(row.len % f32_bytes == 0)`, `assert(row.len == input.len)`,
`assert(row.len % iq4_nl_block_bytes == 0)`) are the *expected* death those helpers deliberately
cause by forking. `src/ops/vec_dot_iq.zig`'s refusal test adds 10 such forks to every test binary
that imports `ops`, and the runner then reports one of those children as the status of whichever
test is running. The two stray verdict lines in the same log (`expected error.TooManyExperts,
found void`, `expected 1, found 2`) belong to other modules' tests in the same binary and show the
same mis-attribution.

The last edit before this report reduced my file's refusal pairs from 15 to 10 (two per entry
point: cut row, and a row of two weight blocks with one input block — the `&[_]u8{}` empty-input
pairs duplicate the input-count guard). That reduction is in the tree; the run above already
included it, and it did not clear the gate.

`line_length_max 102`: the remaining over-length lines are all comments or assert tails in
`src/ops/vec_dot_iq.zig`, listed by
`awk 'length > 100 {printf "%s:%d %d\n", FILENAME, FNR, length}'` as
317, 340, 385, 423, 478, 656, 738, 746 (102), 755, 756, 778 (102), 804, 811 — each 101–102
columns. Wrapping them is a mechanical edit I did not reach inside the cap.

## Concerns

1. **`test_ok` is the gate that matters and it is a harness collision, not a wrong value.** The
   cheapest way through is not fewer assertions: `dot_refuses`'s fork-then-die pattern is already
   unsafe next to Zig 0.17's `--listen=-` test runner, and my file is the third test area to use
   it. A fix in `vec_dot_float.zig`/`vec_dot_k_quants.zig` (have the child report through a pipe
   or `exit_group(1)` on refusal instead of dying on the assert) would make every area's refusal
   test safe at once; I did not have time to attempt it, and it touches files whose round-1 form
   the plan did not ask me to change.
2. **No mutation pass this round.** `mutants_survived -` in the table means the gate did not run;
   the survivors round 1 listed are therefore unaddressed, even though the new fixtures (distinct
   second input block, sub-block-3 bytes with an asymmetric IQ4_XS scale code) were written
   specifically to kill the ones the feedback named.
3. **`line_length_max` 102** is a 1–2 column overhang on 13 comment/assert lines in one file; the
   wrap is safe and mechanical.
4. The new sub-block-3 expected values are derived arithmetic
   (`786_429.0 = 31 * -3997 + 7 * -32 * -4064`, `278.0 = 7*32 + 26 + 7*4`,
   `254.0 = 8*32 - 2`, `269.0 = 0.125 * (8*256 + 168 - 64)`); the test passes when the binary runs
   alone, but no mutation pass has yet shown that each of those literals pins the offset it
   claims.
