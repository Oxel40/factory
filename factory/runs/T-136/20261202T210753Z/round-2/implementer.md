# T-136 round 2 — implementer report

## Summary

Round 2 finished the implementation the round-1 gates had not reached (parse error,
unregistered file, assertion density). Work ran out of wall clock before the last test
failures in `src/ops/dot_floats.zig`'s own test section were fixed, so this round is
**not green**: `zig build` succeeds, `zig build test` exits 1 with two failing test
blocks in `src/ops/dot_floats.zig` (round 1's float tests, which never ran there before
because the file was not registered). No fitness run and no mutation pass were reached.

State of the plan:

* `src/ops/dot_k_quants.zig` — new: `dot_q4_k`, `dot_q5_k`, `dot_q6_k`, the shared
  `add_products`, the row guard `blocks_of`, the Q8_K block reader.
* `src/ops/dot_q8_0.zig` — new: `dot_q8_0`, `dot_q2_0`, its own `blocks_of`, plus two
  unit test blocks (one block / three identical / only the last block non-zero / three
  stored scales) with fixture writers.
* `src/ops/dot_floats.zig` — round 1's parse error (`///` attached to a test) is fixed;
  its two test blocks now run and **fail** (see Fitness).
* `src/quant/float.zig` — `bf16_to_f32` is now `pub`.
* `src/quant/k_quants.zig` — `ScaleMin`, `scale_min`, `scale_min_bytes` and `qh_bytes`
  are now `pub`; no body changed.
* `src/ops.zig` — re-exports the eight dots and `block_bytes` / `block_elements` from the
  size table, imports the three dot files, and registers all three in the area's test
  block.
* `tests/golden/compare.zig` — `MatvecSections` and `matvec_sections` moved here
  (`pub`); `tests/golden/matvec_test.zig` now calls `compare.matvec_sections`.

Not written: `tests/golden/vec_dot_test.zig` (the golden walk of all eight dots against
the `vec_dot` sections of `matvec.bin`, the byte-order test, the refusal test, and the
comptime check that the switch covers 8 of 13 formats and skips 5), and the unit tests
of the three K-quant dots. `build.zig` is unchanged, so the fifteenth golden root is
also missing.

## Files changed

`git diff --numstat` against the round-1 tree (`7fde040`):

```
5	0	src/ops.zig            (imports, re-exports, registrations)
```

plus the untracked new files `src/ops/dot_k_quants.zig` (~300 lines) and
`src/ops/dot_q8_0.zig` (~200 lines), and edits to `src/ops/dot_floats.zig`,
`src/quant/float.zig`, `src/quant/k_quants.zig`, `tests/golden/compare.zig` and
`tests/golden/matvec_test.zig`.

## Deviations from the plan

* `k_quants.scale_min_bytes` and `k_quants.qh_bytes` were also made `pub`, not only
  `ScaleMin` and `scale_min`: the K dots slice the 12-byte scale section and need
  Q5_K's `qs` offset (`2*2 + 12 + 32`), and writing those two numbers again in
  `dot_k_quants.zig` would be a second copy of the layout.
* `src/ops.zig` also re-exports `block_bytes` and `block_elements` from
  `gguf/tensor_type.zig`; the golden test the plan dictates needs one block of each
  format (weights and `vec_dot` type) to build its shifted windows and its refusal
  fixtures, and they were not reachable from `ops`.
* Plan §3's "seven source files" table is inconsistent with its own list of eight dots
  in three files (the plan's own text notes it); the three new files were written with
  the eight dots as the task states.

## Feedback addressed

Round 1's feedback is the fitness table alone (the evaluator did not run). Each failing
gate was addressed:

* `format` / `parse_errors` — the cause was `src/ops/dot_floats.zig:94`, a `///` doc
  comment attached to a `test` block ("documentation comments cannot be attached to
  tests"). Now a plain comment; `zig ast-check` passes on all three dot files and
  `zig build` succeeds.
* `referenced-files` / `registered-files` — `dot_floats.zig` is imported by `src/ops.zig`
  and registered in its area test block, as are the two new files.
* `assertion-density` (1.9914, needs 2.0) — the new source functions carry two asserts
  each where an input can reach them (per-lane int32/f32-exactness bounds in the three
  K dots, the per-block and per-group int32 bounds in `dot_q8_0` / `dot_q2_0`,
  `scales.len == groups` and `group_elements % product_lanes == 0` in `add_products`),
  with the layout invariants in `comptime` blocks. The measure was not re-run, so the
  gate is unverified.

## Fitness

Not run: `zig fmt`, `fitness/run.sh` and `mutate.sh` were never reached.

Measured in this session:

* `zig build` — succeeds.
* `zig build test` — exit 1. Two test blocks fail, both in `src/ops/dot_floats.zig`,
  both round 1 tests that only started running now that the file is registered:
  `dot_f32 reads one element, the last element of a row, and a row of several` panics on
  the fixture helper's own precondition (`f32_row(3, 1.0, weights[0..])` into a
  four-element array), and `dot_f16 and dot_bf16 read one element, the last, and a row
  of several` answers `7` where the test expects `36`.

## Concerns

* The two failing `dot_floats` fixtures must be fixed (size the arrays to the fixture,
  and check the F16/BF16 expected value against what the row actually holds) — nothing
  else in the tree fails.
* Until `tests/golden/vec_dot_test.zig` exists, **no test exercises any of the eight
  dots against the goldens**: the K-quant and Q8_0/Q2_0 implementations are unverified
  against `matvec.bin`, and the mutation pass will report survivors on every line of the
  two new files.
* `matvec.bin`'s `vec_dot` section holds exactly one row of the input vector, so plan
  §7's "the input row starting one block later in the section" runs past the section for
  every format; the byte-order test the plan wants has to shift one operand and cut the
  other to match its element count.
* `src/ops/dot_q8_0.zig`'s two test blocks are the only unit tests of the plan's three
  row shapes; the K-quant equivalents were not written.
