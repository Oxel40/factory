# T-058 round 1 — implementer

## Summary

`src/ops/matvec.zig` is the reference matvec: each row of a quantized tensor is dequantized with
`quant/dequantize.zig`'s `dequantize_rows` into the caller's one-row scratch window, the products
are taken in `f64`, summed in index order, and the sum is rounded to `f32` once — the arithmetic
`tests/golden/gen/ops.c`'s `exact_dots` performs. Its signature is the task's unchanged:
`pub fn matvec(out: []f32, tensor: Tensor, first_row: u64, x: []const f32, scratch: []f32) !void`,
no allocation, six guards in the plan's order (`NotWholeRows`, the row price's
`NotBlockAligned`/`TooManyElements`, `VectorLengthMismatch` with `!=`, `ScratchTooSmall`, then two
`RowOutOfRange` bounds measured against `tensor.data.len / row_bytes`, never `dimensions[1]`).
The file is Appendix A pasted whole (386 lines, 11 `test` blocks); `src/ops.zig` is Appendix B;
`build.zig` got Appendix C's hunk via `git apply`; `tests/golden/sample.zig` line 164 is now
`pub const Case = struct {`; and Appendix D's block is appended to `tests/golden/ops_test.zig`
after the SwiGLU test, with the three lines the plan's own arithmetic implies in front of it
(see Deviations).

Every §6 `Check:` line was run and matched:

```
$ wc -l src/ops/matvec.zig            → 386 src/ops/matvec.zig
$ grep -n 'addImport("quant"' build.zig
62:    golden_tests.root_module.addImport("quant", quant_module);
74:    dequantize_tests.root_module.addImport("quant", quant_module);
103:    ops_tests.root_module.addImport("quant", ops_module);
$ grep -n 'pub const Case = struct' tests/golden/sample.zig
164:pub const Case = struct {
$ wc -l tests/golden/ops_test.zig     → 1069 tests/golden/ops_test.zig
$ zig fmt src tests build.zig         → (no output), exit 0
$ grep -c '^test ' src/ops/matvec.zig → 11
$ awk 'NR>=837' tests/golden/ops_test.zig | grep -c '^test ' → 3
```

§6.9's analyzer call (whole tree) printed exactly the predicted metrics:

```
{"files":37,"functions":190,"tests":278,"loc":14358,"fn_lines_max":48,"line_length_max":100,
 "asserts":323,"assert_density":2.0709677419354837,"density_functions":155,"usize_count":0,
 "todo_count":0,"history_refs":0,"vacuous_asserts":0,"layer_violations":0,"import_cycles":0,
 "allocation_sites":3,"fuzz_tests":5,"unreferenced_files":0,"unregistered_files":0}
```

## Files changed

`git diff --numstat` plus the untracked new file:

```
6	1	build.zig
13	0	src/ops.zig
241	5	tests/golden/ops_test.zig
1	1	tests/golden/sample.zig
?? src/ops/matvec.zig   (386 lines, new)
```

- `src/ops/matvec.zig` — new: the op, its guards, `f64` dot, six `comptime`/fixture pins and 11
  unit tests, all pinned against `unwritten = @bitCast(@as(u32, 0xFFFF_FFFF))`.
- `src/ops.zig` — re-exports `Tensor`, `TensorType`, `row_bytes`, `from_u32` and `matvec`, and
  names the new file in its `test` block.
- `build.zig` — `ops_tests.root_module.addImport("quant", ops_module)` (was `quant_module`),
  with the plan's five-line comment: `src/ops/matvec.zig` path-imports `src/quant/dequantize.zig`
  and `src/gguf/tensor_type.zig`, so those would sit in two modules. The other two `quant`
  imports still point at `quant_module`.
- `tests/golden/sample.zig` — `Case` made `pub` (one word).
- `tests/golden/ops_test.zig` — three golden tests over `matvec.bin` (bit-for-bit against the
  exact half; ggml's half within the per-format bound table `matvec_bounds`, whose five figures
  match `tests/golden/ops/README.md:76-80`; and the three refusals on each golden case), the
  helpers `matvec_operand_a`, `matvec_sections`, `largest_relative_difference`, the two
  `@import("ops")` names the block needs, and the file's `//!` header corrected (Deviation 2).

## Deviations from the plan

1. **Appendix D's paste is 233 lines; §3 and §6.5 need a 236-line append that lands on
   `wc -l 1069` and `awk 'NR>=837' … == 3`.** The pasted block uses two names the file does not
   hold — `Tensor` (return type of `matvec_operand_a`) and `matvec` (the op the three tests call) —
   and §4.2 says `ops.zig` re-exports "`Tensor` for the new test helpers". So the three lines the
   plan's own arithmetic implies were added between the SwiGLU test's `}` and the block: a blank
   line, then

   ```zig
   const Tensor = @import("ops").Tensor; // the tensor pair `matvec` is handed, from `src/ops.zig`
   const matvec = @import("ops").matvec; // the third op of the area: `src/ops/matvec.zig`
   ```

   With them the two checks print `1069` and `3` as predicted; without them the file does not
   compile. The plan gives no body for these lines, so their wording is mine.
2. **`tests/golden/ops_test.zig`'s header prose went false with this op, so six `//!` lines were
   rewritten** (hence `241 5` where §6.8 predicted `236 0`). The file said "`rms_norm.bin` and
   `swiglu.bin` are the two op files whose op has a file in `src/ops/`, so the two tests at the end
   of this file …" and "`matvec.bin` is the golden of the one op that `src/ops/` does not have
   yet." Both are false now that `src/ops/matvec.zig` exists. The replacement names all three ops
   and says what each comparison pins (RMSNorm bit for bit, matvec bit for bit against the exact
   half and within the README's bound against ggml's half, SwiGLU within the ulp bound). Line
   count is unchanged at 1069; other §6.8 rows match the prediction.
3. **Two plan-dictated comments in Appendix A were false as written and were fixed.**
   - The `//!` header described `exact_dots` as summing "`sum += (double) scratch[element] *
     (double) x[element];` over `element` in `[0, rows)`". That loop runs over the row's elements,
     not over rows (`tests/golden/gen/ops.c:369-372`: `for (uint32_t element = 0; element <
     vector_elements; ++element)`, the `row` loop being `[0, rows)`). Now: "for every `element` of
     a row,".
   - The `x`-length test commented "a guard that only refused the short side would take the long
     vector and dot the first eight of it, which is the value the test below would accept." The
     test below does not accept it: it asserts `untouched(&made)`, and the weakening writes
     `made[0]`. Now: "a guard that refused only the short side would answer the long vector with
     row 0's dot, 36.0, and both the second refusal below and the untouched buffer would catch
     that it was taken." (row 0 of `counted` is 1..8, the long vector is nine 1.0s, so the dot of
     its first eight is 36.0).
4. **Plan §9 says "No mutation run of any kind by the implementer"; my prompt ordered one**, so
   exactly one pass was run, with `FITNESS_MUTATION_BASE` and the task's base — not a whole-tree
   pass, and not backgrounded. The prompt's instruction wins.
5. `zig fmt` removed one blank line the Appendix D paste carried between `matvec_sections`'s
   signature and its body; `fmt_ok` is 1, so the pasted text was otherwise already formatted.

No test was deleted, weakened or added beyond the plan's §Tests list; nothing outside
`src/`, `tests/`, `build.zig` was touched.

## Fitness

```
zig build            exit 0, no output
zig build test       exit 0
zig fmt src tests build.zig   exit 0, no output
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` (with the mutation base) printed
`### Fitness: all gates pass` — every gate `pass`, exit 0:

```
build_ok 1, test_ok 1, fmt_ok 1, fn_lines_max 48 (<=70), line_length_max 100 (<=100),
assert_density 2.0709677419354837 (>=2), recursive_fns 0, unbounded_loops 0, swallowed_errors 0,
vacuous_asserts 0, dependencies 0, parse_errors 0, tests 278 (no_decrease, previous 264),
usize_count 0, allocation_sites 3, layer_violations 0, import_cycles 0, unlisted_areas 0,
unreferenced_files 0, unregistered_files 0, history_refs 0, inspect_real_ok 1, todo_count 0,
alloc_untested_files 0, fuzz_tests 5, fuzz_ok 1, fuzz_edges 675, mutation_score 1,
mutation_ok 1, mutants_survived 0, mutants_equivalent 0, loc 14358
```

Mutation pass:

```
### Mutation: 28 of 28 mutants killed (lines changed since `b5403b7c8baf`)

3 did not compile and count for nothing; 22 s.

No mutant survived.
```

`mutants_generated 31, mutants_planted 28, mutants_killed 28, mutants_survived 0,
mutants_equivalent 0, mutants_invalid 3`. No equivalent-mutant claim was made, so
`tests/equivalent_mutants.jsonl` was not written.

## Concerns

- **The five bound constants are tied to this ggml build.** `matvec_bounds` pins each format's
  README figure to half the width of its last printed digit (`expectApproxEqAbs`), which is what
  stops the bound going slack; regenerating the goldens with another ggml would require those five
  `relative_max` values to be re-measured. The test prints the format and both numbers when they
  disagree.
- **`assert_density` fell from 2.114 to 2.071.** Still above the 2.0 floor, and §8 predicted this
  exactly (the new file's op body carries one assert and the new test helpers one or two each),
  but a later op-heavy change has less headroom than before.
- **The row bound comes from `tensor.data`, not `dimensions[1]`** — as `dequantize_rows` does, and
  as unit test 11 pins. A caller that hands a truncated window of a tensor therefore gets a
  shorter tensor rather than the declared one; that is the documented behaviour, but M5's kernels
  will have to keep the same reading.
- One `zig build test` run printed a `failed command: … --listen=-` line while exiting 0 (a CLI
  test binary writing its usage text to stderr). Every run whose exit code was checked was 0, and
  the fitness run reports `test_ok 1`.
- The op is never called by product code yet (`src/cli/`, `src/model/` unchanged, per §9), so its
  only reach is through the `ops` module root and the golden tests; the plan puts the callers in
  M5.
