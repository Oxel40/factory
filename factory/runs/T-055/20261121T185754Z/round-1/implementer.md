# T-055, round 1 — implementer

## Summary

The task's run — `fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/dequantize.zig`, which counts every
line of that file as changed — planted 26 mutants and left 2 survivors on the unedited tree. Both are
now handled: one is killed by two new `expectEqual` pins in an existing test, one is claimed in
`tests/equivalent_mutants.jsonl`. No product line changed.

Survivors before the change (step 1, on the unedited tree; `FACTORY_STATE="$TMPDIR/state"
fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/dequantize.zig`, exit 0):

```markdown
### Mutation: 24 of 26 mutants killed (all of `src/quant/dequantize.zig`)

7 did not compile and count for nothing; 98 s.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/quant/dequantize.zig:126` arithmetic: `const run_end: u64 = @intFromPtr(blocks.ptr) + @as(u64, blocks.len);` → `const run_end: u64 = @intFromPtr(blocks.ptr) - @as(u64, blocks.len);`
- `src/quant/dequantize.zig:417` limit: `const padding_fill: u8 = 0xEE; // what fills that gap and nothing else in the data section` → `const padding_fill: u8 = 239; // what fills that gap and nothing else in the data section`
```

### The kill — `:417 limit` (`padding_fill` 0xEE → 239)

Two pins added to `test "the first row, the middle row and the last row of a Q8_0 tensor come from
their own bytes"`, after the existing fixture-shape block (base line 572):

```zig
    const gap_first: u8 = fixture.file.bytes[fixture_data_start + attn_bytes]; // file byte 332
    const gap_last: u8 = fixture.file.bytes[fixture_data_start + norm_offset - 1]; // file byte 351
    try std.testing.expectEqual(@as(u8, 0xEE), gap_first);
    try std.testing.expectEqual(@as(u8, 0xEE), gap_last);
```

The indexes: `fixture_data_start + attn_bytes` = 128 + 204 = 332, and
`fixture_data_start + norm_offset - 1` = 128 + 224 − 1 = 351, so the two bytes are the ends of the
half-open gap 332..352, which is 352 − 332 = 20 = `padding_bytes` (`assert(padding_bytes == 20)` is
already in the file's `comptime` block, `assert(fixture_data_start == 128)` and
`assert(norm_offset …)` its neighbours).

Why a literal and not the constant kills the mutant: the `limit` mutant moves `padding_fill` to 239,
the writer's `@memset(target[attn_bytes..norm_offset], padding_fill)` then fills the gap with 239, and
the writer's own `assert(target[attn_bytes] == padding_fill)` compares the byte against the *mutated*
constant, so it still holds. The pins above compare a byte read out of the finished file against the
literal `0xEE` — a second source for the value with no shared constant — and they fail. The two ends
matter, not one byte: a gap of 19 or 21 bytes, or a `norm` section starting one byte early, moves
`gap_last` while leaving a pin somewhere inside the gap green.

The pins read `fixture.file.bytes` (what `gguf/file.zig` was handed), not the writer's `data` buffer,
so they also depend on the builder's `data_start` rounding and `finish(alignment, data)` copy — the
`fixture.file.data_start` and `fixture.file.bytes.len` pins directly above are what close that chain.

### The claim — `:126 arithmetic` (`run_end = ptr + len` → `ptr - len`)

Appended as the 6th line of `tests/equivalent_mutants.jsonl`, its `original` and `mutated` texts taken
out of the run's own JSON rather than retyped — verified byte-for-byte: the plan's line and the
survivor entry agree under `jq -c '{file,operator,original,mutated}'` (`diff` of the two printed
nothing). The run then reads it back and prints it as `Claimed equivalent`.

The reason's three claims, each re-measured in this session:

1. The two `RowOutOfRange` guards (lines 116 and 119) leave `first_byte + run_bytes <= data_bytes`:
   `first_row <= rows_in_data` bounds `first_byte = first_row * row_stride_bytes`, and
   `rows <= left_bytes / row_stride_bytes` gives `run_bytes <= data_bytes − first_byte`.
2. A run one byte longer never reaches line 128 — it dies at line 123's bounds-checked slice.
   Measured in a copy under `$TMPDIR/hand` (never the worktree) with line 122 changed to
   `const run_end_byte: u64 = first_byte + run_bytes + 1;`, `zig build test` exit 1:

   ```
   thread 2474995 panic: index out of bounds: index 205, len 204
   thread 2475002 panic: index out of bounds: index 69, len 68
   ...
   Build Summary: 7/9 steps succeeded (1 failed); 257/266 tests passed (2 failed, 7 crashed)
   ```

   (The `index 205, len 204` one is `attn.weight`'s 204-byte `data`; `index 69, len 68` is the
   68-byte window of the "rows of the bytes handed with it" test.)
3. The mutant changes only the local `run_end`, whose sole reader is `assert(run_end <= data_end)`:
   subtracting the length instead of adding it stays below `data_end` for any pointer a slice can
   carry, so both versions compare a relation true of every input. The run confirms the mutant is
   behaviour-free: with it planted, all 266 tests still ran and passed (that is why it survived).

### The `@divExact` finding (not claimed, per §2)

T-038's other judged-equivalent mutant, `@divExact(out_elements, row_elements)` → `/` at line 111, is
not a survivor of this run and no claim was written for it, because the tool never plants it.
Evidence — the analyzer asked for every mutant it can generate for the whole file
(`"$TMPDIR/state/analyzer/bin/analyzer" --mutants "$PWD/src/quant/dequantize.zig"`, 33 generated):

```
$ jq -c 'select(.line==111)' all_mutants.jsonl          # prints nothing
$ grep -c 'divExact' all_mutants.jsonl
0
$ jq -r '.operator' all_mutants.jsonl | sort | uniq -c
      8 arithmetic
      2 boundary
      4 guard-delete
      7 limit
      1 logic
      3 negate
      7 operand
      1 statement-delete
```

Line 111 is `    const rows: u64 = @divExact(out_elements, row_elements);` — a builtin call, which no
operator in `fitness/analyzer/src/mutants.zig` touches (its switch rewrites comparison operators,
`+ - * /` between binary operands, integer literals for `limit`/`mask`/`shift-amount`, endian names,
boolean literals, whole guards and whole statements). A claim whose texts no survivor line can print
would be inert bytes in a reviewed file, so the equivalence is recorded here instead.

## Files changed

```
$ git diff --numstat HEAD -- src tests
9	0	src/quant/dequantize.zig
1	0	tests/equivalent_mutants.jsonl
```

- `src/quant/dequantize.zig` — 8 lines inside the `test "the first row, …"` block (base line 555),
  plus the blank separating them; 832 → 841 lines. Product code, the asserts at lines 113/128, the
  fixture byte map and `padding_fill` itself are untouched (`padding_fill` is still `0xEE`).
- `tests/equivalent_mutants.jsonl` — one claim line appended, 5 → 6 lines;
  `git diff HEAD -- tests/equivalent_mutants.jsonl | grep -c '^-[^-]'` prints `0`, and
  `jq -e -s 'all(.[]; …all six string fields…)'` over the non-blank lines prints `true`.

Nothing else: no new file, no `build.zig` change, nothing under `fitness/`, no new `test` declaration
(`tests` stays 252).

## Deviations from the plan

1. **One comment clause rewritten.** Appendix A dictated
   `// as the constant the writer fills with: the writer's byte asserts read that constant, so a`.
   That states a count that is false: `write_fixture_data` has four byte-level asserts
   (`0x42`, `0x3F`, `0x43` and the gap one) and only one of them,
   `assert(target[attn_bytes] == padding_fill)`, reads the constant. Shipped line 575 reads
   `// as the constant the writer fills with: its own assert on that byte reads the constant, so a`
   (98 columns). Everything else in Appendix A is byte-for-byte as given; the kill does not depend on
   the wording — the named run was re-run after the reword and is quoted below.
2. **`fuzz_edges` differs from §8's prediction.** §8 predicted 615; the full fitness runs on the
   patched tree printed `618` and then `642` (previous history value `616`). It is a `track` function,
   not a gate, and the fuzzer is random — `fuzz_ok` was 1 in both runs. Every other metric matches the
   prediction exactly (see `## Fitness`).
3. **The named mutation run was run three times**, not the plan's two (steps 1 and 4): once on the
   unedited tree, once after the insertion and claim, and once more after the comment reword of
   deviation 1, so the numbers in this report come from the tree as shipped. Each took 98–102 s, each
   in the foreground with its own `timeout`; no whole-tree run, no backgrounded pass.

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

`zig build` exit 0; `zig build test` exit 0 (the `failed command: … --listen=-` line is the test
artifact's stderr, not a failure — exit code read each time); `zig fmt --check src tests build.zig`
prints nothing, exit 0; `awk 'length > 100' src/quant/dequantize.zig` prints nothing (longest new line
99).

`FITNESS_MUTATION_BASE=12af52b3d177b2b14f1f1a61d4417f99eac6e544 /home/erik/factory/fitness/run.sh .
"$TMPDIR/fitness2"` → `### Fitness: all gates pass`, exit 0, `"pass": true`. Every gate in the table
reads `pass`; the metrics line:

```json
{"files":33,"functions":175,"tests":252,"loc":13289,"fn_lines_max":48,"line_length_max":100,"asserts":306,"assert_density":2.125874125874126,"density_functions":143,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":3,"vacuous_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":5,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":1,"fuzz_ok":1,"fuzz_edges":642,"mutants_planted":0,"mutants_killed":0,"mutants_survived":0,"mutants_equivalent":0}
```

which matches §8's prediction on all 33 fields except `fuzz_edges` (deviation 2).

The acceptance measurement, the task's own run, on the shipped tree
(`FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh . "$TMPDIR/m4" HEAD src/quant/dequantize.zig`):

```
### Mutation: 25 of 26 mutants killed (all of `src/quant/dequantize.zig`)

7 did not compile and count for nothing; 102 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/quant/dequantize.zig:126` arithmetic: … : The two operands of `run_end <= data_end` are fixed by the guards above it, …
```

```
$ jq -c '{generated:.mutants_generated,planted:.mutants_planted,killed:.mutants_killed,survived:.mutants_survived,invalid:.mutants_invalid,equivalent:.mutants_equivalent}' "$TMPDIR/m4.json"
{"generated":33,"planted":26,"killed":25,"survived":0,"invalid":7,"equivalent":1}
```

and the diff-shaped run the round makes (`fitness/mutate.sh . "$TMPDIR/m3" HEAD`, no file named):

```
### Mutation: not applicable (no src/ or tests/ line changed since `HEAD` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
$ jq .mutants_survived "$TMPDIR/m3.json"
0
```

Gates: **all pass** (build, tests, format, function-length, line-length, assertion-density,
no-recursion, bounded-loops, handled-errors, no-vacuous-asserts, zero-dependencies, parse-errors,
tests-never-shrink, explicit-int-sizes, allocation-sites, layering, no-import-cycles, listed-areas,
referenced-files, registered-files, no-history-comments, real-model-inspect, todo-markers,
allocation-failure-tests, fuzz-tests-never-shrink, fuzz, fuzz-coverage, mutation-score, mutation-runs,
no-surviving-mutants, equivalent-mutants, size).

## Concerns

- **The `:126` claim is only as strong as line 123's bounds check.** It stands while
  `tensor.data[@intCast(first_byte)..@intCast(run_end_byte)]` is a bounds-checked slice; a later task
  that built the run's bytes some other way (pointer arithmetic, an unchecked cast, a `[*]const u8`)
  would make `assert(run_end <= data_end)` reachable and the claim a missing test. The claim's reason
  says this, and §7.5 of the plan repeats it for the evaluator.
- **The round's own mutation run plants nothing.** The only changed `src/` lines are inside a `test`
  block, which `fitness/analyzer/src/mutants.zig` never mutates, so
  `no-surviving-mutants` passes for the round by construction (`mutants_planted: 0`). That is why the
  named-file run above is the acceptance measurement — it is also what the task text names. An
  evaluator reading only `fitness.json` sees zero mutants; `"$TMPDIR/m4.json"`'s 26 planted / 25
  killed / 0 survived / 1 equivalent is the evidence, quoted above.
- **`equivalent-mutants` shows 0 in the fitness run** (`mutants_equivalent: 0`) because that run
  planted nothing to match the claim against. The claim was matched and counted (`equivalent: 1`) by
  the named-file run.
- The `@divExact` equivalence from T-038 remains unclaimed and unmutable by the current operator set;
  reaching it would mean a new operator in `fitness/analyzer/src/mutants.zig`, explicitly out of scope
  here (§9 of the plan).
