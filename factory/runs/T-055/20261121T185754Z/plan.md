PLAN
## T-055: Kill or claim every surviving mutant in `src/quant/dequantize.zig`

## 1. Goal

Make the mutation run the task names — `fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/dequantize.zig` —
leave no unclaimed survivor: kill the one survivor a test can tell apart, and claim the one no test can
tell apart, so they stop charging the next task that edits next to them.

## 2. Assumptions

- The run to satisfy is the named-file one (`HEAD`, then the file), which counts every line of
  `src/quant/dequantize.zig` as changed and plants no `golden-byte` mutant (a named-file run reads no
  changed golden file — `fitness/mutate.sh`, `changed_goldens`). Measured on a scratch copy of this
  tree: 33 generated, 26 planted, 7 invalid, 24 killed, **2 survivors** (Appendix C.1). Both are handled
  below: the one at line 417 is killed by a test, the one at line 126 is claimed.
- `tests/equivalent_mutants.jsonl` is matched on `file` + `operator` + whitespace-normalized `original`
  and `mutated` texts, so the claim's texts are copied out of the run's own JSON (Appendix B), never
  retyped.
- T-038's other judged-equivalent mutant, `@divExact(out_elements, row_elements)` → `/` at line 111, is
  **not a survivor of this run and is not claimed**: `fitness/analyzer/src/mutants.zig` has no operator
  that touches a builtin call (its list is `boundary`, `negate`, `logic`, `boolean`, `arithmetic`,
  `operand`, `guard-delete`, `guard-swap`, `limit`, `statement-delete`, `shift`, `shift-amount`, `mask`,
  `endian`, `golden-byte`), and the generated list has no mutant on line 111. A claim whose texts no
  survivor line ever prints is inert bytes in a file under review, so that equivalence goes in the
  implementer's report (§6 step 8), not in the claims file.
- The other survivor is a *fixture* constant in a product file, and the honest verdict is "missing test",
  not "equivalent": a fixture byte is a golden value, and the file already pins its other fixture bytes
  against measured literals (`write_fixture_data`'s `0x42`/`0x3F`/`0x43` asserts). So it is killed.
- No new `test` declaration: the pins join the fixture-shape block of an existing test, and
  `tests-never-shrink` is `no_decrease`. Measured: `tests` stays 252.

## 3. Files

| File | Purpose |
|---|---|
| `src/quant/dequantize.zig` | Its test block gains two measured pins on the fixture's marker byte in the finished GGUF: 8 lines (Appendix A), 9 added lines counting the blank that separates them. Product code — `dequantize`, `dequantize_rows`, their asserts, and the test-only constants — is not touched. |
| `tests/equivalent_mutants.jsonl` | One claim line appended (Appendix B): the `run_end` arithmetic survivor, with the reason that names the mechanism. The other five lines stay byte-identical. |

Nothing else. No new file, no `build.zig` change, no change under `fitness/`.

`git diff --numstat HEAD -- src tests`, measured on the scratch copy with the change applied:

```
9	0	src/quant/dequantize.zig
1	0	tests/equivalent_mutants.jsonl
```

## 4. Design

No new function, no new constant, no signature, no type: the change is two assertions inside an existing
test block and one JSON claim line. Line numbers below are of the base tree (`git show HEAD` of the
file), which the implementer's tree is.

### 4.1 The kill — `src/quant/dequantize.zig`, test block starting at line 555

The test `test "the first row, the middle row and the last row of a Q8_0 tensor come from their own
bytes"` (line 555) already pins the fixture as the parsed file hands it out, at lines 566-571
(`attn.data.len`, the two `info.offset`s, `norm.data.len`, `file.data_start`, `file.bytes.len`). The 8
lines of Appendix A go after line 572 — the blank line that follows that block — so the block ends with
them and `var row: [64]f32 = undefined;` (base line 573) follows them with one blank line between:

- `const gap_first: u8 = fixture.file.bytes[fixture_data_start + attn_bytes];` — the first byte of the
  gap in the finished file. Index: `fixture_data_start + attn_bytes` = 128 + 204 = **332**.
- `const gap_last: u8 = fixture.file.bytes[fixture_data_start + norm_offset - 1];` — the gap's last
  byte. Index: 128 + 224 − 1 = **351**; the gap is the half-open range 332..352, which is
  352 − 332 = 20 = `padding_bytes`, and `norm.weight`'s first byte is 352.
- `try std.testing.expectEqual(@as(u8, 0xEE), gap_first);` and the same with `gap_last`. The expected
  value is the **literal** `0xEE`, not the constant `padding_fill` (line 417) the writer fills with, and
  that difference is the whole kill: the `limit` mutant at line 417 moves the constant to 239, the
  writer then fills the gap with 239 and its own assert still agrees with the mutated constant, while
  these two pins do not.

The two new assertions and what makes them fireable:

1. `gap_first == 0xEE` — read of the bytes `gguf/file.zig` was handed, literal on the other side. It
   fires if the fixture's marker byte stops being 0xEE.
2. `gap_last == 0xEE` — same shape, one end further along. It fires if the gap stops ending at 351, so
   the two together pin both ends of the gap, not one byte.
3. Both read `fixture.file.bytes` (the finished file), not the writer's in-memory buffer, so they pin
   what the parser sees, the same independence the block above already has.

Measured in a throwaway probe of the scratch copy: `bytes[332]` and `bytes[351]` are `0xEE`, all 20
bytes of `bytes[332..352]` are `0xEE`, and `bytes[331]` and `bytes[352]` are not — so the two indexes
really are the gap's two ends and not data bytes that happen to share the fill value. That probe is not
shipped; §7 names what the shipped pins do.

Invariant the block keeps: the fixture's data section is `attn` 204 bytes, 20 gap bytes, `norm` 1024
bytes (`fixture_data_bytes` 1248), the gap belonging to no tensor. `padding_fill` stays `0xEE`.

### 4.2 The claim — `tests/equivalent_mutants.jsonl`, one line

`{"file":"src/quant/dequantize.zig","operator":"arithmetic","original":…,"mutated":…,"reason":…}` — the
line of Appendix B, appended as the file's 6th line. `original` and `mutated` are the two line texts the
survivor prints (Appendix C.1); the reason makes three claims, each measured in this session:

- the two `RowOutOfRange` guards (lines 116 and 119) leave `first_byte + run_bytes <= data_bytes`, so
  the slice on line 123 is inside `tensor.data` for every call that returns at all;
- a run one byte longer dies at that bounds-checked slice before line 128 is reached — measured by hand
  in a scratch copy with `const run_end_byte: u64 = first_byte + run_bytes + 1;` (line 122), which
  gives `thread … panic: index out of bounds: index 205, len 204` and `index 69, len 68` for the 68-byte
  window, `zig build test` exit 1;
- the mutant changes only the local `run_end`: `@intFromPtr(blocks.ptr) - blocks.len` sits below
  `data_end` for every pointer a slice can carry (an address below the byte count of the slice that
  starts there is in the unmapped low page, and a run of no bytes leaves the subtraction exact), so
  `assert(run_end <= data_end)` at line 128 compares a relation true of every input either way.

The claim stands only while line 123's slice stays bounds-checked: a later task that built the run's
bytes some other way would make that assert reachable and this claim a missing test. §7 says so for the
evaluator.

### 4.3 What stays pinned by the existing suite

The guards §4.2 cites are covered by the tests already in the file, which is why no input escapes them:
`"rows past the tensor's last row are refused, and leave out untouched"` (both sides of lines 116 and
119, and `maxInt(u64)`), `"an out that is not a whole number of rows is refused before the range is
read"`, and `"the rows of a tensor are the rows of the bytes handed with it"` (the 67-byte and 68-byte
windows). None of those tests changes.

## 5. Template

- The shape of the addition is the block it joins: `src/quant/dequantize.zig:563-571`, a comment naming
  where the number comes from, then `try std.testing.expectEqual(…)` against `fixture.file.…`. Copy that
  voice; Appendix A is that block's continuation.
- The claim's voice: `tests/equivalent_mutants.jsonl:5` (the `tests/golden/sample.zig` `guard-swap`
  claim) — mechanism first, then the input that cannot tell the two apart, then the verdict. It runs to
  the same length as Appendix B.
- No code sketch needed: Appendix A is the finished text, taken from the scratch tree the numbers in this
  plan were measured on.

## 6. Steps

1. Reproduce the task's run before editing anything, so the two survivors are on the record:
   `FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/dequantize.zig`
   (give it a `timeout` of its own; it took 106 s here).
   Check: the report matches Appendix C.1 — `### Mutation: 24 of 26 mutants killed (all of
   \`src/quant/dequantize.zig\`)` and the two survivor lines for `:126 arithmetic` and `:417 limit`.
2. Insert Appendix A's 8 lines into `src/quant/dequantize.zig` after line 572 (the blank that follows the
   `fixture.file.bytes.len` pin), keeping one blank line before and after the new block.
   Check: `wc -l src/quant/dequantize.zig` prints `841` (832 + 9); `zig fmt --check src tests build.zig`
   prints nothing; `awk 'length > 100 {print FNR}' src/quant/dequantize.zig` prints nothing;
   `zig build test` exits 0.
3. Append Appendix B's single line to `tests/equivalent_mutants.jsonl` (paste it whole — a retyped claim
   stops matching).
   Check: `wc -l tests/equivalent_mutants.jsonl` prints `6`;
   `git diff HEAD -- tests/equivalent_mutants.jsonl | grep -c '^-[^-]'` prints `0`;
   `grep -v '^[[:space:]]*$' tests/equivalent_mutants.jsonl | jq -e -s 'all(.[]; type == "object" and
   (.file | type) == "string" and (.operator | type) == "string" and (.original | type) == "string" and
   (.mutated | type) == "string" and (.reason | type) == "string" and (.reason | length) > 0)'` prints
   `true`; `git diff --numstat HEAD -- src tests` prints the two rows of §3's table.
4. Re-run step 1's command.
   Check: the report matches Appendix C.2 — `### Mutation: 25 of 26 mutants killed`, `No mutant
   survived.`, and the claim printed under `Claimed equivalent`.
5. Re-run the run the round itself makes, on the diff: `FACTORY_STATE="$TMPDIR/state"
   fitness/mutate.sh . "$TMPDIR/m3" HEAD` (no file named).
   Check: Appendix C.3 — `### Mutation: not applicable (no src/ or tests/ line changed since \`HEAD\` is
   mutable: only test blocks, \`comptime\` blocks, \`/// Test helper\` bodies, declarations and asserts
   changed)`, and `jq .mutants_survived "$TMPDIR/m3.json"` prints `0`.
6. Re-measure the panic the claim quotes, for the report, in a copy under `$TMPDIR` — never in the
   worktree: `cp -R . "$TMPDIR/hand"`, edit line 122 there to `first_byte + run_bytes + 1`, run
   `zig build test`, quote the `panic: index out of bounds:` line and exit code 1, then throw the copy
   away. This changes no line of the worktree.
7. Full fitness with the task's base: `FITNESS_MUTATION_BASE=<task base> fitness/run.sh .
   "$TMPDIR/fitness"`.
   Check: every gate passes; the metrics match §8's prediction, `loc` 13289 in particular.
8. Write `round-N/implementer.md`: the two survivors; the two pins that kill the `limit` one and why a
   literal rather than the constant kills it; the claim and its reason; the step 6 panic line; and the
   `@divExact` finding with its evidence (§2, last bullet). No other file.

## 7. Tests

No new `test` declaration; `tests` measured 252 before and 252 after. What each new pin asserts, and the
negative space it covers:

1. `test "the first row, the middle row and the last row of a Q8_0 tensor come from their own bytes"` —
   `gap_first == 0xEE` at file byte 332. Kills `src/quant/dequantize.zig:417 limit`
   (`0xEE` → `239`): with the mutated constant the writer fills the gap with 239, its own
   `assert(target[attn_bytes] == padding_fill)` still agrees with the mutant, and this pin does not.
   Measured killed in the run of Appendix C.2.
2. Same test — `gap_last == 0xEE` at file byte 351, the byte immediately before `norm.weight` starts at
   352. It is the other end of the gap: a fixture whose padding were 19 or 21 bytes, or whose `norm`
   section started one byte early, moves it. Together with pin 1 it pins both ends of the 20-byte gap
   rather than one byte inside it.
3. Both pins read `fixture.file.bytes`, the bytes `gguf/file.zig` was handed, so they pin the finished
   file and not the writer's buffer: they agree with `write_fixture_data` only if the builder's
   `data_start` rounding and the `finish(alignment, data)` copy are right too — the `data_start` and
   `bytes.len` pins above (lines 570-571) are what make that chain close.
4. The `@memset` that fills the gap is covered by the writer's own
   `assert(target[attn_bytes] == padding_fill)`; the pins add the literal, so the fill value has two
   sources. The `0xEE` value's uniqueness (no data byte is `0xEE`) was checked in the scratch probe and
   is not shipped as an assertion — the two pins do not depend on it.
5. Claimed equivalent, not a test: the `:126 arithmetic` survivor. The input that would kill it is a
   `dequantize_rows` call whose run ends past `tensor.data`; §4.2 measured that such a call dies at
   line 123's bounds-checked slice (`index 205, len 204`), and every call that returns has
   `run_end <= data_end` in both versions of the line. If a later task replaces that slice with an
   unchecked one, this claim turns into a missing test and must be re-argued.

## 8. Fitness risks

- `no-surviving-mutants` (gate, `mutants_survived <= 0`): the task's run leaves 2 survivors before the
  change and 0 after (Appendix C.1 → C.2). The round's own diff-shaped run plants nothing at all
  (Appendix C.3), because the only changed `src/` lines are inside a `test` block, which
  `fitness/analyzer/src/mutants.zig` never mutates. Risk of the gate passing vacuously is real here and
  is why the named-file run is the acceptance measurement, not the diff run.
- `mutation-runs` (gate, `mutation_ok == 1`): a malformed claims line makes `equivalents()` die and the
  whole run report nothing. Step 3's `jq -e` check is the guard; Appendix B's line parses (measured: the
  run of C.2 read it and printed it as `Claimed equivalent`).
- `equivalent-mutants` (advisory): rises by one claim, judged by the evaluator. No claim is added that
  the run cannot match.
- `tests-never-shrink`, `fuzz-tests-never-shrink` (gates): unchanged at 252 and 5 (measured).
- `line-length` (fixed gate, 100): the longest new line is 99 columns (measured with `awk 'length'`).
- `no-vacuous-asserts` (gate, hard 0): the new pins are `std.testing.expectEqual`, which
  `fitness/analyzer/src/vacuous.zig` does not read, and each compares a byte read out of the built file
  against a literal from no other source. Measured `vacuous_asserts 0` after the change.
- `assertion-density` (fixed gate, 2.0): unchanged at 2.125874125874126 — the metric counts `assert`
  calls, and none is added or removed.
- `registered-files`, `referenced-files`, `layering`, `import-cycles`: no file is added or moved.
- `real-model-inspect`, `fuzz`, `build`, `tests`, `format` (gates): measured 1, 1, 1, 1, 1 on the patched
  scratch tree; the change is test-block text, so nothing they measure can move.
- Time: the named run costs ~100 s and re-runs `zig build test` per mutant. Do not widen it: a whole-tree
  run is minutes of the same build and is the 900 s stall, and it is not what the task asks for.

```fitness-prediction
{"loc":13289,"files":33,"functions":175,"tests":252,"fuzz_tests":5,"asserts":306,"assert_density":2.125874125874126,"fn_lines_max":48,"line_length_max":100,"vacuous_asserts":0,"usize_count":0,"todo_count":0,"history_refs":0,"allocation_sites":3,"unreferenced_files":0,"unregistered_files":0,"alloc_untested_files":0,"build_ok":1,"test_ok":1,"fmt_ok":1,"inspect_real_ok":1,"fuzz_ok":1,"fuzz_edges":615,"mutation_ok":1,"mutants_planted":0,"mutants_killed":0,"mutants_survived":0,"mutants_equivalent":0}
```

Every number above is the measured summary of the patched scratch tree (`fitness/run.sh`, then the
analyzer over `src/` and `tests/`); `mutants_*` are the round's diff-shaped run of step 5, and `loc` is
13280 before and 13289 after. The named-file run of step 4 instead gives 26 planted, 25 killed, 0
survived, 1 equivalent.

## 9. Out of scope

- No product line of `src/quant/dequantize.zig` changes: not `dequantize`, not `dequantize_rows`, not the
  asserts at lines 113 and 128, not `fixture_block_bytes`, not the fixture byte map at lines 400-430, and
  not `padding_fill` itself — its value stays `0xEE` and only a test starts demanding that of it.
- No change under `fitness/` — not `mutate.sh`, not `analyzer/src/mutants.zig`, not `manifest.json`.
  Growing the operator set to reach `@divExact` is not this task.
- No whole-tree mutation run (`fitness/mutate.sh . out HEAD` with no file named, `find src tests …`), and
  no background mutation pass. The single-file run of step 1 and the diff run of step 5 are the only runs.
- No claim for a mutant the run does not plant — in particular not T-038's hand-planted `@divExact` → `/`
  (see §2). It belongs in the report of step 8, with the evidence.
- No other file's survivors are hunted: `src/gguf/`, `src/model/`, `src/cli/` and the rest are untouched,
  and the five existing claim lines stay byte-identical.
- No new `test` declaration, no new test helper, no new fixture tensor, no golden file, no fuzz test.
- `BACKLOG.md`, `docs/`, `factory/` and every file outside §3's table stay untouched; the only other file
  written is your own `round-N/implementer.md`.

## Appendix A — `src/quant/dequantize.zig`: the 8 lines to insert after line 572

> 8 lines, byte-for-byte the block the scratch tree was measured with; with the blank line that separates them from the pin above they are the 9 added lines §3 counts.

```zig
    // The 20 bytes between the two tensors are covered by no tensor's rows, and their fill byte is
    // this fixture's own marker. It is spelled here as a literal, at both ends of the gap, and not
    // as the constant the writer fills with: the writer's byte asserts read that constant, so a
    // literal is the second source for the value, and the only one that says it is still 0xEE.
    const gap_first: u8 = fixture.file.bytes[fixture_data_start + attn_bytes]; // file byte 332
    const gap_last: u8 = fixture.file.bytes[fixture_data_start + norm_offset - 1]; // file byte 351
    try std.testing.expectEqual(@as(u8, 0xEE), gap_first);
    try std.testing.expectEqual(@as(u8, 0xEE), gap_last);
```

## Appendix B — `tests/equivalent_mutants.jsonl`: the one claim line to append

> 1 line, the 6th of the file, taken from the file the run of Appendix C.2 read. `original` and `mutated` are the two texts of the survivor in Appendix C.1, so paste the whole line rather than retyping it: the match is token-for-token after whitespace is collapsed, and a reworded `original` leaves the survivor unclaimed.

```jsonl
{"file":"src/quant/dequantize.zig","operator":"arithmetic","original":"    const run_end: u64 = @intFromPtr(blocks.ptr) + @as(u64, blocks.len);","mutated":"    const run_end: u64 = @intFromPtr(blocks.ptr) - @as(u64, blocks.len);","reason":"The two operands of `run_end <= data_end` are fixed by the guards above it, so no input can make that assert fire: the two `RowOutOfRange` guards leave `first_byte + run_bytes <= data_bytes`, and line 123 builds `blocks` as a bounds-checked slice of `tensor.data`, so a run one byte longer dies there (measured by hand on this tree with `run_end_byte + 1`: `panic: index out of bounds: index 205, len 204`, and `index 69, len 68` for the 68-byte window, exit 1) before line 128 is reached. The mutant changes only the local `run_end`: `@intFromPtr(blocks.ptr) - blocks.len` is below `data_end` for every pointer a slice can carry, because an address below the byte count of the slice starting there lies in the unmapped low page and a run of no bytes leaves the subtraction exact. Both versions compare a relation that holds of every input, so no test can tell them apart."}
```

The command that produced it, from the JSON of the run of step 1 (`original` and `mutated` copied out of the survivor entry, only `reason` written):

```sh
jq -c 'first(.survivors[] | select(.line == 126)) | {file, operator, original, mutated, reason: "<the reason of the line above>"}' "$TMPDIR/m.json" >> tests/equivalent_mutants.jsonl
```

## Appendix C — the four measured reports behind this plan

### C.1 `fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/dequantize.zig` on the unedited tree (8 lines)

```markdown
### Mutation: 24 of 26 mutants killed (all of `src/quant/dequantize.zig`)

7 did not compile and count for nothing; 106 s.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/quant/dequantize.zig:126` arithmetic: `const run_end: u64 = @intFromPtr(blocks.ptr) + @as(u64, blocks.len);` → `const run_end: u64 = @intFromPtr(blocks.ptr) - @as(u64, blocks.len);`
- `src/quant/dequantize.zig:417` limit: `const padding_fill: u8 = 0xEE; // what fills that gap and nothing else in the data section` → `const padding_fill: u8 = 239; // what fills that gap and nothing else in the data section`
```

The 7 invalid mutants are the `limit` ones on the fixture byte map: `attn_row_bytes`, `attn_rows`, `norm_offset`, `norm_row_bytes`, `norm_rows`, `attn_info_bytes` and one more each break a `comptime` assert, so the mutant does not compile and counts for nothing.

### C.2 The same run with Appendix A and Appendix B applied (9 lines)

```markdown
### Mutation: 25 of 26 mutants killed (all of `src/quant/dequantize.zig`)

7 did not compile and count for nothing; 97 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/quant/dequantize.zig:126` arithmetic: `const run_end: u64 = @intFromPtr(blocks.ptr) + @as(u64, blocks.len);` → `const run_end: u64 = @intFromPtr(blocks.ptr) - @as(u64, blocks.len);`: The two operands of `run_end <= data_end` are fixed by the guards above it, so no input can make that assert fire: the two `RowOutOfRange` guards leave `first_byte + run_bytes <= data_bytes`, and line 123 builds `blocks` as a bounds-checked slice of `tensor.data`, so a run one byte longer dies there (measured by hand on this tree with `run_end_byte + 1`: `panic: index out of bounds: index 205, len 204`, and `index 69, len 68` for the 68-byte window, exit 1) before line 128 is reached. The mutant changes only the local `run_end`: `@intFromPtr(blocks.ptr) - blocks.len` is below `data_end` for every pointer a slice can carry, because an address below the byte count of the slice starting there lies in the unmapped low page and a run of no bytes leaves the subtraction exact. Both versions compare a relation that holds of every input, so no test can tell them apart.
```

### C.3 The diff-shaped run the round makes — same base, no file named (1 line)

```markdown
### Mutation: not applicable (no src/ or tests/ line changed since `HEAD` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
```

### C.4 The metrics before and after (one line each)

Before, the unedited tree, `analyzer --build build.zig $(find src tests -name '*.zig' | sort) | jq -c .summary`:

```json
{"files":33,"functions":175,"tests":252,"loc":13280,"fn_lines_max":48,"line_length_max":100,"asserts":306,"assert_density":2.125874125874126,"density_functions":143,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":3,"vacuous_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":5,"unreferenced_files":0,"unregistered_files":0}
```

After, the patched tree, `fitness/run.sh . "$TMPDIR/fitness" | jq -c .metrics` (the dynamic half of §8's block; `mutation_ok` is null there because that run got no `FITNESS_MUTATION_BASE`, and step 7's run is what §8 predicts for it):

```json
{"files":33,"functions":175,"tests":252,"loc":13289,"fn_lines_max":48,"line_length_max":100,"asserts":306,"assert_density":2.125874125874126,"density_functions":143,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":3,"vacuous_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":5,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":615}
```
