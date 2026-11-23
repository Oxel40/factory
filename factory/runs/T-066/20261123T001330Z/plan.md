PLAN
## T-066: One golden test file per op
PLAN
## 1. Goal

Split the op golden-test hotspot `tests/golden/ops_test.zig` (1 073 lines) into one file per op's
comparison tests plus one shared helper file, moving code rather than rewriting it, and give the op
case header's `output_values` a named maximum in `tests/golden/sample.zig` with a guard that
refuses a larger count before it is used.

## 2. Assumptions

- "Move, do not rewrite" means the moved bodies keep their text character for character; the only
  edits are `pub` on the moved declarations, the import/alias lines at the head of each new file,
  and the doc-comment line of each new file. Two comments in the moved block change because they
  pointed *down* the old file at code that no longer shares it with them (the `unwritten` note
  about "the comparison below", and the two comments in the new bound test that name a guard);
  Appendix A and Appendix B hold the final text.
- The four files of the split all live in `tests/golden/`, so `@embedFile("ops/…")` paths stay
  unchanged in every file that embeds, and `compare.zig` is reached by a relative
  `@import("compare.zig")` exactly as `sample.zig` already is (AGENTS.md: a file belongs to one
  module; a helper shared by test modules is reached by a relative import).
- The three `@embedFile` consts move to `compare.zig` because the `files` table moves there and
  its rows name them (`.bytes = rms_norm_bin` at `tests/golden/ops_test.zig:139` at the task
  base); `ops_test.zig` keeps its framing pins through an alias line.
- A helper "used by more than one op file" is decided from the measured call counts in §4.3, not
  from a name list: `rms_norm_epsilon`, the `ulp_*` family, and every `matvec_*` name stay in the
  one file that calls them.
- `read_case` keeps its inferred error set (`!CaseProgress`), so the new `TooManyOutputValues`
  needs no error-set annotation anywhere: the error set is inferred by Zig and the whole tree
  still compiles (measured, §8). `Cases.init`, `Cases.next` and `first_case` inherit it.
- The new bound test is one `test` declaration (the `tests` metric counts declarations, so it
  adds exactly 1); both sides of the bound live inside it, matching how the existing
  "a declared element or row count over the limit is refused before it is priced" test covers
  both of its limits.
- `build.zig` gets one `addTest` module per new test file, each importing `ops` under **both**
  names `ops` and `quant`, because `src/ops/matvec.zig` imports `src/quant/dequantize.zig` by
  path and Zig keeps one file in one module (the reason the current comment at `build.zig:96-101`
  gives). `ops_test.zig` no longer imports `ops`, so its module keeps only `quant`, pointed at
  `quant_module` like the two golden modules above it.
- `git diff --numstat` is the only line-count command this plan dictates (GNU `diff`'s
  changed-line pairs are a different number and must not be quoted).

## 3. Files

| path | action | `wc -l` after | `git diff --numstat` (added/removed) |
| - | - | - | - |
| `tests/golden/compare.zig` | new: the three `@embedFile` consts, the case tables, and the helpers ≥2 files call | 188 | new file, untracked |
| `tests/golden/ops_test.zig` | rewritten to framing only: budget, refusal, bit-for-bit pins, README, and the new bound test | 531 (was 1 073) | 70 612 |
| `tests/golden/rms_norm_test.zig` | new: the RMSNorm comparison test, unchanged body | 63 | new file, untracked |
| `tests/golden/swiglu_test.zig` | new: the ulp helpers and both SwiGLU tests, unchanged bodies | 162 | new file, untracked |
| `tests/golden/matvec_test.zig` | new: the matvec helpers, tables and all three matvec tests, unchanged bodies | 262 | new file, untracked |
| `tests/golden/sample.zig` | modify: `case_output_values_max` and its guard in `read_case` | 430 (was 422) | 10 2 |
| `build.zig` | modify: three new test modules, `ops_tests` loses its `ops` import | 142 (was 105) | 46 9 |

Nothing else changes: no `src/` file, no golden `.bin` or `.md` under `tests/golden/ops/`, no file
under `tests/golden/gen/`, no `fitness/` file, no `bench/` (there is none in this tree).

## 4. Design

### 4.1 Where every line of `tests/golden/ops_test.zig` at the task base goes

The ranges are line numbers of the base file, and each appendix is the file built from them.

| base range | what it is | goes to |
| - | - | - |
| 1-7 | doc comment, first half | `ops_test.zig` unchanged |
| 8-13 | doc comment, second half: the three op files and what each op's test does | rewritten in `ops_test.zig`, which now also names the four files of the split (Appendix B lines 8-15) |
| 14-27 | imports (`std`, `assert`, `quant`, `TensorType`, `sample`, and `rms_norm` and `swiglu` from the `ops` root), the three `@embedFile`s, `ops_readme` | `ops_test.zig` keeps `std`, `assert`, `quant`, `TensorType`, `sample` and `ops_readme`, drops the two `ops` imports, and gains `compare` with the alias lines of §4.4; the two `ops` imports go to the file that calls each op; the three embeds go to `compare.zig`, whose `files` table names them |
| 28-32 | `op_file_bytes_max = 1_048_576` and its doc | `ops_test.zig` unchanged |
| 34-160 | `Case`, `File`, the three case tables, the `files` table | `compare.zig`, `pub` |
| 161-177 | the `comptime` block that prices the tables | `ops_test.zig` unchanged |
| 179-201 | `header`, `first_case`, `drain` | `ops_test.zig` unchanged |
| 203-207 | `f32_at` | `compare.zig` as `pub fn` |
| 209-226 | `fits_budget`, `count` | `ops_test.zig` unchanged |
| 228-606 | the 13 framing/budget/pin/README tests | `ops_test.zig` unchanged |
| 608-612 | `rms_norm_epsilon` | `rms_norm_test.zig` unchanged |
| 614-617 | `unwritten` | `compare.zig` as `pub const` |
| 619-628 | `f32_values` | `compare.zig` as `pub fn` |
| 630-649 | `count_differences` | `compare.zig` as `pub fn` |
| 651-689 | the RMSNorm test | `rms_norm_test.zig` unchanged |
| 691-833 | `swiglu_ulp_max`, `ulp_order`, `ulp_difference`, `UlpReport`, `worst_ulp_difference`, both SwiGLU tests | `swiglu_test.zig` unchanged |
| 835-1073 | the `ops` imports, `MatvecBound`, `matvec_bounds`, its `comptime` block, `matvec_operand_a`, `MatvecSections`, `matvec_sections`, `largest_relative_difference`, the three matvec tests | `matvec_test.zig` unchanged |

Lines 33, 202, 208, 607, 613, 618, 629, 650, 690 and 834 are blank between the ranges; they are
not moved text, and every blank line of the new files is the one the appendices show.

### 4.2 `tests/golden/compare.zig` (Appendix A)

Owns, all `pub`: `rms_norm_bin`, `matvec_bin`, `swiglu_bin` (the three `@embedFile`s), `Case`,
`File`, `rms_norm_cases`, `matvec_cases`, `swiglu_cases`, `files`, `f32_at`, `unwritten`,
`f32_values`, `count_differences`. Its own imports are `std`, `assert`, `quant` (module name) and
`@import("sample.zig")`; it holds **no** `test` declaration and no `comptime` block, so every line
of it is a declaration the other four files reach. The signatures of the moved helpers do not
change:

```zig
pub fn f32_at(bytes: []const u8, at: u64) f32;
pub fn f32_values(bytes: []const u8, values: []f32) void;
pub fn count_differences(made: []const f32, output: []const u8) u32;
pub const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // 0xFFFF_FFFF, a quiet NaN
```

`f32_at`'s precondition (`at + 4 <= bytes.len`, asserted at `compare.zig:149` in Appendix A) and
`count_differences`' length postcondition (`made.len * sample.f32_bytes_per_element == output.len`,
Appendix A) move with their bodies; neither is restated in a caller.

### 4.3 Which helpers are shared, and which are not

`calls outside its own file` counts call sites in the finished files of Appendices B-F, excluding
each definition and each `const x = compare.x;` alias. Measured, over the five files, by the
`grep -cE` sweep whose table follows; "yes" means ≥2 of the four test files call it.
| helper | ops_test | rms_norm | swiglu | matvec | calls outside its own file |
| - | - | - | - | - | - |
| Case | 0 | 0 | 0 | 2 | no |
| File | 0 | 0 | 0 | 0 | no |
| rms_norm_cases | 2 | 1 | 0 | 0 | yes |
| matvec_cases | 1 | 0 | 0 | 5 | yes |
| swiglu_cases | 1 | 0 | 1 | 0 | yes |
| files | 17 | 1 | 2 | 4 | yes |
| f32_at | 2 | 0 | 0 | 1 | yes |
| unwritten | 0 | 1 | 4 | 6 | yes |
| f32_values | 0 | 2 | 2 | 4 | yes |
| count_differences | 0 | 1 | 0 | 1 | yes |
| rms_norm_epsilon | 0 | 1 | 0 | 0 | no |
| swiglu_ulp_max | 0 | 0 | 2 | 0 | no |
| ulp_order | 0 | 0 | 2 | 0 | no |
| ulp_difference | 0 | 0 | 8 | 0 | no |
| UlpReport | 0 | 0 | 2 | 0 | no |
| worst_ulp_difference | 0 | 0 | 1 | 0 | no |
| MatvecBound | 0 | 0 | 0 | 1 | no |
| matvec_bounds | 0 | 0 | 0 | 4 | no |
| matvec_operand_a | 0 | 0 | 0 | 3 | no |
| MatvecSections | 0 | 0 | 0 | 1 | no |
| matvec_sections | 0 | 0 | 0 | 3 | no |
| largest_relative_difference | 0 | 0 | 0 | 3 | no |

### 4.4 The head of each op test file (the only new code in them)

Each new file's imports are `std` plus what its body names, and each helper it calls arrives as a
one-line alias so that its body keeps the bare name it had at the base:

- `tests/golden/rms_norm_test.zig` (Appendix C): `std`, `@import("sample.zig")`,
  `@import("compare.zig")`, `@import("ops").rms_norm`; aliases `files`, `rms_norm_cases`,
  `f32_values`, `count_differences`, `unwritten`. No `assert`, no `quant`: its body names neither.
- `tests/golden/swiglu_test.zig` (Appendix D): `std`, `assert`, `sample`, `compare`,
  `@import("ops").swiglu`; aliases `files`, `swiglu_cases`, `f32_values`, `unwritten`.
- `tests/golden/matvec_test.zig` (Appendix E): `std`, `assert`, `quant` (module), `TensorType`,
  `sample`, `compare`, and the `@import("ops")` pair `Tensor`/`matvec` that the moved block already
  carried at base lines 835-836; aliases `files`, `matvec_cases`, `f32_at`, `f32_values`,
  `count_differences`, `unwritten`.
- `tests/golden/ops_test.zig` (Appendix B): `std`, `assert`, `quant`, `TensorType`, `sample`,
  `compare`, `@embedFile("ops/README.md")`; aliases `rms_norm_bin`, `matvec_bin`, `swiglu_bin`,
  `files`, `rms_norm_cases`, `matvec_cases`, `swiglu_cases`, `f32_at`.

An alias line, not a call, is what keeps the moved bodies free of `compare.` prefixes; a file that
aliases a name it never calls is dead wiring, so the counts of §4.3 are the check that no alias is
inert.

### 4.5 The named bound in `tests/golden/sample.zig` (Appendix F)

The header's fourth `u32` is the only section length in `read_case` with no named maximum: the
element count has `case_vector_elements_max` (`sample.zig:153` at the base) and the row count has
`case_row_count_max` (`sample.zig:156`). Add, between `case_row_count_max` and `case_count_max`:

```zig
pub const case_output_values_max: u32 = case_vector_elements_max; // 4 096 values
```

Units: values. It is `element_count_max` (4 096, `sample.zig:25`) under the output's own name,
because the widest output any of the three goldens declares is one value per element of its input
vector: `output_values` is 2 560 against `vector_elements` 2 560 in the RMSNorm case and 640
against 640 in the SwiGLU case, and 32 against 2 560 in each of the five matvec cases. At the
bound the output section costs 4 096 x 4 = 16 384 bytes (`f32_bytes_per_element` is 4), so the
`consumed` sum stays far inside the `u64` that holds it.

The guard goes in `read_case` after the row guard and before the comment that prices the sections,
so it is the third limit guard and stays below `EmptyCase`:

```zig
    if (output_values > case_output_values_max) return error.TooManyOutputValues;
```

Its two assertions, both in the new test of §7: the precondition that the count is a header field
already read (a 16-byte buffer reaches it, so the guard on `consumed > bytes.len` 20 lines below
answers `TruncatedCase` only when no limit refused first), and the postcondition that a count at
the bound is read by nothing — the case at the bound parses, `output_bytes` is 16 384, and its
bytes cover the buffer exactly (`walk.rest.len == 0`).

The `read_case` doc comment says "the two limits"; it becomes "the three limits". The comment
inside `read_case` that prices `row_bytes` says "the two limits above multiply to 65 536 elements";
it becomes "the element and row limits above multiply to 65 536 elements", because the output count
is not one of the two that multiply.

### 4.6 `build.zig` (Appendix F)

`ops_tests` keeps its module and drops `addImport("ops", ops_module)` (its file no longer imports
`ops`), keeping `addImport("quant", quant_module)` like `golden_tests` and `dequantize_tests`.
Three new modules follow it, each the same shape as `ops_tests`:

```zig
    const rms_norm_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/rms_norm_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    rms_norm_tests.root_module.addImport("ops", ops_module);
    rms_norm_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(rms_norm_tests).step);
```

and the same for `swiglu_test.zig` and `matvec_test.zig`. The paths must be written out as string
literals: `fitness/analyzer/src/reach.zig` takes the roots of `build.zig` from its `.zig` string
literals, so a `"tests/golden/" ++ op ++ "_test.zig"` loop would leave all three files counted as
unreferenced.

Invariants that hold after the change and are checked by the analyzer run of §6:
`unreferenced_files == 0`, `unregistered_files == 0`, `layer_violations == 0`,
`import_cycles == 0`, `parse_errors == 0`.

## 5. Template

- `build.zig:ops_tests` (base lines 90-104) is the shape of every new module: `b.addTest` with a
  `createModule` root, then `addImport`, then `test_step.dependOn(&b.addRunArtifact(...).step)`.
  `build.zig:golden_tests` (base 55-63) is the shape for a module whose file reaches only
  `quant`.
- `tests/golden/dequantize_test.zig` is the shape of a golden test file: a `//!` block naming the
  golden it reads and what it compares, `@import("quant")` for the module, and
  `@import("sample.zig")` by relative path.
- `tests/golden/sample.zig:case_row_count_max` (base 154-156) is the shape of the new constant's
  doc comment: a `///` line that names the unit and states what the goldens declare.
- `tests/golden/ops_test.zig` base line 424 ("a declared element or row count over the limit is
  refused before it is priced") is the shape of the new bound test: a 16-byte `header(...)` buffer
  for the limit-only refusal, then the at-the-bound walk.

No code sketch is needed: Appendices A-F are the finished files, measured in a scratch copy.

## 6. Steps

Each Check was run in the scratch copy that holds Appendices A-F; the printed value is what the
step must produce. Run the Checks in the order below, and note that step 7's `zig build test` is
what proves the wiring, not the format.

1. Create `tests/golden/compare.zig` as Appendix A, whole.
   Check: `wc -l tests/golden/compare.zig` -> `188`; `grep -c '^test ' tests/golden/compare.zig`
   -> `0`; `grep -c '^pub ' tests/golden/compare.zig` -> `13`.
2. Rewrite `tests/golden/ops_test.zig` as Appendix B, whole.
   Check: `wc -l tests/golden/ops_test.zig` -> `531`; `grep -c '^test ' tests/golden/ops_test.zig`
   -> `14`; `grep -c '@embedFile(' tests/golden/ops_test.zig` -> `1` (the README only).
3. Create `tests/golden/rms_norm_test.zig`, `tests/golden/swiglu_test.zig` and
   `tests/golden/matvec_test.zig` as Appendices C, D and E, whole.
   Check: `wc -l tests/golden/rms_norm_test.zig tests/golden/swiglu_test.zig tests/golden/matvec_test.zig`
   -> `63`, `162`, `262`; `grep -c '^test '` -> `1`, `2`, `3`.
4. Patch `tests/golden/sample.zig` by the two hunks of Appendix F: the constant block and the guard
   line, plus the two doc-comment edits.
   Check: `wc -l tests/golden/sample.zig` -> `430`;
   `grep -n 'case_output_values_max' tests/golden/sample.zig` -> two lines, the `pub const` at 162
   and the `if` at 203.
5. Patch `build.zig` by Appendix F: the new `ops_tests` comment, the dropped `ops` import, and the
   three new modules.
   Check: `wc -l build.zig` -> `142`; `grep -c 'b.addTest' build.zig` -> `8`.
6. `zig fmt tests/golden/*.zig build.zig` then `zig fmt --check tests/golden/*.zig build.zig`.
   Check: the second prints nothing and exits 0. `zig fmt` re-wraps nothing, so a line longer than
   100 columns stays long:
   `awk 'length > 100 {print FILENAME":"FNR}' tests/golden/*.zig build.zig` prints nothing.
7. `zig build test; echo $?` -> `0`. Then `git diff --numstat -- build.zig tests/golden/sample.zig
   tests/golden/ops_test.zig` -> exactly
   ```
   46	9	build.zig
   70	612	tests/golden/ops_test.zig
   10	2	tests/golden/sample.zig
   ```
8. Measure the tree: from the project root,
   `analyzer --build build.zig $(find src tests -name '*.zig' -type f | sort)` (the analyzer
   binary is `$HOME/.local/state/factory/analyzer/bin/analyzer`, the one `fitness/run.sh` builds).
   Check: the summary prints `files 41`, `tests 279`, `loc 14509`, `functions 190`,
   `fn_lines_max 48`, `line_length_max 100`, `asserts 322`, `assert_density 2.064516129032258`,
   `vacuous_asserts 0`, `unreferenced_files 0`, `unregistered_files 0`.

## 7. Tests

No test name changes and no test body changes. The 19 test declarations of `ops_test.zig` at the
base split into 13 that stay and 6 that move; one new declaration is added. The names, as they
read in the finished files:
```text
ops_test.zig
  "every case is framed as its op and shaped as its header says"
  "the op files fit their budget and each holds what its name says"
  "a case that declares a type its file does not hold is refused"
  "a case header field used as a section length is refused"
  "the tensor length comes from the size table applied to both counts"
  "a case header that is truncated or declares an empty section is refused"
  "a declared element or row count over the limit is refused before it is priced"
  "a declared output value count over the limit is refused before it is priced"
  "more cases than the limit are refused, not walked to their end"
  "the cases of a file cover it exactly, and a cut file is refused"
  "the two matvec output halves differ, and every output value is finite"
  "the output sections of the op goldens are pinned bit for bit"
  "the op golden files are pinned bit for bit"
  "the README names the tensors, the metadata and the ggml build the run recorded"
rms_norm_test.zig
  "the RMSNorm op reproduces the output of its golden case bit for bit"
swiglu_test.zig
  "the ulp distance counts f32 steps, and the bound sits between 4 and 5 of them"
  "the SwiGLU op reproduces the output of its golden case within the pinned ulp bound"
matvec_test.zig
  "the matvec op reproduces the exact half of every matvec case bit for bit"
  "the matvec op matches ggml's own rows within the bound its README records"
  "matvec refuses a short vector, a short scratch and a row past a golden case"
```


The counts: 14 `test` declarations in `ops_test.zig`, 1 in `rms_norm_test.zig`, 2 in
`swiglu_test.zig`, 3 in `matvec_test.zig`, 0 in `compare.zig`, and `sample.zig`'s 7 unchanged -
`tests` goes 278 -> 279, one declaration for the new test of §7.2. Nothing is counted twice: the
analyzer counts a declaration once per file even though `sample.zig`'s 7 run inside four test
binaries, and `compare.zig` adds none.

### 7.1 The moved tests (no new assertions)

Every moved declaration keeps its name and body, so each keeps the input that reaches its guard:
`the two matvec output halves differ, and every output value is finite` and
`the output sections of the op goldens are pinned bit for bit` stay in `ops_test.zig` because they
pin the *files*; `the RMSNorm op reproduces the output of its golden case bit for bit`, the two
SwiGLU tests and the three matvec tests move, and each of the three new modules runs only its own
op. A test that stopped running would show as `tests` falling below 279 and as a
`test`-step failure, so step 7 and step 8 of §6 are the check that the move lost nothing.

### 7.2 The new test, `a declared output value count over the limit is refused before it is priced`

In `tests/golden/ops_test.zig`, after "a declared element or row count over the limit is refused
before it is priced". It pins the guard of §4.5 against every weakening the mutation pass plants
on it, with `past_output = sample.case_output_values_max + 1` (4 097):

- A 16-byte `header(0, 1, 1, past_output)` answers `TooManyOutputValues`, which pins the guard
  *above* the `consumed > bytes.len` check 20 lines below it: with only a header in hand, that
  check would answer `TruncatedCase`.
- `header(0, 1, 1, past_output)` in a `[16_412]u8` buffer - 16 + 4 + 4 + 4 097 x 4 bytes, long
  enough for the whole case it declares - still answers `TooManyOutputValues`. This is the input
  that kills "delete the guard": without it the case reads, and `expectError` fails.
- `over[0 .. 16_412 - 1]` (16 411 bytes) answers `TooManyOutputValues` and not `TruncatedCase`:
  the guard sits above the whole-case guard, so moving it below `consumed` is a kill.
- `header(0, 1, 1, sample.case_output_values_max)` in a `[16_408]u8` buffer - 16 + 4 + 4 +
  4 096 x 4 - parses: `assert(one.?.output_bytes == 16_384)` and `assert(walk.rest.len == 0)`.
  These are the two postconditions, and both fire on a moved bound: at `>=` the parse answers
  `TooManyOutputValues` and `try walk.next()` fails; at `case_output_values_max + 1` the 4 097
  cases above parse and their `expectError` fails. `output_bytes` comes from the size table
  applied to the header's own count, not from a constant the test defines, so the assert on it
  is not a restatement.
- `header(0, past_elements, 1, past_output)` answers `TooManyElements` and
  `header(0, 1, past_rows, past_output)` answers `TooManyRows`, where `past_elements` is
  `case_vector_elements_max + 1` (4 097) and `past_rows` is `case_row_count_max + 1` (17). Each
  header trips two limit guards at once, and the answer names the one that runs first; an output
  guard moved above the other two answers `TooManyOutputValues` for both.

`assert(one != null)` is the third assert; `walk.next()` returns `?Case`, so it is what makes the
two asserts after it read a real case rather than unwrap a `null`.

### 7.3 Two assertions added to an existing test

`a case header that is truncated or declares an empty section is refused` gains one `expectError`:
`header(0, 0, 1, past_output)` - no vector elements *and* an output count past its bound - answers
`EmptyCase`. It pins the new guard below the empty guard, the same order the test already pins for
the two existing limit guards; an output guard placed above `EmptyCase` answers
`TooManyOutputValues` here.

## 8. Fitness risks

- `referenced-files` is the gate this change can break: a `.zig` under `tests/` that no `build.zig`
  root reaches fails it. Steps 3 and 5 pair every new file with a `b.path("…")` literal, and the
  scratch run measures `unreferenced_files 0`, `unregistered_files 0`.
- `tests` must not fall: 278 -> 279 (measured), and every moved declaration is in §7's list, so a
  lost test shows as 278 or a `zig build test` failure.
- `line-length`: the moved prose keeps its base length, and the new alias/doc lines and the new
  test are typed at <= 100 columns; the tree's `line_length_max` stays 100 (measured). `rms_norm_test.zig`
  carries three 100-column lines (Appendix C lines 27, 42 and 43): moved text, 100 columns at
  the base too (base lines 653, 668 and 669).
- `function-length` and `assertion-density` cannot move: no function or test body changes, so
  `fn_lines_max` stays 48, `density_functions` 155 and `assert_density` 2.064516129032258
  (measured; the analyzer counts asserts outside test blocks, and the three new asserts are inside
  a test).
- `no-vacuous-asserts`: measured 0 in the scratch tree, which holds the three new asserts.
- Layering and cycles: `compare.zig` imports only the `quant` module and `sample.zig`, so
  `layer_violations 0` and `import_cycles 0` (measured). Do not import `ops` from `compare.zig`.
- Mutation: with `FITNESS_MUTATION_BASE` at the task base the four new files count as changed, but
  `fitness/mutate.sh` plants only on changed lines outside test blocks, `comptime` blocks and
  `/// Test helper` bodies, and almost all the moved text lives inside one of those: `f32_at`,
  `f32_values` and `count_differences` in `compare.zig`, every `ulp_*` helper and every `matvec_*`
  helper are `/// Test helper:` bodies (10 of them, at `compare.zig:147,158,169`,
  `swiglu_test.zig:28,38,48,64` and `matvec_test.zig:58,78,101`). Measured on the scratch copy of
  Appendices A-F, `fitness/mutate.sh <scratch> <out> d9ec2ec`: 13 mutants planted, 13 killed, 0 that
  did not compile, 0 survivors, 0 equivalents, `mutants_truncated false`, 11 s. So no `tests/equivalent_mutants.jsonl` entry is needed: there is
  no survivor to claim, and the new bound test of §7.2 is what kills the guard mutants among those
  13. `unwritten`'s sentinel value is not planted by the pass; that is the tool's choice, not a
  test's, and this task adds no test that compares a value against the sentinel.
- `fuzz_ok`/`fuzz_edges` and `inspect_real_ok` are untouched: no `src/` file changes, so the 5 fuzz
  tests and the 83 GB `app inspect` run the same code.
- `build_ok`, `test_ok`, `fmt_ok`: 1 in the scratch copy (steps 6 and 7).

```fitness-prediction
{"files":41,"functions":190,"tests":279,"loc":14509,"fn_lines_max":48,"line_length_max":100,"asserts":322,"assert_density":2.064516129032258,"density_functions":155,"vacuous_asserts":0,"unreferenced_files":0,"unregistered_files":0,"parse_errors":0,"layer_violations":0,"import_cycles":0,"fuzz_tests":5,"build_ok":1,"test_ok":1,"fmt_ok":1,"inspect_real_ok":1,"mutation_ok":1,"mutants_planted":13,"mutants_killed":13,"mutants_survived":0,"mutants_equivalent":0}
```

## 9. Out of scope

- Moving, renaming, re-ordering or re-wording any test body, case-table number, golden `.bin`,
  `tests/golden/ops/README.md` or `tests/golden/gen/` file. Appendices A-F are the finished text;
  the only lines that differ from the base are those appendices show.
- Any other edit to `tests/golden/sample.zig`: its 7 tests, its `f32`-sample writer, and the
  `element_count_max`/`case_count_max` bounds stay as they are. In particular, do not bound
  `output_values` in the writer, and do not add a guard to `Cases.init` or `Cases.next`.
- Any change under `src/`, `fitness/`, `docs/`, `BACKLOG.md` or `factory/`, and any change to
  `tests/golden/framing_test.zig` or `tests/golden/dequantize_test.zig`.
- A fifth test file, a `tests/golden/compare/` directory, or a `for` loop over module names in
  `build.zig` (see §4.6).
- Making `rms_norm_epsilon`, `swiglu_ulp_max`, `ulp_order`, `ulp_difference`, `UlpReport`,
  `worst_ulp_difference`, `MatvecBound`, `matvec_bounds`, `matvec_operand_a`, `MatvecSections`,
  `matvec_sections` or `largest_relative_difference` `pub`, or moving any of them into
  `compare.zig`: §4.3 measures that exactly one file calls each.
- Any test beyond the one of §7.2 and the one assertion of §7.3, and no
  `tests/equivalent_mutants.jsonl`: the measured run of §8 leaves no survivor to claim.
- No whole-tree mutation run and no re-run of `fitness/run.sh` beyond what your prompt shows.

Appendix A is `tests/golden/compare.zig`, Appendix B `tests/golden/ops_test.zig`, Appendix C
`tests/golden/rms_norm_test.zig`, Appendix D `tests/golden/swiglu_test.zig`, Appendix E
`tests/golden/matvec_test.zig`, and Appendix F the diff of `build.zig` and
`tests/golden/sample.zig`. Each block is the bytes of the scratch copy that steps 6-8 of §6 were
run on.

## Appendix A: tests/golden/compare.zig (188 lines)

Measured bytes of the scratch copy; paste whole.

```zig
//! What more than one golden op test file needs: the case tables of `tests/golden/ops/`, the
//! bytes of the three op goldens, and the helpers that compare what an op of `src/ops/` writes
//! with the output section ggml wrote. The tables hold numbers read off the generated files, and
//! the bytes come from `@embedFile`, so nothing here opens a file or reads the model.
//! `ops_test.zig` pins what the three files are - their framing, their byte ranges, their
//! checksums and their README - and `rms_norm_test.zig`, `swiglu_test.zig` and `matvec_test.zig`
//! hand one op the operands of its own case. Each of the four reaches this file by a relative
//! `@import`, the way `tests/golden/sample.zig` is reached.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader, whose f32 width the helpers use

pub const rms_norm_bin = @embedFile("ops/rms_norm.bin");
pub const matvec_bin = @embedFile("ops/matvec.bin");
pub const swiglu_bin = @embedFile("ops/swiglu.bin");

/// One case of an op file: the four fields its header declares, the operand width the size
/// table prices for that format, the half-open byte range the generated file gives it, and the
/// FNV-1a of its output section. Every number was read off the generated file.
pub const Case = struct {
    kind: TensorType,
    vector_elements: u32,
    row_count: u32,
    output_values: u32,
    tensor_bytes: u64,
    first_byte: u64,
    last_byte: u64,
    output_checksum: u64, // over the `output_values` f32 values, in order
};

/// One op file: its bytes, the format its cases share (`null` where the file holds one case per
/// format and so names none), its cases in order, its length and its FNV-1a.
pub const File = struct {
    bytes: []const u8,
    kind: ?TensorType,
    cases: []const Case,
    file_bytes: u64,
    checksum: u64, // over those bytes
};

pub const rms_norm_cases = [_]Case{
    .{
        .kind = .f32,
        .vector_elements = 2_560,
        .row_count = 1,
        .output_values = 2_560,
        .tensor_bytes = 10_240,
        .first_byte = 0,
        .last_byte = 30_736,
        .output_checksum = 0x69d3_cda7_f73a_effc,
    },
};

pub const matvec_cases = [_]Case{
    .{
        .kind = .q4_k,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 23_040,
        .first_byte = 0,
        .last_byte = 33_424,
        .output_checksum = 0x58fd_81d9_6a1a_91b8,
    },
    .{
        .kind = .q6_k,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 33_600,
        .first_byte = 33_424,
        .last_byte = 77_408,
        .output_checksum = 0x29be_53ae_1bec_ae10,
    },
    .{
        .kind = .iq3_s,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 17_600,
        .first_byte = 77_408,
        .last_byte = 105_392,
        .output_checksum = 0xcde4_d728_6ae4_7d68,
    },
    .{
        .kind = .iq4_xs,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 21_760,
        .first_byte = 105_392,
        .last_byte = 137_536,
        .output_checksum = 0xaec1_30be_7ae4_5f83,
    },
    .{
        .kind = .bf16,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 81_920,
        .first_byte = 137_536,
        .last_byte = 229_840,
        .output_checksum = 0xe0a1_f86a_3edf_0391,
    },
};

pub const swiglu_cases = [_]Case{
    .{
        .kind = .f32,
        .vector_elements = 640,
        .row_count = 1,
        .output_values = 640,
        .tensor_bytes = 2_560,
        .first_byte = 0,
        .last_byte = 7_696,
        .output_checksum = 0x5be0_ca43_6a50_86a5,
    },
};

pub const files = [_]File{
    .{
        .bytes = rms_norm_bin,
        .kind = .f32, // the norm weight is f32, as the file's one case declares
        .cases = &rms_norm_cases,
        .file_bytes = 30_736,
        .checksum = 0xd40f_567c_6c36_f3cc,
    },
    .{
        .bytes = matvec_bin,
        .kind = null, // one case per quantized format, so the file names no single one
        .cases = &matvec_cases,
        .file_bytes = 229_840,
        .checksum = 0x3afb_c8ac_5820_e07c,
    },
    .{
        .bytes = swiglu_bin,
        .kind = .f32, // the gate vector is f32, as the file's one case declares
        .cases = &swiglu_cases,
        .file_bytes = 7_696,
        .checksum = 0x7604_e53f_b22b_2f79,
    },
};

/// Test helper: one little-endian f32 of an output section, at byte `at`.
pub fn f32_at(bytes: []const u8, at: u64) f32 {
    assert(at + 4 <= bytes.len); // the value is inside the section the caller named
    return @bitCast(std.mem.readInt(u32, bytes[@intCast(at)..][0..4], .little));
}

// What no op writes for these cases: a float whose bits are all ones is a quiet NaN, every operand
// of every case here is finite, and so an output slot that an op left unwritten keeps it:
// `count_differences` below counts such a slot as a difference, never as a match.
pub const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the `values.len` little-endian f32 values of `bytes`, read into `values` in place.
/// Four bytes per value, taken through `readInt` from a fixed-size window, so the alignment of the
/// embedded file's bytes is nothing the read has to assume.
pub fn f32_values(bytes: []const u8, values: []f32) void {
    assert(bytes.len == values.len * sample.f32_bytes_per_element);
    for (values, 0..) |*value, index| {
        const at = index * sample.f32_bytes_per_element;
        value.* = @bitCast(std.mem.readInt(u32, bytes[at..][0..4], .little));
    }
}

/// Test helper: how many of `made` differ in their bits from the f32 values held by `output`. The
/// first four differences are printed with the index of the value, which is how a porting
/// difference gets found rather than only counted.
pub fn count_differences(made: []const f32, output: []const u8) u32 {
    assert(made.len * sample.f32_bytes_per_element == output.len);
    var different: u32 = 0;
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
        if (@as(u32, @bitCast(value)) != golden_bits) {
            if (different < 4) {
                std.debug.print("output[{d}] is {x:0>8}, the golden holds {x:0>8}\n", .{
                    index, @as(u32, @bitCast(value)), golden_bits,
                });
            }
            different += 1;
        }
    }
    return different;
}
```

## Appendix B: tests/golden/ops_test.zig (531 lines)

Measured bytes of the scratch copy; paste whole.

```zig
//! The golden CPU ops of `tests/golden/ops/`, one file per reference op of milestone M2, read
//! through the case framing of `sample.zig`: what each case declares, what its three sections
//! cost, and the byte ranges the generated file gives them. `ops.c` builds each case as a
//! one-thread ggml graph and writes ggml's answer, so these tests pin the framing and the bytes
//! rather than re-deriving the arithmetic: one FNV-1a per file and one per output section say
//! which bytes ggml made, and a matvec case holds ggml's row beside the exact row so the two can
//! be told apart. The bytes come from `@embedFile`, so nothing here opens a file or reads the
//! The case tables and the comparison helpers those files share are in `compare.zig`, and each
//! op's own comparison tests are in `rms_norm_test.zig`, `swiglu_test.zig` and `matvec_test.zig`,
//! one file per op of `src/ops/`: each hands that op its case's operands and counts the values
//! that differ from ggml's - RMSNorm's bit for bit, matvec's bit for bit against the exact half
//! of its output section and within the bound its README records against ggml's half, and
//! SwiGLU's within a bound on the ulp difference per element, because Zig's `@exp` need not round
//! like the `ggml_v_expf` that made those bytes.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader and the walk over a file
const compare = @import("compare.zig"); // the case tables and the helpers an op test file shares

const rms_norm_bin = compare.rms_norm_bin; // the three golden files, embedded by `compare.zig`
const matvec_bin = compare.matvec_bin;
const swiglu_bin = compare.swiglu_bin;
const files = compare.files; // one table row per case of each of them
const rms_norm_cases = compare.rms_norm_cases;
const matvec_cases = compare.matvec_cases;
const swiglu_cases = compare.swiglu_cases;
const f32_at = compare.f32_at; // the one helper this file and an op test file both call

const ops_readme = @embedFile("ops/README.md");

/// Size budget of the op goldens. Units: bytes, over the three files of `tests/golden/ops/`
/// together; the thirteen quant files hold a budget of the same width in `framing_test.zig`, and
/// it is exclusive like that one. The three files measure 268 272 bytes, so a wider case or
/// another format still fits.
const op_file_bytes_max: u64 = 1_048_576; // one mebibyte, an exclusive bound

comptime {
    // The fixtures, not the reader: a file that is not the one its table describes would make
    // every range and checksum below agree with the wrong bytes.
    assert(rms_norm_bin.len == 30_736);
    assert(matvec_bin.len == 229_840);
    assert(swiglu_bin.len == 7_696);
    // One table row per case of each file, and the matvec file is the one at the case limit.
    assert(rms_norm_cases.len == 1);
    assert(matvec_cases.len == sample.case_count_max);
    assert(swiglu_cases.len == 1);
    // The widest case the two limits allow prices its operand `a` without the size table
    // refusing it: 65 536 elements of q4_K is 256 whole blocks, 36 864 bytes. So a header at
    // either limit is refused by the limit alone, and not by a size table that cannot price
    // what it declares.
    const widest_elements: u64 = sample.case_vector_elements_max * sample.case_row_count_max;
    assert((quant.row_bytes(.q4_k, widest_elements) catch 0) == 36_864);
}

/// Test helper: one case header as the generator writes it, four little-endian `u32` and nothing
/// else. Sixteen bytes is enough for every guard that fires before a length is derived.
fn header(type_id: u32, vector_elements: u32, row_count: u32, output_values: u32) [16]u8 {
    var bytes: [16]u8 = undefined;
    std.mem.writeInt(u32, bytes[0..4], type_id, .little);
    std.mem.writeInt(u32, bytes[4..8], vector_elements, .little);
    std.mem.writeInt(u32, bytes[8..12], row_count, .little);
    std.mem.writeInt(u32, bytes[12..16], output_values, .little);
    return bytes;
}

/// Test helper: the first case of `bytes`, thrown away. The walk is the only public way into the
/// reader, so a refusal test hands `init` its buffer and asks the first `next` what it answers.
fn first_case(bytes: []const u8, expected: ?TensorType) !void {
    var walk = try sample.Cases.init(bytes, expected);
    _ = try walk.next();
}

/// Test helper: the whole walk of `bytes`, thrown away, so a limit test can ask what it answers.
fn drain(bytes: []const u8, expected: ?TensorType) !void {
    var walk = try sample.Cases.init(bytes, expected);
    while (try walk.next()) |_| {}
}

/// Test helper: whether `total` bytes of op goldens fit the budget above. Units: bytes. The
/// budget is a limit over files a later task will grow, so the predicate that applies it is what
/// a test can put on both sides of the bound.
fn fits_budget(total: u64) bool {
    return total < op_file_bytes_max;
}

/// Test helper: how many times `needle` occurs in `haystack`.
fn count(haystack: []const u8, needle: []const u8) u32 {
    assert(needle.len > 0); // an empty needle would count every position
    var found: u32 = 0;
    var rest: []const u8 = haystack;
    while (std.mem.indexOf(u8, rest, needle)) |hit| {
        found += 1;
        rest = rest[hit + needle.len ..];
    }
    return found;
}

test "every case is framed as its op and shaped as its header says" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var index: u32 = 0;
        var position: u64 = 0;
        while (try walk.next()) |got| {
            const want = file.cases[index];
            index += 1;
            // The four header fields, read back as the table has them.
            try std.testing.expectEqual(want.kind, got.tensor_type);
            try std.testing.expectEqual(want.vector_elements, got.vector_elements);
            try std.testing.expectEqual(want.row_count, got.row_count);
            try std.testing.expectEqual(want.output_values, got.output_values);
            // Operand `a` costs what the size table prices for that format, which is what the
            // generated file really spends on it: q4_K 23 040, q6_K 33 600, iq3_s 17 600, iq4_xs
            // 21 760 and bf16 81 920 bytes for the same 40 960 elements.
            try std.testing.expectEqual(want.tensor_bytes, got.tensor_bytes);
            const consumed: u64 = sample.case_header_bytes + got.tensor_bytes + got.vector_bytes +
                got.output_bytes;
            // The case sits where the measured byte map says it does, and is as long as that map
            // says it is, so the output section ends where the next case begins.
            try std.testing.expectEqual(want.first_byte, position);
            try std.testing.expectEqual(want.last_byte, position + consumed);
            const output_start: u64 = position + sample.case_header_bytes + got.tensor_bytes +
                got.vector_bytes;
            assert(output_start + got.output_bytes == want.last_byte);
            position += consumed;
        }
        // The walk handed out exactly the table's cases, and the file holds no case the table
        // lacks.
        try std.testing.expectEqual(@as(u32, @intCast(file.cases.len)), index);
        try std.testing.expectEqual(index, walk.walked);
    }
}

test "the op files fit their budget and each holds what its name says" {
    // The case count of each file, read off the generated file, and the budget next to it.
    const counts = [_]u32{ 1, 5, 1 };
    var total: u64 = 0;
    for (files, counts) |file, case_count| {
        total += file.bytes.len;
        try std.testing.expectEqual(file.file_bytes, file.bytes.len); // the table's own measure
        try std.testing.expectEqual(case_count, @as(u32, @intCast(file.cases.len)));
        assert(file.bytes.len > 0); // an empty file would hold no op at all
    }
    assert(fits_budget(total)); // the three files together, against the budget that holds them
    // The budget on both sides of its own bound. 1 MiB is 1024 x 1024 = 1 048 576 bytes and the
    // budget is exclusive, so 1 048 575 bytes of goldens fit and 1 048 576 do not: a budget
    // constant moved by one byte would let through a golden set the limit of the task refuses,
    // and no other input here reads the constant.
    assert(fits_budget(1_048_575)); // one byte under a mebibyte fits
    assert(!fits_budget(1_048_576)); // and a whole mebibyte does not
    // One file per op: the RMSNorm and SwiGLU files hold one case each, and the matvec file as
    // many as the framing allows - a count read off the generated file, not off the limit above
    // it.
    try std.testing.expectEqual(sample.case_count_max, counts[1]);
    // `rms_norm.bin` is the file its single case implies: 16 + 10 240 + 10 240 + 10 240.
    const rms = &rms_norm_cases[0];
    try std.testing.expectEqual(
        sample.case_header_bytes + rms.tensor_bytes + rms.vector_elements * 4 +
            rms.output_values * 4,
        rms.last_byte - rms.first_byte,
    );
}

test "a case that declares a type its file does not hold is refused" {
    // An F16 case where `rms_norm.bin` names F32. Sixteen bytes hold only the header, so the
    // refusal can only come from the type check: no length is derived before it has passed.
    try std.testing.expectError(
        error.TypeMismatch,
        first_case(&header(1, 2_560, 1, 2_560), .f32),
    );
    // Id 2 is q4_0, a ggml id outside the thirteen the product knows: the table answers alike
    // in the file that names F32 and in the file that names none.
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(2, 2_560, 1, 2_560), .f32),
    );
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(2, 2_560, 1, 2_560), null),
    );
    // An id beyond the ggml range the table covers at all.
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(0xFFFF_FFFF, 2_560, 1, 2_560), null),
    );
    // The type check sits above the empty check: no elements and an F16 id still answers by type.
    try std.testing.expectError(error.TypeMismatch, first_case(&header(1, 0, 1, 0), .f32));
    // A format the table knows in a file that names none: q8_0 is not one of the matvec cases,
    // and still reads, because only the size table prices what it costs. 16 + 2 720 + 10 240 +
    // 4 is the whole buffer, so nothing is left to refuse this one.
    var q8: [12_980]u8 = undefined;
    @memcpy(q8[0..16], &header(8, 2_560, 1, 1));
    var walk = try sample.Cases.init(&q8, null);
    const one = try walk.next();
    assert(one != null);
    assert(one.?.tensor_bytes == 2_720); // 2 560 elements of q8_0: 80 blocks of 34 bytes
    assert(walk.rest.len == 0); // and the buffer is exactly that case
}

test "a case header field used as a section length is refused" {
    // The whole of `rms_norm.bin` with its output section one value longer than the file holds:
    // 16 + 10 240 + 10 240 + 10 244 is four bytes past the end of the file.
    var rms: [30_736]u8 = undefined;
    @memcpy(&rms, rms_norm_bin);
    std.mem.writeInt(u32, rms[12..16], 2_561, .little);
    try std.testing.expectError(error.TruncatedCase, first_case(&rms, .f32));
    // One value shorter, with every byte of the file still there: the case reads, and the walk
    // refuses the four bytes left over. A guard that priced the section as "at most what is left"
    // would call this file covered.
    std.mem.writeInt(u32, rms[12..16], 2_559, .little);
    var short = try sample.Cases.init(&rms, .f32);
    const one = try short.next();
    assert(one != null);
    assert(one.?.output_bytes == 2_559 * sample.f32_bytes_per_element);
    assert(short.rest.len == 4); // four bytes of a section the header no longer claims
    try std.testing.expectError(error.TruncatedCase, short.next());
    // One element wider, so all three sections grow: 16 + 10 244 + 10 244 + 10 244 where the file
    // has 30 736 bytes.
    std.mem.writeInt(u32, rms[4..8], 2_561, .little);
    std.mem.writeInt(u32, rms[12..16], 2_561, .little);
    try std.testing.expectError(error.TruncatedCase, first_case(&rms, .f32));
    // A q4_K case whose vector is one whole q4_K block wider, in a buffer the size of the 33 424
    // bytes the first matvec case really takes: 2 816 elements over 16 rows costs 25 344 bytes of
    // operand a, 2 304 more than the file gives that case — one more block a row, 16 rows.
    var wide_a: [33_424]u8 = undefined;
    @memcpy(&wide_a, matvec_bin[0..33_424]);
    @memcpy(wide_a[0..16], &header(12, 2_816, 16, 32));
    try std.testing.expectError(error.TruncatedCase, first_case(&wide_a, null));
    // One row more than the RMSNorm case declares, against a buffer one byte short of what that
    // case would then cost: 16 + 20 480 + 10 240 + 10 240 = 40 976 bytes. The same header in a
    // buffer of exactly 40 976 reads, which is what pins the bound at "it fits" and not below it.
    var rows: [40_976]u8 = undefined;
    @memcpy(rows[0..16], &header(0, 2_560, 2, 2_560));
    try std.testing.expectError(error.TruncatedCase, first_case(rows[0 .. 40_976 - 1], .f32));
    try first_case(&rows, .f32);
}

test "the tensor length comes from the size table applied to both counts" {
    // 2 555 elements x 16 rows is 40 880 elements, and a q4_K block is 256 elements: the count is
    // not a whole number of blocks, so the size table refuses it whatever the buffer holds, and a
    // 16-byte buffer leaves nothing else the reader could answer with.
    try std.testing.expectError(
        error.NotBlockAligned,
        first_case(&header(12, 2_555, 16, 32), null),
    );
    // 128 elements x 2 rows is 256 elements, one whole q4_K block: the product of the two
    // counts is what is sized, and it costs 512 bytes of operand a for bf16, 512 of operand b
    // and 128 of output.
    var narrow: [1_168]u8 = undefined;
    @memcpy(narrow[0..16], &header(30, 128, 2, 32));
    try std.testing.expectError(error.TruncatedCase, first_case(narrow[0 .. 1_168 - 1], null));
    var walk = try sample.Cases.init(&narrow, null);
    const one = try walk.next();
    assert(one != null);
    assert(one.?.tensor_bytes == 512); // 256 elements of bf16, priced by the table
    assert(one.?.vector_bytes == 512); // 128 elements, f32
    assert(one.?.output_bytes == 128); // 32 values, f32
    assert(walk.rest.len == 0); // the buffer is exactly that case
    // The same counts as a q4_K case, where 256 elements is 144 bytes rather than 512: the format
    // decides the price, not the element count alone. 16 + 144 + 512 + 128 is the whole buffer.
    var q4: [800]u8 = undefined;
    @memcpy(q4[0..16], &header(12, 128, 2, 32));
    var q4_walk = try sample.Cases.init(&q4, null);
    const q4_case = try q4_walk.next();
    assert(q4_case != null);
    assert(q4_case.?.tensor_bytes == 144);
    assert(q4_walk.rest.len == 0);
}

test "a case header that is truncated or declares an empty section is refused" {
    // Fifteen bytes of the first case of `rms_norm.bin`: one byte short of a header.
    try std.testing.expectError(
        error.TruncatedCase,
        first_case(rms_norm_bin[0 .. sample.case_header_bytes - 1], .f32),
    );
    // No vector elements, no rows, and no output values: each is a case with nothing to read.
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 0, 1, 2_560), .f32));
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 2_560, 0, 2_560), .f32));
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 2_560, 1, 0), .f32));
    // No elements *and* seventeen rows: the empty answer comes first, because a limit guard above
    // the empty guard would call this header over-large rather than empty.
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 0, 17, 0), .f32));
    // The other two empty fields each paired with an element count past its own bound: the
    // element limit is a limit guard too, and both headers are still empty cases, so the empty
    // guard sits above it and not between it and the row guard.
    const past_elements = sample.case_vector_elements_max + 1; // 4 097, one past the bound
    const no_rows_past = header(0, past_elements, 0, 1); // past the element bound, no rows
    const no_output_past = header(0, past_elements, 1, 0); // and the same with no output values
    try std.testing.expectError(error.EmptyCase, first_case(&no_rows_past, .f32));
    try std.testing.expectError(error.EmptyCase, first_case(&no_output_past, .f32));
    // No vector elements *and* an output count past its own bound: the empty guard sits above
    // the output limit too, so this header is an empty case and not an over-large one.
    const past_output = sample.case_output_values_max + 1; // 4 097, one past the value bound
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 0, 1, past_output), .f32));
    // An empty file holds no case at all.
    try std.testing.expectError(error.TruncatedCase, sample.Cases.init("", .f32));
}

test "a declared element or row count over the limit is refused before it is priced" {
    const past_elements = sample.case_vector_elements_max + 1; // 4 097, one past the bound
    const past_rows = sample.case_row_count_max + 1; // 17, one past the row bound
    // A billion vector elements of f32 is not a whole number of anything, so a guard that sized
    // the row first would answer `NotBlockAligned` or an overflow instead of the limit.
    try std.testing.expectError(
        error.TooManyElements,
        first_case(&header(0, 1_000_000_000, 1, 1), .f32),
    );
    // A billion rows with seventeen elements: the row limit answers, and a guard that multiplied
    // the two counts before comparing either would answer something else for this header.
    try std.testing.expectError(
        error.TooManyRows,
        first_case(&header(0, 17, 1_000_000_000, 1), .f32),
    );
    // One element and one row over the limits, each with the other field legal.
    try std.testing.expectError(
        error.TooManyElements,
        first_case(&header(0, past_elements, 1, 1), .f32),
    );
    try std.testing.expectError(
        error.TooManyRows,
        first_case(&header(0, 2_560, past_rows, 1), .f32),
    );
    // Both counts past their bound at once: the element guard sits above the row guard, so the
    // element limit is what answers here, and those two guards in the other order would say
    // `TooManyRows` for the same sixteen bytes.
    const both_past = header(0, past_elements, past_rows, 1);
    try std.testing.expectError(error.TooManyElements, first_case(&both_past, .f32));
    // A case at each limit exactly is refused by nothing, which is what pins `>` and not `>=` on
    // both bounds: 4 096 f32 elements cost 16 384 bytes of operand a and 16 384 of operand b.
    var wide: [16 + 16_384 + 16_384 + 4]u8 = undefined;
    @memcpy(wide[0..16], &header(0, sample.case_vector_elements_max, 1, 1));
    var walk = try sample.Cases.init(&wide, .f32);
    const at_max = try walk.next();
    assert(at_max != null);
    assert(at_max.?.tensor_bytes == 16_384);
    assert(at_max.?.vector_bytes == 16_384);
    // Sixteen rows is the row limit exactly, and the real matvec cases declare it, so a guard
    // that refused the limit itself would refuse `matvec.bin` too - the walk of that file is
    // the input that pins `>` and not `>=` on the row bound.
}

test "a declared output value count over the limit is refused before it is priced" {
    const past_output = sample.case_output_values_max + 1; // 4 097, one past the value bound
    // Sixteen bytes hold only the header. One f32 element in one row costs 4 bytes of operand
    // `a` and 4 of operand `b`, so the guard further down that requires the whole case to be in
    // hand would answer `TruncatedCase` for these bytes if no limit refused them first.
    try std.testing.expectError(
        error.TooManyOutputValues,
        first_case(&header(0, 1, 1, past_output), .f32),
    );
    // The same header in a buffer long enough for the whole case it declares: 16 + 4 + 4 +
    // 4 097 x 4 = 16 412 bytes. Nothing but the limit stands between this case and a read, so
    // the refusal is the bound itself and not a short buffer.
    var over: [16_412]u8 = undefined;
    @memcpy(over[0..16], &header(0, 1, 1, past_output));
    try std.testing.expectError(error.TooManyOutputValues, first_case(&over, .f32));
    // One byte less, so this header trips the output limit and the whole-case guard at once: the
    // limit sits above the guard on `consumed > bytes.len`, and those two guards in the other
    // order would answer `TruncatedCase` for the same bytes.
    try std.testing.expectError(
        error.TooManyOutputValues,
        first_case(over[0 .. 16_412 - 1], .f32),
    );
    // The bound exactly is refused by nothing: 4 096 values cost 4 096 x 4 = 16 384 bytes of
    // output, and the whole case costs 16 + 4 + 4 + 16 384 = 16 408 bytes. That is what pins
    // `>` on this bound and not `>=`.
    var at: [16_408]u8 = undefined;
    @memcpy(at[0..16], &header(0, 1, 1, sample.case_output_values_max));
    var walk = try sample.Cases.init(&at, .f32);
    const one = try walk.next();
    assert(one != null);
    assert(one.?.output_bytes == 16_384); // 4 096 values at four bytes each
    assert(walk.rest.len == 0); // and the buffer is exactly that case
    // The two count guards sit above this one: a header past the element bound and past the
    // output bound answers `TooManyElements`, and one past the row bound and past the output
    // bound answers `TooManyRows`. Those limits in the other order answer
    // `TooManyOutputValues` for the same sixteen bytes.
    const past_elements = sample.case_vector_elements_max + 1; // 4 097, one past the bound
    const past_rows = sample.case_row_count_max + 1; // 17, one past the row bound
    try std.testing.expectError(
        error.TooManyElements,
        first_case(&header(0, past_elements, 1, past_output), .f32),
    );
    try std.testing.expectError(
        error.TooManyRows,
        first_case(&header(0, 1, past_rows, past_output), .f32),
    );
}

test "more cases than the limit are refused, not walked to their end" {
    // `matvec.bin` plus its own first case again: six well-formed cases that cover the buffer
    // exactly, where the limit allows five.
    const six = matvec_bin ++ matvec_bin[0..33_424];
    assert(six.len == 263_264); // five cases of the file plus its first case again
    try std.testing.expectError(error.CasesCountTooLarge, drain(six, null));
    // `matvec.bin` twice: ten cases, every one of them agreeing with its own sizes, so nothing
    // but the limit can stop this walk.
    try std.testing.expectError(error.CasesCountTooLarge, drain(matvec_bin ++ matvec_bin, null));
    // Five cases are allowed: a guard that fired one case earlier would stop here, and one that
    // fired only above the limit would walk a six-case file to its end.
    var walk = try sample.Cases.init(matvec_bin, null);
    var handed: u32 = 0;
    while (try walk.next()) |_| handed += 1;
    try std.testing.expectEqual(sample.case_count_max, handed);
}

test "the cases of a file cover it exactly, and a cut file is refused" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var covered: u64 = 0;
        var before: u64 = file.bytes.len;
        while (try walk.next()) |one| {
            const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
                one.output_bytes;
            assert(consumed == before - walk.rest.len); // one case at a time, no overlap
            covered += consumed;
            before = walk.rest.len;
        }
        try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the cases cover the file
        try std.testing.expectEqual(file.bytes.len, covered); // and every byte of it is a case
    }
    // The last 128 bytes of `matvec.bin` are its bf16 case's output section: with them gone the
    // fifth case is cut, and only a walk that read four whole ones reaches the cut.
    var cut = try sample.Cases.init(matvec_bin[0..229_712], null);
    var read: u32 = 0;
    while (read < sample.case_count_max) : (read += 1) {
        const one = cut.next() catch |err| {
            assert(err == error.TruncatedCase); // the fifth case is the one that is cut
            break;
        };
        assert(one != null);
    }
    try std.testing.expectEqual(@as(u32, 4), read); // four cases read before the refusal
    // One byte gone from the end of `rms_norm.bin`: its single case no longer fits.
    try std.testing.expectError(
        error.TruncatedCase,
        first_case(rms_norm_bin[0 .. 30_736 - 1], .f32),
    );
}

test "the two matvec output halves differ, and every output value is finite" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var position: u64 = 0;
        while (try walk.next()) |one| {
            const output_start: u64 = position + sample.case_header_bytes + one.tensor_bytes +
                one.vector_bytes;
            const output: []const u8 = file.bytes[output_start..][0..one.output_bytes];
            var index: u32 = 0;
            while (index < one.output_values) : (index += 1) {
                const value = f32_at(output, index * sample.f32_bytes_per_element);
                assert(!std.math.isNan(value)); // ggml wrote a number, not a NaN
                assert(!std.math.isInf(value)); // and a finite one, at that
            }
            // A matvec case holds ggml's row and then the exact row, so tell them apart.
            if (one.output_values == 2 * one.row_count) {
                const half: u64 = one.row_count * sample.f32_bytes_per_element;
                var differs: u32 = 0;
                var row: u32 = 0;
                while (row < one.row_count) : (row += 1) {
                    const at: u64 = row * sample.f32_bytes_per_element;
                    if (f32_at(output, at) != f32_at(output, at + half)) differs += 1;
                }
                // On every row of every case here, ggml's mul_mat is not the exact dot: it first
                // quantizes the input vector to the format's `vec_dot_type`, which is why the
                // tolerance an op test needs is a per-format bound and never `==`.
                try std.testing.expectEqual(one.row_count, differs);
                try std.testing.expect(
                    sample.checksum(output[0..half]) != sample.checksum(output[half..]),
                );
            }
            position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
                one.output_bytes;
        }
    }
}

test "the output sections of the op goldens are pinned bit for bit" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var index: u32 = 0;
        var position: u64 = 0;
        while (try walk.next()) |one| {
            const output_start: u64 = position + sample.case_header_bytes + one.tensor_bytes +
                one.vector_bytes;
            const output: []const u8 = file.bytes[output_start..][0..one.output_bytes];
            const want: u64 = file.cases[index].output_checksum;
            try std.testing.expectEqual(want, sample.checksum(output));
            index += 1;
            position = file.cases[index - 1].last_byte;
        }
        try std.testing.expectEqual(@as(u32, @intCast(file.cases.len)), index);
    }
}

test "the op golden files are pinned bit for bit" {
    for (files) |file| {
        try std.testing.expectEqual(file.checksum, sample.checksum(file.bytes));
    }
    // The three files hash apart, so a table that paired a file with another file's checksum
    // would be caught here and not only by the walk of the file it sits in.
    assert(sample.checksum(rms_norm_bin) != sample.checksum(swiglu_bin));
    assert(sample.checksum(swiglu_bin) != sample.checksum(matvec_bin));
}

test "the README names the tensors, the metadata and the ggml build the run recorded" {
    const named = [_][]const u8{
        "blk.0.hc_attn_norm.weight", // the RMSNorm weight
        "blk.0.attn_gate.weight", // the q4_K matvec rows
        "blk.0.attn_qkv.weight", // the q6_K matvec rows
        "blk.17.ffn_gate_exps.weight", // the iq3_s matvec rows
        "blk.0.ffn_up_shexp.weight", // the iq4_xs matvec rows
        "blk.0.ffn_gate_inp.weight", // the bf16 matvec rows
        "general.architecture", // the key that names the two widths
        "general.name", // the key that names the model
        "qwen4exp.embedding_length", // the width the matvec and RMSNorm cases declare
        "qwen4exp.expert_feed_forward_length", // the width the SwiGLU case declares
        "qwen4exp.attention.layer_norm_rms_epsilon", // the key the epsilon comes from
        "0x4C6165644F664C65", // the seed of the input generator
        "Strata commit:", // which ggml made these bytes
    };
    for (named) |name| {
        try std.testing.expect(std.mem.indexOf(u8, ops_readme, name) != null);
    }
    // The generator's own fallback for a name it could not read: its absence is what makes the
    // lines above a fact about this model rather than a placeholder the run left in.
    try std.testing.expectEqual(@as(u32, 0), count(ops_readme, "unknown"));
    try std.testing.expectEqual(@as(u32, 0), count(ops_readme, "not found"));
}
```

## Appendix C: tests/golden/rms_norm_test.zig (63 lines)

Measured bytes of the scratch copy; paste whole.

```zig
//! The RMSNorm golden: the one f32 case of `tests/golden/ops/rms_norm.bin`, its two operand
//! sections handed to `src/ops/rms_norm.zig`, and its output section compared bit for bit with
//! what ggml wrote there. The framing of that case - what its header declares and what each of
//! its sections costs - is pinned in `ops_test.zig`; the case table and the comparison helpers
//! this file calls are in `compare.zig`, so this file holds the comparison and nothing else. The
//! bytes come from `@embedFile`, so nothing here opens a file or reads the model.

const std = @import("std");
const sample = @import("sample.zig"); // the case reader, and the limits the buffers are sized by
const compare = @import("compare.zig"); // the case tables and the shared comparison helpers
const rms_norm = @import("ops").rms_norm; // `build.zig` points this at `src/ops.zig`

const files = compare.files; // this golden is the first file of the table
const rms_norm_cases = compare.rms_norm_cases;
const f32_values = compare.f32_values; // the helpers an op test file besides this one needs
const count_differences = compare.count_differences;
const unwritten = compare.unwritten;

// The epsilon the RMSNorm golden was computed with: `README.md` records it as the f32 the model's
// metadata holds under `qwen4exp.attention.layer_norm_rms_epsilon`, written 9.99999997e-07, which
// is the f32 0x3586_37bd. An op case's header carries no epsilon of its own, so the op is handed
// the value `ops.c` handed ggml, and the golden's output is what that value produced.
const rms_norm_epsilon: f32 = 9.99999997e-07;

test "the RMSNorm op reproduces the output of its golden case bit for bit" {
    // `rms_norm.bin`, the first of the three: its one case names f32, so `Cases.init` refuses the
    // file unless every case is f32, and its element count is inside the limit that makes the three
    // buffers below long enough for whatever the header declares.
    const file = files[0];
    var weight: [sample.case_vector_elements_max]f32 = undefined;
    var vector: [sample.case_vector_elements_max]f32 = undefined;
    var made: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        // The weight vector is operand `a` and the vector being normalized operand `b`, the order
        // `ops.c` writes them in. All three sections are f32, so each costs 4 bytes per element.
        const weight_start: u64 = position + sample.case_header_bytes;
        const vector_start: u64 = weight_start + one.tensor_bytes;
        const output_start: u64 = vector_start + one.vector_bytes;
        f32_values(file.bytes[weight_start..][0..one.tensor_bytes], weight[0..one.vector_elements]);
        f32_values(file.bytes[vector_start..][0..one.vector_bytes], vector[0..one.vector_elements]);
        rms_norm(
            made[0..one.vector_elements],
            vector[0..one.vector_elements],
            weight[0..one.vector_elements],
            rms_norm_epsilon,
        );
        try std.testing.expectEqual(@as(u32, 0), count_differences(
            made[0..one.vector_elements],
            file.bytes[output_start..][0..one.output_bytes],
        ));
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    // Every RMSNorm case of the file ran: the walk stopped exactly where the table says the file
    // ends, and it handed out one case per table row.
    try std.testing.expectEqual(@as(u32, rms_norm_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}
```

## Appendix D: tests/golden/swiglu_test.zig (162 lines)

Measured bytes of the scratch copy; paste whole.

```zig
//! The SwiGLU golden: the one f32 case of `tests/golden/ops/swiglu.bin`, its gate and up vectors
//! handed to `src/ops/swiglu.zig`, and its output section compared with what ggml wrote there -
//! not bit for bit, because the golden's `exp` is `ggml_v_expf` and this op takes `@exp`, but
//! within a bound on the ulp difference of every single element. The framing of that case is
//! pinned in `ops_test.zig`, and the case table and the helpers this file shares with another op
//! test file are in `compare.zig`. The bytes come from `@embedFile`, so nothing here opens a file
//! or reads the model.

const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig"); // the case reader, and the limits the buffers are sized by
const compare = @import("compare.zig"); // the case tables and the shared comparison helpers
const swiglu = @import("ops").swiglu; // `build.zig` points this at `src/ops.zig`

const files = compare.files; // this golden is the third file of the table
const swiglu_cases = compare.swiglu_cases;
const f32_values = compare.f32_values; // the helpers an op test file besides this one needs
const unwritten = compare.unwritten;

// The largest difference this op is allowed against its golden case, in f32 ulps per element. The
// golden's `exp` is `ggml_v_expf` of the ggml build `tests/golden/ops/README.md` records, and this
// op takes `@exp`, so the case cannot be pinned bit for bit the way the RMSNorm case is. Measured
// with `src/ops/swiglu.zig` on the one case of `swiglu.bin`: 12 of its 640 output values differ,
// the worst of them by 3 ulps at element 585, so the bound leaves one ulp of room and is not a
// bound this port happens to sit at.
const swiglu_ulp_max: u32 = 4;

/// Test helper: the bits of one f32 as an ordered key that grows with the value: a negative float
/// keeps its sign bit and has its 31 magnitude bits inverted, which sorts -max below -1.0 below
/// -0.0, and the whole is read as `i32`, where the most negative float is the most negative key
/// and +max the most positive. The distance between two keys is the number of representable f32
/// values between them, one for -0.0 and +0.0.
fn ulp_order(bits: u32) i32 {
    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
    return @bitCast(flipped);
}

/// Test helper: how many f32 steps `made` sits from `golden`. Every key is an `i32`, so the
/// distance fits a `u32`. A quiet NaN carries the key of a huge negative, which puts it over two
/// billion steps from any finite value: an output slot the op left unwritten is never inside the
/// bound.
fn ulp_difference(made: f32, golden: f32) u32 {
    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
        @as(i64, ulp_order(@bitCast(golden)));
    return @intCast(if (apart < 0) -apart else apart);
}

/// Test helper: whether one element's ulp difference sits inside the bound above. The bound is a
/// tolerance a ported `exp` could retire, so the predicate that applies it is what a test can put
/// on both sides of the bound.
fn within_ulp_bound(difference: u32) bool {
    return difference <= swiglu_ulp_max;
}

/// What one comparison of an op's output against a golden output section reports: the largest ulp
/// difference over its elements, the index of the element that reached it, and how many elements
/// differ at all.
const UlpReport = struct {
    worst_ulp: u32,
    worst_index: u32,
    differing_elements: u32,
};

/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
/// values `output` holds, element by element. When the worst is past the bound, that element's
/// index, its difference and both bit patterns are printed, which is how a porting
/// difference gets found rather than only counted.
fn worst_ulp_difference(made: []const f32, output: []const u8) UlpReport {
    assert(made.len * sample.f32_bytes_per_element == output.len);
    var report: UlpReport = .{ .worst_ulp = 0, .worst_index = 0, .differing_elements = 0 };
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
        const apart = ulp_difference(value, @bitCast(golden_bits));
        if (apart != 0) report.differing_elements += 1;
        if (apart > report.worst_ulp) {
            report.worst_ulp = apart;
            report.worst_index = @intCast(index);
        }
    }
    if (report.worst_ulp > swiglu_ulp_max) {
        const at: u64 = @as(u64, report.worst_index) * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[@intCast(at)..][0..4], .little);
        std.debug.print("swiglu output[{d}] is {x:0>8}, {d} ulps from the golden {x:0>8}\n", .{
            report.worst_index,
            @as(u32, @bitCast(made[@intCast(report.worst_index)])),
            report.worst_ulp,
            golden_bits,
        });
    }
    return report;
}

test "the ulp distance counts f32 steps, and the bound sits between 4 and 5 of them" {
    // Steps away from 1.0, whose bits are 0x3f80_0000 and whose ulp is 2^-23: the distance is a
    // count of representable values, so the value four steps up is 4 away and five steps up is 5.
    const one: f32 = 1.0;
    const one_up: f32 = @bitCast(@as(u32, 0x3f80_0001));
    const one_up_four: f32 = @bitCast(@as(u32, 0x3f80_0004));
    const one_up_five: f32 = @bitCast(@as(u32, 0x3f80_0005));
    try std.testing.expectEqual(@as(u32, 0), ulp_difference(one, one));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, one_up));
    try std.testing.expectEqual(@as(u32, 4), ulp_difference(one, one_up_four));
    try std.testing.expectEqual(@as(u32, 5), ulp_difference(one, one_up_five));
    // The sign of a zero costs one step, and one step of the sign bit is what the bound therefore
    // tolerates between -0.0 and +0.0; the two ends of the f32 range are 4 278 190 079 steps
    // apart, which is why an unwritten slot (a NaN) or a wrong exponent is never inside the bound.
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    try std.testing.expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
    const nan: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // what an unwritten slot holds
    try std.testing.expectEqual(@as(u32, 2_147_483_648), ulp_difference(nan, 0.0));
    // The bound on both sides of itself: the largest difference the case is allowed is inside it,
    // and one ulp more is not. A bound constant moved by one ulp would let a worse port through,
    // and nothing else in this file reads the constant.
    assert(within_ulp_bound(4)); // four ulps is the bound itself, and it fits
    assert(!within_ulp_bound(5)); // and five is past it
}

test "the SwiGLU op reproduces the output of its golden case within the pinned ulp bound" {
    // `swiglu.bin`, the third of the three files: its one case names f32, so all three of its
    // sections cost 4 bytes per element, and the gate and up vectors are each as long as the
    // output row - the shape `swiglu` asserts of its three slices.
    const file = files[2];
    var gate: [sample.case_vector_elements_max]f32 = undefined;
    var up: [sample.case_vector_elements_max]f32 = undefined;
    var made: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        // The gate vector is operand `a` and the up vector operand `b`, the order `ops.c` writes
        // the two halves in, and both are `one.vector_elements` long.
        const gate_start: u64 = position + sample.case_header_bytes;
        const up_start: u64 = gate_start + one.tensor_bytes;
        const output_start: u64 = up_start + one.vector_bytes;
        f32_values(file.bytes[gate_start..][0..one.tensor_bytes], gate[0..one.vector_elements]);
        f32_values(file.bytes[up_start..][0..one.vector_bytes], up[0..one.vector_elements]);
        swiglu(
            made[0..one.vector_elements],
            gate[0..one.vector_elements],
            up[0..one.vector_elements],
        );
        const report = worst_ulp_difference(
            made[0..one.vector_elements],
            file.bytes[output_start..][0..one.output_bytes],
        );
        // Every element of the case, not an average over it: the worst element of the 640 sits 3
        // ulps from ggml's value, at element 585, and 12 of the 640 differ at all. Those two
        // numbers are what this port reaches with `@exp`; the bound of 4 is what the task pins.
        assert(within_ulp_bound(report.worst_ulp));
        try std.testing.expectEqual(@as(u32, 3), report.worst_ulp);
        try std.testing.expectEqual(@as(u32, 12), report.differing_elements);
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    // Every SwiGLU case of the file ran: the walk stopped exactly where the table says the file
    // ends, and it handed out one case per table row.
    try std.testing.expectEqual(@as(u32, swiglu_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}
```

## Appendix E: tests/golden/matvec_test.zig (262 lines)

Measured bytes of the scratch copy; paste whole.

```zig
//! The matvec goldens: the five cases of `tests/golden/ops/matvec.bin`, one per quantized format,
//! each one's operand pair handed to `src/ops/matvec.zig` and its rows compared with the two
//! halves of that case's output section - bit for bit against the exact half, and within the
//! bound the README records per format against ggml's own half, because ggml quantizes the input
//! vector to the format's `vec_dot_type` before it multiplies. The framing of those cases is
//! pinned in `ops_test.zig`, and the case table and the helpers this file shares with another op
//! test file are in `compare.zig`. The bytes come from `@embedFile`, so nothing here opens a file
//! or reads the model.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader, and the limits the buffers are sized by
const compare = @import("compare.zig"); // the case tables and the shared comparison helpers

const files = compare.files; // this golden is the second file of the table, with five cases
const matvec_cases = compare.matvec_cases;
const f32_at = compare.f32_at; // the helpers an op test file besides this one needs
const f32_values = compare.f32_values;
const count_differences = compare.count_differences;
const unwritten = compare.unwritten;

const Tensor = @import("ops").Tensor; // the tensor pair `matvec` is handed, from `src/ops.zig`
const matvec = @import("ops").matvec; // the third op of the area: `src/ops/matvec.zig`
// The five matvec cases of `matvec.bin` hold ggml's `row_count` values first and C's `exact_dots`
// after them, and `src/ops/matvec.zig` runs that second arithmetic, so its output is pinned
// bit against the second half. Against ggml's own half it is pinned to the bound the format's
// entry in the README's "Matvec accuracy" table records: what that format's `vec_dot_type`
// quantization of the input vector costs, measured over that case's 16 rows. The bound is
// written to the six significant digits the README prints; the test below measures the same
// quantity the generator measures, `largest_relative_difference` of `tests/golden/gen/ops.c:380`,
// and prints what it finds beside these constants when the two disagree.
const MatvecBound = struct {
    kind: TensorType,
    relative_max: f64, // the README's figure, printed `%.6g` by `tests/golden/gen/ops.c:699`
    rounding: f64, // half the width of the place that `%.6g` rounds to, in relative units
};
const matvec_bounds = [_]MatvecBound{
    .{ .kind = .q4_k, .relative_max = 0.0426469, .rounding = 5.0e-8 },
    .{ .kind = .q6_k, .relative_max = 0.0938878, .rounding = 5.0e-8 },
    .{ .kind = .iq3_s, .relative_max = 0.0325599, .rounding = 5.0e-8 },
    .{ .kind = .iq4_xs, .relative_max = 0.027051, .rounding = 5.0e-8 },
    .{ .kind = .bf16, .relative_max = 0.00478936, .rounding = 5.0e-9 },
};

comptime {
    // One bound per matvec case, in the order `matvec_cases` holds them.
    assert(matvec_bounds.len == matvec_cases.len);
    assert(matvec_bounds.len == sample.case_count_max);
    for (matvec_bounds, matvec_cases) |bound, case| {
        assert(bound.kind == case.kind); // the bound belongs to the format, not to a row
        assert(bound.relative_max > 0.0); // a bound of zero would pin an op that equals ggml
        assert(bound.rounding > 0.0 and bound.rounding < bound.relative_max / 100.0);
    }
}

/// Test helper: the operand `a` of a matvec case as the `model_files` pair `matvec` is handed:
/// the case's block bytes, and the shape its header declares, two dimensions of
/// `vector_elements` by `row_count`, which is what `ops.c` wrote the tensor with.
fn matvec_operand_a(
    case: sample.Case,
    bytes: []const u8,
) Tensor {
    assert(bytes.len == case.tensor_bytes); // Precondition: the case's whole operand `a`
    return .{
        .info = .{
            .name = "matvec operand a",
            .dimensions = .{ case.vector_elements, case.row_count, 1, 1 },
            .dimension_count = 2,
            .tensor_type = case.tensor_type,
            .offset = 0,
        },
        .data = bytes,
    };
}

/// Test helper: the four byte sections of the case that starts at `position` in the file. The
/// offsets come from the header the reader has already checked, which is what keeps these slices
/// inside the embedded bytes; `exact` is the second half of the output section.
const MatvecSections = struct {
    a: []const u8,
    b: []const u8,
    ggml: []const u8, // ggml's `row_count` values
    exact: []const u8, // `exact_dots`' `row_count` values
};
fn matvec_sections(file: []const u8, position: u64, case: sample.Case) MatvecSections {
    assert(case.output_values == 2 * case.row_count); // Precondition: two halves of `row_count`
    const a_start: u64 = position + sample.case_header_bytes;
    const b_start: u64 = a_start + case.tensor_bytes;
    const output_start: u64 = b_start + case.vector_bytes;
    const half: u64 = case.row_count * sample.f32_bytes_per_element;
    return .{
        .a = file[a_start..][0..case.tensor_bytes],
        .b = file[b_start..][0..case.vector_bytes],
        .ggml = file[output_start..][0..half],
        .exact = file[output_start + half ..][0..half],
    };
}

/// Test helper: the largest relative difference between `got` and `exact` over the values whose
/// exact value is not zero - the quantity `largest_relative_difference` of
/// `tests/golden/gen/ops.c:380` measures, and the one the README reports per format. The second
/// field counts the values the zero skip left, and the caller checks it is every row.
fn largest_relative_difference(got: []const f32, exact: []const f32) struct { f64, u32 } {
    assert(got.len == exact.len and got.len > 0); // Precondition: one value per row
    var largest: f64 = 0.0;
    var compared: u32 = 0;
    for (got, exact) |ggml_value, exact_value| {
        const want: f64 = @floatCast(exact_value);
        if (want == 0.0) continue; // a zero exact value has no relative difference to state
        const difference: f64 = @abs((@as(f64, ggml_value) - want) / want);
        if (difference > largest) largest = difference;
        compared += 1;
    }
    return .{ largest, compared };
}

test "the matvec op reproduces the exact half of every matvec case bit for bit" {
    // `matvec.bin`, the second of the three files: it names no format, so its walk accepts the
    // five cases it holds, and every one of them is 16 rows of 2 560 elements, the widths the
    // three buffers below are sized for.
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var made: [sample.case_row_count_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        f32_values(at.b, x[0..one.vector_elements]);
        const operand = matvec_operand_a(one, at.a);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        // One call for the case's 16 rows from row 0, over one row of scratch: the exact half of
        // the output section is C's `exact_dots`, reproduced value for value.
        try matvec(rows, operand, 0, vector, &scratch);
        try std.testing.expectEqual(@as(u32, 0), count_differences(rows, at.exact));
        // Every row of the case was written, and the scratch window the op reuses holds the last
        // row it read: no slot of either keeps the quiet NaN no row of this file can produce.
        for (rows) |value| try std.testing.expect(@as(u32, @bitCast(value)) != 0xFFFF_FFFF);
        for (scratch[0..one.vector_elements]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) != 0xFFFF_FFFF);
        }
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}

test "the matvec op matches ggml's own rows within the bound its README records" {
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [sample.case_vector_elements_max]f32 = undefined;
    var made: [sample.case_row_count_max]f32 = undefined;
    var ggml: [sample.case_row_count_max]f32 = undefined;
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        f32_values(at.b, x[0..one.vector_elements]);
        const operand = matvec_operand_a(one, at.a);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        try matvec(rows, operand, 0, vector, &scratch);
        // ggml's own 16 values are the first half of the output section and the exact ones the
        // second, so the distance from this op to ggml is the distance the README measured:
        f32_values(at.ggml, ggml[0..one.row_count]);
        const measured = largest_relative_difference(ggml[0..one.row_count], rows);
        const difference: f64 = measured[0];
        const bound = matvec_bounds[walked];
        assert(bound.kind == one.tensor_type); // the walk is in the table's order
        if (difference > bound.relative_max + bound.rounding) {
            std.debug.print("matvec {s}: ggml differs by {d}, the bound is {d}\n", .{
                @tagName(one.tensor_type), difference, bound.relative_max,
            });
            return error.GgmlBoundExceeded;
        }
        // The README prints `%.6g`, six significant digits, so its figure is the measured distance
        // rounded and may sit that half-digit either side of it. This is what keeps the recorded
        // bound from being slack this op sits far inside: the measured distance agrees with it.
        try std.testing.expectApproxEqAbs(bound.relative_max, difference, bound.rounding);
        // Every row of the case reached the comparison: no exact value these five cases hold is
        // zero, so the helper's zero skip left all 5 × 16 = 80 of them for the bound above.
        try std.testing.expectEqual(one.row_count, measured[1]);
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
}

test "matvec refuses a short vector, a short scratch and a row past a golden case" {
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var made: [sample.case_row_count_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        const operand = matvec_operand_a(one, at.a);
        // The case's own input vector: the refusals below answer whatever it holds, and the one
        // call that is asked to succeed reproduces the exact value the case records for its row.
        f32_values(at.b, x[0..one.vector_elements]);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        // The run's slots are reset for every case: a previous case's last-row call wrote slot 0,
        // and a refusal is only checkable against a buffer that starts empty of results.
        @memset(&made, unwritten);
        // One element short of a row, and a whole row of scratch: the vector's length answers.
        try std.testing.expectError(
            error.VectorLengthMismatch,
            matvec(rows, operand, 0, x[0 .. one.vector_elements - 1], &scratch),
        );
        // A whole vector, a scratch one element short of a row, and a `first_row` past the case:
        // the scratch answers, which is what tells the two refusals apart.
        try std.testing.expectError(
            error.ScratchTooSmall,
            matvec(
                rows,
                operand,
                99,
                vector,
                scratch[0 .. one.vector_elements - 1],
            ),
        );
        try std.testing.expectError(
            error.RowOutOfRange,
            matvec(rows, operand, 99, vector, &scratch),
        );
        // Neither refusal wrote a slot of the run: every one keeps the pattern no row of this
        // file produces, so a partial write before the guard would show up here.
        for (made[0..one.row_count]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) == 0xFFFF_FFFF);
        }
        // Row 15 of 16 is the last the case holds, and its value is the last of the exact half;
        // row 16 is past the case, and the refusal writes no slot of the run it was given.
        @memset(&made, unwritten);
        const last: []f32 = made[0..1];
        try matvec(last, operand, one.row_count - 1, vector, &scratch);
        const at_last: u64 = (one.row_count - 1) * sample.f32_bytes_per_element;
        try std.testing.expectEqual(f32_at(at.exact, at_last), last[0]);
        try std.testing.expectError(
            error.RowOutOfRange,
            matvec(last, operand, one.row_count, vector, &scratch),
        );
        // The one-row run wrote exactly one slot: the 15 slots it was not asked for keep the
        // pattern no row of this file produces.
        for (made[1..one.row_count]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) == 0xFFFF_FFFF);
        }
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
    }
}
```

## Appendix F: the whole diff of build.zig and tests/golden/sample.zig (112 lines)

The output of `git diff -- build.zig tests/golden/sample.zig` in the scratch copy; apply it
as-is, so the line counts of §3 and the two hunks of §4.5 agree with it.

```diff
diff --git a/build.zig b/build.zig
index 7ef6102..771876f 100644
--- a/build.zig
+++ b/build.zig
@@ -85,8 +85,11 @@ pub fn build(b: *std.Build) void {
         .optimize = optimize,
     });
 
-    // The CPU op goldens of `tests/golden/ops/`, one file per reference op of milestone M2, read
-    // by the case framing of `tests/golden/sample.zig` and priced by the same size table.
+    // What the CPU op goldens of `tests/golden/ops/` *are*: the case tables' byte ranges, the
+    // refusals of the case reader `tests/golden/sample.zig` implements, and the bit-for-bit pins
+    // of the files and their output sections. `tests/golden/compare.zig` holds the case tables and
+    // the comparison helpers, reached by a relative `@import`, and the name `quant` comes from the
+    // quant area root for the reason the note above `quant_module` gives.
     const ops_tests = b.addTest(.{
         .root_module = b.createModule(.{
             .root_source_file = b.path("tests/golden/ops_test.zig"),
@@ -94,12 +97,46 @@ pub fn build(b: *std.Build) void {
             .optimize = optimize,
         }),
     });
-    // `src/ops/matvec.zig` imports `src/quant/dequantize.zig` by path, so the `ops` module holds
-    // every file the `quant` module roots, and Zig keeps one file in one module. The name `quant`
-    // still resolves in this module - `tests/golden/sample.zig`, shared with the two test modules
-    // above, imports it - but to the ops root, which re-exports the table names the framing prices
-    // a case with.
-    ops_tests.root_module.addImport("ops", ops_module);
-    ops_tests.root_module.addImport("quant", ops_module);
+    ops_tests.root_module.addImport("quant", quant_module);
     test_step.dependOn(&b.addRunArtifact(ops_tests).step);
+
+    // The comparison tests, one module per op file of `src/ops/`: each hands the operands of its
+    // own golden case to that op and compares what it writes with the bytes ggml wrote, so an op
+    // task changes its own test file and at most `tests/golden/compare.zig`. Each of the three
+    // takes `ops_module` under both names: `src/ops/matvec.zig` imports `src/quant/dequantize.zig`
+    // by path, so the `ops` module already roots every file `quant_module` roots, and Zig keeps one
+    // file in one module - while `compare.zig` and `sample.zig`, which all three reach, import the
+    // name `quant` to price a case's sections with.
+    const rms_norm_tests = b.addTest(.{
+        .root_module = b.createModule(.{
+            .root_source_file = b.path("tests/golden/rms_norm_test.zig"),
+            .target = target,
+            .optimize = optimize,
+        }),
+    });
+    rms_norm_tests.root_module.addImport("ops", ops_module);
+    rms_norm_tests.root_module.addImport("quant", ops_module);
+    test_step.dependOn(&b.addRunArtifact(rms_norm_tests).step);
+
+    const swiglu_tests = b.addTest(.{
+        .root_module = b.createModule(.{
+            .root_source_file = b.path("tests/golden/swiglu_test.zig"),
+            .target = target,
+            .optimize = optimize,
+        }),
+    });
+    swiglu_tests.root_module.addImport("ops", ops_module);
+    swiglu_tests.root_module.addImport("quant", ops_module);
+    test_step.dependOn(&b.addRunArtifact(swiglu_tests).step);
+
+    const matvec_tests = b.addTest(.{
+        .root_module = b.createModule(.{
+            .root_source_file = b.path("tests/golden/matvec_test.zig"),
+            .target = target,
+            .optimize = optimize,
+        }),
+    });
+    matvec_tests.root_module.addImport("ops", ops_module);
+    matvec_tests.root_module.addImport("quant", ops_module);
+    test_step.dependOn(&b.addRunArtifact(matvec_tests).step);
 }
diff --git a/tests/golden/sample.zig b/tests/golden/sample.zig
index 1f2ca52..051d694 100644
--- a/tests/golden/sample.zig
+++ b/tests/golden/sample.zig
@@ -154,6 +154,12 @@ pub const case_vector_elements_max: u32 = element_count_max;
 /// Most rows of operand `a` one case may declare. Units: rows. The matvec cases were generated
 /// with 16 rows of one model tensor each, and that is the most any case declares.
 pub const case_row_count_max: u32 = 16;
+/// Most f32 values one op case's output section may hold. Units: values. The widest output a
+/// case of these files writes is one value per element of its input vector, which is what the
+/// RMSNorm and the SwiGLU case declare, so this is the element limit under the output's own
+/// name: at the bound the output section costs 4 096 x 4 = 16 384 bytes, and the count is
+/// bounded before it is widened to `u64` and multiplied.
+pub const case_output_values_max: u32 = case_vector_elements_max;
 /// Most cases one op file may hold. Units: cases. `matvec.bin` holds one case for each of the
 /// five formats its goldens start with — q4_K, q6_K, iq3_s, iq4_xs and bf16 — which is more than
 /// the single-case files hold.
@@ -176,7 +182,7 @@ const CaseProgress = struct { case: Case, rest: []const u8 };
 /// The case at the front of `bytes`, and the bytes after it. `expected` is the format the file is
 /// named for, or `null` for a file like `matvec.bin` that holds one case per format and so names
 /// none. Every guard below is the reason the slicing after it stays inside the buffer, and each
-/// answers an error a hand-assembled header can hand this function; the two limits are what keep
+/// answers an error a hand-assembled header can hand this function; the three limits are what keep
 /// the derived lengths inside the integers that hold them before any of them is multiplied.
 fn read_case(bytes: []const u8, expected: ?TensorType) !CaseProgress {
     if (bytes.len < case_header_bytes) return error.TruncatedCase; // bounds the header read
@@ -194,10 +200,12 @@ fn read_case(bytes: []const u8, expected: ?TensorType) !CaseProgress {
     if (vector_elements == 0 or row_count == 0 or output_values == 0) return error.EmptyCase;
     if (vector_elements > case_vector_elements_max) return error.TooManyElements; // before price
     if (row_count > case_row_count_max) return error.TooManyRows;
+    if (output_values > case_output_values_max) return error.TooManyOutputValues;
     // Neither length is the file's: the rows of operand `a` are priced by the size table, so a
     // count that is not a whole number of blocks of the declared format answers
     // `NotBlockAligned` here. The `TooManyElements` that `row_bytes` can answer is unreachable:
-    // the two limits above multiply to 65 536 elements, far under `row_elements_max`.
+    // the element and row limits above multiply to 65 536 elements, far under
+    // `row_elements_max`.
     const row_elements: u64 = @as(u64, vector_elements) * row_count;
     const tensor_bytes: u64 = try quant.row_bytes(kind, row_elements);
     const vector_bytes: u64 = @as(u64, vector_elements) * f32_bytes_per_element;
```
