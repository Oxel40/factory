PLAN
## T-108: Move the config fixture and tests out of `src/model/config.zig`

## 1. Goal

Move the synthetic-GGUF fixture of `src/model/config.zig` to a new test-only file
`src/model/testing.zig`, and the 41 tests built on it to a new file `src/model/config_test.zig`,
so that `config.zig` holds only product code (2 383 lines to 585). Move the code without
rewriting it: every declaration keeps its name, its body and its comments.

## 2. Assumptions

- **Every test moves; none stays in `config.zig`.** `task.md` says "Tests that need no fixture
  may stay next to the code they test; the planner decides which, and says why." Measured in the
  scratch tree: all 41 `test` declarations of the base file name a name of the fixture block, or
  call the two test helpers `config_of` and `expect_config_error` (at
  `src/model/config_test.zig:626` and `:635` of Appendix B), whose only body is
  `parse_fixture` of the fixture. The six that name no fixture declaration directly
  (Appendix B lines 687, 789, 810, 885, 1014, 1038) each call `expect_config_error`. So keeping
  any test behind would split one fixture across two files, and `config.zig` would still hold a
  `test` block: the acceptance asks for none.
- **`pub` follows the file that owns the name.** `task.md`: "A private name the tests need becomes
  `pub` in `config.zig`, and only that." The tests now live in a second file, so the fixture
  names the tests reach across that boundary get the same treatment in `testing.zig`; the set is
  exactly the 15 names Appendix B's `model_testing.` aliases list (§4.3), and no other fixture
  name becomes `pub`. `src/gguf/testing.zig` is the precedent: all 6 of its declarations are
  `pub` and it is imported by `src/gguf/model_files.zig`, `src/cli/dequantize.zig` and
  `src/cli/inspect.zig`.
- **The test-only import comment form is the one the base uses**: `// test-only: <what it is
  for>`, as in `src/gguf/model_files.zig:28` and the base `src/model/config.zig` itself.
- **One equivalent-mutant claim is added** to `tests/equivalent_mutants.jsonl` (a path the
  acceptance allows), for the `limit` mutant of `fixture_buffer_bytes` in the new file. The base
  file already carries the same claim against `src/model/config.zig` (line 15); that line is
  left untouched (§9), because the claim file holds every earlier task's claim and the append
  rule of `fitness/mutate.sh`'s header is one JSON object per line.
- `src/model.zig`'s doc comment stays as it is: it promises "Nothing is re-exported; the area's
  files are imported by path", and Appendix D adds only two `_ = @import(...)` lines.

## 3. Files

| Path | Purpose | Change | Owner of the exact text |
|---|---|---|---|
| `src/model/config.zig` | product code only: the `Config` type, the two read tables, `from_metadata`, its guards, `Ple`, `injects_ple`, `layer_kind`, `is_full_attention` | 2 383 to 585 lines (15 lines changed to `pub`, 1 798 lines deleted, 1 line of the section banner re-flowed into the file's `//!` header) | Appendix C (whole file, 585 lines) |
| `src/model/testing.zig` | new, test-only: the fixture tables, byte-map constants and writer/reader helpers | new, 645 lines | Appendix A (whole file, 645 lines) |
| `src/model/config_test.zig` | new, test-only: the 41 tests of `config.zig`, plus the two test helpers they share | new, 1 229 lines | Appendix B (whole file, 1 229 lines) |
| `src/model.zig` | area root: registers the two new files so their tests run | 10 to 12 lines (+2) | Appendix D (whole file, 12 lines) |
| `tests/equivalent_mutants.jsonl` | one appended claim for the `fixture_buffer_bytes` `limit` mutant | 20 to 21 lines (+1) | Appendix E (diff, 9 lines) |

No other path changes. `src/model/weights.zig` is not touched.

## 4. Design

Nothing is written from scratch. Every declaration below is moved text; this section states only
what the move has to decide: which names cross a file boundary, which comments the mutation tool
must skip, and where the imports go.

### 4.1 `src/model/config.zig` (Appendix C, 585 lines)

The base file's lines 1-585 are kept, with two edits:

1. Its section banner (base line 586-594, the box that begins "The synthetic GGUF these tests
   build") is deleted with the fixture. The two sentences of the base's `//!` header that pointed
   at it are re-flowed so the header still describes the file: Appendix C lines 1-14.
2. Thirteen private names become `pub`, because a file outside `config.zig` now reads them. From
   `grep -n '^pub ' src/model/config.zig` on Appendix C:

```
67:pub const key_ple_layers: []const u8 = "qwen4exp.ple.layers";
73:pub const key_ple_layer_multipliers: []const u8 = "qwen4exp.ple.layer_multipliers";
74:pub const key_ple_head_offsets: []const u8 = "qwen4exp.ple.head_offsets";
75:pub const key_ple_head_vocab_sizes: []const u8 = "qwen4exp.ple.head_vocab_sizes";
84:pub const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;
85:pub const ple_head_count_max: u32 = ple_rows.head_count_max;
90:pub const rope_section_count: u64 = 4;
94:pub const ple_layer_count: u32 = 1;
100:pub const ple_head_range_max: u64 = std.math.maxInt(i32);
123:pub const ple_key_reads = [_]Ple_key_read{
141:pub const key_reads = [_]Key_read{
395:pub fn check_ple_head_ranges(ple: *const Ple) Error!void {
431:pub fn get_int_array(
```

   Every one has a reader: `key_ple_layers`, `key_ple_layer_multipliers`, `key_ple_head_offsets`,
   `key_ple_head_vocab_sizes`, `key_reads`, `ple_key_reads`, `ple_head_range_max`,
   `ple_ngram_size_max`, `get_int_array` and `check_ple_head_ranges` are aliased by Appendix B
   (§4.3); `ple_head_count_max`, `rope_section_count` and `ple_layer_count` are aliased by
   Appendix A, where `array_element_count` prices an array's length with them. Nothing else in
   `config.zig` becomes `pub`, and no `test` block, `Fixture`, `build_fixture`, `write_entry`,
   `fixture_specs` or `array_specs` remains in the file -- §6 item 2 greps for them.

### 4.2 `src/model/testing.zig` (Appendix A, 645 lines)

- Header (Appendix A lines 1-9): a `//!` block that says what the file is and who calls it, in
  the shape of `src/gguf/testing.zig`'s and `src/quant/testing.zig`'s headers.
- Imports (Appendix A lines 11-26): `std`, `assert`, `../gguf/file.zig`, `../gguf/builder.zig`,
  `../gguf/metadata.zig`, `../gguf/tensor_info.zig`, `../gguf/header.zig`, `config.zig`, and six
  aliases (`Value`, `Config`, `key_reads`, `ple_key_reads`, `ple_head_count_max`,
  `rope_section_count`, `ple_layer_count`). The three the base marked test-only keep their
  comment: `gguf/builder.zig` (`// test-only: the fixture writer`),
  `gguf/tensor_info.zig` (`// test-only: the padding rule`), `gguf/header.zig`
  (`// test-only: the header's own width`).
- `layering`: the file sits in `model`, imports only `gguf` and `model/config.zig` below it, and
  nothing imports it except `config_test.zig` -- as `src/gguf/testing.zig` is imported only by
  tests. The `layering` and `import_cycles` gates measured 0 with this in place (§8).
- Fifteen declarations are `pub`, the set Appendix B aliases; the rest (`Spec`'s and `Fixture`'s
  fields, `Array_spec`, `array_spec_bytes`, `array_element_count`, `array_elements_for`,
  `names_key`, `matches`, `write_entry`, `write_array_entries`, `fixture_header_bytes`,
  `fixture_entry_count`, `array_elements_max`, `no_data`, `fixture_unwritten_i32`,
  `fixture_unwritten_u64`) stay private to the file. `pub const fixture_bytes: u64 =` is the one
  declaration the `pub` pushes past 100 columns, so it is broken after the `=` (Appendix A lines
  373-374); every other line of the file is at most 100 columns.
- **`/// Test helper` on every function.** `fitness/mutate.sh` never plants a mutant inside a
  `test` block, a `comptime` block or a `/// Test helper` body (header of `fitness/mutate.sh`,
  `exclude` in `fitness/analyzer/src/mutants.zig`), and `task.md` asks for exactly this: "Its
  helpers keep (or get) their `/// Test helper` comments, so the mutation tool leaves them alone."
  Seven of the fourteen functions lacked the marker and get it as a new first `///` line of their
  doc comment, so the base's own doc lines are byte-for-byte unchanged below it:

| Function (Appendix A line) | Marker line inserted above it |
|---|---|
| `spec_bytes` (205) | `/// Test helper: prices one row of `fixture_specs` for the byte map a test checks.` |
| `array_spec_bytes` (234) | `/// Test helper: prices one row of `array_specs` for the byte map a test checks.` |
| `array_element_count` (252) | `/// Test helper: how many elements the fixture writes under an array key.` |
| `matches` (441) | `/// Test helper: does one of this fixture's optional keys name `name`?` |
| `write_entry` (451) | `/// Test helper: writes one fixture entry, whichever `Value` tag it carries.` |
| `build_fixture` (505) | `/// Test helper: writes the fixture's whole metadata-only shard into `buffer`.` |
| `parse_fixture` (625) | `/// Test helper: the fixture's bytes, built and parsed back into a `gguf.File`.` |

  With that, the only mutant the tool generates anywhere in the file is one `limit` mutant on the
  container-scope `pub const fixture_buffer_bytes: u64 = 3_072;` (Appendix A line 193) --
  `analyzer --mutants src/model/testing.zig` printed exactly that one line. It is claimed in
  Appendix E (§7 item 44).

- Assertions: the moved code keeps the asserts it had, unchanged -- the preconditions
  `assert(@as(u64, buffer.len) == fixture_buffer_bytes)` (Appendix A line 513, `build_fixture`:
  the caller's scratch is the size the constant states) and
  `assert(@as(u64, bytes.len) < fixture_buffer_bytes)` (line 636, `parse_fixture`: the returned
  slice is a prefix, so the caller's buffer outlives every view it hands back); the
  postcondition loop `assert(spec_bytes(spec) == written)` inside `build_fixture`, which prices
  the fixture entry by entry against what the writer really wrote; and the shape assert
  `assert(fixture_infos_end < fixture_buffer_bytes)` (line 380). `fixture_buffer_bytes` is a
  capacity, and `fixture_bytes`, computed from `fixture_infos_end` by
  `gguf_tensor_info.data_start`, is the length the writer builds; the two are different
  quantities, and no assert compares them. `vacuous_asserts` measured 0 on the moved file (§8).

### 4.3 `src/model/config_test.zig` (Appendix B, 1 229 lines)

- Header (Appendix B lines 1-4) then imports (lines 6-49): `std`, `gguf/file.zig`,
  `gguf/metadata.zig` and `gguf/tensor_info.zig` (the base's test-only comment
  `// test-only: the padding rule` moves with it), then two module imports --
  `const config_module = @import("config.zig"); // the reader every test below calls` and
  `const model_testing = @import("testing.zig"); // the fixture every test below builds on` --
  then 36 one-line aliases, 18 from `config_module` and 18 from `model_testing`, listed in the
  appendix. The names are aliased rather than qualified because the moved bodies use them bare
  and §2 of this plan forbids rewriting a body.
- The module import is named `config_module`, not `config`: nine moved tests declare a local
  `const config: Config = ...` and Zig refuses the shadow. It is not named `model`: one test
  declares `const model: Config = ...`.
- After the imports, the two shared helpers `config_of` (line 626) and `expect_config_error`
  (line 635) move unchanged, with their base `/// Test helper:` comments, and then the 41 `test`
  blocks move unchanged, in the base's order. `analyzer --mutants src/model/config_test.zig`
  generates no mutant of this file: every line of it is a `test` block, a `/// Test helper` body
  or an import.

### 4.4 `src/model.zig` (Appendix D, 12 lines)

The base block, in path order, with the two new files added:

```zig
test {
    _ = @import("model/config.zig");
    _ = @import("model/config_test.zig");
    _ = @import("model/testing.zig");
    _ = @import("model/weights.zig");
}
```

The order is alphabetical by path, the order `src/quant.zig` uses for its ten lines. Both new
files are registered: `config_test.zig` because nothing else imports it and its 41 tests would
never run (the `registered-files` gate), `testing.zig` because `config_test.zig` imports it but
the root block is what names every file of the area.

## 5. Template

- `src/gguf/testing.zig` -- the shape of the new fixture file: a `//!` header saying only tests
  use it, `pub` constants and functions reached from other files, and `/// Test helper:` as the
  first doc line of every function (`build_shard` at `src/gguf/testing.zig:25-30`,
  `tmp_path` at `:38-40`).
- `src/quant/testing.zig` -- the closest fixture: 6 functions, all 6 documented
  `/// Test helper`, and only its 7 container-scope `const` lines generate mutants
  (`analyzer --mutants src/quant/testing.zig` prints 7 `limit` mutants and nothing else).
- `src/cli/inspect.zig:18` and `src/gguf/model_files.zig:28` -- the `// test-only:` comment on an
  import of a `testing.zig`.
- `src/quant.zig`'s `test { _ = @import(...); }` block -- the registration block Appendix D
  copies.
- No sketch is needed: Appendices A to D are the whole text, compiled in a scratch copy.

## 6. Steps

All checks below were run in a scratch copy of this tree at `f548bff` with the four appendices
applied; each `Check:` line is what that run printed.

1. Write `src/model/testing.zig` from Appendix A, `src/model/config_test.zig` from Appendix B,
   `src/model/config.zig` from Appendix C, `src/model.zig` from Appendix D. Do not type any of it
   from the prose of §4: the appendices are the text.
   Check: `wc -l src/model/config.zig src/model/testing.zig src/model/config_test.zig src/model.zig`
   prints `585`, `645`, `1 229`, `12` -- `585 src/model/config.zig`, `645 src/model/testing.zig`,
   `1229 src/model/config_test.zig`, `12 src/model.zig`.
2. Check the fixture is out of the product file.
   Check: `grep -c 'fixture\|Fixture\|^test ' src/model/config.zig` prints `0`.
3. Apply Appendix E: `git apply -p1` of that fence, appending one claim line.
   Check: `wc -l tests/equivalent_mutants.jsonl` prints `21`, and
   `tail -n 1 tests/equivalent_mutants.jsonl | jq -r .file` prints `src/model/testing.zig`.
4. Check the shape of the diff.
   Check: `git diff --numstat HEAD -- src/model/config.zig src/model.zig` prints
   `2	0	src/model.zig` and `15	1813	src/model/config.zig`.
5. `zig fmt --check src build.zig`. Check: no output, exit 0. Then
   `awk 'length > 100 {print FILENAME":"FNR}' src/model/*.zig`: no output.
6. `zig build test`. Check: exit 0. A passing run prints `N/N steps succeeded` and no test count;
   the count comes from step 7, not from that line.
7. `fitness/run.sh . "$TMPDIR/fit"`. Check: every gate row `pass`; `tests` 524, the same count as
   the base, `loc` 28 534 against the base's 28 454, `asserts` 647 in both.
8. `fitness/mutate.sh . "$TMPDIR/m" HEAD src/model/config.zig` -- the run the acceptance names.
   Check: 88 mutants generated, 87 killed, 7 did not compile, 0 survived, and 1 claimed
   equivalent (`config.zig:402`, the `ple_head_range_max` boundary claim already in the file).
   Nothing is planted in fixture code: `config.zig` holds none after step 1.
9. `fitness/mutate.sh . "$TMPDIR/m2" HEAD` -- the run the round runs, changed lines only. Check:
   3 planted, 2 killed, 0 survived, 1 claimed equivalent (Appendix E's `fixture_buffer_bytes`).
10. `bash tests/golden/gen/run.sh --out "$TMPDIR/gold"` is not part of this task; `run.sh`'s
    `golden-regen` row covers it. Do not regenerate anything by hand.

## 7. Tests

No test is written, renamed or rewritten by this task: 41 `test` declarations move from
`config.zig` to `config_test.zig` with their names and bodies byte-identical, and the `tests`
metric stays at 524 (base 524, scratch 524, both measured with the analyzer in this session).
Items 1-41 are the moved tests in the order Appendix B holds them, each named exactly as its
`test "..."` line reads; what each asserts is the fixture-independent contract it already pinned.

1. `the parsed fixture's keys and values view the caller's own buffer` -- the two pointers a
   parsed key and a string value are built from are inside the caller's own `buffer`, and the
   byte range of every entry of the fixture lies inside it: `low` and `high` bracket them.
2. `the fixture's byte map moves with the fixture, and the helper's guard knows it` --
   `fixture_infos_end` and `fixture_bytes` equal the sum of `spec_bytes` over `fixture_specs` and
   of the array rows over `array_specs`, entry by entry; and `build_fixture` refuses a buffer
   shorter than a header with `error.TooSmall` while the capacity is pinned by
   `assert(smaller_than_a_header_bytes < fixture_header_bytes)`.
3. `the real model's hyperparameters parse into every Config field` -- the fixture's values land
   in every field of `Config`, with the values of the base's fixture table quoted as literals.
4. `row i of key_reads names field i of Config, and the fixture holds every key` --
   `std.meta.fieldNames(Config, ...)[i]` and `key_reads[i].key` agree through `arrays_named_by_reads`,
   and every key of `key_reads` and `ple_key_reads` is a key of the fixture (`has_fixture_key`).
5. `a row's price is its key, its type id and its value's own width` -- `spec_bytes` for one row
   of each of the 13 `Value` tags, against a literal per tag.
6. `every key of the fixture's table is required: dropping any one is MissingKey` -- one case per
   key of `key_reads`, each expecting `error.MissingKey`.
7. `a wrong architecture is UnsupportedArchitecture, before the missing key beside it is read` --
   a replaced `general.architecture` answers `error.UnsupportedArchitecture`, pinning the guard
   order: the byte cost of dropping that key is also priced (`architecture_bytes`).
8. `an integer key is accepted in every GGUF integer type` -- the same value read as `u8`, `i8`,
   `u16`, `i16`, `u32`, `i32`, `u64`, `i64` reaches the same `Config` field.
9. `an integer key accepts zero in every signed GGUF type` -- zero in each signed type parses; the
   negative case is item 11.
10. `an integer value no u32 holds is OutOfRange, and maxInt(u32) itself is not` -- the bound is
    tested on both sides: `maxInt(u32)` parses, `maxInt(u32) + 1` answers `error.OutOfRange`.
11. `a value that is not an integer is InvalidValueType, not MissingKey` -- a `float32` under an
    integer key answers `error.InvalidValueType`, the junction against `MissingKey`.
12. `a float key takes a float32 only, and a positive finite one` -- `error.InvalidValueType` for
    the wrong tag, `error.OutOfRange` for a negative, a NaN and an infinite value.
13. `head_count must be a whole multiple of head_count_kv, which may not be zero` -- both
    relations, and the zero case first.
14. `expert_used_count may equal expert_count but not exceed it` -- the `>` versus `!=` boundary,
    equal on one side and one past on the other.
15. `block_count must be a whole multiple of full_attention_interval, which may not be zero`.
16. `two broken relations report the first one: head count before experts` -- the junction of
    `validate`'s guards: with both broken, the answer is the head-count error.
17. `is_full_attention is true for layers 3, 7, ... 47 of the real model`.
18. `is_full_attention does not divide by zero and does not overflow at maxInt(u32)` --
    `full_attention_interval` of 0, and the interval that makes `layer % interval` the whole
    domain.
19. `the PLE scalars are read as a group, every one into its own field`.
20. `the image token id falls back to the EOS id, and only that one key is optional`.
21. `a file with no PLE group leaves every field of it zero, keys and all`.
22. `the gate key is what opens the block: without it its keys are not read at all` -- dropping
    `qwen4exp.ple.layers` answers `error.MissingKey` before any other PLE key is asked for.
23. `a PLE key that is not an integer is InvalidValueType, before the zero checks beside it` --
    via `expect_config_error`, so the junction with the zero guards is pinned.
24. `the conv kernel and the per-layer width are refused at zero, the conv kernel first` -- the
    junction of the two zero guards, both broken at once, expecting `PleConvKernelZero`.
25. `the n-gram size is refused outside 2..8, and its bound runs before the product` -- 1 and the
    bound plus one, and the multiply-first mutant separated by a case whose product fits.
26. `the head count is derived and bounded, after the n-gram bound`.
27. `the two PLE bounds refuse each other's neighbour: n-gram before head count` -- both bounds
    broken, expecting the n-gram error, via `expect_config_error`.
28. `a file that names its recurrent layers is refused, before any key is read` -- the
    `attention_recurrent_layers` refusal, ahead of the missing-key walk.
29. `layer_kind names the four-layer cycle`.
30. `layer_kind names the eight-layer cycle and the interval that tiles it twice`.
31. `an array of the wrong element type is InvalidArrayElementType, whatever its length` -- one
    length per element type, via `expect_config_error`.
32. `a row of the wrong element type holds elements this fixture never writes` -- `array_specs`
    rows are typed against the reader's element type through `write_array_entry`.
33. `an array's element count is the one its key prices, and both sides refuse` -- each array key
    at its own count and at one more and one fewer, expecting `InvalidArrayLength`; the count and
    the key are the two halves `get_int_array` compares.
34. `every array key the reader asks for is required: dropping it is MissingKey` -- one case per
    array key.
35. `an array key holding a scalar is InvalidValueType, not MissingKey` -- the junction against
    the missing-key guard.
36. `the PLE counts are bounded before the arrays they price are read` -- `array_element_count`
    reads `ple_head_count_max`, `rope_section_count` and `ple_layer_count`, so a broken count is
    refused before the array walk; via `expect_config_error`.
37. `a PLE layer index names a layer of this model, on both sides of block_count` -- `-1`, `0`,
    `block_count - 1` and `block_count`.
38. `a head's offset and row count fit the row index the gather addresses` -- one case per
    conjunct of `check_ple_head_ranges`, each at its bound and one past.
39. `injects_ple names exactly the layer the ple.layers array holds`.
40. `a PLE head size past the row index is refused before that sum is taken` -- a hand-assembled
    `Ple` at `ple_head_range_max` with a `maxInt(u64)` size, handed to
    `check_ple_head_ranges` directly, expecting `PleHeadRangeInvalid` and not a trapping add.
41. `an array read zeroes the caller's slots past the elements the file holds` -- a
    `[ple_ngram_size_max]u64` prefilled with `maxInt(u64)`, read by `get_int_array` for three
    rows: the three literals the fixture holds, and the other five slots zero.
42. Negative space of the move itself: `config.zig` ends with no `test` block and no fixture name
    (§6 item 2), and both new files are registered (§6 items 1 and 7 -- an unregistered
    `config_test.zig` drops the `tests` metric to 483, which the `tests-never-shrink` gate
    reports).
43. `mutation` coverage of the moved code: the acceptance run of §6 item 8 kills 87 of 88 mutants
    of `src/model/config.zig` and plants none in fixture code, because none is left there. In the
    new files, `analyzer --mutants` generates 1 mutant for `src/model/testing.zig` and 0 for
    `src/model/config_test.zig`.
44. The one claim: `limit` on `pub const fixture_buffer_bytes: u64 = 3_072;` to `3073`. No test
    can tell it: every fixture test declares `[fixture_buffer_bytes]u8`, `build_fixture` asserts
    the capacity it was handed and returns what `builder.finish` hands back, and `parse_fixture`
    asserts that returned slice is shorter than the capacity and hands `gguf.parse` that prefix,
    never the slack. The claim line is Appendix E.
45. Not a claim, and not a test: the two `limit` mutants the round plants on the changed lines of
    `config.zig` (`pub const rope_section_count: u64 = 4;` to `5`, `pub const ple_layer_count:
    u32 = 1;` to `2`) are killed -- both change the length of a `Config` array field, so the
    fixture row and the tests' literals disagree. §6 item 9 is that measurement.

## 8. Fitness risks

Rows are from `fitness/manifest.json` and from the scratch run described in §6 (value = the
scratch tree with the four appendices applied; previous = the same run's `previous` column).

| Fitness function | Metric (`op`, gate) | Base | After | Result |
|---|---|---|---|---|
| tests-never-shrink | `tests` (`no_decrease`, gate) | 524 | 524 | pass |
| tests | `test_ok` (`== 1`, gate) | 1 | 1 | pass |
| size | `loc` (`track`, advisory) | 28 454 | 28 534 | tracked, +80 lines: the two new headers, the alias blocks and the 7 marker lines |
| function-length | `fn_lines_max` (`<= 70`, gate) | 66 | 66 | pass -- no function body changes |
| line-length | `line_length_max` (`<= 100`, gate) | 100 | 100 | pass -- the one line `pub` pushes over 100 is broken after `=` (§4.2) |
| assertion-density | `assert_density` (`>= 2`, gate) | 2.035830618892508 | 2.035830618892508 | pass -- 647 asserts in both |
| no-vacuous-asserts | `vacuous_asserts` (`no_increase` from 0, gate) | 0 | 0 | pass -- no assert is authored by this change |
| explicit-int-sizes | `usize_count` (`no_increase` from 0, gate) | 0 | 0 | pass -- the moved text declares no `usize`; `analyzer` counts the identifier in every module it walks, tests included |
| no-history-comments | `history_refs` (`no_increase` from 0, gate) | 0 | 0 | pass -- the new headers name no task id and no earlier declaration |
| registered-files | `unregistered_files` (`<= 0`, gate) | 0 | 0 | pass -- Appendix D registers both new files |
| referenced-files | `unreferenced_files` (`<= 0`, gate) | 0 | 0 | pass -- `testing.zig` is imported by `config_test.zig`; nothing else in the scratch tree is `.zig` |
| layering | `layer_violations` (`<= 0`, gate) | 0 | 0 | pass -- `model/testing.zig` imports `gguf/*` and `model/config.zig` only; `model/config.zig` imports nothing above |
| no-import-cycles | `import_cycles` (`<= 0`, gate) | 0 | 0 | pass -- `config.zig` does not import `testing.zig` |
| allocation-failure-tests | `alloc_untested_files` (`<= 0`, gate) | 0 | 0 | pass -- the two allocating fixture functions keep the tests that call them in the same area |
| citations-never-grow | `citations_bad` (`no_increase` from 9, gate) | 9 | 9 | pass -- the moved comments keep their citations; none is re-pointed |
| mutation-runs / no-surviving-mutants | `mutation_ok` (`== 1`), `mutants_survived` (`<= 0`) | 1, 0 | 1, 0 | pass -- 3 planted, 2 killed, 1 claimed (Appendix E) |
| real-model-inspect | `inspect_real_ok` (`== 1`, gate) | 1 | 1 | pass -- `config.zig`'s product code is byte-identical apart from `pub` |
| golden-regen | `golden_regen_ok` (`== 1`, gate) | 1 | 1 | pass -- no golden and no generator is touched |
| fuzz | `fuzz_ok` (`== 1`), `fuzz_tests` (`no_decrease`), `fuzz_edges` (`track`) | 1, 6, 838-842 | 1, 6, 838 | pass, unchanged |
| todo-markers | `todo_count` (`<= 0`, gate) | 0 | 0 | pass |
| format | `fmt_ok` (`== 1`, gate) | 1 | 1 | pass -- `zig fmt` is a no-op on all four files |

Two rows to watch. `loc` is advisory and goes up by 80 lines because the move adds two headers,
two import blocks with 43 alias lines and 7 `/// Test helper` markers while deleting nothing but
the section banner: the hotspot the task names is `config.zig`'s 2 383 lines, which fall to 585.
`tests` is a gate and stays 524 only if both new files are registered; with an unregistered
`src/model/config_test.zig`, `tests` drops to 483 and that gate fails.

```fitness-prediction
{"loc": 28534, "tests": 524, "asserts": 647, "assert_density": 2.035830618892508, "fn_lines_max": 66, "line_length_max": 100, "usize_count": 0, "history_refs": 0, "vacuous_asserts": 0, "unregistered_files": 0, "unreferenced_files": 0, "layer_violations": 0, "import_cycles": 0, "citations_bad": 9, "mutants_survived": 0, "mutants_planted": 3, "mutants_invalid": 0, "mutants_equivalent": 1, "todo_count": 0}
```

## 9. Out of scope

- Do not touch `src/model/weights.zig`, `src/ops/`, `src/quant/`, `src/gguf/`, `src/cli/`,
  `tests/` other than appending one line to `tests/equivalent_mutants.jsonl`, `build.zig`,
  `build.zig.zon`, `fitness/`, `docs/` or `BACKLOG.md`. Only the five paths of §3 change.
- Do not rewrite, rename, split, re-order or re-format a single test or fixture declaration: no
  fixture name is "improved", no comment is re-flowed except the two `config.zig` header lines
  §4.1 item 1 names, and no test body changes. Appendix C is 585 lines of the base's own text
  with 13 `pub ` prefixes added and nothing else.
- Do not make any name `pub` beyond the 13 of §4.1 and the 15 of §4.2, and do not add a `_ =
  &name;` anchor: every moved function still has a caller in `config_test.zig` or inside
  `testing.zig`.
- Do not add, delete or re-word a line of `tests/equivalent_mutants.jsonl` other than the one
  line Appendix E appends. Do not delete the base's claim for
  `const fixture_buffer_bytes: u64 = 3_072;` in `src/model/config.zig`: the file is a log of
  claims, and `fitness/mutate.sh` reads it line by line.
- No whole-tree mutation run (`fitness/mutate.sh . out HEAD` with no base, or over all of
  `src/`): §6 items 8 and 9 are the two runs, and both name their files or their base.
- Do not regenerate a golden file, do not run `tests/golden/gen/run.sh` by hand, and do not write
  a report file: the round's report is `round-N/implementer.md` and nothing else.
- Do not delete the base's section banner comment of `config.zig` from the *fixture* file's header
  by re-using its wording: Appendix A's header is its own text.
