PLAN
## T-060: One GGUF test fixture for every area that opens a model file

## 1. Goal

Move the byte-identical one-shard GGUF fixture (`fixture_tensor_name`, `fixture_row_elements`,
`fixture_shard_name`, `tmp_subdirectory`, `build_shard`) and `model_files.zig`'s test path join
(`tmp_path`) out of the three files that each hold a copy into one new file of the `gguf` area,
`src/gguf/testing.zig`, which the two CLI commands and `model_files.zig` already may import. No
assertion and no product (non-test) line of behavior changes.

## 2. Assumptions

- The "path join that `model_files.zig`'s tests use to name a file under `std.testing.tmpDir`" is
  the test helper `tmp_path` (`src/gguf/model_files.zig:955` at the base, `git log --oneline -1`
  prints `026cf55 factory: start T-060`), not the product function `shard_path`. `tmp_path` moves.
- `tmp_path` is also used at the two CLI call sites that today build the same path with an inline
  `std.fmt.bufPrint(&path_buffer, "{s}/{s}/{s}", .{ tmp_subdirectory, &tmp.sub_path,
  fixture_shard_name })`. The join is the same three parts and two slashes, so the `path` handed to
  `inspect` / `print_row` is byte-identical and no test changes what it asserts; the duplication
  this task is about is exactly that join plus `tmp_subdirectory`. `var path_buffer: [128]u8` stays.
- `tmp_path`'s precondition drops from `buffer.len >= path_bytes_max` to `buffer.len >= join_bytes`,
  its own join length: `path_bytes_max` is `pub` in `gguf/model_files.zig`, and importing it from
  `testing.zig` while `model_files.zig` imports `testing.zig` would put the two files on an import
  cycle (the `no-import-cycles` gate). Every call site keeps its buffer (`[path_bytes_max]u8` in
  `model_files.zig`, `[128]u8` in the CLI), and both hold the join.
- Its last postcondition can no longer name `shard_extension` (a private constant of
  `model_files.zig`); it names the `name` argument's own last byte, which is the same claim about
  the order of the parts the writer just wrote.
- The import alias in every caller is `gguf_testing`, matching the area-prefixed aliases already in
  those files (`gguf_model`, `gguf_file`, `gguf_builder`, `quant_dequantize`).
- `testing.zig` holds no `test` block of its own. Its only new test declaration is the area root's
  registration block in `src/gguf.zig`, which is what makes `tests` go 251 → 252 and the
  `registered-files` gate see the file (AGENTS.md: a file under `src/<area>/` must be imported
  inside a test block of `src/<area>.zig`).
- The acceptance grep as written in `task.md`,
  `grep -n 'fn build_shard\|tmp_subdirectory: \[\]const u8 =' src/`, fails on this machine with
  `grep: src/: Is a directory` (exit 2), because `src/` is a directory and this grep needs `-r`.
  §6 step 7 dictates the `-r` form and pastes its output; the `-r` form is the same pattern.

## 3. Files

| File | Change |
| --- | --- |
| `src/gguf/testing.zig` (new, 61 lines) | The fixture: the three `fixture_*` constants, `tmp_subdirectory`, `build_shard`, `tmp_path`. Complete contents in Appendix A. |
| `src/gguf.zig` | One more registration block `test { _ = @import("gguf/testing.zig"); }` after the `tensor_type.zig` block (4 added lines). |
| `src/gguf/model_files.zig` | Loses its `tmp_subdirectory` constant and `tmp_path`; imports `testing.zig`; its 3 `tmp_path` calls and 1 `tmp_subdirectory` use go through `gguf_testing`; the IsDir call is wrapped (the joined line would be 109 columns) and its comment now names the constant. (9 added, 32 removed.) |
| `src/cli/inspect.zig` | Loses `fixture_*`, `tmp_subdirectory`, `build_shard`; loses the now-unused `gguf_builder` import (its only uses were in `build_shard`); keeps `gguf_file` (used at the `.alignment = gguf_file.alignment_default` lines of the later tests); calls the shared helpers. (10 added, 31 removed.) |
| `src/cli/dequantize.zig` | Same, and loses both `gguf_builder` and `gguf_file` imports (`gguf_file`'s only use was `alignment_default` inside `build_shard`). (12 added, 34 removed.) |

Nothing else changes: `build.zig`, `build.zig.zon`, `tests/`, `BACKLOG.md`, and every other file are
untouched, as `task.md`'s third acceptance bullet requires.

The changed-line count is `git diff --numstat` on the scratch tree of this plan, in this order, and
no other count is authoritative:

```
12	34	src/cli/dequantize.zig
10	31	src/cli/inspect.zig
4	0	src/gguf.zig
9	32	src/gguf/model_files.zig
61	0	src/gguf/testing.zig
```

96 added lines, 97 removed lines, of which every added line except the 4 `src/gguf.zig` lines and
the `import` lines is a test-helper declaration or a line inside a `test` block. No product
statement, guard or constant of the runtime changes.

## 4. Design

`src/gguf/testing.zig` — Appendix A is the whole file and is the only copy of this code in the
plan; the signatures and limits below are what it must contain.

Constants (all `pub`, all read by code in this file or by a caller in another file — none inert):

```zig
pub const fixture_tensor_name: []const u8 = "t";
pub const fixture_row_elements: u64 = 12;
pub const fixture_shard_name: []const u8 = "model.gguf";
pub const tmp_subdirectory: []const u8 = ".zig-cache/tmp"; // 14 bytes, measured
```

```zig
/// Test helper: the whole one-shard model of the calling test, built into `buffer` by
/// `gguf/builder.zig` …
pub fn build_shard(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8
```

- Precondition (asserted): `@as(u64, data.len) == fixture_row_elements * 4`, because F32 prices four
  bytes an element, so `data` is the whole data section. 12 elements × 4 = 48 bytes.
- Postcondition, pinned where it is observable — in the two calling tests, unchanged by this task:
  `try std.testing.expectEqual(@as(u64, 144), @as(u64, shard_bytes.len))`, on the bytes the writer
  built. The 144 is 24 of header + one 57-byte tensor info + padding to the 96th byte + 48 of tensor
  data, and both call sites' comments already count it out.
- `build_shard` carries one `assert` of its own, carried over verbatim from both copies it replaces;
  its pair is the callers' 144-byte pin. Do not add a second assert here: a `builder.position == 96`
  claim would need a constant no code reads (an inert declaration), and the 96 is already pinned by
  the callers' `shard_bytes.len`.

```zig
/// Test helper: `buffer` filled with the path of `name` inside `tmp`, answered as a view into it.
/// The three parts are joined by two slashes, and nothing else is written.
pub fn tmp_path(buffer: []u8, tmp: *const std.testing.TmpDir, name: []const u8) []const u8
```

- Ownership: the returned `[]const u8` is a view into the caller's `buffer`; the caller owns those
  bytes and `path` must not outlive it. The doc comment says "as a view into it"; keep that.
- `const join_bytes: u64 = @as(u64, tmp_subdirectory.len) + @as(u64, tmp.sub_path.len) + name.len + 2;`
  Units: bytes. The 2 is the two slashes between the three parts; `tmp_subdirectory.len` is 14.
- Assertions, in this order (the order is load-bearing: `name.len > 0` is what makes
  `name[name.len - 1]` below defined, and the length precondition is what makes the writes in the
  loop in-bounds):
  1. `assert(@as(u64, name.len) > 0);` — an empty name would end the path in a slash.
  2. `assert(@as(u64, buffer.len) >= join_bytes);` — the caller's buffer holds the join.
  3. `assert(written == join_bytes);` after the loop — every byte of the join landed; a part dropped
     or a missing slash answers a different count.
  4. `assert(buffer[written - 1] == name[name.len - 1]);` — the name is the last part; a reordered
     join ends in a character of `tmp.sub_path` instead.
- The loop, the `written > 0` slash guard, the `@memcpy` and the `buffer[0..written]` return are
  copied verbatim from `model_files.zig:955`'s body (Appendix B shows the deletion).

Call sites after the change (Appendix B is the exact diff):

- `src/gguf/model_files.zig`: `const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp,
  first_shard_name);` at its 3 former `tmp_path(...)` sites, and
  `open(io, std.testing.allocator, gguf_testing.tmp_subdirectory)` in the IsDir test, wrapped onto
  four lines because the single-line form is 109 columns and `zig fmt` wraps nothing.
- `src/cli/inspect.zig` and `src/cli/dequantize.zig`: `gguf_testing.build_shard`,
  `gguf_testing.fixture_row_elements`, `gguf_testing.fixture_shard_name`,
  `gguf_testing.fixture_tensor_name`, and `gguf_testing.tmp_path(&path_buffer, &tmp,
  gguf_testing.fixture_shard_name)` wrapped onto five lines (one line would be 104 columns), plus
  the `tmp.dir.writeFile` argument list wrapped onto four lines (one line would be 101 columns).
  Those three wrappings are required by the 100-column gate; measure with `awk 'length > 100'`.

## 5. Template

- `src/gguf/builder.zig` (`//!` header, lines 1–17): the way a test-only GGUF file states that
  "Tests are its only caller; nothing in the runtime imports it". Appendix A's header follows it, as
  `task.md` asks.
- `src/gguf/model_files.zig:build_split_first` / `:tmp_path` (base lines 918–973): the shape of a
  `/// Test helper:` declaration with a precondition assert on the caller's buffer. `tmp_path`'s
  body is copied, not re-derived — Appendix B shows the whole old body being deleted and Appendix A
  the new one.
- `src/gguf.zig`'s existing `test { _ = @import("gguf/<file>.zig"); }` blocks: the registration
  pattern for the new file. Nothing is re-exported there; keep that.

## 6. Steps

Each Check line was run in the scratch tree `$TMPDIR/T060` of this plan with the change fully
applied; the output pasted under it is what that command printed there.

1. Create `src/gguf/testing.zig` with Appendix A's contents exactly, then `zig fmt src/gguf/testing.zig`.
   Check: `wc -l src/gguf/testing.zig` → `61 src/gguf/testing.zig`.
   Check: `zig fmt --check src/gguf/testing.zig` prints nothing.
   The file compiles on its own: at this point nothing imports it, and `zig build test` still passes.
2. Append to `src/gguf.zig`, after the `gguf/tensor_type.zig` block, the 4 lines Appendix B adds:
   a blank line, then `test {\n    _ = @import("gguf/testing.zig");\n}`.
   Check: `grep -c 'test {' src/gguf.zig` → `10`.
3. `src/gguf/model_files.zig`: add the import line after `const gguf_tensor_info = @import(…)`;
   delete the 27 lines from `/// The directory `std.testing.tmpDir` makes, as a path:` through
   `tmp_path`'s closing `}` and the blank line after it (base lines 947–973); rename the 3 call
   sites and the IsDir use as §4 states; replace that test's second comment line with
   `    // `gguf_testing.tmp_subdirectory` names it relative to this process's working directory.`
   Check: `grep -n 'gguf_testing' src/gguf/model_files.zig` prints 6 lines — the import, the 3
   `tmp_path` calls, the comment, and the `open(..., gguf_testing.tmp_subdirectory)` argument.
   Check: `grep -n 'tmp_path\|tmp_subdirectory' src/gguf/model_files.zig` prints those 5 lines and
   no others, every one qualified by `gguf_testing.`: no `const tmp_subdirectory`, no unqualified
   `tmp_path(`. Measured output, line numbers from the scratch tree with this step applied:

   ```
   980:    const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp, first_shard_name);
   1061:    const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp, first_shard_name);
   1105:    const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp, first_shard_name);
   1129:    // `gguf_testing.tmp_subdirectory` names it relative to this process's working directory.
   1132:        open(io, std.testing.allocator, gguf_testing.tmp_subdirectory),
   ```
4. `src/cli/inspect.zig`: delete the `const gguf_builder = @import("../gguf/builder.zig");` import;
   add `const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture shard` after
   the `gguf_tensor_type` import; delete the fixture block (base lines 231–254: the three
   `fixture_*` constants, `tmp_subdirectory` with its comment, and `build_shard`); rewrite the call
   sites and the two wrappings per §4.
   Check: `grep -c 'gguf_testing' src/cli/inspect.zig` → `6`.
5. `src/cli/dequantize.zig`: delete both the `gguf_builder` and the `gguf_file` import lines; add the
   `gguf_testing` import after `const gguf_model = @import(…)`; delete the fixture block (base lines
   104–127); rewrite the call sites (including `.name = gguf_testing.fixture_tensor_name,` in the
   `RowOutOfRange` call) and the two wrappings per §4.
   Check: `grep -c 'gguf_testing' src/cli/dequantize.zig` → `8`.
6. Check nothing of the old names survives anywhere in `src/`:
   `grep -rn 'fixture_tensor_name\|fixture_row_elements\|fixture_shard_name' src/ | grep -v gguf_testing | grep -v src/gguf/testing.zig`
   prints nothing (measured: no output).
7. Check the acceptance grep, in the `-r` form (see §2):
   `grep -rn 'fn build_shard\|tmp_subdirectory: \[\]const u8 =' src/` prints exactly

   ```
   src/gguf/testing.zig:23:pub const tmp_subdirectory: []const u8 = ".zig-cache/tmp";
   src/gguf/testing.zig:30:pub fn build_shard(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
   ```
8. `zig fmt src`, then `zig build` and `zig build test` (exit 0). `zig build test` prints
   `failed command: … --listen=-` while still exiting 0 because the test binary writes usage text to
   stderr: read the exit code, not that line.
   Check: `awk 'length > 100 {print FILENAME":"FNR":"length}' $(find src -name '*.zig')` prints
   nothing (the three wrappings of §4 are what keeps it empty).
9. `fitness/run.sh . "$TMPDIR/fitness"` with `FITNESS_MUTATION_BASE` set to the task base: every gate
   passes; §8's numbers are the measured ones.

## 7. Tests

No test in the tree changes what it asserts; Appendix B touches only fixture declarations, imports,
and the lines that build the fixture and its path. The tests that keep the moved code honest, with
what each pins and the negative space it covers:

- `test "the shard a report is read from is unregistered even when the config is refused"`
  (`src/cli/inspect.zig`) — pins `shard_bytes.len == 144` on the bytes `gguf_testing.build_shard`
  built, then asks `inspect` for that path and expects `error.MissingKey`. The negative space is the
  refusal itself: a shard that parsed to no tensor, or a `close` that left it registered, shows up
  here as a leak or a different error.
- `test "the command refuses through a shard this repository wrote, mapped and parsed whole"`
  (`src/cli/dequantize.zig`) — the same 144-byte pin, plus `error.TensorNotFound` for a name the
  shard does not hold and `error.RowOutOfRange` for row 1 of a one-row tensor (one row past the
  fixture's 48 bytes). This is the test that killed the round's only mutant: with
  `fixture_row_elements = 13` the shard is 148 bytes and `expectEqual(@as(u64, 144), …)` fails.
- `test "open maps a three-shard model, and each tensor's bytes come from its own shard"`,
  `test "close unmaps every shard, and a second close unmaps nothing"`,
  `test "a declared second shard that is not there is refused, and the first is released"`
  (`src/gguf/model_files.zig`) — the three call sites of `gguf_testing.tmp_path`. They pin
  `error.FileNotFound` and `error.TensorOutOfBounds` from paths the helper built, so a join that
  dropped a part or a slash fails there on the path it cannot open, not silently.
- `test "open on a directory is refused before anything is mapped"` (`src/gguf/model_files.zig`) —
  reaches `gguf_testing.tmp_subdirectory` directly and pins `error.IsDir`, so a `tmp_subdirectory`
  value that is not the directory `std.testing.tmpDir` writes into answers `FileNotFound` instead.
- `test { _ = @import("gguf/testing.zig"); }` (`src/gguf.zig`) — the registration block, not an
  assertion: it is what makes the file reach the build (AGENTS.md, `registered-files`,
  `referenced-files` gates). `tests` counts it: 251 → 252.
- Mutation (the round's run, not a step for the implementer): `fitness/mutate.sh` plants exactly one
  mutant on this diff, `src/gguf/testing.zig:17` `limit`
  `pub const fixture_row_elements: u64 = 13;` (measured: `analyzer --mutants src/gguf/testing.zig`,
  every line of the file a candidate, prints that one mutant; `analyzer --mutants <file> <the
  changed lines>` prints none for the other four files, because their
  changed lines are imports, `/// Test helper` bodies, declarations, asserts and test blocks). It was
  run here and is killed (`zig build test` exits 1 on the dequantize test above). There is therefore
  nothing to claim in `tests/equivalent_mutants.jsonl`, and no need for a new test.

## 8. Fitness risks

- `tests-never-shrink` (`tests` no_decrease): the risk is a fixture block deleted without its
  replacement being reached. The count goes **up** by one, the `src/gguf.zig` block: 251 → 252.
- `registered-files` / `referenced-files`: a new file under `src/gguf/` that the area root does not
  name in a test block fails both. Step 2 is the guard; measured `unregistered_files 0`,
  `unreferenced_files 0`.
- `no-import-cycles` / `layering`: `testing.zig` imports only `builder.zig` and `file.zig` (same
  area) and `std`; `model_files.zig` and the two CLI files import it downward. Never import
  `model_files.zig` from `testing.zig` — that is the cycle §2 avoids by dropping `path_bytes_max`.
  Measured `import_cycles 0`, `layer_violations 0`.
- `line-length` (≤100, gate, fixed): the `gguf_testing.` prefix puts three existing lines over the
  limit — the two `tmp.dir.writeFile(io, .{ .sub_path = … })` lines at 101 and the `open(io, …,
  gguf_testing.tmp_subdirectory)` line at 109. `zig fmt` wraps none of them, so §4's wrappings are
  mandatory; step 8's `awk` check catches any missed one. Measured `line_length_max 100`.
- `no-vacuous-asserts` (hard zero): `tmp_path`'s postcondition no longer sums the constants in the
  line it is compared against (it compares `written` with the named `join_bytes`), and its fourth
  assert no longer reads a foreign constant. Measured `vacuous_asserts 0`, and the analyzer lists
  none. `build_shard`'s single precondition assert is carried over verbatim from the two copies; it
  is not new, and the analyzer's four mechanical shapes do not flag it.
- `no-history-comments` (`history_refs` hard zero): the moved comments name only what the code does
  (`std/testing.zig`'s `tmpDir`, `gguf/builder.zig`, `gguf/model_files.zig`'s `open`). Measured
  `history_refs 0`.
- `assertion-density` (≥2, fixed): one function of 5+ lines leaves the count (`build_shard` was
  counted twice, once per copy), so the average rises. Measured 2.1180555555555554 → 2.125874125874126.
- `function-length` (≤70, fixed): unchanged, the longest function in `src/` is elsewhere.
  Measured `fn_lines_max 48`.
- `real-model-inspect`: no product line changes; `app inspect` on the real model was run against the
  scratch tree and `diff -q fitness/holistic/inspect.expected` printed nothing. Measured
  `inspect_real_ok 1`.
- `fuzz` / `fuzz-tests-never-shrink`: the fuzz step's root is `src/gguf.zig`, which now also names
  `testing.zig`; `zig build fuzz --fuzz=200` in the scratch tree printed `Runs: 0 -> 1113` and
  `Coverage: 0/13949 -> 586/13949 (4.20%)` and exited 0. `fuzz_tests` stays 5. `fuzz_edges` depends
  on cache warmth and is tracked, not gated.
- `allocation-failure-tests`, `allocation-sites`, `explicit-int-sizes`, `todo-markers`, `bounded-loops`,
  `handled-errors`, `no-recursion`, `zero-dependencies`, `size`: untouched by the move. Measured
  `allocation_sites 3`, `alloc_untested_files 0`, `usize_count 0`, `todo_count 0`, `loc 13280`
  (the two deleted copies and the new file net to the same total).

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "files": 33, "functions": 175, "tests": 252, "loc": 13280,
 "fn_lines_max": 48, "line_length_max": 100, "asserts": 306, "assert_density": 2.125874125874126,
 "density_functions": 143, "recursive_fns": 0, "usize_count": 0, "todo_count": 0, "history_refs": 0,
 "parse_errors": 0, "unbounded_loops": 0, "swallowed_errors": 0, "allocation_sites": 3,
 "vacuous_asserts": 0, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0,
 "alloc_untested_files": 0, "fuzz_tests": 5, "unreferenced_files": 0, "unregistered_files": 0,
 "dependencies": 0, "inspect_real_ok": 1, "fuzz_ok": 1, "mutation_ok": 1, "mutants_planted": 1,
 "mutants_killed": 1, "mutants_survived": 0, "mutants_equivalent": 0}
```

All values except `mutants_*` (from `fitness/mutate.sh`, which the gate reads under different key
names) were printed by `analyzer --build build.zig $(find src tests -name '*.zig' | sort)` on the
scratch tree with the change applied; `line_length_max`, `functions`, `asserts` and
`density_functions` are the ones that moved, and every one of them moved in the direction that keeps
its gate.

## 9. Out of scope

- No change to `build.zig`, `build.zig.zon`, anything under `tests/` (including
  `tests/equivalent_mutants.jsonl`, which needs no new claim — §7's mutant is killed), `fitness/`,
  `docs/`, or `BACKLOG.md`.
- Only the five files of §3 change. Do not touch `src/cli/run.zig`, `src/gguf/fuzz.zig`,
  `src/gguf/builder.zig`, `src/gguf/file.zig`, `src/gguf/header.zig`, `src/gguf/metadata.zig`,
  `src/gguf/tensor_info.zig`, `src/gguf/tensor_type.zig`, `src/main.zig`, `src/model/`, `src/ops/`,
  or `src/quant/`.
- Do not move or rename anything else the task did not name: `model_files.zig`'s own fixture
  (`split_*_bytes`, `first_shard_name`, `weight_name`, `build_split_first/second/third`,
  `write_data`), `path_bytes_max`, `shard_extension`, `inspect.zig`'s `test_info`, `dequantize.zig`'s
  `test_tensor` and `capture`, or `run.zig`'s `usage_file_name` test that uses `std.testing.tmpDir`
  with no join.
- Do not add behavior: no new error, no new parameter, no validation, no `test` block inside
  `testing.zig`, no `_ = &build_shard;` anchor (its callers exist already, in test blocks, and are
  the anchor), no `comptime` byte-map block in the new file.
- Do not change any assertion, expected number or comment in a test beyond the identifier prefixes
  and the three line wrappings §4 names, and do not delete a test to make a gate pass.
- No mutation run by the implementer beyond the pass the round's prompt already shows, and no
  whole-tree mutation pass.

## Appendix A: `src/gguf/testing.zig`, complete (61 lines, formatted with `zig fmt`, tests green)

```zig
//! The fixture every area that opens a model file builds its tests on: one whole small GGUF shard
//! written by `gguf/builder.zig`, the tensor and shard names it carries, and the path a file
//! written into `std.testing.tmpDir` has when `gguf/model_files.zig`'s `open` resolves it against
//! the working directory. Tests are its only callers, as they are `gguf/builder.zig`'s: nothing in
//! the runtime imports this file, and the runtime reads model files through `file.zig` and
//! `model_files.zig`.
const std = @import("std");
const assert = std.debug.assert;
const gguf_builder = @import("builder.zig");
const gguf_file = @import("file.zig");
/// The one tensor of the shard `build_shard` below writes, and that shard's own name. Units of
/// `fixture_row_elements`: elements in that tensor's row.
pub const fixture_tensor_name: []const u8 = "t";
pub const fixture_row_elements: u64 = 12;
pub const fixture_shard_name: []const u8 = "model.gguf";
/// Where `std.testing.tmpDir` writes, relative to the process's working directory
/// (`std/testing.zig`, `tmpDir`), and the directory `gguf/model_files.zig`'s `open` resolves a
/// path against: the same working directory. Joining these names the file a test just wrote.
pub const tmp_subdirectory: []const u8 = ".zig-cache/tmp";
/// Test helper: the whole one-shard model of the calling test, built into `buffer` by
/// `gguf/builder.zig`: the 24-byte header, no metadata entries, one F32 tensor info of
/// `fixture_row_elements` elements at offset 0, padding out to the default alignment, then
/// `data`. A file with no `split.count` entry is a model of one shard, so `open` opens this path
/// and no other, and a file with no metadata entries has no `general.architecture`.
pub fn build_shard(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
    // Precondition: F32 prices four bytes an element, so this is the whole data section.
    assert(@as(u64, data.len) == fixture_row_elements * 4);
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 0);
    try builder.add_tensor(fixture_tensor_name, &.{ fixture_row_elements, 1, 1, 1 }, .f32, 0);
    return builder.finish(gguf_file.alignment_default, data);
}
/// Test helper: `buffer` filled with the path of `name` inside `tmp`, answered as a view into it.
/// The three parts are joined by two slashes, and nothing else is written.
pub fn tmp_path(buffer: []u8, tmp: *const std.testing.TmpDir, name: []const u8) []const u8 {
    assert(@as(u64, name.len) > 0); // Paired: an empty name would end in a slash.
    // The join's own length, from the three parts the writer below copies and the two slashes
    // between them: the precondition is on it, not on a caller's buffer size. Units: bytes.
    const join_bytes: u64 = @as(u64, tmp_subdirectory.len) + @as(u64, tmp.sub_path.len) +
        name.len + 2;
    assert(@as(u64, buffer.len) >= join_bytes); // Precondition: the buffer holds what is written.
    var written: u64 = 0; // units: bytes of `buffer` used
    for ([_][]const u8{ tmp_subdirectory, &tmp.sub_path, name }) |part| {
        if (written > 0) { // a slash between the parts, never before the first
            buffer[written] = '/';
            written += 1;
        }
        @memcpy(buffer[written .. written + part.len], part);
        written += @as(u64, part.len);
    }
    // Postconditions on the bytes just written: the count is the three parts and two slashes, and
    // the last byte is the name's, so a part dropped or reordered answers a different path.
    assert(written == join_bytes);
    assert(buffer[written - 1] == name[name.len - 1]);
    return buffer[0..written];
}
```
Measured: `wc -l src/gguf/testing.zig` → `61`.

## Appendix B: the exact diff for the four modified files (`git diff --no-color HEAD`, base `026cf55`)

```diff
diff --git a/src/cli/dequantize.zig b/src/cli/dequantize.zig
index c0e0cbf..874cf1f 100644
--- a/src/cli/dequantize.zig
+++ b/src/cli/dequantize.zig
@@ -11,9 +11,8 @@
 const std = @import("std");
 const assert = std.debug.assert;
-const gguf_builder = @import("../gguf/builder.zig"); // test-only: the fixture shard's writer
-const gguf_file = @import("../gguf/file.zig"); // test-only: the alignment that fixture pads to
 const gguf_model = @import("../gguf/model_files.zig");
+const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture shard
 const quant_dequantize = @import("../quant/dequantize.zig");
 const Tensor = gguf_model.Tensor;
@@ -101,30 +100,6 @@ fn capture(captured: *std.ArrayList(u8)) Writer {
     return Writer.fromArrayList(captured);
 }
-/// The one tensor of the fixture shard and the shard's own name. Units of
-/// `fixture_row_elements`: elements in that tensor's row.
-const fixture_tensor_name: []const u8 = "t";
-const fixture_row_elements: u64 = 12;
-const fixture_shard_name: []const u8 = "model.gguf";
-
-/// Where `std.testing.tmpDir` writes, relative to the process's working directory
-/// (`std/testing.zig`, `tmpDir`), and the directory `gguf/model_files.zig`'s `open` resolves a
-/// path against: the same working directory. Joining these names the file a test just wrote.
-const tmp_subdirectory: []const u8 = ".zig-cache/tmp";
-
-/// Test helper: the whole one-shard model of the end-to-end test below, built into `buffer` by
-/// `gguf/builder.zig`: the 24-byte header, no metadata entries, one F32 tensor info of
-/// `fixture_row_elements` elements at offset 0, padding to the default alignment, then `data`. A
-/// file with no `split.count` entry is a model of one shard, so `open` opens this path and no
-/// other.
-fn build_shard(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
-    // Precondition: F32 prices four bytes an element, so this is the whole data section.
-    assert(@as(u64, data.len) == fixture_row_elements * 4);
-    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 0);
-    try builder.add_tensor(fixture_tensor_name, &.{ fixture_row_elements, 1, 1, 1 }, .f32, 0);
-    return builder.finish(gguf_file.alignment_default, data);
-}
-
 /// Test helper: `write_row` with the allocator its caller hands it, so
 /// `std.testing.checkAllAllocationFailures` can fail the row's allocation in turn. The values go
 /// to a discarding writer: this test is about the allocation, and what a row prints is pinned by
@@ -229,10 +204,10 @@ test "the command refuses through a shard this repository wrote, mapped and pars
     // it, and bounds every tensor's bytes, so `find_tensor` and `dequantize_rows` below are
     // reached the way the runtime reaches them. The bytes are the ones `test_tensor` writes —
     // element `i` holding `i + 1` — and the tensor's 48 bytes are the whole data section.
-    var data: [fixture_row_elements * 4]u8 = undefined;
-    _ = test_tensor(fixture_row_elements, 1, &data);
+    var data: [gguf_testing.fixture_row_elements * 4]u8 = undefined;
+    _ = test_tensor(gguf_testing.fixture_row_elements, 1, &data);
     var shard_buffer: [1024]u8 = undefined;
-    const shard_bytes: []const u8 = try build_shard(&shard_buffer, &data);
+    const shard_bytes: []const u8 = try gguf_testing.build_shard(&shard_buffer, &data);
     // The fixture's shape, counted off the bytes the writer built: 24 of header, one info of four
     // dimensions at 8 + 1 + 4 + 4 * 8 + 4 + 8 = 57, the padding out to the 96th byte, and the
     // tensor's own 48 bytes last.
@@ -243,12 +218,15 @@ test "the command refuses through a shard this repository wrote, mapped and pars
     const io: std.Io = threaded.io();
     var tmp: std.testing.TmpDir = std.testing.tmpDir(.{}); // a real directory, as `open` needs
     defer tmp.cleanup();
-    try tmp.dir.writeFile(io, .{ .sub_path = fixture_shard_name, .data = shard_bytes });
+    try tmp.dir.writeFile(io, .{
+        .sub_path = gguf_testing.fixture_shard_name,
+        .data = shard_bytes,
+    });
     var path_buffer: [128]u8 = undefined;
-    const path: []const u8 = try std.fmt.bufPrint(
+    const path: []const u8 = gguf_testing.tmp_path(
         &path_buffer,
-        "{s}/{s}/{s}",
-        .{ tmp_subdirectory, &tmp.sub_path, fixture_shard_name },
+        &tmp,
+        gguf_testing.fixture_shard_name,
     );
     // Both refusals, reached through a model that opened cleanly: the library's own answers, not
@@ -271,7 +249,7 @@ test "the command refuses through a shard this repository wrote, mapped and pars
         error.RowOutOfRange,
         print_row(io, std.testing.allocator, .{
             .path = path,
-            .name = fixture_tensor_name,
+            .name = gguf_testing.fixture_tensor_name,
             .row = 1,
         }),
     );
diff --git a/src/cli/inspect.zig b/src/cli/inspect.zig
index 3008fdf..d6e050d 100644
--- a/src/cli/inspect.zig
+++ b/src/cli/inspect.zig
@@ -10,12 +10,12 @@
 const std = @import("std");
 const assert = std.debug.assert;
-const gguf_builder = @import("../gguf/builder.zig"); // test-only: the fixture shard's writer
 const gguf_file = @import("../gguf/file.zig"); // test-only: the alignment the fixture shards use
 const gguf_header = @import("../gguf/header.zig");
 const gguf_model = @import("../gguf/model_files.zig");
 const gguf_tensor_info = @import("../gguf/tensor_info.zig");
 const gguf_tensor_type = @import("../gguf/tensor_type.zig");
+const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture shard
 const model_config = @import("../model/config.zig");
 const Config = model_config.Config;
@@ -228,30 +228,6 @@ test "inspect with a path that names no file is the file's own answer" {
     try std.testing.expectError(error.IsDir, inspect(io, std.testing.allocator, "."));
 }
-/// The one tensor of the fixture shard built by `build_shard` below, and that shard's name. Units
-/// of `fixture_row_elements`: elements in that tensor's row.
-const fixture_tensor_name: []const u8 = "t";
-const fixture_row_elements: u64 = 12;
-const fixture_shard_name: []const u8 = "model.gguf";
-
-/// Where `std.testing.tmpDir` writes, relative to the process's working directory
-/// (`std/testing.zig`, `tmpDir`), and the directory `gguf/model_files.zig`'s `open` resolves a
-/// path against: the same working directory. Joining these names the file a test just wrote.
-const tmp_subdirectory: []const u8 = ".zig-cache/tmp";
-
-/// Test helper: the whole one-shard model of the test below, built into `buffer` by
-/// `gguf/builder.zig`: the 24-byte header, no metadata entries, one F32 tensor info of
-/// `fixture_row_elements` elements at offset 0, padding out to the default alignment, then the
-/// tensor's own bytes. A file with no `split.count` entry is a model of one shard, so `open` opens
-/// this path and no other, and a file with no metadata entries has no `general.architecture`.
-fn build_shard(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
-    // Precondition: F32 prices four bytes an element, so this is the whole data section.
-    assert(@as(u64, data.len) == fixture_row_elements * 4);
-    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 0);
-    try builder.add_tensor(fixture_tensor_name, &.{ fixture_row_elements, 1, 1, 1 }, .f32, 0);
-    return builder.finish(gguf_file.alignment_default, data);
-}
-
 test "the shard a report is read from is unregistered even when the config is refused" {
     // The whole front end of the command over bytes this repository wrote: `open` maps and parses
     // the shard, and `from_metadata` refuses it for the architecture key it never holds — so the
@@ -259,9 +235,9 @@ test "the shard a report is read from is unregistered even when the config is re
     // armed by then and runs on the way out. The testing allocator does the asserting: the parsed
     // shard's tensor array is allocated by `parse` and freed only by that `close`, so an `inspect`
     // that leaves the model registered shows up as a leak in this test.
-    var data: [fixture_row_elements * 4]u8 = undefined;
+    var data: [gguf_testing.fixture_row_elements * 4]u8 = undefined;
     var shard_buffer: [1024]u8 = undefined;
-    const shard_bytes: []const u8 = try build_shard(&shard_buffer, &data);
+    const shard_bytes: []const u8 = try gguf_testing.build_shard(&shard_buffer, &data);
     // The fixture's shape, counted off the bytes the writer built: 24 of header, one info of four
     // dimensions at 8 + 1 + 4 + 4 * 8 + 4 + 8 = 57, padding out to the 96th byte, and the tensor's
     // 48 bytes last. The tensor is what makes `parse` allocate: a shard of no tensors and no
@@ -273,12 +249,15 @@ test "the shard a report is read from is unregistered even when the config is re
     const io: std.Io = threaded.io();
     var tmp: std.testing.TmpDir = std.testing.tmpDir(.{}); // a real directory, as `open` needs
     defer tmp.cleanup();
-    try tmp.dir.writeFile(io, .{ .sub_path = fixture_shard_name, .data = shard_bytes });
+    try tmp.dir.writeFile(io, .{
+        .sub_path = gguf_testing.fixture_shard_name,
+        .data = shard_bytes,
+    });
     var path_buffer: [128]u8 = undefined;
-    const path: []const u8 = try std.fmt.bufPrint(
+    const path: []const u8 = gguf_testing.tmp_path(
         &path_buffer,
-        "{s}/{s}/{s}",
-        .{ tmp_subdirectory, &tmp.sub_path, fixture_shard_name },
+        &tmp,
+        gguf_testing.fixture_shard_name,
     );
     try std.testing.expectError(
diff --git a/src/gguf.zig b/src/gguf.zig
index 0172d88..3f776ea 100644
--- a/src/gguf.zig
+++ b/src/gguf.zig
@@ -40,3 +40,7 @@ test {
 test {
     _ = @import("gguf/tensor_type.zig");
 }
+
+test {
+    _ = @import("gguf/testing.zig");
+}
diff --git a/src/gguf/model_files.zig b/src/gguf/model_files.zig
index f2f9f77..2b820e4 100644
--- a/src/gguf/model_files.zig
+++ b/src/gguf/model_files.zig
@@ -25,6 +25,7 @@ const gguf_builder = @import("builder.zig"); // test-only: the writer these test
 const gguf_file = @import("file.zig");
 const gguf_metadata = @import("metadata.zig");
 const gguf_tensor_info = @import("tensor_info.zig");
+const gguf_testing = @import("testing.zig"); // test-only: the fixture path these tests open
 const File = gguf_file.File;
 const MemoryMap = std.Io.File.MemoryMap; // one shard's bytes, mapped read-only
@@ -944,33 +945,6 @@ fn build_split_third(buffer: []u8, data: []const u8) gguf_builder.Error![]const
     return builder.finish(gguf_file.alignment_default, data);
 }
-/// The directory `std.testing.tmpDir` makes, as a path: it opens `.zig-cache/tmp` under the
-/// process's own working directory and then a random sub-directory of it (`std/testing.zig`,
-/// `tmpDir`), and `open` resolves a path that does not start with `/` against that same working
-/// directory (`std.Io.Dir.cwd`, `openFile`). So joining these names the file a test just wrote.
-const tmp_subdirectory: []const u8 = ".zig-cache/tmp";
-
-/// Test helper: `buffer` filled with the path of `name` inside `tmp`, answered as a view into it.
-/// The three parts are joined by two slashes, and nothing else is written.
-fn tmp_path(buffer: []u8, tmp: *const std.testing.TmpDir, name: []const u8) []const u8 {
-    assert(@as(u64, buffer.len) >= path_bytes_max); // Precondition: a path buffer of this file's.
-    assert(@as(u64, name.len) > 0); // Paired: an empty name would end in a slash.
-    var written: u64 = 0; // units: bytes of `buffer` used
-    for ([_][]const u8{ tmp_subdirectory, &tmp.sub_path, name }) |part| {
-        if (written > 0) { // a slash between the parts, never before the first
-            buffer[written] = '/';
-            written += 1;
-        }
-        @memcpy(buffer[written .. written + part.len], part);
-        written += @as(u64, part.len);
-    }
-    // Postconditions on the bytes just written: the join is the three parts and two slashes, and
-    // the last byte is the extension's, so a part dropped or reordered answers a different path.
-    assert(written == @as(u64, tmp_subdirectory.len) + @as(u64, tmp.sub_path.len) + name.len + 2);
-    assert(buffer[written - 1] == shard_extension[shard_extension.len - 1]);
-    return buffer[0..written];
-}
-
 test "open maps a three-shard model, and each tensor's bytes come from its own shard" {
     var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
     defer threaded.deinit();
@@ -1003,7 +977,7 @@ test "open maps a three-shard model, and each tensor's bytes come from its own s
     try tmp.dir.writeFile(io, .{ .sub_path = third_shard_name, .data = third_bytes });
     var path_buffer: [path_bytes_max]u8 = undefined;
-    const path: []const u8 = tmp_path(&path_buffer, &tmp, first_shard_name);
+    const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp, first_shard_name);
     var model: ModelFiles = try open(io, std.testing.allocator, path);
     defer close(&model, io); // whatever the assertions below do, the shards get unmapped
@@ -1084,7 +1058,7 @@ test "close unmaps every shard, and a second close unmaps nothing" {
     try tmp.dir.writeFile(io, .{ .sub_path = second_shard_name, .data = second_bytes });
     try tmp.dir.writeFile(io, .{ .sub_path = third_shard_name, .data = third_bytes });
     var path_buffer: [path_bytes_max]u8 = undefined;
-    const path: []const u8 = tmp_path(&path_buffer, &tmp, first_shard_name);
+    const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp, first_shard_name);
     var model: ModelFiles = try open(io, std.testing.allocator, path);
     defer close(&model, io); // the third close, on the way out of the test
@@ -1128,7 +1102,7 @@ test "a declared second shard that is not there is refused, and the first is rel
     // first shard's two parsed arrays on the error path.
     try tmp.dir.writeFile(io, .{ .sub_path = first_shard_name, .data = first_bytes });
     var path_buffer: [path_bytes_max]u8 = undefined;
-    const path: []const u8 = tmp_path(&path_buffer, &tmp, first_shard_name);
+    const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp, first_shard_name);
     try std.testing.expectError(error.FileNotFound, open(io, std.testing.allocator, path));
     // The same path again, now that the second shard exists but stops 32 bytes short of the data
@@ -1152,6 +1126,9 @@ test "open on a directory is refused before anything is mapped" {
     defer tmp.cleanup();
     // `tmpDir` made this directory, and nothing was written into it. Its own path needs no join:
-    // it is the one constant above, relative to the working directory this process has.
-    try std.testing.expectError(error.IsDir, open(io, std.testing.allocator, tmp_subdirectory));
+    // `gguf_testing.tmp_subdirectory` names it relative to this process's working directory.
+    try std.testing.expectError(
+        error.IsDir,
+        open(io, std.testing.allocator, gguf_testing.tmp_subdirectory),
+    );
 }
```
Measured: `git diff --no-color HEAD -- src/gguf.zig src/gguf/model_files.zig src/cli/inspect.zig src/cli/dequantize.zig` in the scratch tree, 267 lines of diff; its `--numstat` is the table in §3.
