PLAN
## T-054: Fuzz the GGUF parser

## 1. Goal

Give the GGUF reader five `std.testing.fuzz` tests — the cursor's reads, `header.parse`,
`metadata.parse_entry`, `tensor_info.parse` and `gguf_file.parse` — and a `zig build fuzz` step
that runs 50K generated inputs per fuzz test without a crash, seeded from one valid file written
by the area's own writer so the fuzzer starts from a real file shape.

## 2. Assumptions

- All five fuzz tests live in one new file, `src/gguf/fuzz.zig`, referenced from the area root
  `src/gguf.zig` like every other file under `src/gguf/`. The task names the fuzz *targets*, not
  their home; one leaf file is the only place that may import `builder.zig` and every parser at
  once: `src/gguf/cursor.zig` cannot import `builder.zig` (it would close an import cycle, and the
  `no-import-cycles` gate would fail the round), so the cursor's corpus could not be "one valid
  input from the T-006 builder" if that fuzz test lived in `src/gguf/cursor.zig`.
- "One valid input from the T-006 builder" is one whole GGUF file, built at **compile time** by
  `gguf/builder.zig`'s `Builder` (`init`/`add_string`/`add_u32`/`add_string_array`/`add_tensor`/
  `finish`), and it is the corpus of **all five** tests: the cursor test reads its first bytes as
  reads, the parser tests read it as their own unit. Its exact shape is Appendix A's
  `write_seed`; the file length is taken from the writer (`seed.len`), never counted by hand.
- `std.testing.fuzz` with no `--fuzz` replays `options.corpus` and nothing else, so the corpus
  replay under `zig build test` is the "runs each fuzz test once on its corpus" bullet, and needs
  no extra wiring: `src/main.zig`'s test block reaches `src/gguf.zig`, which will reach
  `src/gguf/fuzz.zig`.
- The task's `.use_llvm = true` is the field of `std.Build.TestOptions` in Zig 0.17
  (`b.addTest(.{ .root_module = ..., .use_llvm = true })`). The module's own `.fuzz = true` flag
  is **not** set: measured in a scratch copy, setting it makes the fuzz binary segfault inside
  `fuzzer_new_input` (`/usr/lib/zig/fuzzer.zig:2249`) before any input is generated, because the
  build runner first *rebuilds and probes* the test binaries itself
  (`/usr/lib/zig/compiler/Maker/Fuzz.zig`, "Rebuilding Unit Tests") and only then starts the
  instrumented one. `.use_llvm = true` alone is what `fitness/run.sh` expects: its failure note
  says `"pcs_len was zero" means the fuzz step was not built with .use_llvm = true`.
- Arbitrary bytes may legitimately make the parsers return any error; the fuzz tests assert the
  postconditions that must hold *when a value comes back*, plus the cursor invariant, and treat
  every error as an acceptable answer.

## 3. Files

| File | Purpose | Change |
| --- | --- | --- |
| `src/gguf/fuzz.zig` | new: the five fuzz tests, their `Smith` drivers, and the builder-written corpus seed | new file, 265 lines (Appendix A, `wc -l` from the scratch tree) |
| `src/gguf.zig` | the area root that references every file of the area | +4 lines: one more `test { _ = @import("gguf/fuzz.zig"); }` block, kept in the file's alphabetical position (after `gguf/file.zig`) |
| `build.zig` | the build graph | +18 lines: the `fuzz` step (Appendix B) |

Nothing else changes. `src/gguf/*.zig` product code is **not** touched: the fuzz tests drive the
existing `pub` entry points, and no parser needs a new signature. `git ls-files` of the base tree
is the source of every path above; `build.zig` in the base tree is 60 lines and has no `fuzz`
step (`grep -n 'b.step' build.zig` in the base prints `run`, `test` only).

## 4. Design

### 4.1 Corpus seed (`src/gguf/fuzz.zig`)

```zig
/// A whole GGUF file, and how many of its bytes are the file. …
const Seed = struct {
    bytes: [1024]u8 = undefined, // Room for the file below. Units: bytes.
    len: u64 = 0, // The file itself. Units: bytes.
};

/// Test helper: writes one valid GGUF file into `into` with the area's own writer …
fn write_seed(into: *Seed) void;

/// The corpus seed: the file `write_seed` writes, at compile time.
const seed: Seed = build_seed: { var built: Seed = .{}; write_seed(&built); break :build_seed built; };
```

`Seed` is a struct of an array, not a slice, because a container-scope `const` may not hold a
slice of the compile-time buffer the writer filled (`error: global variable contains reference to
comptime var`, measured in the scratch tree). Every `catch` inside `write_seed` is
`@compileError(...)`: the seed is written while the program is compiled, so a seed the writer
refuses is a build failure and not a test failure. Contents: 2 tensors, 3 entries, alignment
`gguf_file.alignment_default` (32) — the two tensors of `docs/GGUF.md`'s example, a 256×2 `.q4_k`
at offset 0 and a 64-element `.q8_0` 288 bytes later, so the data section is 288 + 68 = 356 bytes.

### 4.2 Limits and their units

| Name | Value | Units | Why |
| --- | --- | --- | --- |
| `input_bytes_max` | `4 * seed.len` (measured: seed.len is `not measured`, so this is `not measured`) | bytes | ceiling on one fuzz input; 4× a real file so the fuzzer can hold, cut and repeat it |
| `Seed.bytes` | 1024 | bytes | room for the seed file; `write_seed`'s own asserts (`builder.zig`'s `assert(self.position + 16 <= self.buffer.len)`) refuse a buffer too small |

No other limit constant. The cursor walk is bounded by `input_bytes_max` itself (§4.4), which
kills no mutant: `fitness/mutators` plant a `limit` mutant only on a line of the exact shape
`const name: T = <number literal>;`, and neither line has that shape. A `const
cursor_reads_max: u64 = 64;` **would** be planted, and nothing in the suite could kill it, so this
plan does not declare one.

### 4.3 Shared helpers (all `/// Test helper:`)

```zig
/// Test helper: whether one read answered with a value rather than an error. …
fn answered(result: anytype) bool;

/// Test helper: the cursor's rule for one read of `width` bytes …
fn check_advance(cursor: *const Cursor, bytes: []const u8, before: u64, width: u64, value: bool) void;
```

`answered` takes `anytype` because a payload cannot be discarded into a declared
`anyerror!void` (measured: `error union payload 'u8' cannot cast into error union payload 'void'`),
and `anyerror!anytype` is not a type expression in Zig 0.17 (measured: `expected type expression,
found 'anytype'`).

`check_advance` asserts, for every read of the cursor test:
- `assert(cursor.position == before + width)` when the read answered with a value — a value
  consumes exactly its width;
- `assert(cursor.position == before)` when it answered with an error — "a read that returned an
  error leaves `position` exactly where it was", `cursor.zig`'s own doc comment;
- `assert(cursor.position >= before)` — forward-only;
- `assert(cursor.position <= @as(u64, bytes.len))` — the task's required invariant, on every input.

`before + width` is only formed on the value path, where it is inside `bytes` by construction, so
no u64 addition here can overflow.

### 4.4 The cursor fuzz test

```zig
const Operation = enum { u8, u16, u32, u64, i8, i16, i32, i64, f32, f64, boolean, string, skip };

/// Test helper: one read chosen by the fuzzer, run at the cursor's current position.
fn read_one(cursor: *Cursor, smith: *Smith, bytes: []const u8, operation: Operation) void;

/// Test helper: one input for the cursor: arbitrary bytes, then a bounded walk of reads …
fn fuzz_cursor(context: void, smith: *Smith) !void;
```

`Operation` has 13 members: every `pub fn` of `Cursor` (`grep -c 'pub fn read' src/gguf/cursor.zig`
and `skip`; Appendix A's enum lists them next to the `cursor.zig` lines). `read_one`'s switch runs
one of them, and `skip`'s length comes straight from `Smith` (`smith.valueWithHash(u64, …)`), so a
`skip` lands over, at, and under the end of the buffer. The `.string` arm asserts the two things
`read_string` promises: the cursor ends at `before + 8 + value.len`, and the returned bytes are the
input's own (`value.ptr == bytes[before + 8 ..].ptr`), never a copy.

`fuzz_cursor` walks the cursor `input_bytes_max` times, one read per byte of the largest input: a
read that fails does not advance, so a counter tied to the input length bounds the walk without a
limit of its own. Each round calls `read_one`, and the last line of the walk asserts
`cursor.position <= @as(u64, bytes.len)`.

### 4.5 The four parser fuzz tests

Each: `sliceWithHash` the input, build a `Cursor` at position 0, run the entry point once, and
assert what must hold either way. The `else` arm of every one asserts
`cursor.position == before`: all four parsers set `errdefer cursor.position = before` (T-016), so a
refused record consumes nothing — and that assert is what fails when that `errdefer` is deleted.

- `fuzz_header`: `header.version == gguf_header.version_supported`;
  `header.tensor_count <= gguf_header.tensor_count_max`;
  `header.metadata_count <= gguf_header.metadata_count_max`;
  `cursor.position == before + gguf_header.header_size_bytes`.
- `fuzz_metadata`: `entry.key.len <= gguf_cursor.string_length_max`;
  `entry.key.ptr == bytes[before + 8 ..].ptr` (borrowed, not copied);
  `cursor.position >= before + 13` — a key prefix, a key, a type id and a value: 13 bytes is the
  shortest entry that can parse (empty key, one `f32`), and `metadata.zig`'s own
  `entry_size_min_bytes` is file-private, so the number is spelled out with that reason.
- `fuzz_tensor_info`: parsed with `gguf_file.alignment_default` (32), the alignment
  `gguf_file.parse` passes; `info.dimension_count >= 1`, `<= gguf_tensor_info.dimension_count_max`,
  every `info.dimensions[i] >= 1`, `info.offset % gguf_file.alignment_default == 0`, and
  `cursor.position == before + (8 + name.len + 4 + 8 * dimension_count + 4 + 8)`.
  `@as(u64, info.dimension_count) * 8`: a `u8` count times an `IntLiteral` would be computed in
  `u8`, and the widened form says which type does the arithmetic.
- `fuzz_file`: `gguf_file.parse(std.testing.allocator, bytes) catch return` — an error is an
  acceptable answer, and `std.testing.allocator` fails the test if any input leaks the two arrays.
  For a value: `file.bytes.len == bytes.len` (the `File` views exactly the buffer it was handed),
  `file.entries.len <= gguf_header.metadata_count_max`,
  `file.tensors.len <= gguf_header.tensor_count_max`, `1 <= file.alignment <=
  gguf_file.alignment_max`, `file.data_start <= @as(u64, bytes.len)`, every entry's key within
  `gguf_cursor.string_length_max`, and for every tensor
  `gguf_file.tensor_data(&file, &info) catch unreachable` with `assert(data.len >= 1)`:
  `check_data` walked these very infos during the parse, so the read is total for a parsed file and
  an error means the parse's check and the reader disagree.

### 4.6 The five test declarations

```zig
test "fuzz the cursor's reads on arbitrary bytes" {
    try std.testing.fuzz({}, fuzz_cursor, .{ .corpus = &.{seed.bytes[0..seed.len]} });
}
```
and the same shape for `fuzz header.parse on arbitrary bytes`, `fuzz metadata.parse_entry on
arbitrary bytes`, `fuzz tensor_info.parse on arbitrary bytes`, `fuzz gguf file.parse on arbitrary
bytes`. The analyzer counts `fuzz_tests` by occurrences of `testing.fuzz(` → 5, which is the
acceptance minimum.

## 5. Template

- The file's shape — a file-scope `comptime` block of asserts, product/`Test helper` code, then the
  `test` declarations — is `src/gguf/cursor.zig` (its `comptime { assert(...) }` block at 19-22 and
  its tests from line 155).
- Building a valid GGUF file in a test: `src/gguf/file.zig:build_example_file` (the same
  `Builder.init(&buffer, 2, 3)` / five `add_*` calls / `finish(32, &data)` sequence, and the same
  two tensors); its layout comment (`example_infos_end = 24 + 159 + 90`, `example_data_start = 288`,
  `example_file_bytes = 644`) is the shape `write_seed` reproduces.
- Asserting a cursor's position after a parse: `src/gguf/header.zig`'s tests, which compare
  `cursor.position` against `gguf_header.header_size_bytes`.
- A new file under `src/gguf/` being referenced: `src/gguf.zig`'s eight `test { _ = @import(...) }`
  blocks — copy one, in alphabetical order.
- Zig 0.17 has no in-tree fuzz-test example in this repository (there is no `fuzz` step in the base
  `build.zig`), so Appendix A is the whole validated file and Appendix B the whole build hunk.

## 6. Steps

1. Create `src/gguf/fuzz.zig` with Appendix A verbatim, `zig fmt` it. Check: `zig build test` still
   exits 0 (the five fuzz tests replay their corpus inside the existing test step).
2. Add the `test { _ = @import("gguf/fuzz.zig"); }` block to `src/gguf.zig` after the
   `gguf/file.zig` block. Check: `grep -c 'fuzz.zig' src/gguf.zig` prints `1`.
3. Add Appendix B's `fuzz` step to `build.zig`, between the `test` step and the golden steps.
   Check: `zig build -l | grep -E '^ +fuzz'` prints the step — `fitness/run.sh` looks for exactly
   that pattern before it runs the fuzz step, and reports `fuzz_ok: null` without it.
4. `zig fmt src build.zig`; check `git diff --stat` prints 3 files.
5. `zig build test` → exit 0. Check the log has no `panic:` line:
   `zig build test 2>&1 | grep -cE 'panic:'` prints `0`.
6. `zig build fuzz --fuzz=50K` → exit 0 and a report line `^Runs: ` (both are what
   `fitness/run.sh`'s `fuzz_run` requires, together with no `${ZIG_LOCAL_CACHE_DIR}/f/crash` file
   and no `terminated with signal|panic: ` in the log). Expected wall clock on this machine:
   `not measured in the base tree yet; the scratch copy ran 50K×5 inputs in 5.7 s`.
7. `fitness/run.sh . /tmp/fitness` → every gate passes, with `fuzz_tests` 5 and `fuzz_ok` 1.
8. No mutation runs, no report files beyond `round-N/implementer.md`.

## 7. Tests

The five fuzz tests are the tests. Their negative space is the whole input space; what pins it is
the corpus and the `Smith` draws, so each test is named for the entry point it drives and each
assert is reachable by a mutated corpus file. What each one pins, and what a broken version would
have to be caught by:

| Test | Asserts (Appendix A lines) | Fails when |
| --- | --- | --- |
| `fuzz the cursor's reads on arbitrary bytes` | width consumed on a value; nothing consumed on an error; `position` never decreases; `position <= bytes.len`; `read_string` ends at `before + 8 + len` and returns the input's own bytes | any bounds check in `Cursor.view`/`skip`/`read_string` is removed or moved — the slice goes out of range and panics, or `position` passes `bytes.len` and the invariant assert fires |
| `fuzz header.parse on arbitrary bytes` | the version is the one supported; both counts are within their maxima; exactly 24 bytes consumed; nothing consumed on an error | `header.parse`'s maxima guards are removed (a count past the bound reaches `file.parse`'s allocation), or its `errdefer` is deleted |
| `fuzz metadata.parse_entry on arbitrary bytes` | key length within `string_length_max`; the key is borrowed; at least 13 bytes consumed; nothing consumed on an error | `metadata.zig`'s array-count/key guards are removed (a key longer than the bound, or an entry that consumed less than its own minimum) |
| `fuzz tensor_info.parse on arbitrary bytes` | dimension count in `1..4`; every dimension ≥ 1; the offset aligned; the exact width consumed; nothing consumed on an error | `tensor_info.zig`'s `MisalignedTensor`, zero-dimension or count guards are removed |
| `fuzz gguf file.parse on arbitrary bytes` | `File.bytes` is the caller's buffer; array lengths within the header maxima; alignment in range; `data_start` inside the file; every key bounded; `tensor_data` total for every parsed tensor, at least one whole block each | `file.zig:check_data`, `read_alignment`, or the padding computation is wrong: a tensor outside the data section makes `tensor_data` error where the parse promised it could not |

Plus the file's `comptime` block, which is a test-shaped guard that runs at compile time:
`assert(seed.len > 0)` (the corpus is not empty, so the replay under `zig build test` really reads
a file), `assert(input_bytes_max > gguf_header.header_size_bytes)` (a whole header fits one input,
so the header test's positive space is reachable), `assert(input_bytes_max < std.math.maxInt(u32))`
(`sliceWithHash` bounds its length by `u32`). Each one fires on a change to `write_seed`, not on a
value it defines.

Not run in this session yet: the per-test kill list (the evaluator's mutation pass owns it).

## 8. Fitness risks

- **`fuzz_ok` (gate, `== 1`).** New: the step exists, so the metric stops being null and every
  round runs 50K inputs through each fuzz test. It fails if any input crashes the parser. Measured
  on the scratch tree: `zig build fuzz --fuzz=50K` exits 0 and reports 250,978 runs (≈50K × 5) in
  5.7 s, no crash. If a future product change makes an input panic, the fix is in the parser, never
  in the fuzz test; do not "fix" it by shrinking `input_bytes_max` or dropping an `Operation`,
  because `fuzz-tests-never-shrink` is also a gate (`fuzz_tests` no_decrease).
- **`mutation-score` / `mutation-runs` (gate `mutation_ok == 1`, no surviving mutants).** Every new
  function in `fuzz.zig` carries a `/// Test helper:` doc comment, which keeps the mutant
  generator out of its body (`fitness/analyzer/src/mutants.zig`: mutation happens only inside
  function bodies, never in `test` blocks, `comptime` blocks or `/// Test helper` functions), and
  the file declares no `const name: T = <literal>;` line, so no `limit` mutant is planted on it.
  `build.zig` is not `src/`, so it is not mutated. Measured planted-mutant count for the diff:
  `not run`.
- **`no-vacuous-asserts` (gate, hard 0).** No assert compares a constant with itself or with the
  constants that define it; `input_bytes_max` is defined from `seed.len` (the writer's length) and
  the comptime assert reads `seed.len` back, so no line asserts `4 * seed.len == 4 * seed.len`.
  Every parser assert reads a field or `position` that the parse wrote. Measured
  `vacuous_asserts` after the change: `not run`.
- **`assertion-density` (gate, ≥ 2.0).** The new `Test helper` functions are counted in
  `functions` and, being ≥5 lines, in `density_functions`; each holds at least 2 asserts, so the
  average cannot fall. Measured `assert_density`: `not run`.
- **`line-length` (gate ≤ 100) and `function-length` (gate ≤ 70).** `zig fmt` does not wrap: the
  longest new line is kept ≤ 98 columns by hand, and `read_one`'s 13-arm switch plus its arms is
  32 lines, `fuzz_file` 26, both under 70. Measured `fn_lines_max`, `line_length_max`: `not run`.
- **`explicit-int-sizes` (advisory `usize_count`, currently 0).** No `usize` token anywhere in the
  new code: lengths are widened with `@as(u64, bytes.len)`, `sliceWithHash` returns `u32`, and
  `@intFromPtr` is not used. Measured `usize_count`: `not run`.
- **`allocation-testing` (`alloc_untested_files`).** `fuzz.zig` calls no allocating method by name;
  the allocations happen inside `gguf_file.parse`, whose own file already has the
  `checkAllAllocationFailures` test from T-053. Measured `allocation_sites`: `not run`.
- **`layering` / `no-import-cycles`.** `src/gguf/fuzz.zig` imports only `src/gguf/` files
  (`builder`, `cursor`, `file`, `header`, `metadata`, `tensor_info`), and nothing imports
  `fuzz.zig` except the area root. Measured `layer_violations`, `import_cycles`: `not run`.
- **Wall clock of the round.** `fitness/run.sh` now runs the fuzz step every round: +6 s.

```fitness-prediction
{"fuzz_tests": 5, "fuzz_ok": 1, "tests": 237, "loc": 12339, "functions": 162, "files": 30,
 "asserts": 292, "assert_density": 2.1, "density_functions": 137, "fn_lines_max": 48,
 "line_length_max": 100, "vacuous_asserts": 0, "usize_count": 0, "unbounded_loops": 0,
 "swallowed_errors": 0, "allocation_sites": 3, "alloc_untested_files": 0, "layer_violations": 0,
 "import_cycles": 0, "parse_errors": 0, "todo_count": 0, "history_refs": 0, "recursive_fns": 0,
 "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "mutation_ok": 1, "mutants_planted": 0,
 "mutants_killed": 0, "mutants_survived": 0, "mutants_equivalent": 0, "dependencies": 0}
```

## 9. Out of scope

- No change to any file under `src/gguf/` other than adding the reference block to `src/gguf.zig`,
  and no change to `src/gguf/*.zig` product code at all: no new error, no relaxed assert, no new
  `pub` item. The fuzz tests use what is there.
- No fuzz test for `model_files.zig`, `tensor_type.zig`, `src/quant/`, `src/model/`, `src/cli/`, or
  the real 83.6 GB model. No test reads the model (AGENTS.md).
- Do not touch `fitness/` (`run.sh` already knows how to find and run the step), `BACKLOG.md`,
  `docs/`, or `tests/`. In particular do not add a `tests/golden/` fuzz harness, and do not add a
  `tests/equivalent_mutants.jsonl` entry — there is no surviving mutant to claim, and a malformed
  entry fails the `mutation-runs` gate.
- No `.fuzz` corpus directories, no crash files, no `zig-out`/`.zig-cache` committed; nothing under
  the model directory is copied.
- No mutation pass, no coverage report, and no extra build steps (`fuzz-one`, `fuzz-reduce`, …).
  One `fuzz` step, five fuzz tests.
- Do not set the module's `.fuzz = true` flag in `build.zig` (§2: it segfaults the probe run in
  Zig 0.17), and do not add `.name`/`.filter` to the test step.
