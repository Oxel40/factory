PLAN
## T-049: One golden-sample reader for every golden test

## 1. Goal

One copy of the golden-sample framing: a new `tests/golden/sample.zig` holds the sample header
layout, `Sample`, `read_sample` and the walk over a file, plus a test for every guard it holds, and
both golden test files import it instead of keeping their own copy.

## 2. Assumptions

- The shared file is reached by a **relative** `@import("sample.zig")` from both test files, which
  makes it part of each test module. Measured in this session (scratch experiment): a test
  declaration in a file reached that way **runs** in both test binaries, while a test declaration in
  a file wired in as its own build module (`b.createModule` + `addImport`) **does not run at all**
  (the artifact reported `1/2 tests passed`). So the shared file must not become a module of its
  own, and the wiring `build.zig` adds is the size-table import its own `@import("tensor_type")`
  needs in the second test module. Reusing the existing `tensor_type_module` adds no new module.
- `@import("tensor_type")` resolves in the dequantize artifact next to its `quant` module even
  though `src/quant.zig` re-exports the same file (measured: it compiles; the "file exists in two
  modules" error only fires when two *distinct* modules root the same file). `quant.TensorType` and
  `tensor_type.TensorType` are one type, so the shared `Sample.tensor_type` is a fine argument to
  `quant.dequantize`.
- Field names follow `framing_test.zig` (`element_count`, `byte_count`, `block_bytes`,
  `value_bytes`): they name the header's own fields, which the dequantize copy drops. The
  dequantize copy's four call sites are renamed to them.
- The two copies' `file_bytes_max` mean different things and are **not** shared: `framing_test.zig`
  keeps `file_bytes_max = 1_048_576` (budget over all thirteen files), and `dequantize_test.zig`
  renames its `65_568` buffer size to `largest_file_bytes`.
- `tests/golden/sample.zig` is a test helper, not product code: the layering gate reads `src/` only,
  so its `@import("tensor_type")` is checked by nothing and is correct by construction.

## 3. Files

| path | purpose |
|---|---|
| `tests/golden/sample.zig` | new: the 16-byte sample header, `Sample`, `read_sample`, the `Samples` walk over a file, the shared limits, and the tests of every guard (Appendix A) |
| `tests/golden/framing_test.zig` | loses its `Sample`, `Progress`, `read_sample`, `check_file` and the framing limits; imports `sample.zig`; keeps the thirteen-file table, the checksums, the F32 rule and the file-size budget |
| `tests/golden/dequantize_test.zig` | loses its `Sample`, `Progress`, `read_sample` and the framing limits; its `check_file` keeps the dequantize and compare step and calls the shared walk; imports `sample.zig` |
| `build.zig` | hands `tensor_type_module` to `dequantize_tests` as well, which is what the shared file's own import needs; no new step, no new module object, no dependency |

Nothing under `src/` changes, and no file under `tests/golden/quant/` (the goldens) changes.

## 4. Design

### 4.1 Constants in `tests/golden/sample.zig` (units last)

| name | type | value | note |
|---|---|---|---|
| `header_bytes` | `u64` | `16` | pub; `u32 type_id`, `u32 element_count`, `u64 byte_count` |
| `f32_bytes_per_element` | `u64` | `4` | pub; bytes per element of the value section |
| `element_count_max` | `u32` | `4_096` | pub; bounds every multiply and the caller's row buffer |
| `model_sample_count` | `u32` | `2` | pub; model samples per golden file |
| `sample_count_max` | `u32` | `model_sample_count + 1` | pub; bounds the walk. Defined from `model_sample_count`, so the old `assert(sample_count_max >= model_sample_count)` and the old `assert(sample_count_max == 3)` are **dropped**: with this definition each restates the constants that define it |
| `q4_k_sample_bytes` | `u64` | `header_bytes + 2_304 + 4_096 * f32_bytes_per_element` | private; sizes the corrupt-header buffers of the refusal tests |
| `f16_sample_bytes` | `u64` | `header_bytes + 8_192 + 4_096 * f32_bytes_per_element` | private; the same for one whole F16 model sample |

`comptime` block of the new file, each line pinned against a byte count the file itself embeds
(all three already exist in the tree today and are measured, not hand-summed):

```zig
assert(header_bytes == @sizeOf(u32) + @sizeOf(u32) + @sizeOf(u64));
assert(element_count_max % tensor_type_module.block_elements_max == 0);
assert(q4_k_sample_bytes * 2 == samples_q4_k.len); // that file holds exactly two of them
```

### 4.2 Types

```zig
pub const TensorType = tensor_type_module.TensorType; // the 13 formats `from_u32` knows

const Sample = struct {           // private; handed out by `Samples.next`
    tensor_type: TensorType,
    element_count: u32,
    byte_count: u64,              // what the header states, already checked against the table
    block_bytes: []const u8,      // both sections borrow the buffer the walk was handed
    value_bytes: []const u8,
};

const Progress = struct { sample: Sample, rest: []const u8 }; // private
```

### 4.3 Functions

```zig
/// The sample at the front of `bytes`, and the bytes after it. `expected` is the format the file
/// is named for. Returns `error.TruncatedSample | error.UnsupportedTensorType |
/// error.TypeMismatch | error.EmptySample | error.TooManyElements | error.NotBlockAligned |
/// error.ByteCountMismatch`; every guard below is why the slicing after it is inside the buffer.
fn read_sample(bytes: []const u8, expected: TensorType) !Progress
```

Body: the guard chain of `framing_test.zig:read_sample` verbatim, in this order, with the
dequantize copy's comment wording: `bytes.len < header_bytes` → `TruncatedSample`;
`from_u32` → `UnsupportedTensorType`; `kind != expected` → `TypeMismatch`;
`element_count == 0` → `EmptySample`; `element_count > element_count_max` → `TooManyElements`;
`row_bytes(kind, element_count)` → `NotBlockAligned` (its `TooManyElements` is unreachable, the
limit above it is smaller than `row_elements_max`); `byte_count != table_bytes` →
`ByteCountMismatch`; `byte_count + value_bytes > bytes.len - header_bytes` → `TruncatedSample`.
Assertions: the postcondition it already carries,

```zig
// Both sections are in hand, and every format in the table compresses: a sample's values are
// never narrower than the blocks they came from (F32, at 4 bytes an element, is the tie).
assert(sample.block_bytes.len <= sample.value_bytes.len);
```

which fires if the byte-count guard above it is weakened so a hostile header prices its block
section above its value section. The guards stay **error returns, not assertions**: a hand-built
header is exactly what the refusal tests feed it, and an assertion there would panic instead of
answering the documented error.

```zig
/// The samples of one golden file, in order: the walk ends only when the samples cover the file
/// exactly, so a cut tail or trailing junk is a refusal here and never a short read. Every slice
/// it hands out borrows `all`, which the caller owns for the whole walk.
pub const Samples = struct {
    rest: []const u8,        // the bytes not yet walked; empty when the file is covered
    expected: TensorType,
    walked: u32,             // samples handed out so far; never above `sample_count_max`

    /// A file of samples of `expected` and no other format. An empty file holds no sample at all,
    /// which is a refusal, not an empty walk. A buffer shorter than one header starts a walk: the
    /// refusal comes from the read of the first sample, which is what keeps that refusal reachable
    /// for a buffer of any length (Appendix A's truncation test walks a 15-byte buffer).
    pub fn init(all: []const u8, expected: TensorType) !Samples

    /// The next sample, or `null` once the file is covered. The sample limit fires before the next
    /// header is read, so junk after the last whole sample answers `SampleCountTooLarge` and not
    /// the short read that walking off the end would give.
    pub fn next(self: *Samples) !?Sample
};
```

`next`'s body, with its two assertions in the order the implementer must write them (both before
the `self.rest` assignment, so neither restates it):

```zig
if (self.rest.len == 0) return null;                        // the samples cover the file
if (self.walked == sample_count_max) return error.SampleCountTooLarge; // bounds the walk
const progress = try read_sample(self.rest, self.expected);
// Every sample takes at least its header, so each call moves the walk forward.
assert(progress.rest.len < self.rest.len);
self.walked += 1;
assert(self.walked <= sample_count_max); // Postcondition: the walk never outruns its limit.
self.rest = progress.rest;
return progress.sample;
```

Both assertions can fire: the first on any `read_sample` whose `rest` does not shrink (the walk
would otherwise spin), the second on the count guard weakened to `>` or moved to `4` (which is also
the mutant §7's doubled-file tests kill).

No other name is exported. `read_sample`, `Sample` and `Progress` stay private, so
`grep -n 'fn read_sample' tests/` has one hit and the test files cannot reach an unchecked header
read.

### 4.4 `dequantize_test.zig`'s `check_file` after the change

```zig
/// Every sample of `all`, dequantized and compared, in the file's own order. `out` belongs to this
/// function and no sample's values escape it. `quiet` reaches `compare_sample`.
fn check_file(all: []const u8, kind: quant.TensorType, quiet: bool) !Walk {
    var walk = try sample.Samples.init(all, kind); // the framing guards, empty file included
    var out: [sample.element_count_max]f32 = undefined;
    var totals: Walk = .{ .samples = 0, .elements = 0 };
    var mismatches: u32 = 0;
    while (try walk.next()) |one| {
        const row: []f32 = out[0..one.element_count];
        try quant.dequantize(one.tensor_type, one.block_bytes, row);
        mismatches += compare_sample(row, one.value_bytes, totals.samples, quiet);
        totals.samples += 1;
        totals.elements += one.element_count;
    }
    if (mismatches != 0) return error.ValueMismatch; // one mismatch is enough, all are printed
    return totals;
}
```

`Walk = struct { samples: u32, elements: u64 }` and `compare_sample` are unchanged; the shared
`element_count_max` is what `out` is sized by, which is why §7 keeps the element-limit test in this
file as well as in the shared one.

### 4.5 `framing_test.zig` after the change

Its first and last tests keep their meaning and use the walk instead of their own copy; the
consumption assertion keeps its exact form by reading the walk's own `rest`:

```zig
var walk = try sample.Samples.init(file.bytes, file.kind);
var walked: u32 = 0;
for (0..file.samples) |index| {
    const before: u64 = walk.rest.len;
    const one = (try walk.next()).?;
    ...element_count / byte_count expectations as today...
    const consumed: u64 = sample.header_bytes + one.block_bytes.len + one.value_bytes.len;
    try std.testing.expectEqual(consumed, before - walk.rest.len);
    walked += 1;
}
try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the samples cover the file
try std.testing.expectEqual(file.samples, walked);
```

and the F32 rule becomes a `while (try walk.next()) |one|` loop over
`sample.Samples.init(samples_f32, .f32)` that still counts `f32_compared_pairs` byte pairs.

## 5. Template

`tests/golden/framing_test.zig` (its `read_sample`, `check_file`, its four refusal tests and its
`comptime` block) is the structure to copy: the new file is that code with the two files'
differences resolved as above. Appendix A is the whole file already built and compiled in the
scratch copy, and Appendix B the exact edits to the two existing files.

## 6. Steps

1. `git status --porcelain` is empty and `head -n 1 tests/golden/framing_test.zig` is a `//!` line:
   the task base is the tree §5 cites.
2. Create `tests/golden/sample.zig` as Appendix A. `zig build test` still passes: nothing imports
   it yet, so the file is not in any test module and adds nothing to the build.
3. Edit `build.zig`: add `dequantize_tests.root_module.addImport("tensor_type", tensor_type_module);`
   after the existing `addImport("quant", quant_module)` line, with the two-line comment of
   Appendix B. No new `createModule`, no new `b.step`, no new `addTest`.
4. Edit `framing_test.zig` per Appendix B: add `const sample = @import("sample.zig");`, delete the
   copied declarations and the four moved tests, rewrite the two walk tests.
   `zig build test` passes.
5. Edit `dequantize_test.zig` per Appendix B: add the import, delete the copied declarations and the
   two moved tests, rewrite `check_file` as §4.4. `zig build test` passes.
6. `grep -n 'fn read_sample' tests/` prints exactly one line,
   `tests/golden/sample.zig:N:fn read_sample(` (measured N in Appendix B).
7. `grep -c '^test ' tests/golden/framing_test.zig tests/golden/dequantize_test.zig tests/golden/sample.zig`
   prints the per-file counts of §7 (5, 6, 7).
8. `fitness/run.sh . /tmp/fit` (the orchestrator runs it with the task base): every gate passes, and
   `tests` is at least the base's 237.
9. Byte flips, in a scratch copy only, are §7's last two items; report their failing output in
   `round-N/implementer.md`, which is the only report file this task writes.

## 7. Tests

`tests/golden/sample.zig` (7, every one a *negative* input that reaches the guard it names):

1. `test "a sample that declares another format or an id outside the table is refused"` — a
   16-byte Q4_K header asked for as `.q5_k` → `TypeMismatch`; the same header with `type_id = 2`
   (Q4_0, outside the 13) → `UnsupportedTensorType`; `type_id = 0` (F32, a golden format) with
   `element_count = 0` asked for as `.q4_k` → `TypeMismatch`, which pins the type check **above**
   the empty check; `type_id = 12` again → `TruncatedSample`, because nothing but a header is there.
2. `test "a byte count that disagrees with the element count is refused"` — a whole `q4_k` sample
   (2_336 bytes) with `byte_count` written to `2_304 + 144` (one block too many) and to `2_304 - 1`
   (one byte too few): both → `ByteCountMismatch`, which pins `!=` and not `>`; the same sample with
   `element_count = 4_095` → `NotBlockAligned`; a 4096-element F16 header declaring
   `4_096 * 4 = 16_384` block bytes and one declaring `8_192 - 1` → `ByteCountMismatch` twice, the
   second separating `!=` from a `>` bound that would blame the file's length.
3. `test "an element count over the limit is refused before its size is trusted"` — `4_294_967_295`
   elements with the header's block bytes left sane → `TooManyElements` (the multiply never runs);
   and `element_count_max + 1 = 4_097` elements with the `16_388` bytes that count really prices:
   the byte-count guard accepts that pair, so only the limit stands between this header and a row
   the caller's buffer cannot hold.
4. `test "an empty sample is refused, whatever its header states"` — 0 elements with 0 block bytes
   → `EmptySample`; 0 elements with 8 block bytes → `EmptySample`, not `ByteCountMismatch`, which
   pins the empty guard **above** the table price and its byte-count check.
5. `test "truncation inside a sample is refused"` — `samples_q4_k[0 .. header_bytes + 8]` (block
   section cut) → `TruncatedSample`; `samples_q4_k[0 .. header_bytes + 2_304 + 1]` (value section
   cut) → `TruncatedSample`; one whole sample plus a header one byte short (31 bytes) →
   `TruncatedSample`; `samples_f16[0..49_239]`, three bytes off the last value of the last sample →
   `TruncatedSample`; and a walk started on a 15-byte buffer (shorter than one header) whose first
   `next()` answers `TruncatedSample`, which is why `init` refuses only the empty file and why the
   header-length guard stays inside the read.
6. `test "a file with more samples than the limit is refused, not walked to its end"` — three whole
   `q4_k` samples plus a fourth header → `SampleCountTooLarge`; `samples_f16 ++ samples_f16` (six
   well-formed samples where three are allowed) and `samples_q4_k ++ samples_q4_k` (four samples,
   74_816 bytes, and nothing after them) → `SampleCountTooLarge`, which pins `walked ==
   sample_count_max` against `walked > sample_count_max` and against a limit of 4: with a limit of 4
   the doubled `q4_k` file answers `Walk`-equivalent success at 4 samples and the doubled `f16` file
   walks on to a sixth and fails its own limit.
7. `test "the walk covers a file exactly, and an empty file is refused"` — over `q4_k.bin` and
   `f16.bin`: `next()` hands out 2 and 3 samples, each step shrinks `rest` by exactly
   `header_bytes + block_bytes.len + value_bytes.len`, `rest.len == 0` after the last sample and the
   next `next()` returns `null`, and `walked` reads back 2 and 3; `Samples.init("", .q4_k)` →
   `TruncatedSample`.

`tests/golden/framing_test.zig` keeps its other 5 (whole-samples walk, per-file sizes and the
thirteen-file budget, the f16/bf16 special-pattern samples, the thirteen checksums, the F32 rule).
`tests/golden/dequantize_test.zig` keeps its other 6 (all thirteen formats dequantize bit for bit;
a flipped value byte; a flipped block byte; `test "a sample over the element limit is refused, not
read into a row of its size"`, which stays here because the buffer it protects is this file's
`out: [sample.element_count_max]f32`; and the two IQ lookup-table tests).

Test count: 9 + 8 here become 5 + 6 + 7, so `tests` goes 237 → 238. Six declarations are removed as
exact duplicates of the shared ones (framing's four refusal tests, dequantize's
"stops inside a sample" and "more samples than the limit"), and their inputs are the union §7 lists
— both copies' cases survive in the shared tests.

Byte flips (the acceptance's check, run in a scratch copy, never in the tree):
`tests/golden/gen/` regenerates nothing; flip a byte in place instead, in a copy of the repo, with
`printf '\x00' | dd of=tests/golden/quant/q4_k.bin bs=1 seek=100 count=1 conv=notrunc` (a value
byte: `q4_k_sample_bytes` ends at 2_336 and the first sample's values run 2_320..2_335) and
`seek=8` (a header byte: the low byte of `byte_count`, whose only reader is the shared guard). Both
must make `zig build test` fail; the first fails the checksum test and the dequantize walk, the
second fails `read_sample` in both binaries. Restore the file from git afterwards.

## 8. Fitness risks

- `tests-never-shrink` (`tests`, no_decrease): the refactor removes 6 declarations and adds 7. §7's
  counts come from the scratch tree, and step 7 re-checks them per file.
- `assertion-density` (fixed, `>= 2`): density counts only asserts inside `fn_decl` nodes of 5+
  lines. Four such functions leave (two `read_sample`, two `check_file`, 1 assert between them) and
  three arrive (`read_sample`, `Samples.next`, `Samples.init`); measured on the scratch tree below.
  Do not add restated asserts to move the number — `assert(sample_count_max == 3)` and
  `assert(sample_count_max >= model_sample_count)` are deleted, not moved, because §4.1 now derives
  one constant from the other.
- `no-vacuous-asserts` (hard zero, gate): every assert the new file dictates is listed in §4.3 with
  the edit that would make it fire; the two guards that a caller can reach (`all.len == 0`,
  `bytes.len < header_bytes`) stay error returns. The scratch `fitness/run.sh` output below reports
  `vacuous_asserts 0`.
- `no-history-comments` (`history_refs`, hard zero): the analyzer flags any comment containing a
  `T-\d\d\d` id, `mutant`, `this task`, `the acceptance`, a role name, or a quoted `pub fn `/
  `pub const `. No comment in the new file or the diffs quotes a declaration; the task text's "as
  T-048 asks" must not reach a comment.
- `line-length` (fixed, 100): every pasted line in Appendix A is `zig fmt`-clean and ≤ 100 columns;
  measure with `awk 'length > 100' tests/golden/*.zig`.
- `bounded-loops`: `next()` has no loop, and both callers use `while (try walk.next())`, bounded by
  the sample limit inside `next`.
- `mutation`: the shared `read_sample` body and the walk are new changed `tests/` lines outside test
  blocks, so the tool plants on them; §7 names an input for each guard weakening (both sides of
  `!=`, the limit at `max + 1` and at `max + 1` samples, guard order pinned by two inputs). The
  golden `.bin` files are untouched, so no golden-byte mutant is planted.
- `layering` / `import_cycles` / `allocation_sites` / `fuzz_tests`: untouched — the analyzer reads
  `src/` for layering, and no `src/` file changes.

Measured on the scratch copy of this tree with Appendix A and B applied
(`fitness/run.sh`, fuzz limit 100, real model check skipped):

```fitness-prediction
{"tests": 238, "loc": 12530, "assert_density": 2.1739130434782608, "line_length_max": 100, "fn_lines_max": 48, "vacuous_asserts": 0, "history_refs": 0, "files": 31, "functions": 164, "asserts": 300, "usize_count": 0, "unbounded_loops": 0, "parse_errors": 0}
```

## 9. Out of scope

- No change to anything under `src/`, `bench/`, `docs/`, `fitness/`, `BACKLOG.md` or
  `tests/golden/quant/` (including the `.bin` goldens and `tests/equivalent_mutants.jsonl`).
- No new `b.step`, no new `b.createModule`, no new test binary, no dependency in `build.zig.zon`.
- Do not turn `sample.zig` into a build module wired with `addImport`: §2 says its tests would stop
  running. Do not add a `test { _ = &read_sample; }`-style anchor either; the file's tests are
  reached by the two `@import("sample.zig")` lines.
- Do not extract the golden `.bin` tables, the FNV checksum, `compare_sample`, the IQ table
  assertions, or the dequantize walk into the shared file: only the framing is shared.
- Do not merge the two files' `file_bytes_max` meanings (§2), and do not regenerate or re-pad any
  golden file.
- No mutation run, no report file other than `round-N/implementer.md`, no edits to
  `factory/`.
