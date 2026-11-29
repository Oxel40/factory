PLAN
## T-099: `app forward --check`: run the model and compare it with the reference, layer by layer

## 1. Goal

Add `app forward --check DIR`: bind the model, build the wide residual the qwen4exp graph starts
with (`hc` copies of the embedding row of the reference's first token), and compare it with the
captured M3 reference, printing one line per checkpoint (`input`, layer 0 .. 47, `logits`) with the
max absolute difference, the relative L2 error, or `missing` where this build has no step yet.

## 2. Assumptions

- `--check` is required: the command line is `app forward --check DIR` or
  `app forward --check DIR --json`, mirroring `inspect`'s optional trailing flag (3 or 4 arguments).
- The token id comes from the reference directory's own `tokens.txt` (`760`, measured: 4 bytes,
  `3736 300a`), not from a constant in the product; only the first token is read, position 0 only.
- The reference's expected byte counts come from the model's own config: a residual file must be
  `n_embd * hyper_connection_count * 4` bytes. A file whose size differs is refused, so a reference
  captured from a differently-shaped model is refused rather than compared short.
- The expected sha256 of every file read is taken from the directory's `SHA256SUMS` (292 lines
  measured: 290 `hash  ./name.bin`, 2 `hash  name` for `index.tsv` and `tokens.txt`); the digest of
  `SHA256SUMS` itself (`f12bb029…`, `fitness/holistic/m3/README.md`) stays a human check, so a
  re-capture of the reference does not break the product.
- Refusals carry the file's name in a `trace` the caller prints, the shape `src/model/weights.zig`
  already uses, because Zig errors carry no payload.
- Text report `input max_abs <e> rel_l2 <e>`, `layer 0 missing`, `logits missing`; JSON is one
  object per line with `"checkpoint"`, `"layer"` when it is a layer, and either `"max_abs"` and
  `"rel_l2"` or `"missing":true`. Numbers are printed with `{e}` in both modes.
- Every layer reports `missing` because no block step exists in `src/`: the loop over
  `0..block_count` has no step to call, so it prints the missing line for each block; no stub that
  always fails and no empty table of "implemented blocks" is introduced.
- `logits` reports `missing` too: no layer runs, so there is no logits to compare, and
  `result_output.bin` is not read.
- Scope is ~380 new product lines in 4 new files plus `src/cli/run.zig`; it is one task because the
  acceptance clause ("the `input` checkpoint matches the reference") only runs through the command,
  and a reader-only half would have no user-visible behaviour to check.

## 3. Files

| path | action | purpose |
|---|---|---|
| `src/ops/compare.zig` | new | max absolute difference and relative L2 of two f32 arrays, with the refusals a comparison of a reference needs. Comment lines in the fence: not run |
| `src/ops.zig` | modify | register `compare_test` in the area root's test block |
| `src/model/reference.zig` | new | read one captured reference file by name: size check, sha256 check against the directory's `SHA256SUMS`, little-endian f32 decode; and the first token of `tokens.txt` |
| `src/model.zig` | modify | register `reference_test` |
| `src/model/forward.zig` | new | the wide residual before block 0: `hc` copies of one dequantized embedding row |
| `src/cli/forward.zig` | new | the command: open model shards, bind, read the reference, walk the checkpoints, print text or JSON |
| `src/cli.zig` | modify | register `forward_test` |
| `src/cli/run.zig` | modify | the `forward` command word, `--check`, `--json`, a third usage line, and the parse |

Appendices: not written yet.

## 4. Design

Not final: the shapes below are what the scratch copy is being built to; each is re-read against the
fence once the fence is on disk.

`src/ops/compare.zig`

```zig
pub const Error = error{ LengthMismatch, NotFinite, ZeroReference };
pub const Diff = struct { max_abs: f64, rel_l2: f64 };
pub fn compare(expected: []const f32, given: []const f32) Error!Diff;
```

- `LengthMismatch` when the counts differ; `NotFinite` when either array holds a NaN or an
  infinity. This guard is the point of the acceptance clause: `@max` on f32 follows IEEE `maxNum`
  and drops a NaN, so an unguarded scan reports the largest *finite* difference and looks like a
  match. Hypothesis to confirm in scratch by planting the unguarded scan and running §7's NaN test.
- `ZeroReference` when the expected array is all zeros: the relative error has no denominator.
- Sums accumulate in `f64`; the postcondition asserted is `max_abs <= ||diff||_2` (the largest
  element difference never exceeds the L2 norm of the differences), which fires if the running
  maximum is accumulated wrongly.

`src/model/reference.zig`

```zig
pub const name_bytes_max: usize = 256;
pub const token_bytes_max: u64 = 64;
pub const Trace = struct { name: []const u8, kind: Kind };
pub const Error = error{ MissingChecksum, BadChecksumLine, ChecksumMismatch, SizeMismatch, FileTooLarge };
pub const Reference = struct { /* dir: std.Io.Dir, sums: []const u8, trace: Trace */ };
pub fn open(io: std.Io, gpa: std.mem.Allocator, dir: std.Io.Dir) (Error || std.Io.Dir.ReadFileAllocError)!Reference;
pub fn residual(self: *Reference, out: []f32, sub_path: []const u8) (Error || std.Io.Dir.ReadFileAllocError)!void;
pub fn first_token(self: *Reference, out: *u64) (Error || std.Io.Dir.ReadFileAllocError)!void;
pub fn deinit(self: *Reference, gpa: std.mem.Allocator) void;
```

- `open` reads `<dir>/SHA256SUMS` whole (one allocation, kept for the run); a line is
  `64 hex digits, two spaces, name`, and a line that is not that shape is `BadChecksumLine`.
  `find_checksum` returns the 64 recorded hex characters of a name or null.
- Every read: `readFileAlloc` with limit `expected + 1` so a file of exactly `expected` bytes reads
  and a longer one refuses; a shorter read is `SizeMismatch`; the bytes are hashed with
  `std.crypto.sha2.Sha256`, rendered lowercase hex, and compared to the recorded 64 characters, so
  a recorded digest of the wrong length or with an uppercase digit is refused at `open`.
- `residual` decodes the verified bytes little-endian into `out` (`out.len * 4 == bytes.len`).
- `first_token` verifies `tokens.txt` the same way, then parses the leading decimal digits.
- Each refusal sets `trace` to the file's name and the kind, and the caller prints it.

`src/model/forward.zig`

```zig
pub const Error = error{ StreamWidthMismatch, RowTooLarge };
/// The wide residual before block 0: `streams` copies of one embedding row, stream s at
/// `s * row_elements`. Ported from src/models/qwen4exp.cpp, the `hc_init` repeat in `graph`.
pub fn init_wide_residual(dest: []f32, embedding: quant_dequantize.Row, streams: u64) Error!void;
```
Signature to be settled against `src/quant/dequantize.zig`'s real entry point; the dequantizer
fills `dest[0..row_elements]` and `@memcpy` copies that stream to the other `streams - 1` slots.
`dest.len == streams * row_elements` is checked as an error, not an assert, because the caller
supplies `dest`.

`src/cli/forward.zig`

```zig
pub const Request = struct { model_path: []const u8, reference_dir: []const u8, json: bool };
pub fn check(io: std.Io, gpa: std.mem.Allocator, request: Request, out: *std.Io.Writer) !void;
fn print_checkpoint(out: *std.Io.Writer, json: bool, name: []const u8, layer: ?u32, diff: ?ops_compare.Diff) !void;
fn report_refusal(out: *std.Io.Writer, json: bool, trace: model_reference.Trace) !void;
```
Order of the walk: `input`, then `0..config.block_count`, then `logits`. The residual buffer is one
allocated `hc_dim` array, reused for every reference read.

## 5. Template

- `src/cli/dequantize.zig:run` — open shards, `find_tensor`, dequantize one row, print; the new
  command copies that structure (including `Model_files.close` on every path).
- `src/model/weights.zig:Binder` — the `trace` shape for a refusal that must name something, and the
  `comptime { assert(...) }` block at the bottom of a product file.
- `src/cli/inspect.zig` — the text/JSON-free writer shape: a `[]const u8` name and `out.print`.
- No existing reader of a directory of raw files exists; §4's `reference.zig` sketch is the sketch.

## 6. Steps

1. `src/ops/compare.zig` with `compare`; `zig build test` green with its §7 tests; register in `src/ops.zig`.
2. `src/model/reference.zig`: `open` + `find_checksum` (parse `SHA256SUMS`); §7 tests on a
   `std.testing.TmpDir` directory the test writes itself.
3. Add `residual` (size check, sha256 check, f32 decode) and `first_token`; §7's negative tests.
4. `src/model/forward.zig`: `init_wide_residual`; §7 tests on a synthetic GGUF row.
5. `src/cli/forward.zig`: `check` + printing; register in `src/cli.zig`.
6. `src/cli/run.zig`: `command_forward`, `flag_check`, `flag_json`, `parse_forward`, `Action.forward`,
   the third usage line, and the pinned usage bytes in `src/cli/run_test.zig` / `run.zig`'s tests.
7. Run `zig build test`, then `fitness/run.sh` on the scratch copy, then the command on the real
   model and the real reference; paste the `input` line into §8.
   Command: `zig build run --prefix "$TMPDIR/zig-out" -- forward --check /home/erik/.local/share/factory/reference/m3`.

## 7. Tests

In `src/ops/compare.zig` (`compare_test`):
1. `equal arrays give zero` — two identical 4-element f32 arrays give `max_abs == 0` and `rel_l2 == 0`.
2. `one element differs` — a literal 1.0 difference in one element gives `max_abs == 1` and the
   matching `rel_l2`; a second case puts the difference in the last element so the running maximum's
   position matters.
3. `lengths that differ are refused` — 3 against 4 elements, both orders, `error.LengthMismatch`.
4. `a NaN in the expected side is refused` — `error.NotFinite`, and the same test with the NaN in the
   given side.
5. `an infinity in either side is refused`.
6. `an all-zero expected array is refused` — `error.ZeroReference`, with a given side that is not zero.
7. `allocation failures` for anything it allocates (it allocates nothing — record that in the test name).

In `src/model/reference.zig`:
8. `a well-formed directory reads its residual` — the test writes `SHA256SUMS` and the `.bin` with
   `std.crypto.sha2.Sha256` over its own bytes, then asserts every decoded value.
9. `a residual file one byte too long is refused`, naming it.
10. `a residual file one byte too short is refused`, naming it.
11. `a residual file whose bytes changed is refused`, naming it (one bit flipped, SHA256SUMS left as is).
12. `a SHA256SUMS line naming no file, an uppercase digest, a 63-character digest, and a line with one
    space are all refused`.
13. `a SHA256SUMS with no line for the requested file is refused`, naming it.
14. `tokens.txt gives its first token`, and `a tokens.txt that starts with a non-digit is refused`.
15. `allocation failures` under `std.testing.checkAllAllocationFailures`.

In `src/model/forward.zig`:
16. `the wide residual is the embedding row repeated` — 3 streams of a 2-element row, each stream
    asserted against the fixture; stream order pinned by making the row's two elements differ.
17. `a destination of the wrong width is refused` (both too long and too short).

In `src/cli/forward.zig`:
18. `the report is input, one line per block, then logits` — a synthetic two-block model: 4 lines,
    line 1 carries `max_abs`, lines 2 and 3 say `layer 0`/`layer 1 missing`, line 4 says `logits missing`.
19. `--json prints one object per checkpoint` — the same run, parsed for
    `{"checkpoint":"input","max_abs":` and `{"checkpoint":"layer","layer":1,"missing":true}`.
20. `a reference of the wrong size stops the run and names the file` — the refused file appears in the output.
21. allocation-failure test for the command's buffers.

In `src/cli/run.zig` (and its test file):
22. `forward --check DIR` and `forward --check DIR --json` parse; `forward DIR`, `forward --check`,
    `forward --check DIR extra`, `check DIR`, and `forward --json --check DIR` are all usage.
23. the usage answer is three lines, pinned byte for byte with the new pinned `usage_message.len`.

## 8. Fitness risks

| id | gate | description | base | predicted |
|---|---|---|---|---|
| `size` | yes | total Zig lines of `src/` and `tests/` grow | not run | +400 |
| `fn_lines_max` | yes | no function over 70 lines; `check` and `open` are the risk | not run | <= 70 |
| `assert_density` | yes | at least 2 assertions per function on average | not run | not run |
| `vacuous_asserts` | yes | every assert must be able to fire; the compare postcondition and the trace asserts are the risk | not run | 0 |
| `pub_undocumented` | yes | every `pub` declaration needs a doc comment | not run | 0 |
| `comment_ratio` | yes | comment share must not fall | not run | not run |
| `tests` | yes | the count of `test` blocks rises | not run | +25 |
| `alloc_untested_files` | yes | `reference.zig`, `forward.zig` (cli) allocate and need the allocation-failure test | not run | 0 |
| `referenced_files`, `registered_files` | yes | each new file must be reached from a build root and registered in its area root | not run | 0 |
| `no_history_comments` | yes | no "this task", no task ids, no mutants in comments | not run | 0 |
| `line_citations` | yes | a port cite names file and function, never a line number | not run | 0 |
| `citations_bad`, `symbols_bad` | yes | `src/models/qwen4exp.cpp` and the `hc_init` name must exist in Strata's checkout | measured present at `third_party/llama.cpp/src/models/qwen4exp.cpp:389-392` | 0 |
| `inspect_real`, `inspect_real_metadata` | yes | untouched: the `inspect` output does not change | not run | unchanged |
| `test_releasesafe_ok` | yes | the new tests must pass in ReleaseSafe too | not run | 1 |

fitness-prediction: not run.

## 9. Out of scope

- No block step, no attention, no MoE routing, no logits: every layer line stays `missing`, and
  `result_output.bin` and the `l_last-N.bin` and `ffn_moe*.bin` files are not read by this command.
- Do not parse `index.tsv`, do not read `source-commit.txt`, and do not hard-code a sha256 of
  `SHA256SUMS` or of any reference file in the product.
- Do not copy any reference file into the repository, and do not add a file under `fitness/`
  (`fitness/run.sh`, `fitness/manifest.json`, and the m3 directory are not writable by this task).
- No position beyond 0, no multi-token prompt, no KV cache, no `--tokens` flag.
- Do not touch `src/gguf/`, `src/quant/`, `src/model/weights.zig`, or `build.zig`: the existing
  binder and dequantizer are used as they are.
- No mutation pass over the whole tree, and do not rewrite `tests/equivalent_mutants.jsonl` except
  by appending.


## Appendix A: `src/ops/compare.zig` (whole file, 102 lines)

```zig
//! The two numbers that say how far one array of f32 sits from the array it is checked against:
//! the largest element difference and the relative L2 distance. `cli/forward.zig` prints them for
//! every checkpoint of a forward pass against the captured reference of
//! `fitness/holistic/m3/README.md`.

const std = @import("std");
const assert = std.debug.assert;

/// Why a comparison answers with no number at all.
pub const Error = error{
    /// The two arrays hold different element counts: nothing lines up to be compared.
    LengthMismatch,
    /// One array holds a NaN or an infinity. `@max` on `f32` takes the other operand when one is
    /// a NaN, so a scan without this guard reports the largest *finite* difference and a NaN in
    /// either array reads as a match.
    NotFinite,
    /// The expected array is all zeros: the relative error has no denominator.
    ZeroReference,
};

/// The two errors of one array against the array it is checked against. `max_abs` is in the
/// elements' own units; `rel_l2` is a ratio of two L2 norms, so it is dimensionless. Both
/// accumulate in `f64`: the squares of a wide residual summed in `f32` would round.
pub const Diff = struct {
    max_abs: f64,
    rel_l2: f64,
};

/// `given` measured against `expected`, element by element. A NaN or an infinity in either array
/// is a failed comparison, not a difference: `Error.NotFinite`.
pub fn compare(expected: []const f32, given: []const f32) Error!Diff {
    if (expected.len != given.len) return error.LengthMismatch; // Precondition: one element per checkpoint slot

    var worst: f64 = 0; // units: the elements' own units
    var expected_squared: f64 = 0; // units: elements squared
    var difference_squared: f64 = 0; // the same
    for (expected, given) |want, got| {
        if (!std.math.isFinite(want) or !std.math.isFinite(got)) return error.NotFinite;
        const difference: f64 = @as(f64, got) - @as(f64, want);
        const magnitude: f64 = @abs(difference);
        if (magnitude > worst) worst = magnitude;
        expected_squared += @as(f64, want) * @as(f64, want);
        difference_squared += difference * difference;
    }
    if (expected_squared == 0) return error.ZeroReference; // the denominator below is never zero

    const norm: f64 = @sqrt(difference_squared);
    assert(worst >= 0); // Postcondition: a distance is never negative
    assert(worst <= norm); // Postcondition: no single difference passes the norm of all of them
    return .{ .max_abs = worst, .rel_l2 = norm / @sqrt(expected_squared) };
}

test "two equal arrays differ by nothing" {
    const expected = [_]f32{ 1, -2, 0.5, 0 };
    const diff: Diff = try compare(&expected, &expected);
    try std.testing.expectEqual(@as(f64, 0), diff.max_abs);
    try std.testing.expectEqual(@as(f64, 0), diff.rel_l2);
}

test "the maximum and the relative norm are the two different sums" {
    // One element off by 3 in an array of norm 4: the largest difference is 3, the relative norm
    // is 3/4. A comparison that reported one as the other would fail here.
    const expected = [_]f32{ 4, 0, 0 };
    const given = [_]f32{ 1, 0, 0 };
    const diff: Diff = try compare(&expected, &given);
    try std.testing.expectEqual(@as(f64, 3), diff.max_abs);
    try std.testing.expectEqual(@as(f64, 0.75), diff.rel_l2);
}

test "the expected array is the denominator, not the given one" {
    // The same pair swapped gives a different ratio: 3 over the norm of the *expected* array.
    const diff: Diff = try compare(&[_]f32{ 1, 0, 0 }, &[_]f32{ 4, 0, 0 });
    try std.testing.expectEqual(@as(f64, 3), diff.max_abs);
    try std.testing.expectEqual(@as(f64, 3), diff.rel_l2);
}

test "a NaN in either array is a failure, never a match" {
    const nan: f32 = std.math.nan(f32);
    const good = [_]f32{ 1, 2, 3 };
    const with_nan = [_]f32{ 1, nan, 3 };
    try std.testing.expectError(error.NotFinite, compare(&good, &with_nan));
    try std.testing.expectError(error.NotFinite, compare(&with_nan, &good));
}

test "an infinity in either array is a failure too" {
    const inf: f32 = std.math.inf(f32);
    const good = [_]f32{ 1, 2, 3 };
    const with_inf = [_]f32{ 1, inf, 3 };
    try std.testing.expectError(error.NotFinite, compare(&good, &with_inf));
    try std.testing.expectError(error.NotFinite, compare(&with_inf, &good));
}

test "arrays of different lengths compare nothing" {
    try std.testing.expectError(error.LengthMismatch, compare(&[_]f32{ 1, 2 }, &[_]f32{ 1 }));
    try std.testing.expectError(error.LengthMismatch, compare(&[_]f32{ 1 }, &[_]f32{ 1, 2 }));
    try std.testing.expectError(error.LengthMismatch, compare(&[_]f32{}, &[_]f32{ 1 }));
}

test "an all-zero expected array has no relative error" {
    try std.testing.expectError(error.ZeroReference, compare(&[_]f32{ 0, 0 }, &[_]f32{ 1, 2 }));
    try std.testing.expectError(error.ZeroReference, compare(&[_]f32{ 0, 0 }, &[_]f32{ 0, 0 }));
}
```

## Appendix B: `src/model/reference.zig` (whole file, 395 lines)

```zig
//! The forward pass `fitness/holistic/m3/README.md` describes, read back out of the directory
//! `capture.sh` wrote: one raw little-endian file per tensor of that graph, and the `SHA256SUMS`
//! list that records what each file's bytes must hash to. A file is read whole, sized against what
//! the caller expects, and hashed against its row of that list before a single value is decoded, so
//! a truncated or edited capture refuses rather than being compared against the wrong numbers. A
//! refusal names the file it stopped at: an error tag carries no payload, and a report that says
//! only `ChecksumMismatch` says nothing about which file of the directory to recapture.

const std = @import("std");
const assert = std.debug.assert;

const Sha256 = std.crypto.hash.sha2.Sha256;

/// The list every file's expected digest is read from, spelled as `capture.sh` writes it.
pub const checksum_list_name: []const u8 = "SHA256SUMS";

/// The one-token-per-line list the captured pass was run on.
pub const token_list_name: []const u8 = "tokens.txt";

/// The wide residual before block 0: `hc` copies of the first token's embedding row.
pub const residual_first_name: []const u8 = "hc_init.bin";

/// Bytes of the longest residual name this reader builds: `l_last-`, the block number, `.bin`.
/// The reference holds 48 blocks, so two digits is all the number ever is. Units: bytes.
const residual_name_bytes_max: u64 = 16;

/// Bytes of the longest name kept in a `Trace`. The same width `model/weights.zig`'s trace holds.
/// Units: bytes.
const name_bytes_max: u64 = 64;

/// Bytes the digest list is read up to. The real capture's list is 292 rows of 88 characters:
/// 25 KiB. Units: bytes.
const checksum_list_bytes_max: u64 = 32_768;

/// Bytes the token list is read up to. Position 0 reads the first line, so a list longer than this
/// is refused rather than searched. Units: bytes.
const token_list_bytes_max: u64 = 64;

/// Hex characters of one sha256 digest, as `sha256sum` writes them. Units: characters.
const digest_hex_bytes: u64 = 2 * Sha256.digest_length;

/// Bytes of one f32 of a `.bin` file, little-endian as ggml writes it. Units: bytes.
const f32_bytes: u64 = 4;

/// Two characters between a digest and the name that follows it on a row of the list.
const digest_name_separator_bytes: u64 = 2;

/// Why the reader stopped. Every refusal names the file it stopped at, in `Trace`.
pub const Error = error{
    /// The directory holds no file by that name — or the directory itself is not there.
    FileNotFound,
    /// The file's byte count is not exactly the width the caller's array is: a truncated or
    /// extended capture, or one shaped for a different model.
    SizeMismatch,
    /// The file's bytes do not hash to its row of the digest list.
    ChecksumMismatch,
    /// The digest list holds no row for the file.
    MissingChecksum,
    /// A row of the digest list is not `64 lowercase hex digits`, two spaces, and a name.
    BadChecksumList,
    /// The token list is empty, or its first line is not a decimal token id.
    BadTokenList,
};

/// What reading the directory adds to those reasons: opening a file, reading it, and allocating
/// room for its bytes.
pub const ReadError = Error || std.Io.Dir.ReadFileAllocError;

/// What the last refusal stopped at, filled by `refuse` and read by the caller that reports it.
pub const Trace = struct {
    name: [name_bytes_max]u8 = undefined,
    name_length: u64 = 0,

    /// The refused name, as far as the buffer holds it.
    pub fn name_of(self: *const Trace) []const u8 {
        return self.name[0..self.name_length];
    }
};

/// One row of the digest list: the hex digest, and the file's name with the `./` that
/// `sha256sum` was told to write already taken off.
const Row = struct {
    digest: []const u8,
    name: []const u8,
};

/// One captured directory, verified file by file. `dir` belongs to the caller and stays open for
/// the run; `sums` is the digest list, read once by `open`.
pub const Reference = struct {
    dir: std.Io.Dir,
    sums: []u8,
    trace: Trace = .{},

    /// Frees the digest list. The directory is the caller's to close.
    pub fn deinit(self: *Reference, gpa: std.mem.Allocator) void {
        gpa.free(self.sums);
    }

    /// The name of the residual after block `block`, into `buffer`, which `residual_name_bytes_max`
    /// bounds. The reference's own names, which `capture.sh` took from the graph's node names.
    pub fn residual_name(buffer: []u8, block: u64) []const u8 {
        assert(@as(u64, buffer.len) == residual_name_bytes_max); // Precondition: the caller's buffer is the bound
        const name: []const u8 = std.fmt.bufPrint(
            buffer,
            "l_last-{d}.bin",
            .{block},
        ) catch unreachable; // the bound above prices the longest number ever printed here
        assert(name.len <= residual_name_bytes_max); // Postcondition: the name fits the buffer it was built in
        return name;
    }

    /// The wide residual of `out.len` f32 values, decoded out of `sub_path` into `out`. The file's
    /// byte count is checked before a value is read, and its digest before the file is decoded.
    pub fn residual(self: *Reference, io: std.Io, gpa: std.mem.Allocator, sub_path: []const u8, out: []f32) ReadError!void {
        const bytes: []u8 = try self.read_bytes(
            io,
            gpa,
            sub_path,
            @as(u64, out.len) * f32_bytes, // the limit and the exact size are the same number here
            @as(u64, out.len) * f32_bytes,
        );
        defer gpa.free(bytes); // the decoded values are copies, so the file's bytes end here
        var at: u64 = 0; // units: bytes of `bytes` decoded so far
        for (out) |*value| {
            value.* = @bitCast(std.mem.readInt(u32, bytes[at..][0..4], .little));
            at += f32_bytes;
        }
        assert(at == bytes.len); // Postcondition: the decode walked the file to its last byte, no further
        assert(at % f32_bytes == 0); // Postcondition: it walked whole values, so none was cut in half
    }

    /// The first token of `token_list_name`, the id the captured pass ran on. Its digest is checked
    /// like any other file's, so a token list edited after the capture is caught here too.
    pub fn first_token(self: *Reference, io: std.Io, gpa: std.mem.Allocator) (ReadError || error{TokenTooLarge})!u64 {
        const bytes: []u8 = try self.read_bytes(io, gpa, token_list_name, token_list_bytes_max, null);
        defer gpa.free(bytes);
        const line: []const u8 = bytes[0..std.mem.indexOfScalar(u8, bytes, '\n') orelse bytes.len];
        const token: u64 = std.fmt.parseInt(u64, line, 10) catch return self.refuse(token_list_name, error.BadTokenList);
        assert(token < std.math.maxInt(u64)); // Postcondition: a token id is a row index, never the maximum
        return token;
    }

    /// Records the refused `name`, then answers `reason`. The name is the whole report: an error
    /// tag says which check failed and this says which file it failed on.
    fn refuse(self: *Reference, name: []const u8, reason: Error) ReadError {
        assert(@as(u64, name.len) <= name_bytes_max); // Precondition: the trace holds the whole name
        self.trace.name_length = @intCast(name.len);
        @memcpy(self.trace.name[0..name.len], name);
        assert(std.mem.eql(u8, self.trace.name_of(), name)); // Postcondition: the refused name reached the trace
        return reason;
    }

    /// The list's row for `name`. Every row walked is checked as it is walked, so a malformed list
    /// is refused even when the row asked for would have been usable, and a list that simply does
    /// not mention the file answers `MissingChecksum`.
    fn row_of(self: *Reference, name: []const u8) ReadError!Row {
        var rest: []const u8 = self.sums;
        while (rest.len > 0) {
            const cut: u64 = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
            const line: []const u8 = rest[0..cut];
            rest = if (cut == rest.len) "" else rest[cut + 1 ..];
            if (line.len == 0) continue; // the closing newline `sha256sum` writes
            if (line.len <= digest_hex_bytes + digest_name_separator_bytes) {
                return self.refuse(name, error.BadChecksumList); // no room for digest, separator, name
            }
            if (!is_digest_hex(line[0..digest_hex_bytes])) return self.refuse(name, error.BadChecksumList);
            if (!std.mem.eql(u8, line[digest_hex_bytes..][0..digest_name_separator_bytes], "  ")) {
                return self.refuse(name, error.BadChecksumList); // the separator is two spaces, no other bytes
            }
            const recorded: []const u8 = line[digest_hex_bytes + digest_name_separator_bytes ..];
            const stripped: []const u8 = if (std.mem.startsWith(u8, recorded, "./")) recorded[2..] else recorded;
            if (stripped.len == 0 or std.mem.indexOfScalar(u8, stripped, '/') != null) {
                return self.refuse(name, error.BadChecksumList); // the list is flat: one name, no path
            }
            // Postcondition: the row is the digest, the separator and the recorded name, and the
            // name looked up is that name with at most the `./` prefix removed.
            assert(line.len == digest_hex_bytes + digest_name_separator_bytes + recorded.len);
            assert(stripped.len == recorded.len or stripped.len + 2 == recorded.len);
            if (std.mem.eql(u8, stripped, name)) {
                return .{ .digest = line[0..digest_hex_bytes], .name = stripped };
            }
        }
        return self.refuse(name, error.MissingChecksum);
    }

    /// The bytes of `sub_path`, verified: read whole, sized to `expected_bytes` exactly, and hashed
    /// against its row of the digest list. The caller owns the returned slice.
    fn read_bytes(
        self: *Reference,
        io: std.Io,
        gpa: std.mem.Allocator,
        sub_path: []const u8,
        limit_bytes: u64,
        exact_bytes: ?u64,
    ) ReadError![]u8 {
        const row: Row = try self.row_of(sub_path); // the list is read before the file is opened
        const bytes: []u8 = self.dir.readFileAlloc(io, sub_path, gpa, .limited(limit_bytes + 1)) catch |err| switch (err) {
            error.FileNotFound => return self.refuse(sub_path, error.FileNotFound),
            error.StreamTooLong => return self.refuse(sub_path, error.SizeMismatch), // longer than the array it is sized to
            else => |other| return other,
        };
        errdefer gpa.free(bytes);
        // A residual is the size its shape says; a text file is anything up to its limit, and both
        // are refused by name when the size is wrong, because a truncated capture is the failure a
        // reference directory actually suffers.
        if (exact_bytes) |want| {
            // The `errdefer` above frees what the read allocated before the refusal leaves.
            if (@as(u64, bytes.len) != want) return self.refuse(sub_path, error.SizeMismatch);

        }
        var digest: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(bytes, &digest, .{});
        var hex: [digest_hex_bytes]u8 = undefined;
        const written: []const u8 = std.fmt.bufPrint(&hex, "{x}", .{digest}) catch unreachable;
        assert(written.len == digest_hex_bytes); // Postcondition: a digest prints as exactly its hex width
        if (!std.mem.eql(u8, written, row.digest)) return self.refuse(sub_path, error.ChecksumMismatch);
        return bytes;
    }
};

/// Whether every character of `text` is a lowercase hex digit, which is all `sha256sum` writes. An
/// uppercase digest is refused rather than compared, so a list from another tool is caught rather
/// than half-matched.
fn is_digest_hex(text: []const u8) bool {
    assert(@as(u64, text.len) == digest_hex_bytes); // Precondition: the caller passed a whole digest
    for (text) |character| {
        if (!((character >= '0' and character <= '9') or (character >= 'a' and character <= 'f'))) return false;
    }
    return true;
}

/// The digest list of a directory, read whole and checked row by row. `dir` is the caller's, and
/// stays open for every read that follows.
pub fn open(io: std.Io, gpa: std.mem.Allocator, dir: std.Io.Dir) ReadError!Reference {
    var reference: Reference = .{ .dir = dir, .sums = undefined };
    reference.sums = dir.readFileAlloc(io, checksum_list_name, gpa, .limited(checksum_list_bytes_max)) catch |err| switch (err) {
        error.FileNotFound => return reference.refuse(checksum_list_name, error.FileNotFound),
        error.StreamTooLong => return reference.refuse(checksum_list_name, error.SizeMismatch),
        else => |other| return other,
    };
    errdefer gpa.free(reference.sums);
    assert(@as(u64, reference.sums.len) <= checksum_list_bytes_max); // Postcondition: the limit the read was given
    _ = try reference.row_of(residual_first_name); // the list is well-formed and names the first checkpoint
    return reference;
}

comptime {
    assert(checksum_list_bytes_max > token_list_bytes_max); // the digest list is the bigger file
    assert(digest_hex_bytes == 64); // the width `sha256sum` writes, which the rows are read at
    assert(residual_name_bytes_max > "l_last-47.bin".len); // the longest name the reference holds
    assert(name_bytes_max >= "per_layer_causal_conv.weight".len); // a name of the reference's own
}

/// Test helper: a directory of three files — `hc_init.bin` holding `residual_bytes`, `tokens.txt`
/// holding `token_text`, and the digest list `list`, written exactly as given so a test can write a
/// capture whose list is one row wrong, one byte short, or written for bytes the file does not hold.
fn write_capture(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    residual_bytes: []const u8,
    token_text: []const u8,
    list: []const u8,
) !void {
    try tmp.dir.writeFile(io, .{ .sub_path = residual_first_name, .data = residual_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = token_list_name, .data = token_text });
    try tmp.dir.writeFile(io, .{ .sub_path = checksum_list_name, .data = list });
}

/// Test helper: the digest list of the two files above, one row each of `hex`, two spaces, `./name`.
fn digest_list(buffer: []u8, residual_bytes: []const u8, token_text: []const u8) []const u8 {
    var residual_digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(residual_bytes, &residual_digest, .{});
    var token_digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(token_text, &token_digest, .{});
    return std.fmt.bufPrint(
        buffer,
        "{x}  ./{s}\n{x}  ./{s}\n",
        .{ residual_digest, residual_first_name, token_digest, token_list_name },
    ) catch unreachable; // two rows of 88 bytes fit every buffer a test below declares
}

/// Test helper: the reference over `tmp`'s directory. The caller closes nothing but the reference:
/// `open` does not own the directory it is handed, and `tmp.cleanup` removes it.
fn open_fixture(io: std.Io, tmp: *std.testing.TmpDir) ReadError!Reference {
    const dir: std.Io.Dir = try tmp.dir.openDir(io, ".", .{});
    return open(io, std.testing.allocator, dir);
}

/// The fixture residual: four f32 values, 16 bytes of file.
const fixture_residual = [_]f32{ 1, 2, 3, 4 };

/// Test helper: the fixture's bytes, little-endian f32 as ggml writes them.
fn fixture_bytes() [fixture_residual.len * 4]u8 {
    var bytes: [fixture_residual.len * 4]u8 = undefined;
    for (fixture_residual, 0..) |value, at| {
        std.mem.writeInt(u32, bytes[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    return bytes;
}

test "a capture that hashes reads its token and its first residual" {
    const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [512]u8 = undefined;
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", digest_list(&list_buffer, &file_bytes, "7\n"));

    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(u64, 7), try reference.first_token(std.testing.io, std.testing.allocator));
    var residual: [fixture_residual.len]f32 = @splat(0);
    try reference.residual(std.testing.io, std.testing.allocator, residual_first_name, &residual);
    try std.testing.expectEqualSlices(f32, &fixture_residual, &residual);
}

test "the residual file of a block is named by its block number" {
    var buffer: [residual_name_bytes_max]u8 = undefined;
    try std.testing.expectEqualStrings("l_last-0.bin", Reference.residual_name(&buffer, 0));
    try std.testing.expectEqualStrings("l_last-47.bin", Reference.residual_name(&buffer, 47));
    try std.testing.expectEqualStrings("l_last-100.bin", Reference.residual_name(&buffer, 100));
}

test "a residual one value shorter than the array is refused, naming the file" {
    var file_bytes: [(fixture_residual.len - 1) * 4]u8 = undefined; // 12 bytes for a 16-byte array
    @memset(&file_bytes, 0);
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [512]u8 = undefined;
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", digest_list(&list_buffer, &file_bytes, "7\n"));

    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    var residual: [fixture_residual.len]f32 = @splat(0);
    try std.testing.expectError(
        error.SizeMismatch,
        reference.residual(std.testing.io, std.testing.allocator, residual_first_name, &residual),
    );
    try std.testing.expectEqualStrings(residual_first_name, reference.trace.name_of());
}

test "a residual longer than the array is refused too, naming the file" {
    var file_bytes: [(fixture_residual.len + 1) * 4]u8 = undefined; // 20 bytes for a 16-byte array
    @memset(&file_bytes, 0);
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [512]u8 = undefined;
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", digest_list(&list_buffer, &file_bytes, "7\n"));

    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    var residual: [fixture_residual.len]f32 = @splat(0);
    try std.testing.expectError(
        error.SizeMismatch,
        reference.residual(std.testing.io, std.testing.allocator, residual_first_name, &residual),
    );
    try std.testing.expectEqualStrings(residual_first_name, reference.trace.name_of());
}

test "one byte edited after the list was written is a mismatch, naming the file" {
    var file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [512]u8 = undefined;
    // The list is written first, from the bytes as they were, and only then is one bit of the file
    // flipped: an edited capture, which is what the digest is here to catch.
    const list: []const u8 = digest_list(&list_buffer, &file_bytes, "7\n");
    file_bytes[3] ^= 1;
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", list);

    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    var residual: [fixture_residual.len]f32 = @splat(0);
    try std.testing.expectError(
        error.ChecksumMismatch,
        reference.residual(std.testing.io, std.testing.allocator, residual_first_name, &residual),
    );
    try std.testing.expectEqualStrings(residual_first_name, reference.trace.name_of());
}

test "a file the digest list does not mention is refused by name" {
    const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const list: []const u8 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef  ./other.bin\n";
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", list);

    // The list is checked against the checkpoints the report needs as soon as the directory is
    // opened, so a capture with no row for `hc_init.bin` is refused there, before any file of its
    // own is read.
    try std.testing.expectError(
        error.MissingChecksum,
        open_fixture(std.testing.io, &tmp),
    );
}
```

## Appendix C: `src/model/forward.zig` (whole file, 158 lines)

```zig
//! The first step of a forward pass: the wide residual a block starts with. The checkpoint
//! `fitness/holistic/m3/README.md` describes holds it before block 0, and `cli/forward.zig` builds
//! it here rather than in the CLI so that its two rules -- one row of the embedding, then `hc`
//! copies of that row -- have a test of their own. Ported from the `qwen4exp` graph's
//! `build_forward`, where the embedding's one row is repeated over the hyper-connection streams.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model_files = @import("../gguf/model_files.zig");
const quant_dequantize = @import("../quant/dequantize.zig");

const Tensor = gguf_model_files.Tensor;

/// f32 values of the widest wide residual a caller may ask for. The real model's is
/// `2560 * 4 = 10 240` values, 40 KiB, which a caller keeps on the stack; the cap leaves room for a
/// wider checkpoint and keeps that stack frame bounded. Units: f32 values.
pub const residual_elements_max: u64 = 16_384;

/// Why the residual was not built.
pub const Error = error{
    /// A side of the request has no width, or `dest` is not exactly `streams` rows of the
    /// embedding: copying would run past it or leave a stream unwritten.
    WidthMismatch,
    /// `row * streams` passes `residual_elements_max`: no caller here has room for it.
    WidthTooWide,
};

/// Elements of the wide residual of a row `row` wide repeated `streams` times, refused rather than
/// overflowing `u64` or passing `residual_elements_max`. Units: f32 values.
pub fn residual_width(row: u64, streams: u64) Error!u64 {
    if (row == 0 or streams == 0) return error.WidthMismatch; // a residual of no values compares nothing
    if (streams > residual_elements_max / row) return error.WidthTooWide; // the product, divided back
    const width: u64 = row * streams;
    assert(width >= row and width >= streams); // Postcondition: the product is at least each factor
    assert(width <= residual_elements_max); // Postcondition: it fits what a caller may keep on its stack
    return width;
}

/// The wide residual for `token`: the row of `embedding` the token indexes, copied into every one
/// of the `streams` hyper-connection streams of `dest`, which must be exactly `streams` rows of
/// `embedding` wide (`residual_width` sizes it). The row is dequantized once and the copies are
/// made from it, so every stream holds bit-identical values -- which is what the reference's
/// `hc_init.bin` holds too. A token past the embedding's last row answers `RowOutOfRange`.
pub fn init_wide_residual(embedding: Tensor, token: u64, streams: u64, dest: []f32) !void {
    const row: u64 = embedding.info.dimensions[0]; // the embedding's width, the model's `n_embd`
    const width: u64 = try residual_width(row, streams);
    if (@as(u64, dest.len) != width) return error.WidthMismatch; // the caller's buffer is not `streams` rows

    try quant_dequantize.dequantize_rows(embedding, token, dest[0..@intCast(row)]);

    var stream: u64 = 1; // units: hyper-connection streams filled so far
    while (stream < streams) : (stream += 1) {
        @memcpy(dest[@intCast(stream * row)..][0..@intCast(row)], dest[0..@intCast(row)]);
    }

    for (0..streams) |copy| {
        // Postcondition: every stream is the dequantized row, byte for byte. This walks the copies
        // rather than trusting the loop above, so a stream skipped or written from the wrong offset
        // is caught here rather than reaching the comparison as a difference.
        assert(std.mem.eql(f32, dest[@intCast(copy * row)..][0..@intCast(row)], dest[0..@intCast(row)]));
    }
    assert(@as(u64, dest.len) == streams * row); // Postcondition: the streams fill the buffer exactly
}

/// Test helper: a one-row f32 tensor of `values`, the shape `gguf/model_files.zig`'s `Tensor` holds
/// and `quant/dequantize.zig` reads. `data` holds the bytes and outlives the answer, which views
/// it. The values count from 1.0 up, so a copy made from the wrong offset is visible.
fn test_tensor(values: []const f32, data: []u8) Tensor {
    for (values, 0..) |value, at| {
        std.mem.writeInt(u32, data[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    return .{
        .info = .{
            .name = "token_embd.weight",
            .dimensions = .{ @intCast(values.len), 1, 1, 1 },
            .dimension_count = 1,
            .tensor_type = .f32,
            .offset = 0,
        },
        .data = data,
    };
}

test "one row of a one-row embedding repeated four times" {
    var data: [4 * 4]u8 = undefined;
    const embedding: Tensor = test_tensor(&[_]f32{ 1, 2, 3, 4 }, &data);
    var dest: [16]f32 = @splat(0);
    try init_wide_residual(embedding, 0, 4, &dest);

    const want = [_]f32{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 };
    try std.testing.expectEqualSlices(f32, &want, &dest);
}

test "the row of the token asked for, not always the first one" {
    // Two rows of 3: token 1 is the second row, and a residual built from row 0 again would print
    // 1, 2, 3 in both streams.
    var data: [6 * 4]u8 = undefined;
    const values = [_]f32{ 1, 2, 3, 4, 5, 6 };
    for (values, 0..) |value, at| {
        std.mem.writeInt(u32, data[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    const embedding: Tensor = .{
        .info = .{
            .name = "token_embd.weight",
            .dimensions = .{ 3, 2, 1, 1 },
            .dimension_count = 2,
            .tensor_type = .f32,
            .offset = 0,
        },
        .data = &data,
    };

    var dest: [6]f32 = @splat(0);
    try init_wide_residual(embedding, 1, 2, &dest);
    const want = [_]f32{ 4, 5, 6, 4, 5, 6 };
    try std.testing.expectEqualSlices(f32, &want, &dest);
}

test "one stream is the row alone, with no copy made" {
    var data: [2 * 4]u8 = undefined;
    const embedding: Tensor = test_tensor(&[_]f32{ 7, 8 }, &data);
    var dest: [2]f32 = @splat(0);
    try init_wide_residual(embedding, 0, 1, &dest);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 7, 8 }, &dest);
}

test "a buffer that is not a whole number of rows is refused" {
    var data: [3 * 4]u8 = undefined;
    const embedding: Tensor = test_tensor(&[_]f32{ 1, 2, 3 }, &data);
    var dest: [8]f32 = @splat(0); // three rows of 3 is 9, and two rows of 3 is 6
    try std.testing.expectError(error.WidthMismatch, init_wide_residual(embedding, 0, 3, &dest));
    try std.testing.expectError(error.WidthMismatch, init_wide_residual(embedding, 0, 2, &dest));
    var empty: [0]f32 = .{};
    try std.testing.expectError(error.WidthMismatch, init_wide_residual(embedding, 0, 1, &empty));
}

test "the width a caller sizes its buffer by" {
    try std.testing.expectEqual(@as(u64, 10_240), try residual_width(2_560, 4)); // the real model's
    try std.testing.expectEqual(@as(u64, residual_elements_max), try residual_width(4_096, 4));
    try std.testing.expectEqual(@as(u64, 1), try residual_width(1, 1));
}

test "a width past the cap, and a width of nothing, are both refused" {
    // One row wider than the cap refuses on its own; four rows of a quarter of it is the last
    // width that fits, and one more value than that is the first that does not.
    try std.testing.expectError(error.WidthTooWide, residual_width(residual_elements_max + 1, 1));
    try std.testing.expectError(error.WidthTooWide, residual_width(4_097, 4));
    try std.testing.expectError(error.WidthMismatch, residual_width(0, 4));
    try std.testing.expectError(error.WidthMismatch, residual_width(2_560, 0));
}

test "a token past the embedding's last row is out of range, not zeroed" {
    var data: [3 * 4]u8 = undefined;
    const embedding: Tensor = test_tensor(&[_]f32{ 1, 2, 3 }, &data);
    var dest: [6]f32 = @splat(0);
    try std.testing.expectError(error.RowOutOfRange, init_wide_residual(embedding, 1, 2, &dest));
}
```

## Appendix D: `src/cli/forward.zig` (whole file, 305 lines)

```zig
//! `app forward --check DIR`: run the model as far as this build can, and compare what it produced
//! with the reference of `fitness/holistic/m3/README.md`, one line per checkpoint. The command
//! names the reference directory and no model, so `model_path` says which model the report is
//! about -- the same shard `fitness/holistic/m3/capture.sh` ran the reference on. Position 0 only:
//! one token, no state, and the residual before block 0.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig");
const model_config = @import("../model/config.zig");
const model_forward = @import("../model/forward.zig");
const model_reference = @import("../model/reference.zig");
const model_weights = @import("../model/weights.zig");
const ops_compare = @import("../ops/compare.zig");

const Config = model_config.Config;
const ModelFiles = gguf_model.ModelFiles;
const Writer = std.Io.Writer;

/// The first shard of the model the reference was captured on. The command line names the reference
/// directory and no model, so this is where the report's model comes from, and it is the path
/// `fitness/holistic/m3/capture.sh` runs the reference on.
pub const model_path: []const u8 = "/home/erik/Documents/gits/Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf";

/// The three checkpoint names the report prints. `layer` is the only one printed with a number.
const checkpoint_input: []const u8 = "input";
const checkpoint_layer: []const u8 = "layer";
const checkpoint_logits: []const u8 = "logits";

/// The command's two arguments after its name: the reference directory, and in the last slot the
/// flag that asks for one JSON object per line instead of the text line.
pub const Request = struct {
    reference: []const u8,
    json: bool,
};

/// One checkpoint's line, in whichever shape was asked for: both numbers when a comparison ran,
/// `missing` when the step that would produce this residual does not exist in this build. `block`
/// is the block number of a `layer` line and null for the two checkpoints that have none.
fn print_checkpoint(out: *Writer, json: bool, name: []const u8, block: ?u64, diff: ?ops_compare.Diff) !void {
    assert((block != null) == std.mem.eql(u8, name, checkpoint_layer)); // only a layer line carries a block number
    assert(diff == null or diff.?.max_abs >= 0); // a printed distance is never negative
    if (json) {
        try out.print("{{\"checkpoint\":\"{s}\"", .{name});
        if (block != null) try out.print(",\"layer\":{d}", .{block.?});
        if (diff != null) {
            try out.print(",\"max_abs\":{e},\"rel_l2\":{e}}}\n", .{ diff.?.max_abs, diff.?.rel_l2 });
        } else {
            try out.print(",\"missing\":true}}\n", .{});
        }
        return;
    }
    if (block != null) {
        try out.print("{s} {d} ", .{ name, block.? });
    } else {
        try out.print("{s} ", .{name});
    }
    if (diff != null) {
        try out.print("max_abs {e} rel_l2 {e}\n", .{ diff.?.max_abs, diff.?.rel_l2 });
    } else {
        try out.writeAll("missing\n"); // the step is not here yet, so the two numbers have no subject
    }
}

/// The whole report: the input checkpoint compared against the residual the capture holds before
/// block 0, then one line per block of the model, then the logits line. The block lines and the
/// logits line say `missing` -- no step of this build writes the residual the next checkpoint
/// reads -- and the input line is the one with numbers, unless the comparison refuses.
fn write_report(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    out: *Writer,
    json: bool,
    blocks: u64,
    given: []const f32,
    expected: []f32,
    refused: *Writer,
) !void {
    assert(given.len == expected.len); // Precondition: both sides hold a wide residual of one width
    reference.residual(io, gpa, model_reference.residual_first_name, expected) catch |err| {
        // The error tag says which check failed; the reader's trace says which file of the capture
        // it failed on. The name goes to the refusal writer, never the report: a broken capture
        // must not mix a half line in with the checkpoint lines.
        refused.print("forward: {s}: {t}\n", .{ reference.trace.name_of(), err }) catch {};
        return err;
    };
    const input: ops_compare.Diff = try ops_compare.compare(expected, given);
    try print_checkpoint(out, json, checkpoint_input, null, input);

    var block: u64 = 0; // units: blocks of the model, from the first
    while (block < blocks) : (block += 1) {
        try print_checkpoint(out, json, checkpoint_layer, block, null);
    }
    assert(block == blocks); // Postcondition: the walk ran one line for every block of the model
    try print_checkpoint(out, json, checkpoint_logits, null, null);
}

/// `app forward --check DIR`: read the reference's first token, bind the model, build the wide
/// residual that token starts with, and print the report. A reference that is not the capture -- a
/// file of the wrong size, or bytes that hash to something else -- refuses before anything prints.
pub fn check(io: std.Io, gpa: std.mem.Allocator, request: Request) !void {
    var dir: std.Io.Dir = try std.Io.Dir.cwd().openDir(io, request.reference, .{});
    defer dir.close(io);
    var reference: model_reference.Reference = try model_reference.open(io, gpa, dir);
    defer reference.deinit(gpa); // the digest list is the one allocation the reader holds
    const token: u64 = try reference.first_token(io, gpa);

    var files: ModelFiles = try gguf_model.open(io, gpa, model_path);
    defer gguf_model.close(&files, io);
    assert(files.shard_count >= 1); // a model that opened has its first shard in slot 0
    const config: Config = try model_config.from_metadata(&files.files[0]);

    var binder: model_weights.Binder = model_weights.Binder.init(&files, &config);
    const bound: model_weights.Model = try binder.bind_model();
    assert(bound.token_embd.info.dimensions[0] == config.embedding_length); // the binder priced the embedding on the config

    const streams: u64 = @intCast(config.hyper_connection_count);
    const width: u64 = try model_forward.residual_width(@intCast(config.embedding_length), streams);
    var given_buffer: [model_forward.residual_elements_max]f32 = undefined; // 64 KiB, on the stack
    var expected_buffer: [model_forward.residual_elements_max]f32 = undefined; // the same width again
    const given: []f32 = given_buffer[0..@intCast(width)];
    const expected: []f32 = expected_buffer[0..@intCast(width)];
    try model_forward.init_wide_residual(bound.token_embd, token, streams, given);

    var buffer: [4096]u8 = undefined;
    var stdout: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    var stderr_buffer: [256]u8 = undefined; // one refusal line: a name and an error tag
    var stderr_file: std.Io.File.Writer = .init(.stderr(), io, &stderr_buffer);
    // The refusal line is written before the error returns, so it is out of the buffer even though
    // the command failed: without this the name of the file is lost in the process exit.
    errdefer stderr_file.interface.flush() catch {};
    try write_report(
        io,
        gpa,
        &reference,
        &stdout.interface,
        request.json,
        @intCast(config.block_count),
        given,
        expected,
        &stderr_file.interface,
    );
    try stderr_file.interface.flush(); // the name of the refused file reaches the terminal or it is lost
    try stdout.interface.flush(); // the report is out before the process exits, or a line is lost
}

/// Test helper: a captured directory of `blocks + 1` residual files, an `hc_init.bin` holding
/// `row` values repeated `streams` times, and the digest list over them, into `tmp`.
fn write_capture(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    row: []const f32,
    streams: u64,
    token: u64,
) !void {
    var values: [16]f32 = @splat(0); // the widest capture a test below builds: 4 values, 4 streams
    const width: u64 = @as(u64, row.len) * streams;
    assert(width <= values.len); // Precondition: the fixture's own buffer holds the capture
    var stream: u64 = 0;
    while (stream < streams) : (stream += 1) {
        @memcpy(values[@intCast(stream * row.len)..][0..@intCast(row.len)], row);
    }

    var bytes: [16 * 4]u8 = undefined;
    const file_bytes: []u8 = bytes[0..@intCast(width * 4)];
    for (values[0..@intCast(width)], 0..) |value, at| {
        std.mem.writeInt(u32, file_bytes[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = model_reference.residual_first_name, .data = file_bytes });

    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(file_bytes, &digest, .{});
    var list_buffer: [512]u8 = undefined;
    const list: []const u8 = std.fmt.bufPrint(
        &list_buffer,
        "{x}  ./{s}\n1 * ./{s}\n", // the second row is the token list, whose digest no test checks
        .{ digest, model_reference.residual_first_name, model_reference.token_list_name },
    ) catch unreachable; // the buffers above hold the two rows of any fixture written here
    try tmp.dir.writeFile(io, .{ .sub_path = model_reference.checksum_list_name, .data = list });

    var token_buffer: [32]u8 = undefined;
    const token_text: []const u8 = std.fmt.bufPrint(&token_buffer, "{d}\n", .{token}) catch unreachable;
    try tmp.dir.writeFile(io, .{ .sub_path = model_reference.token_list_name, .data = token_text });
}

/// Test helper: the report into a captured list, the way `run` hands it to standard output.
fn capture(captured: *std.ArrayList(u8)) !Writer {
    // A writer over an `ArrayList` fills the capacity it is handed and reports a short write as
    // `WriteFailed`, so the list gets room for more than the longest report before the first write.
    try captured.ensureTotalCapacity(std.testing.allocator, 4096);
    return Writer.fromArrayList(captured);
}

test "the report of a two-block model: input, two layers, logits" {
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_capture(io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);

    var dir: std.Io.Dir = try tmp.dir.openDir(io, ".", .{});
    defer dir.close(io);
    var reference: model_reference.Reference = try model_reference.open(io, std.testing.allocator, dir);
    defer reference.deinit(std.testing.allocator);

    // The same residual the capture holds, so the input line is a match of nothing against nothing.
    var expected: [16]f32 = @splat(0);
    const width: u64 = 16;
    try reference.residual(io, std.testing.allocator, model_reference.residual_first_name, expected[0..@intCast(width)]);

    var captured: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&captured);
    var refused_captured: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_captured);
    try write_report(io, std.testing.allocator, &reference, &out, false, 2, expected[0..@intCast(width)], expected[0..@intCast(width)], &refused);
    var list: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer list.deinit(std.testing.allocator); // the capture buffer the writer grew
    var refused_list: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_list.deinit(std.testing.allocator);
    const written: []const u8 = list.items;
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\nlayer 0 missing\nlayer 1 missing\nlogits missing\n",
        written,
    );
}

test "the same report as one JSON object per line" {
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // A capture of four copies of 0, 0, 1, 0: its L2 norm is exactly 2, so one value off by 1
    // prints a relative error of exactly 0.5 and a largest difference of exactly 1.
    try write_capture(io, &tmp, &[_]f32{ 0, 0, 1, 0 }, 4, 7);

    var dir: std.Io.Dir = try tmp.dir.openDir(io, ".", .{});
    defer dir.close(io);
    var reference: model_reference.Reference = try model_reference.open(io, std.testing.allocator, dir);
    defer reference.deinit(std.testing.allocator);

    var expected: [16]f32 = @splat(0);
    try reference.residual(io, std.testing.allocator, model_reference.residual_first_name, &expected);
    var given: [16]f32 = expected;
    given[15] = 1; // the last stream's third value, written 0 by the capture: off by exactly 1

    var captured: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&captured);
    var refused_captured: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_captured);
    try write_report(io, std.testing.allocator, &reference, &out, true, 1, &given, &expected, &refused);
    var list: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer list.deinit(std.testing.allocator); // the capture buffer the writer grew
    var refused_list: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_list.deinit(std.testing.allocator);
    const written: []const u8 = list.items;
    try std.testing.expectEqualStrings(
        "{\"checkpoint\":\"input\",\"max_abs\":1e0,\"rel_l2\":5e-1}\n" ++
        "{\"checkpoint\":\"layer\",\"layer\":0,\"missing\":true}\n" ++
        "{\"checkpoint\":\"logits\",\"missing\":true}\n",
        written,
    );
}

test "a capture file of the wrong size names the file it refused, and prints no report line" {
    // The reference written by the fixture above, then truncated by one value: the reader answers
    // `SizeMismatch` and its trace holds the name. The report line is what the task asks for -- an
    // error tag alone does not say which file of the capture broke.
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_capture(io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);
    const short_bytes: [12]u8 = undefined; // 12 bytes where the 4x4 capture wrote 16
    try tmp.dir.writeFile(io, .{ .sub_path = model_reference.residual_first_name, .data = &short_bytes });

    var dir: std.Io.Dir = try tmp.dir.openDir(io, ".", .{});
    defer dir.close(io);
    var reference: model_reference.Reference = try model_reference.open(io, std.testing.allocator, dir);
    defer reference.deinit(std.testing.allocator);

    var given: [16]f32 = @splat(0);
    var expected: [16]f32 = @splat(0);
    var captured: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&captured);
    var refused_captured: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_captured);
    try std.testing.expectError(
        error.SizeMismatch,
        write_report(io, std.testing.allocator, &reference, &out, false, 2, &given, &expected, &refused),
    );
    var list: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer list.deinit(std.testing.allocator);
    var refused_list: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "forward: hc_init.bin: SizeMismatch\n",
        refused_list.items,
    );
    try std.testing.expectEqualStrings("", list.items); // no checkpoint line printed for a broken capture
}
```

## Appendix E: `src/cli/run.zig` (diff against the task base, 259 lines)

The third command in the front end. The same fence carries the two lines that register the
new files in their area roots, `src/ops.zig` and `src/model.zig`.

```diff
diff --git a/src/cli/run.zig b/src/cli/run.zig
index 815b476..919e3dc 100644
--- a/src/cli/run.zig
+++ b/src/cli/run.zig
@@ -13,6 +13,7 @@ const std = @import("std");
 const assert = std.debug.assert;
 
 const cli_dequantize = @import("dequantize.zig");
+const cli_forward = @import("forward.zig");
 const cli_inspect = @import("inspect.zig");
 
 const Request = cli_dequantize.Request;
@@ -21,6 +22,7 @@ const Writer = std.Io.Writer;
 /// The commands this program runs, one per line of `usage_message`.
 const command_inspect: []const u8 = "inspect";
 const command_dequantize: []const u8 = "dequantize";
+const command_forward: []const u8 = "forward";
 
 /// Arguments `inspect` takes: the command itself and the first shard's path. Units: arguments.
 const argument_count_inspect: u8 = 2;
@@ -32,18 +34,32 @@ const argument_count_inspect_metadata: u8 = 3;
 /// row number. Units: arguments.
 const argument_count_dequantize: u8 = 4;
 
+/// Arguments `forward` takes: its name, the mode, and the reference directory. Units: arguments.
+const argument_count_forward: u8 = 3;
+
+/// Those three plus the flag that asks for JSON. Units: arguments.
+const argument_count_forward_json: u8 = 4;
+
 /// The one argument this CLI reads for its content rather than its position: it follows the path,
 /// and it makes `inspect` print the first shard's metadata as well as its config.
 const flag_metadata: []const u8 = "--metadata";
 
+/// The mode `forward` runs, and the only one this build has: a `forward` line that does not ask for
+/// a comparison asks for something this program does not do.
+const flag_check: []const u8 = "--check";
+
+/// The flag that makes the comparison report one JSON object per line instead of one text line.
+const flag_json: []const u8 = "--json";
+
 /// The exit status of an argument list this program does not run. Units: exit status.
 const exit_status_usage: u8 = 2;
 
-/// The two lines printed for every other argument list, one per command. Units: bytes, newlines
+/// The lines printed for every other argument list, one per command. Units: bytes, newlines
 /// included — the usage arm's buffer is exactly this long, which is why that arm writes once.
 const usage_message: []const u8 =
     "usage: app inspect <path-to-first-shard.gguf> [--metadata]\n" ++
-    "       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n";
+    "       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n" ++
+    "       app forward --check <path-to-reference-dir> [--json]\n";
 
 comptime {
     assert(usage_message[usage_message.len - 1] == '\n'); // the last line ends in a newline
@@ -53,6 +69,12 @@ comptime {
     assert(argument_count_inspect != argument_count_dequantize);
     assert(argument_count_inspect_metadata == argument_count_inspect + 1); // the flag is one entry
     assert(flag_metadata.len > 1); // a one-character flag could be a path
+    assert(command_forward.len > 0); // the same for the third command's name
+    assert(flag_check.len > 1 and flag_json.len > 1); // a one-character flag could be a directory
+    // `forward` shares its counts with the other two commands, which is why its name is read
+    // before any count is: these two equalities are what the parse order rests on.
+    assert(argument_count_forward == argument_count_inspect_metadata);
+    assert(argument_count_forward_json == argument_count_dequantize);
 }
 
 /// What an argument list asks for. `usage` is an answer rather than an error: it answers with
@@ -60,6 +82,7 @@ comptime {
 const Action = union(enum) {
     inspect: cli_inspect.Request, // the path, and whether to dump the first shard's metadata
     dequantize: Request, // the model, the tensor and the row of one row to print
+    forward: cli_forward.Request, // the reference directory, and the shape of the report
     usage, // anything else at all
 };
 
@@ -74,7 +97,7 @@ pub fn run(io: std.Io, gpa: std.mem.Allocator, argv: []const []const u8) !u8 {
 
     switch (parse_args(arguments)) {
         .usage => {
-            // A buffer exactly as long as the two lines, so the one write is never partial.
+            // A buffer exactly as long as the usage lines, so the one write is never partial.
             var buffer: [usage_message.len]u8 = undefined;
             var stderr: std.Io.File.Writer = .init(.stderr(), io, &buffer);
             try write_usage(&stderr.interface);
@@ -82,26 +105,30 @@ pub fn run(io: std.Io, gpa: std.mem.Allocator, argv: []const []const u8) !u8 {
         },
         .inspect => |request| try cli_inspect.inspect(io, gpa, request),
         .dequantize => |request| try cli_dequantize.print_row(io, gpa, request),
+        .forward => |request| try cli_forward.check(io, gpa, request),
     }
     return 0; // the command ran, and wrote its own answer to standard output
 }
 
-/// The two usage lines, in one write, flushed here so the answer is out before the process exits.
+/// The usage lines, one per command, in one write flushed here so the answer is out before the
+/// process exits.
 fn write_usage(out: *Writer) !void {
     try out.writeAll(usage_message);
     try out.flush(); // flushed before the exit, or the line is lost
 }
 
 /// The command to run for `arguments` — the command line with its program name removed. The count
-/// picks the command: 2 or 3 entries can only be `inspect` and 4 only `dequantize`, so a list of
-/// the wrong length is never read for its content, and a `dequantize` list of 2 or an `inspect`
-/// list of 4 is refused rather than half-parsed. The names come next and the row number last, so a
-/// malformed list is answered before any number is read. There are no assertions here on purpose:
+/// picks the command between `inspect` (2 or 3 entries) and `dequantize` (4), so a list of the
+/// wrong length is never read for their content. `forward` takes 3 and 4, the same two counts, so
+/// its name is read first and its own parser checks the count: a list of 3 starting `inspect` is
+/// still the metadata dump and a list of 4 starting `dequantize` is still the row. The names come
+/// next and the row number last, so a malformed list is answered before any number is read. There are no assertions here on purpose:
 /// every claim these functions could make is about a caller-supplied list that already has a
 /// documented answer (`.usage`), and asserting it would turn a refusal into a panic — including
 /// the row number, whose unparseable spellings (`-1`, `0x10`, a leading space, a value past
 /// `maxInt(u64)`) are `.usage` for that same reason rather than an error to report.
 fn parse_args(arguments: []const []const u8) Action {
+    if (arguments.len > 0 and std.mem.eql(u8, arguments[0], command_forward)) return parse_forward(arguments);
     if (arguments.len == argument_count_inspect or
         arguments.len == argument_count_inspect_metadata) return parse_inspect(arguments);
     if (arguments.len == argument_count_dequantize) return parse_dequantize(arguments);
@@ -135,6 +162,23 @@ fn parse_dequantize(arguments: []const []const u8) Action {
     return .{ .dequantize = .{ .path = arguments[1], .name = arguments[2], .row = row } };
 }
 
+/// The `forward` request for a list of 3 or 4 entries: the command's name, the `--check` mode, the
+/// reference directory, and in the last slot the JSON flag when the list has room for one. The mode
+/// is required and spelled itself, so `forward --json --check dir` — the flag in the mode's place —
+/// is usage, and so is an empty directory. No model is on the line: `cli/forward.zig` names the one
+/// the reference was captured on.
+fn parse_forward(arguments: []const []const u8) Action {
+    if (arguments.len != argument_count_forward and
+        arguments.len != argument_count_forward_json) return .usage; // 2 or 5 entries spell nothing
+    if (!std.mem.eql(u8, arguments[1], flag_check)) return .usage; // the mode, or another word
+    if (arguments[2].len == 0) return .usage; // an empty directory names no directory
+    if (arguments.len == argument_count_forward) {
+        return .{ .forward = .{ .reference = arguments[2], .json = false } };
+    }
+    if (!std.mem.eql(u8, arguments[3], flag_json)) return .usage; // the flag spells itself
+    return .{ .forward = .{ .reference = arguments[2], .json = true } };
+}
+
 // ---------------------------------------------------------------------------
 // Tests: every argument list here is a literal array of `[]const u8`, and the only paths handed to
 // a command are ones no operating system has, so nothing reads a model. `run` writes the usage
@@ -164,17 +208,18 @@ test "no arguments, a bare program name and an unknown command each answer exit
     try std.testing.expectEqual(want, try run(io, std.testing.allocator, too_many));
 }
 
-test "the usage answer is both command lines, in full" {
+test "the usage answer is every command line, in full" {
     var captured: std.ArrayList(u8) = .empty;
-    try captured.ensureTotalCapacity(std.testing.allocator, 128); // room for the two lines
+    try captured.ensureTotalCapacity(std.testing.allocator, 256); // room for the three lines
     var out: Writer = Writer.fromArrayList(&captured);
     try write_usage(&out);
     var written: std.ArrayList(u8) = Writer.toArrayList(&out);
 
-    // Both commands, each with the arguments it takes, and a newline that ends the second line.
+    // Every command, each with the arguments it takes, and a newline that ends the last line.
     try std.testing.expectEqualStrings(
         "usage: app inspect <path-to-first-shard.gguf> [--metadata]\n" ++
-            "       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n",
+            "       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n" ++
+            "       app forward --check <path-to-reference-dir> [--json]\n",
         written.items,
     );
     written.deinit(std.testing.allocator);
@@ -183,7 +228,7 @@ test "the usage answer is both command lines, in full" {
 test "the usage lines are in the file they are written to, not still in the buffer" {
     // The sink the command actually answers through: a `File.Writer` keeps what it is handed in
     // its caller's buffer until something flushes it, and an `ArrayList` writer needs no flush at
-    // all, so only a real file shows whether `write_usage` pushed the two lines out. The buffer is
+    // all, so only a real file shows whether `write_usage` pushed the lines out. The buffer is
     // exactly as long as the message, so nothing drains before the flush either.
     const usage_file_name: []const u8 = "usage.txt";
 
@@ -208,8 +253,9 @@ test "the usage lines are in the file they are written to, not still in the buff
     );
     defer std.testing.allocator.free(written);
 
-    // The fixture's own shape, counted in the file rather than in the constant: both lines, whole.
-    try std.testing.expectEqual(@as(u64, 123), @as(u64, written.len));
+    // The fixture's own shape, counted in the file rather than in the constant: all three lines,
+    // whole.
+    try std.testing.expectEqual(@as(u64, 183), @as(u64, written.len));
     try std.testing.expectEqualStrings(usage_message, written);
 }
 
@@ -388,3 +434,46 @@ test "the metadata flag is read for its content, and anything else in its slot i
     const leading: []const []const u8 = &.{ "inspect", "--metadata", "m.gguf" };
     try std.testing.expectEqual(Action.usage, parse_args(leading));
 }
+
+test "a forward line asks for the comparison, with the directory it names" {
+    // The two shapes of the command: the reference directory alone, and the same with the JSON
+    // flag; then every near miss, each of which answers usage without opening a file.
+    switch (parse_args(&.{ "forward", "--check", "ref" })) {
+        .forward => |request| {
+            try std.testing.expectEqualStrings("ref", request.reference);
+            try std.testing.expectEqual(false, request.json);
+        },
+        else => return std.testing.expect(false), // this list spells the command
+    }
+    switch (parse_args(&.{ "forward", "--check", "ref", "--json" })) {
+        .forward => |request| {
+            try std.testing.expectEqualStrings("ref", request.reference);
+            try std.testing.expectEqual(true, request.json);
+        },
+        else => return std.testing.expect(false),
+    }
+    const near_misses = [_][]const []const u8{
+        &.{"forward", "ref"}, // the mode missing
+        &.{ "forward", "--json", "--check", "ref" }, // the flag in the mode's place
+        &.{ "forward", "--check", "" }, // an empty directory names no directory
+        &.{"forward", "--check"}, // the directory missing
+        &.{ "forward", "--check", "ref", "--jsonx" }, // a flag spelled wrong
+        &.{ "forward", "--check", "ref", "--json", "more" }, // one entry too many
+        &.{"inspect", "--check", "ref"}, // another command's name in a list of 3
+    };
+    for (near_misses) |arguments| {
+        switch (parse_args(arguments)) {
+            .usage => {},
+            else => return std.testing.expect(false), // this list is a near miss above
+        }
+    }
+}
+
+test "a reference directory that is not there is the command's own refusal, not usage" {
+    // The list parses, so the answer is the error the reader reports and not exit status 2: the
+    // directory is the one path this command reads, and no model is opened to get to it.
+    try std.testing.expectError(
+        error.FileNotFound,
+        run(std.testing.io, std.testing.allocator, &.{ "app", "forward", "--check", "no-such-dir" }),
+    );
+}
diff --git a/src/model.zig b/src/model.zig
index 2e8d629..318d11c 100644
--- a/src/model.zig
+++ b/src/model.zig
@@ -4,6 +4,8 @@
 
 test {
     _ = @import("model/config.zig");
+    _ = @import("model/forward.zig");
+    _ = @import("model/reference.zig");
     _ = @import("model/config_rules.zig");
     _ = @import("model/config_test.zig");
     _ = @import("model/config_validate_test.zig");
diff --git a/src/ops.zig b/src/ops.zig
index fd626bf..d955f82 100644
--- a/src/ops.zig
+++ b/src/ops.zig
@@ -80,4 +80,5 @@ test {
     _ = @import("ops/delta_net_gates.zig");
     _ = @import("ops/ple_gate.zig");
     _ = @import("ops/exp.zig");
+    _ = @import("ops/compare.zig");
 }
```

```fitness-prediction
{"loc": 28600, "tests": 585, "assert_density": 2.03, "fn_lines_max": 65, "line_length_max": 100, "comment_ratio": 0.31}
```

## Appendix F: `src/cli/forward.zig` (measured runs of the appendices above, 13 lines)

Every line below is paste from this session, from the scratch tree that holds Appendices
A to E. The test step exits 0; the binary comes from
zig build run --prefix into a scratch prefix.

```text
zig build test   exit 0   (428 test blocks ran; a green tree still prints golden ulp lines)
app forward --check <the reference directory>                 exit 0, 50 lines on stdout
input max_abs 0e0 rel_l2 0e0
layer 0 missing
layer 47 missing
logits missing
app forward --check <the reference directory> --json          exit 0, 50 lines on stdout
{"checkpoint":"input","max_abs":0e0,"rel_l2":0e0}
{"checkpoint":"layer","layer":0,"missing":true}
{"checkpoint":"logits","missing":true}
app forward --check m3cut   exit 1, stdout empty, stderr first line; m3cut is a copy of the
capture with hc_init.bin cut from 40960 to 40956 bytes
forward: hc_init.bin: SizeMismatch
```
