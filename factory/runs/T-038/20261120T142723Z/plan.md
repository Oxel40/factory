PLAN
## T-038: Dequantize rows of a model tensor

Every number, error name, byte offset and command line below was produced by a command run in this
session. The scratch copy that produced them is the tree described in §10 and §11 verbatim; it is at
`$TMPDIR/T038` and every claim that is not marked otherwise is measured on it.

## 1. Goal

Add `pub fn dequantize_rows(tensor: Tensor, first_row: u64, out: []f32) !void` to
`src/quant/dequantize.zig`, where `Tensor` is the `Tensor` of `src/gguf/model_files.zig`, so one row
(or a whole number of contiguous rows) of a model tensor goes from mapped bytes to `f32` through the
existing `dequantize`; and give `app` a second command,
`app dequantize <path-to-first-shard.gguf> <tensor> <row>`, that prints the first 8 values of that
row in `{e}` form.

## 2. Assumptions

- "`gguf.Tensor`" means `src/gguf/model_files.zig`'s `Tensor`. Measured from that file:
  `pub const Tensor = struct { info: TensorInfo, data: []const u8 };` — a parsed info plus exactly
  that tensor's own bytes, which `gguf_file.tensor_data` bounds. `tensor.data` therefore already
  excludes the padding that GGUF puts *between* tensors, and a tensor's rows are contiguous inside
  it.
- One row is `tensor.info.dimensions[0]` elements (dim 0 is the fastest-varying dimension), priced in
  bytes by the existing `gguf/tensor_type.zig::row_bytes`.
- The two new answers are new error names, declared nowhere: `error.NotWholeRows` and
  `error.RowOutOfRange`. Both functions keep an **inferred** error set. Do not annotate
  `dequantize_rows` as `error{ NotWholeRows, RowOutOfRange } !void`: the compiler refuses it, with
  `note: 'error.NotBlockAligned' not a member of destination error set` and
  `note: 'error.TooManyElements' not a member of destination error set` on the `row_bytes` call. The
  same holds for the CLI function.
- An `out` of zero elements is a run of zero rows: legal, and it reads no bytes, so it is accepted at
  `first_row == rows_in_data` (one past the last row) and refused one further.
- A row of zero elements (`dimensions[0] == 0`) is refused `error.NotWholeRows`: `row_bytes` prices
  zero elements as a legal empty row (0 bytes), and dividing by it would panic, so the whole-rows
  guard owns that case.
- The command's argument count is fixed at 4 (command, path, tensor name, row) and the row is parsed
  with `std.fmt.parseInt(u64, …, 10)`. Measured on this Zig: `1_0` is accepted as 10, `+0` as 0,
  while `-1`, `0x10`, `" 0"` and `18446744073709551616` are refused as a malformed list (status 2).
  `18446744073709551615` is a *number*, so it reaches `dequantize_rows` and answers
  `RowOutOfRange` (status 1) — measured through the built binary.
- The CLI allocates one row of `f32` with the general-purpose allocator. That is the smallest `out`
  the function takes, because `out` must hold a whole number of rows. On the real model,
  `blk.0.attn_gate.weight` is `dims 2560 6144 1 1`, type `q4_k`, 8,847,360 bytes (measured with a
  throwaway probe against `model_files.find_tensor`), so that command allocates 2560 `f32` = 10,240
  bytes.
- "Use at least two formats" is met with `.q8_0` and `.f32` in the new tests: `f32` needs no scale,
  no sub-block and no table, so its expected values are bit-exact by construction.

## 3. Files

| file | purpose | lines before → after (measured on the scratch copy) | `git diff --numstat` |
|---|---|---|---|
| `src/quant/dequantize.zig` | the row entry point plus its tests: imports `gguf/model_files.zig`, adds `dequantize_rows`, and appends a test section that builds a two-tensor GGUF fixture with `gguf/builder.zig` and reads it back with `gguf/file.zig` | 349 → 821 | 472 added, 0 removed |
| `src/main.zig` | the second command: `command_dequantize`, `argument_count_dequantize`, `values_printed`, a `Request` struct and a `.dequantize` arm in `Action`, the row branch of `parse_args`, `print_row`, and two `parse_args` tests | 572 → 698 | 150 added, 24 removed |

Nothing else changes. `build.zig` and `build.zig.zon` are untouched: `main.zig` imports
`quant/dequantize.zig` directly (as `src/quant.zig`'s header says, that root re-exports names only
for test modules outside `src/`), and `src/main.zig`'s existing test block already references
`quant/dequantize.zig`'s tests, so the new function and the new tests are compiled by
`zig build test` with no build change. No new file is created. `src/quant.zig`, `src/quant/float.zig`,
`src/gguf/*.zig` and `tests/` are not touched.

## 4. Design

### 4.1 `dequantize_rows` (`src/quant/dequantize.zig`)

Two new file-scope imports, and one alias:

```zig
const gguf_model = @import("gguf/model_files.zig"); // `Tensor`: a parsed info and its own bytes
const Tensor = gguf_model.Tensor;
```

(The relative path from `src/quant/` is `../gguf/model_files.zig`; §10.1 has the two lines exactly as
they read in the finished file.)

Signature, exactly as the task names it:

```zig
pub fn dequantize_rows(tensor: Tensor, first_row: u64, out: []f32) !void
```

`first_row` is 0-based, in rows; `out` is the caller's buffer and its length must be a whole number
of rows; the error set is inferred. Measured length of the finished function: 29 lines
(`fn_lines_max` of the whole tree stays 48).

The guards, in this order — the order is part of the design and §7 names a test that pins each one:

1. `const row_stride_bytes: u64 = try tensor_type_module.row_bytes(tensor_type, row_elements);`
   **before** anything looks at `out` or `first_row`. A corrupt `dimensions[0]` therefore answers
   `NotBlockAligned` or `TooManyElements` — the row's own error — not a range error.
2. `if (row_elements == 0 or out_elements % row_elements != 0) return error.NotWholeRows;` then
   `const rows: u64 = @divExact(out_elements, row_elements);`. `out_elements` is
   `@as(u64, @intCast(out.len))`.
3. The range guards, **divide before multiply** so no product can overflow `u64`:

```zig
assert(row_stride_bytes >= 1); // the two divisions below and the slice below total on this
const data_bytes: u64 = @intCast(tensor.data.len);
if (first_row > data_bytes / row_stride_bytes) return error.RowOutOfRange;
const first_byte: u64 = first_row * row_stride_bytes; // cannot overflow: guarded above
const left_bytes: u64 = data_bytes - first_byte; // cannot go negative: guarded above
if (rows > left_bytes / row_stride_bytes) return error.RowOutOfRange;
const run_bytes: u64 = rows * row_stride_bytes;
```

   `data_bytes / row_stride_bytes` is the tensor's row count, and `first_row` equal to it names the
   end of the tensor: accepted only for a zero-row run (assumption in §2). With the 68-byte rows of
   the fixture's 204-byte tensor: `204 / 68 = 3`, so rows 0, 1 and 2 are rows and 3 is out of range.
   `1 << 40` as a `first_row` is a 71-gigabyte byte offset, and `maxInt(u64)` is the case that a
   multiply-first version dies on: `maxInt(u64) * 68` wraps before it can be compared.
4. One `dequantize` call for the whole run:
   `try dequantize(tensor_type, tensor.data[first_byte .. first_byte + run_bytes], out);`.
   `dequantize`'s own `SizeMismatch` answer can then never be reached from this function, because the
   slice is exactly the number of rows `out` holds; and one call, not one per row, is what makes a
   multi-row `out` come back contiguous.

Assertions (both measured non-vacuous by the `no-vacuous-asserts` gate, `vacuous_asserts` 0):

- `assert(row_stride_bytes >= 1)` — precondition. It pins the fact the two divisions and the slice
  arithmetic below run on: a row's byte cost is never 0, so neither `data_bytes / row_stride_bytes`
  nor `left_bytes / row_stride_bytes` divides by zero. It fires if `row_bytes` ever answers 0 for a
  type whose elements are nonzero.
- `assert(run_end <= data_end)` after the slice is taken, with
  `run_end = @intFromPtr(blocks.ptr) + @as(u64, blocks.len)` and
  `data_end = @intFromPtr(tensor.data.ptr) + data_bytes`. Postcondition: the run the call reads ends
  at or before the last byte of the window the caller handed. It fires if the guard chain above ever
  lets a run reach past `tensor.data` — the range the writes cannot reach, not a restatement of the
  slice expression.

No allocation, no copy, nothing stored: the row is written into the caller's `out`, and `tensor.data`
stays a window into a mapping that the caller (or `ModelFiles`) owns. `dequantize_rows` never calls
`row_bytes` with `element_count` over `row_elements_max` without `row_bytes` refusing it first, and
it never re-checks `parse`'s invariants: `first_row` is a caller argument with a documented error
answer, so it gets `error.RowOutOfRange`, not an assert.

Doc comment: rows are contiguous because GGUF pads between tensors, not inside one; the caller may
hand a *window* of a tensor (`§7`'s last test makes that an observable), and then `tensor.data` — not
`info.offset`, not `info.dimensions` — is what bounds the rows. The row's elements are not
validated: only their count is.

### 4.2 The CLI (`src/main.zig`)

New constants (units last, as TigerStyle asks):

```zig
const command_dequantize: []const u8 = "dequantize";
const argument_count_dequantize: u8 = 4; // command, path, tensor name, row
const values_printed: u8 = 8; // values of the row this command prints
const usage_buffer_bytes: u16 = 128; // bytes of the buffer `main` writes the usage lines with
```

`usage_message` becomes two lines, one per command, by `++` of two literals; it is 110 bytes
(measured with `wc -c`), so the new comptime assert `assert(usage_message.len <= usage_buffer_bytes)`
holds, and `main`'s usage arm keeps its runtime `assert(usage_message.len <= buffer.len)` with
`buffer: [usage_buffer_bytes]u8` (a `u16` const is a legal array length, and `usize` compared with
`u16` compiles — measured). `usize_count` stays 0 over the whole tree: the CLI takes
`row_elements: u64` and slices with `@intCast`.

```zig
const Action = union(enum) { inspect: []const u8, dequantize: Request, usage };

const Request = struct { path: []const u8, name: []const u8, row: u64 };

fn print_row(io: std.Io, allocator: std.mem.Allocator, request: Request) !void
```

`parse_args` keeps its guard order — count, then command name, then names, then the row number — and
selects the branch by count: a 2-argument list can only be `inspect`, anything else must have 4.
`print_row` is `open` → `find_tensor` (`orelse return error.TensorNotFound`) → one `alloc` of
`dimensions[0]` `f32` with `defer free` → `dequantize_rows` → `{e}` print loop over
`@min(row_elements, @as(u64, values_printed))` values → `flush`. It keeps the single assert
`assert(model.shard_count >= 1);` copied from `inspect` (postcondition of `open`), and no restated
guard: the printed count is `@min(...)`, so a row shorter than 8 values prints what it has rather
than panicking. `parse_args` keeps no asserts by design, as its existing doc comment says; the new
branch's doc comment carries the reason.

## 5. Template

- `src/gguf/model_files.zig::find_tensor` — the style of a guard chain that answers errors rather
  than asserting, on data `parse` already bounded, and the shape of the `Tensor` this function takes.
- `src/main.zig::inspect` — the model-opening body `print_row` copies: `open` →
  `assert(model.shard_count >= 1)` → `defer gguf_model.close(&model, io)` → `find_tensor` → write
  through a `[4096]u8`-buffered `std.Io.File.Writer` → `flush`.
- `src/main.zig::parse_args` and its three tests — the argument guards and their `lists` table style
  (`const lists = [_][]const []const u8{…}` and
  `try std.testing.expectEqual(Action.usage, parse_args(list))`).
- `src/gguf/builder.zig::add_tensor` plus `src/gguf/file.zig::parse` — already used together in
  `src/gguf/model_files.zig`'s tests; the new fixture section copies that pairing.
- The finished code is in §10.1 (the whole `dequantize.zig` addition) and §11 (the whole `main.zig`
  diff); neither §4 nor §7 is a second copy of it.

## 6. Steps

Each `Check:` line is a command run on the scratch copy with both appendices applied; the number it
shows is what it printed there. Run them from the worktree root.

1. In `src/quant/dequantize.zig`, add the two imports of §10.1 in the import block, and `Tensor`
   after it. Check: `grep -n 'model_files' src/quant/dequantize.zig` prints 2 lines.
2. Insert `dequantize_rows` (§10.2) before the existing
   `/// Bytes of the widest row buffer a test here needs:` comment, i.e. after the existing
   `comptime` block. Check: `grep -c 'pub fn dequantize_rows' src/quant/dequantize.zig` prints 1,
   and `awk '/^pub fn dequantize_rows/,/^}/' src/quant/dequantize.zig | wc -l` prints 29.
3. `zig build` — no errors. The function is not yet referenced by the product, but §10.3's tests
   reference it, so no `_ = &dequantize_rows;` anchor is needed once step 4 lands; do not add one.
4. Append the test section of §10.3 to the end of the file, keeping the existing
   `test { _ = @import(...) }` lines untouched. Check: `grep -c '^test ' src/quant/dequantize.zig`
   prints 11.
5. `zig fmt src` then `zig build test` — exit 0. Check:
   `zig build test 2>&1 | grep -cE '^\S+ error:'` prints 0.
6. In `src/main.zig`, apply §11.1–§11.6 in order (header comment, imports and constants, comptime
   block, `main`'s usage buffer and switch, `Action`/`Request`, `parse_args` and `print_row`). Check:
   `grep -c 'dequantize' src/main.zig` prints 20.
7. Append §11.7's two tests to `src/main.zig` before
   `test "tensor bytes are summed per type, one slot per type" {`. Check:
   `grep -c '^test ' src/main.zig` prints 21.
8. `zig fmt src`, `zig build`, `zig build test` (exit 0), then
   `fitness/run.sh . "$TMPDIR/fit"` — all gates pass, and the table reads
   `tests 210`, `loc 11178`, `usize_count 0`, `vacuous_asserts 0`, `fn_lines_max 48`,
   `line_length_max 100`.
9. Real model, both the new command and the old one:
   ```sh
   zig build run -- dequantize \
     /home/erik/Documents/gits/Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
     blk.0.attn_gate.weight 0
   ```
   Check (measured, printed by the scratch binary in this order):
   ```
   -1.5741348e-2
   -1.5741348e-2
   -4.0555e-3
   7.630348e-3
   7.630348e-3
   -9.898424e-3
   -4.0555e-3
   1.3473272e-2
   ```
   Those are the first 8 values of the first sample of `tests/golden/quant/q4_k.bin`, whose declared
   `element_count` is 4096 and whose value bytes start at offset 2320 of that file. Do not add a test
   that runs the real model: the acceptance check is this command.
10. Check: `zig build run -- dequantize <the same path> blk.0.attn_gate.weight 6144` exits 1 with
    `error: RowOutOfRange` on stderr, and `… 6143` exits 0 (both measured). `nope.weight 0` exits 1
    with `error: TensorNotFound`. `dequantize <path> blk.0.attn_gate.weight 0x10` exits 2 with the
    two usage lines on stderr.

## 7. Tests

Six new tests in `src/quant/dequantize.zig` (§10.3) and two in `src/main.zig` (§11.7). The fixture
they all use is built by `gguf_builder` and parsed by `gguf_file.parse`, so every `Tensor` handed to
`dequantize_rows` is the shape `model_files.find_tensor` hands back. Fixture geometry (all four
numbers asserted in the fixture's `comptime` block, and the data bytes asserted in
`write_fixture_data` against the bytes it just wrote):

- `attn.weight`: `.q8_0`, dims `{64, 3}` → 64 elements a row, 68 bytes a row (two 34-byte blocks),
  3 rows, 204 bytes, at data-section offset 0.
- `norm.weight`: `.f32`, dims `{128, 2}` → 128 elements a row, 512 bytes a row, 2 rows, 1024 bytes,
  at data-section offset 224 — the next multiple of `gguf_file.alignment_default` (32) after 204, so
  20 bytes of padding separate the tensors, filled with `0xEE`.
- data section 1248 bytes; `data_start(126, 32) == 128`; file 1376 bytes.
- Values are designed so a wrong row, a wrong block order or a 64-byte stride moves them: element `i`
  of row `r` of `attn.weight` is `(r + 1) * (i % 32)`, and element `v` of `norm.weight` is `v`.
- `unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF))` is the prefill sentinel — a NaN no format of the
  fixture's bytes produces — and `expect_untouched` compares *bit patterns*, because a NaN is never
  equal to itself.

1. `test "the first row, the middle row and the last row of a Q8_0 tensor come from their own bytes"`
   — rows 0, 1 and 2 of `attn.weight` and row 0 of `norm.weight`, at the exact boundary of the last
   row; also asserts the parsed fixture's own shape (`attn.data.len == 204`, `attn.info.offset == 0`,
   `norm.info.offset == 224`, `file.data_start == 128`, `file.bytes.len == 1376`), so the fixture
   claims are measured off the parsed file rather than assumed from the writer.
2. `test "several rows at once come back contiguous, in the tensor's own order"` — two rows and then
   the whole three-row tensor at once: `out[63]` is row 0's last value and `out[64]` row 1's first,
   which a 64-byte stride would get wrong; the same for the 512-byte `f32` row stride; plus the last
   row of `norm.weight` alone, and an empty `out` accepted at row 1.
3. `test "rows past the tensor's last row are refused, and leave out untouched"` — the negative
   space of both range guards, on **both sides of each bound**, in both formats: row 2 ok / row 3
   refused (`attn`, 3 rows), row 1 ok / row 2 refused (`norm`, 2 rows); two rows from row 1 ok / three
   rows from row 1 refused; four rows from row 0 refused / three rows from row 0 ok (the whole
   tensor); three rows of a 2-row `f32` tensor refused. `first_row` of `1 << 32`, `1 << 40` and
   `maxInt(u64)` in both formats, all refused with `out` untouched — these are what kill a
   multiply-before-divide guard (a `u32` byte offset wraps, `maxInt(u64) * 68` overflows). Empty
   `out`: accepted at rows 2 and 3 (204 / 68 = 3 is the largest index a zero run may name), refused
   at 4. Every refusal is followed by `expect_untouched`, so a partial write is caught.
4. `test "an out that is not a whole number of rows is refused before the range is read"` — 63, 65
   and 1 elements against a 64-element row, and 127, 129 against a 128-element row (one element under
   and over each row, and the shortest non-row request); then `maxInt(u64)` as `first_row` with a
   1-element `out`, which answers `NotWholeRows` and not `RowOutOfRange` — that input trips **both**
   guards and expects the first one's error, which is what pins the order; the same data with a whole
   row and `first_row` 3 answers `RowOutOfRange` instead, so the guard below is shown to be reached
   and not skipped. `out` prefilled, `expect_untouched` at the end.
5. `test "a corrupt row is refused as a row, before out or the range is read"` — three hand-assembled
   `TensorInfo`s over a real tensor's bytes, each with a 1-element `out` (not whole rows) **and**
   `first_row` 99 (out of range), so the error names the row itself: `dimensions[0] == 63` answers
   `NotBlockAligned` (63 is not a whole number of 32-element blocks); `row_elements_max + 32` answers
   `TooManyElements` (a whole number of blocks past the limit, so alignment cannot be the reason);
   `dimensions[0] == 0` answers `NotWholeRows` (the guard that keeps the two divisions and the
   `%` from dividing by zero). None of these can come from a parsed file, because
   `gguf/file.zig::check_data` prices every tensor it parses — the comment says so.
6. `test "the rows of a tensor are the rows of the bytes handed with it"` — the same `info` with
   `data` windowed to the **last** row alone (`attn.data[136..204]`): that row becomes row 0 and row 1
   is `RowOutOfRange`; and `attn.data[0..67]`, one byte short of the 68-byte row, where row 0 is
   already out of range. This is the test that fails if the bound moves from `tensor.data.len` to
   anything derived from `info` (`dimensions`, `offset`, `byte_count`).
7. `test "a row request is the command, its two names, and its row number"` (`src/main.zig`) — the
   `.dequantize` arm carries the caller's own `path` and `name` bytes (`expectEqualStrings`, so a
   copy or a truncated view fails) and `row == 12`; `row 0` and `maxInt(u64)` are both accepted
   *here* (the latter answers `RowOutOfRange` in the library, never a usage line), and `1_0` parses
   to 10 — measured behavior of `std.fmt.parseInt` on Zig 0.17, pinned so a future std change is
   visible.
8. `test "the row command's count, name, empty names and non-numbers are all usage"`
   (`src/main.zig`) — ten lists: 3 arguments (row missing), 5 arguments, a 2-argument `dequantize`
   list (refused on the `inspect` branch, which pins that the *count* selects the branch), a
   4-argument `inspect` list (refused on this branch, the other half of the same pin), an empty tensor
   name, an empty path, `Dequantize` (case-sensitive name), and the four refusals of the row number:
   `-1`, `0x10`, a leading space, and `18446744073709551616` (past `maxInt(u64)`). `lists.len == 10`
   is asserted so the table cannot silently shrink.

Guard-weakening cases the suite must kill, named here so the implementer writes them rather than
hunting mutants: `>` → `>=` in the first range guard (row 3 refused at 3 is wrong for an empty run —
test 3's `dequantize_rows(attn, 3, &none)` must stay accepted); the first guard moved below the run
guard (test 4's `maxInt(u64)` + 1-element `out`); the whole-rows guard dropped to `out_elements <
row_elements` (tests 4's 63-element and 127-element cases); the stride taken from `out` rather than
`row_bytes` (tests 1–3); one row off in `first_byte` or `left_bytes` (tests 1–3 both sides); a
multiply before the division guard (test 3's `maxInt(u64)`); `tensor.data` replaced by the whole file
or by `info` (test 6); the `@min` in `print_row` replaced by `values_printed` unconditionally —
unreachable from a test, so it is not asserted there, and the `{e}` output is checked by §6 step 9.

## 8. Fitness risks

- **`tests-never-shrink`** (`tests`): 8 new `test` declarations, 202 → 210. Never delete or rename
  an existing one. `test_ok` and `test_steps_ok` must stay 1, so `zig build test` has to be green
  before the fitness run.
- **`assertion-density`** (≥ 2): the tree sits at 2.1964 over 56 functions; the new functions add 2
  asserts over 1 function (`dequantize_rows`) and 1 assert over `print_row`, which pulls the average
  down but not below the gate — measured 2.1795. Do **not** add restated asserts to raise it: the
  `no-vacuous-asserts` gate fails a round on any new one, and `parse_args` already documents why it
  has none.
- **`no-vacuous-asserts`**: the two asserts of §4.1 and the fixture's `comptime` block are measured
  clean on the scratch copy (`vacuous_asserts 0`). Every fixture number in that block is compared
  against a *different* source — `data_start(126, 32) == 128` is the reader's own rule,
  `attn_name.len == 11 == norm_name.len`, `fixture_file_bytes == 128 + fixture_data_bytes` — and
  `write_fixture_data`'s four asserts read bytes back off the buffer it just built
  (`data[137] == 0x42`, `data[norm_offset + 7] == 0x3F`, `data[norm_offset + 1023] == 0x43`,
  `data[attn_bytes] == 0xEE`). Copy them exactly; do not add a `comptime` assert that sums the
  constants it defines.
- **`function-length`** (≤ 70): `dequantize_rows` is 29 lines and `print_row` is 16; the tree's
  `fn_lines_max` stays 48.
- **`line-length`** (≤ 100): no line of either changed file exceeds 99 columns (measured with
  `awk 'length($0)>99'`). `zig fmt` wraps nothing, so keep every comment short by hand.
- **`explicit-int-sizes`** (`usize_count`, warn on increase from 0): the finished files use **no**
  `usize` identifier at all — `u64` for every count and `@intCast` at the slice and `alloc`
  boundaries. Measured `usize_count 0`.
- **`allocation-sites`** (track): 2 → 3, the one `allocator.alloc` in `print_row`, matched by a
  `defer allocator.free`. Acceptable and expected: the task's command needs a row-sized buffer.
- **`bounded-loops`**, **`no-recursion`**, **`handled-errors`**, **`no-history-comments`**,
  **`todo-markers`**: unchanged at 0. No `T-0NN` reference in any comment; no `while (true)`.
- **`real-model-inspect`**: `inspect` keeps its behavior; §11.5 only changes the buffer constant and
  adds a switch arm. Measured `inspect_real_ok 1`.
- **`mutation-score`** (track): the mutation pass runs over the changed `src/` lines. The suite in §7
  is written against the guard-weakening list above, not against the happy path alone.

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fn_lines_max": 48, "line_length_max": 100, "assert_density": 2.1794871794871793, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "vacuous_asserts": 0, "dependencies": 0, "parse_errors": 0, "tests": 210, "usize_count": 0, "allocation_sites": 3, "history_refs": 0, "inspect_real_ok": 1, "todo_count": 0, "loc": 11178}
```

Measured on the scratch copy with both appendices applied (§10 and §11), by
`fitness/run.sh . "$TMPDIR/fit4"`, whose baseline row of the same table is `tests 202`, `loc 10580`,
`assert_density 2.1964285714285716`.

## 9. Out of scope

- Do not touch `src/quant.zig`, `src/quant/float.zig`, `src/quant/iq_tables.zig`, any
  `src/gguf/*.zig`, `src/model/config.zig`, `build.zig`, `build.zig.zon`, `tests/`, `bench/` or
  `fitness/`. In particular: no change to `dequantize`, `row_bytes`, `tensor_info.zig`,
  `model_files.zig` or `file.zig`, and no new export in `src/quant.zig`.
- No multi-tensor, multi-file or streaming work: no `ModelFiles` change, no row-slicing helper in
  `src/gguf/`, no caching, no second entry point (`dequantize_row`, `row_view`, `RowIterator`).
- No new tests under `tests/`, no new golden file, no test that reads the real model, and no CLI
  integration test that spawns the binary: the CLI is covered by the two `parse_args` tests and by
  §6 step 9's command.
- No flags, no `--help`, no tensor-name search or case-insensitive matching, no JSON output, no
  printing of values past the first `values_printed`, no per-format dispatch outside `dequantize`.
- No change to `inspect`'s output, exit status, or the existing usage line's wording (the second line
  is appended after it).
- Do not run a mutation pass. Do not write any file besides the two in §3 and your own
  `round-N/implementer.md`.

## 10. Appendix A — `src/quant/dequantize.zig` (finished additions, verbatim)

