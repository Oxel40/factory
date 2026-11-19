PLAN

## 1. Goal

Clean up the debt the review nits left behind: delete or replace all 9 vacuous asserts, delete the
two pairs of stale function aliases that only exist to dodge the no-recursion check, strip task
IDs and review history out of `src/` comments, and apply the review items nobody acted on: T-018's
items 1-3 in `src/gguf/model_files.zig` (the `close` comment, one `@intCast` in `open`'s shard loop,
deleting the `open`/`close` anchor) and T-010's items 1 and 3 in `src/main.zig` (`main` first in the
code section; the empty-path assert). No product behaviour changes; no test is removed.

## 2. Assumptions

- The task text says "8 vacuous asserts"; the current tree measures **9** (the retro's entry said
  8 and the merged 9th is `src/gguf/tensor_type.zig:59`). All 9 are handled; the acceptance
  criterion is the metric, `vacuous_asserts == 0`.
- T-010's item 3 offers two readings of `assert(path.len > 0);` in `main.zig`: delete it, or keep
  it paired with a comment. **Delete** it: the analyzer's `no-vacuous-asserts` does not flag it,
  but it is a guard restated a few lines above (`parse_args` already refuses an empty path), and
  deleting keeps `assertion-density` above 2.0 with room to spare. Nothing else in `main.zig`
  relies on it.
- Deleting the `_ = &open; _ = &close;` anchor is safe because `main.zig`'s `inspect` calls
  `open`: measured in a scratch copy, planting `const oops: u64 = nope.nope;` as the first line of
  both `open` and `close` still fails **`zig build` and `zig build test`** (2 errors each). No new
  anchor is needed.
- No new tests are added, and no test is renamed or deleted; `tests` stays 123.
- Comments keep their "why"; only task IDs, review-round references, and restatements of the line
  beside them go away. `docs/`, `fitness/`, `factory/` and `BACKLOG.md` keep their task IDs — the
  grep check in the acceptance criteria covers `src/` only.

## 3. Files

| file | change |
|---|---|
| `src/gguf/file.zig` | delete the `parse_header` / `parse_tensor_info` aliases and call the sub-parsers directly; replace the two vacuous asserts in `deinit` with two fireable preconditions; fix the three vacuous asserts in the alignment test and in the duplicate-keys test |
| `src/gguf/header.zig` | replace `assert(header_size_bytes == 4 + 4 + 8 + 8);` with a literal; one doc comment loses its task IDs |
| `src/gguf/tensor_type.zig` | delete `assert(tensor_type_id_max == 42);` (its reader is already the `@backingInt` assert); one doc comment loses its task IDs |
| `src/gguf/tensor_info.zig` | replace the `542_551_296_285_575_047` literal in a comptime assert with the named constant; task-ID sweep in comments |
| `src/gguf/metadata.zig` | task-ID sweep in comments (2 lines) |
| `src/gguf/builder.zig` | task-ID sweep in comments (3 lines + 1 test name) |
| `src/gguf/model_files.zig` | delete the `find_tensor_info` / `find_tensor_data` aliases and the anchor block; one `@intCast` in `open`'s shard loop; fix `close`'s `slot.* = null;` comment |
| `src/main.zig` | move `pub fn main` to the top of the code section, above `Action`; delete `assert(path.len > 0);` |

No other file may change: `src/gguf/cursor.zig` and `src/model/config.zig` are already clean
(verified: no `T-[0-9]{3}` match, no vacuous assert), and `build.zig`, `build.zig.zon`, `tests/`,
`bench/` are untouched.

## 4. Design

### 4.1 The 9 vacuous asserts, one by one

Baseline list (measured this session with `fitness/run.sh` and the analyzer on the worktree —
`vacuous_asserts = 9`):

| location | flagged shape | what the plan does |
|---|---|---|
| `src/gguf/file.zig:229` | restated_assignment | replaced (below) |
| `src/gguf/file.zig:230` | restated_assignment | replaced (below) |
| `src/gguf/file.zig:629` | own_definition | replaced (below) |
| `src/gguf/file.zig:730` | constant_only | moved onto a named constant, compared with a measured literal |
| `src/gguf/file.zig:731` | constant_only | same block, kept |
| `src/gguf/file.zig:732` | constant_only | same block, kept |
| `src/gguf/header.zig:46` | own_definition | compared with the literal `24` |
| `src/gguf/tensor_info.zig:620` | own_definition | literal replaced by the named `exact_factor` |
| `src/gguf/tensor_type.zig:59` | own_definition | deleted (its pair survives) |

**(a) `file.zig` `deinit` — postcondition replaced by precondition.** Two asserts were reading a
value the line above just wrote; both are unfireable and the test already checks the observable
outcome ("deinit frees both arrays and makes every lookup find nothing"). What is actually
checkable, and cannot fire in normal use, is that the lengths came from a header `parse` bounded:

```zig
pub fn deinit(file: *File, allocator: std.mem.Allocator) void {
    // Precondition, read before anything is released: `parse` sized both arrays from the header's
    // own counts, and `header.parse` bounds those. Longer arrays never came from `parse`, and
    // freeing them would free memory this file does not own.
    assert(file.entries.len <= gguf_header.metadata_count_max);
    assert(file.tensors.len <= gguf_header.tensor_count_max);
    allocator.free(file.tensors);
    allocator.free(file.entries);
    file.entries.len = 0; // A length, not the pointer: the lookups below loop zero times.
    file.tensors.len = 0;
}
```

Both fire on a named edit: hand-build a `File` in a test with `entries.len` above
`gguf_header.metadata_count_max` (`tensor_count_max` for the second) and call `deinit`. They read
the lengths *before* the frees, so they never look at released memory. `gguf_header` is already
imported in this file.

**(b) `file.zig:629`, the alignment test's comptime block.** `assert(alignment_max == 4_096);`
restates the constant's own definition (`pub const alignment_max: u32 = 4_096;`). The claim the
comment makes — the loop walks every accepted alignment up to the ceiling — needs no assert,
because the loop's array ends with `alignment_max` itself. Keep the one half that can fire:

```zig
    comptime {
        // The ceiling is a power of two, so every alignment the loop below walks -- up to that
        // ceiling itself -- is one `read_alignment` accepts rather than refuses.
        assert(std.math.isPowerOfTwo(alignment_max));
    }
```

Fires if someone sets `alignment_max` to a non-power-of-two: the loop would then feed `parse` an
alignment it refuses and the test would fail for a reason the assert names first.
`std.math.isPowerOfTwo` is already used at the top of this file's `comptime` block.

**(c) `file.zig:730-732`, the duplicate-keys test.** The three asserts add literals
(`24 + 33 + 33 + 17 + 17 + 33 + 33`, `190`, `64`, `32`) with no name attached. Put the layout sum
in a named constant and compare it with the *measured* end of the infos, which is independent
information (the byte count `builder.zig` produces, pinned by `builder.zig`'s own
`assert(infos_end_field == 273)`-style checks):

```zig
test "duplicate keys: the first entry wins, for lookups and for the alignment" {
    // Two `general.alignment` entries (64 then 32), two "d" entries (1 then 2), and two tensors
    // both named "t". Both 64 and 32 round the infos' end up to the same 192, which is why the
    // alignment itself, and not `data_start`, is what shows which entry won.
    const second_offset: u64 = 192; // the second tensor's data offset, a multiple of 64
    const dup_infos_end: u64 = 24 + 33 + 33 + 17 + 17 + 33 + 33; // header, 4 entries, 2 infos
    comptime {
        assert(dup_infos_end == 190); // the infos end here, so the data section starts past 190
        assert(dup_infos_end % 64 == 62); // 2 bytes of padding for the winner's alignment
        assert(dup_infos_end % 32 == 30); // and 2 for the loser's, so `data_start` proves nothing
    }
```

The declaration order matters: `second_offset` and `dup_infos_end` come before the `comptime`
block, and the `var data: [second_offset + aligned_tensor_bytes]u8` line that follows is unchanged.
An assert of a defined sum against its own defining expression is one of the four flagged shapes;
a defined sum against a measured literal is the fireable form.

**(d) `header.zig:46`:**

```zig
    // 24 bytes, the width of the header in `docs/GGUF.md`: the fields `parse` reads are magic,
    // version and two u64 counts, and the constant adds up their widths.
    assert(header_size_bytes == 24);
```

Fires if `header_size_bytes` is edited without `docs/GGUF.md`'s 24-byte layout.

**(e) `tensor_type.zig:59`:** delete `assert(tensor_type_id_max == 42);` and fix the comment above
it. The limit stays pinned by the assert that survived, which relates it to the table rather than
to its own value:

```zig
    // The table has exactly the 13 types of `docs/GGUF.md`, and its id limit is the table's own
    // widest tag rather than a number copied out of the document: Q2_0 is the last type.
    assert(@typeInfo(TensorType).@"enum".field_names.len == 13);
    assert(@backingInt(TensorType.q2_0) == tensor_type_id_max);
```

`tensor_type_id_max` keeps a reader, so it does not become dead code.

**(f) `tensor_info.zig:620`:** the literal in the comptime assert is the same value as the named
constant declared two lines below it. Declare the constant first, then assert against it:

```zig
    const exact_factor: u64 = 542_551_296_285_575_047; // maxInt(u64) / 34, the row's own price
    comptime {
        assert(34 * exact_factor == std.math.maxInt(u64) - 17); // the row's price, exactly
    }
```

The rest of that test is untouched; delete the old duplicate declaration of `exact_factor`.

### 4.2 Stale aliases

`src/gguf/file.zig`: delete the comment block and both `const` lines

```zig
// Aliases, not wrappers: the no-recursion check flags any identifier matching the enclosing
// function's name followed by `(`. `parse` calling `gguf_header.parse(` reads as recursion.
const parse_header = gguf_header.parse;
const parse_tensor_info = gguf_tensor_info.parse;
```

and use the real names inside `parse`:

```zig
    const header = try gguf_header.parse(&cursor);
    ...
    for (tensors) |*tensor| tensor.* = try gguf_tensor_info.parse(&cursor, alignment);
```

The comment above `read_alignment` inside `parse` names `parse_tensor_info`; rewrite it to name
`gguf_tensor_info.parse` (keep the "divides each offset by this value … refused rather than
defaulted" reasoning, it is the why).

`src/gguf/model_files.zig`: delete

```zig
// Aliases, not wrappers: the no-recursion check resolves a call by the name it is written under,
// so a `find_tensor` that wrote `gguf_file.find_tensor(` reads as a call cycle. `file.zig`
// aliases `parse_header` for exactly this reason.
const find_tensor_info = gguf_file.find_tensor;
const find_tensor_data = gguf_file.tensor_data;
```

and inside `find_tensor`:

```zig
        const info: TensorInfo = gguf_file.find_tensor(shard, name) orelse continue;
        ...
        const data: []const u8 = gguf_file.tensor_data(shard, &info) catch unreachable;
```

Verified in the scratch copy: `recursive_fns` stays **0** after both removals (the analyzer
resolves `find_tensor` in `gguf_file` and `gguf_model.find_tensor` as different functions). Do not
add any wrapper or alias back.

### 4.3 T-018's two remaining items in `model_files.zig`

Item 3, the anchor at the end of the file's `comptime` block — delete the blank line before it and
these four lines; the block keeps its four asserts and its closing brace:

```zig
    // Nothing calls these until T-010's CLI, and Zig analyzes only what it references: take a
    // reference so the compiler reads the bodies of `open`, `close`, and everything they call.
    _ = &open;
    _ = &close;
```

Item 2, `open`'s sibling-shard loop: one `@intCast` instead of the implicit `number - 1`
conversion. Iterate the slot, derive the number:

```zig
/// `count` shards occupy slots `0..count-1`: shard *number* `n`, the 1-based number a name
/// carries, lives in slot `n - 1`. The loop below fills the `count - 1` slots from 1 up.
```

One `@intCast` either way: the reviewer's own shape, `for (1..count) |slot_index|` with
`const number: u16 = @intCast(slot_index + 1);`, is equally correct; the form below is the one this
plan compiled and probed.

```zig
    const count: u16 = try split_count(&files.files[0]);
    // One iteration per sibling shard, slot 1 to slot count-1. `split_count` refused anything
    // over `shard_count_max`, so the range is at most 1..8 and `slot + 1` cannot overflow.
    for (1..count) |slot_from_range| {
        const slot: u16 = @intCast(slot_from_range); // the 0-based slot this shard lands in
        const number: u16 = slot + 1; // the 1-based shard number the name carries
```

Everything after those three lines is unchanged (`var buffer`, `shard_path`, `open_shard(io,
allocator, sibling, &files.files[slot], &files.maps[slot])`). The `for` body still declares
`buffer` inside the loop — that is deliberate, the existing comment says why.

Invariants to keep, stated in the comment: `split_count` returns `count >= 1` (it refuses
`count < 1`) and at most `shard_count_max`, so `1..count` never has start above end. A Zig range
whose start exceeds its end panics with "integer overflow": measured with a standalone probe,
`for (1..count)` panics at `count == 0` and runs zero iterations at `count == 1`.

Equivalence, measured by probe (counts 1..8, the whole legal range): the old form
(`number` from `2..count`, `slot = number - 1`) and the new form produce identical
`(slot, number)` sequences — count 1: none; count 2: `(1, 2)`; count 3: `(1, 2), (2, 3)`; count 8:
slots 1..7 with numbers 2..8. Total iterations are `count - 1` either way, so
`shard_path(..., number, ...)` receives the same arguments and lands in the same slot.

Item 1, the `close` comment:

```zig
        slot.* = null; // the invariant: `maps[shard_count..]` stay null, whatever the count is
```

The old text blamed the line for making a second `close` a no-op, which is wrong: `files.shard_count
= 0;` at the end of `close` is what makes that true (the reviewer dropped `slot.* = null` in a run of
two `close` calls and nothing changed). What the line really maintains is `close`'s doc-comment
invariant that the unregistered slots hold no map — hence the new text, which names `maps` and the
field `shard_count` that the loop `for (files.maps[0..files.shard_count])` reads.

### 4.4 T-010's two remaining items in `main.zig`

- Move the whole `pub fn main(init: std.process.Init) !void { ... }` block (19 lines) so it sits
  directly after the file's `comptime { ... }` block and before the `/// What an argument list
  asks for.` comment that starts `const Action`. Nothing inside it changes except the item below;
  `zig fmt` keeps the indentation.
- T-010 item 3: replace the `.inspect` arm with the one-line form, dropping
  `assert(path.len > 0);`:

```zig
        .inspect => |path| try inspect(init.io, init.gpa, path),
```

### 4.5 Comment sweep (task IDs, review history, restatements)

Every `T-[0-9]{3}` in `src/` must go; `grep -rnE 'T-[0-9]{3}' src` has to print nothing. Rewrite
the reference into the code element that does the work — never delete the reason. The exact
rewrites that were checked in the scratch copy (others may be needed if a line is missed; keep the
same style):

| file | old reference | new text |
|---|---|---|
| `header.zig` doc | "bounds the loops in T-003 (metadata entries) and T-005 (tensor infos)" | "bounds the loops over a file's metadata entries and tensor infos" |
| `tensor_type.zig` doc | "the byte arithmetic in T-005 and the decoders in T-006 both start from this table" | "`tensor_info.byte_count` and every decoder that reads a tensor's bytes start from this table" |
| `tensor_info.zig` doc | "T-007 loops `parse` over the header's `tensor_count`, which" | "`gguf_file.parse` loops `parse` over the header's count," |
| `tensor_info.zig` doc | "adding that padding is T-009's job" | "`data_start` is where that padding is computed" |
| `tensor_info.zig` doc + assert comment | "T-007 reads", "checked by T-007's caller" | "`gguf_file` reads", "`read_alignment` guarantees it, the cursor never does" |
| `tensor_info.zig` tests (3) | "the largest alignment T-007 will accept", "The largest alignment T-007 accepts" | "the largest `gguf_file` accepts" |
| `metadata.zig` doc (2) | "T-007 loops this over", "`(T-007 onward), one at a time`" | "`gguf_file.parse` loops this over", "one at a time, from a cursor over `bytes`" |
| `builder.zig` doc | "reading a real file stays T-007's job" | "the runtime reads files through `file.zig`" (keep ≤ 98 columns) |
| `builder.zig` method doc | "the alignment is T-009's job, not the writer's" | "the alignment is the caller's job, not the writer's" |
| `builder.zig` round-up comment | "T-005's own rounding rule" | "The reader's own rounding rule, so writer and reader cannot disagree on the boundary" |
| `builder.zig` test name | `test "the acceptance file round-trips through the parsers of T-002, T-003 and T-005"` | `test "the acceptance file round-trips through the header, metadata and tensor info parsers"` |

A test rename is allowed (it is not a removal); `tests` stays 123.

Also drop restated-line comments while in there only where the line is unchanged — do not churn
comments that already carry information.

## 5. Template

- Alias-free call style: `src/gguf/file.zig:parse` already calls `gguf_metadata.parse_entry`
  directly (line ~95) — that is the shape the two remaining sub-parser calls should take, and
  `src/gguf/model_files.zig:find_tensor` copies it with `gguf_file.find_tensor`.
- Fireable assert on a fixture's byte layout: `src/gguf/file.zig:809`'s
  `assert(fits_size == 102); // three whole Q8_0 blocks of 34 bytes` and `src/gguf/tensor_info.zig:259`'s
  `assert(written == 50); // 12 + 10 for the name, ...` — a name compared with a *measured* literal.
  §4.1(c) follows that shape.
- Fireable precondition against a named limit from another file:
  `src/gguf/model_files.zig:find_tensor`'s `assert(files.shard_count <= shard_count_max);` — a
  count compared with the limit that bounds it. §4.1(a) follows it.
- One `@intCast` over a `for (a..b)` range (whose loop variable is `usize`):
  `src/main.zig:sort_shards_by_name`'s `while`-over-indexed-u16 style is the fallback if the
  `for (1..count)` form ever needs an explicit index; the plan uses the `for` form because the
  reviewer suggested it and `count >= 1` is guaranteed.

## 6. Steps

1. `cp -r` the repo to `$TMPDIR/scratch` (or work in the worktree) and confirm the baseline:
   `fitness/run.sh . "$TMPDIR/fitness-before"` → `vacuous_asserts 9`, `recursive_fns 0`,
   `assert_density 2.4761904761904763`, `tests 123`, `loc 6014`, `line_length_max 98`.
2. `src/gguf/file.zig`: delete the alias block; rewrite the two calls in `parse` and the comment
   that names `parse_tensor_info`. Check: `grep -n 'parse_header\|parse_tensor_info' src/gguf/file.zig`
   prints nothing; `zig build` succeeds.
3. `src/gguf/file.zig`: apply §4.1(a) in `deinit`, §4.1(b) in the alignment test, §4.1(c) in the
   duplicate-keys test (declaration order as written). Check: `zig build test` passes and the test
   count is unchanged.
4. `src/gguf/header.zig` §4.1(d), `src/gguf/tensor_type.zig` §4.1(e), `src/gguf/tensor_info.zig`
   §4.1(f). Check: `zig build test`.
5. `src/gguf/model_files.zig`: delete the alias block and the two aliased calls' names (step 2's
   shape), delete the anchor block (§4.3), rewrite `open`'s loop and the doc comment above it, fix
   the `close` comment. Check: `grep -n '_ = &\|find_tensor_info\|find_tensor_data' src/gguf/model_files.zig`
   prints nothing; `zig build` and `zig build test` still fail if a bad identifier is planted
   inside `open` and `close` (this is the anchor-removal check; revert the planted lines).
6. `src/main.zig`: move `main` above `Action`, delete the empty-path assert (§4.4). Check: `grep -n
   'pub fn main' src/main.zig` reports a line number *below* the `comptime` block's closing brace
   and above `const Action`; `grep -n 'path.len > 0' src/main.zig` prints nothing.
7. Comment sweep (§4.5) in `file.zig`, `header.zig`, `tensor_type.zig`, `tensor_info.zig`,
   `metadata.zig`, `builder.zig`, `model_files.zig`. Check: `grep -rnE 'T-[0-9]{3}' src` prints
   nothing (exit status 1).
8. `zig fmt src build.zig`, then `awk 'length > 98 {print FILENAME, FNR, length}'` over every file
   in `src/` prints nothing (`zig fmt` does not wrap lines).
9. `zig build`, `zig build test`, `zig build run --prefix "$TMPDIR/zig-out" -- inspect` (usage
   path, exit status 2). Do **not** run `fitness/mutate.sh`; mutation is the evaluator's check.

## 7. Tests

No test is added, renamed (except `builder.zig`'s one name in §4.5), or deleted; `tests` stays 123.
The changed assertions are pinned by existing tests, and this is how each one fails if it is wrong:

- `test "deinit frees both arrays and makes every lookup find nothing"` (`src/gguf/file.zig`) calls
  `deinit` on a parsed `File`: if the new preconditions are inverted or compared with the wrong
  limit (`entries.len <= tensor_count_max` swapped with `tensors.len <= metadata_count_max`), the
  panic lands in this test, which asserts `find_tensor(...) == null` after `deinit`.
- Negative space for those preconditions (what makes them fireable, and what the evaluator should
  plant): a hand-built `File` with `entries.len` (or `tensors.len`) above the limit — the limit is
  `gguf_header.metadata_count_max` for entries, `gguf_header.tensor_count_max` for tensors. No
  parsed file can reach them, so they cannot fire in the suite.
- `test "every power-of-two alignment up to alignment_max parses at its own data start"` (`file.zig`)
  runs the table of §4.1(b): if the comptime block loses the power-of-two assert and someone
  raises `alignment_max` past the buffer, the `parse` calls in that loop return
  `error.InvalidAlignment` and the test fails.
- `test "duplicate keys: the first entry wins, for lookups and for the alignment"` (`file.zig`)
  asserts `file.alignment == 64` (not 32) and both tensors' offsets against `second_offset == 192`;
  the comptime block's `dup_infos_end == 190` is what makes the "both alignments round to 192"
  claim checkable rather than prose.
- `test "byte_count accepts the factor that fills a u64 exactly"` (`tensor_info.zig`) fails to
  compile if §4.1(f)'s constant declaration is moved below its use, and the round of
  `expectEqual(TensorOutOfBounds, …)` in the same test is what the assert's value feeds.
- `open`'s shard loop has **no** unit test and gains none: `open` mmaps real files, and this
  repository's tests never read a file (`src/main.zig`'s test header comment says so; T-018 tested
  `shard_path`, `split_count` and hand-built `ModelFiles` for the same reason). Expect the
  mutation tool to report survivors on the three changed lines — `for (1..count)`,
  `@intCast(slot_from_range)`, `slot + 1` (and on `number - 1` in the old form) — verdict
  *equivalent-by-construction, caller only reachable from the CLI*: the probe in §4.3 is the
  evidence that the two forms agree over the whole legal `count` range, and `zig build run --
  inspect <real path>` printing `shard_count = 2` (`src/main.zig:215`) is the runtime check. Do not
  add a test that opens a real model file.
- `main.zig`'s `main` move is checked by `parse_args` tests (unchanged) and by `zig build run`
  with no arguments exiting with status 2.

## 8. Fitness risks

- **`assertion-density` (gate, ≥ 2.0, fixed).** Deleting asserts lowers it. Measured after-state:
  207 asserts over 84 functions of 5+ lines = 2.4643, so the margin stays ~39 asserts above the
  floor. Do not add restates to pad it — the `no-vacuous-asserts` gate counts them.
- **`no-vacuous-asserts` (gate, `no_increase` off 9).** Every replacement must land in one of the
  two fireable forms: a defined constant compared with a *measured* literal, or a value compared
  with a limit/field from elsewhere in the tree. The four flagged shapes
  (`fitness/analyzer/src/vacuous.zig`) are: constant vs. its own value, constant vs. the sum of the
  constants that define it, restated assignment, runtime twin of a `comptime` assert.
  §4.1(c)'s `dup_infos_end == 190` is the allowed direction; `assert(dup_infos_end == 24 + 33 + …)`
  would be flagged again.
- **`no-recursion` (gate, fixed at 0).** Removing the aliases must not create a name-based cycle:
  `gguf_model.find_tensor` calling `gguf_file.find_tensor` resolves to a different function,
  measured 0. `file.zig:parse` calling `gguf_header.parse` / `gguf_tensor_info.parse` likewise.
- **`tests-never-shrink` (gate).** 123 before and after; the `builder.zig` rename is not a deletion.
- **`line-length` (gate, fixed at 100; the tree sits at 98).** The reflowed comments in `file.zig`,
  `metadata.zig` and `builder.zig` are the risk: `zig fmt` never wraps. Measured 98.
- **`function-length` (gate, fixed at 70).** `open` keeps its length; `deinit` grows by 5 lines
  (still ~11). Measured `fn_lines_max` 40.
- **`build` / `tests` gates.** Deleting the anchor is the one step that could silently un-analyze
  code; step 5's planted-identifier check is what proves it still compiles `open`/`close`.
- **`mutation-score` (advisory).** Expected survivors listed in §7; nothing else on these lines is
  killable by a unit test.

Measured on a scratch copy with this plan fully applied (`fitness/run.sh` on that tree, all gates
pass):

```fitness-prediction
{"loc": 6000, "files": 10, "functions": 101, "tests": 123, "asserts": 207, "assert_density": 2.4642857142857144, "density_functions": 84, "fn_lines_max": 40, "line_length_max": 98, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "vacuous_asserts": 0, "dependencies": 0, "parse_errors": 0, "usize_count": 0, "allocation_sites": 2, "todo_count": 0}
```

## 9. Out of scope

- No new tests, no new test fixtures, no test deleted or split; do not touch `tests/golden/`.
- Do not change any product behaviour: no guard reordered, no error set touched, no constant value
  changed, no public signature changed. `vacuous_asserts` is fixed by *asserts*, not by deleting
  product code.
- Do not touch `docs/`, `fitness/`, `factory/`, `BACKLOG.md`, `build.zig`, `build.zig.zon`,
  `src/gguf/cursor.zig`, or `src/model/config.zig`.
- Do not add wrappers, aliases, `_ = &fn;` anchors, or `// see T-0NN` comments back. Do not rename
  any function or constant except the `builder.zig` test name in §4.5.
- Do not split `main.zig` or `model_files.zig` into new files, and do not "improve" the CLI output,
  the `inspect` report, or the writer.
- Do not run `fitness/mutate.sh` or write any report file beyond your own `round-N/implementer.md`.
