PLAN

# T-010 — `inspect` command

## 1. Goal

Make `app inspect <path-to-first-shard.gguf>` print the model's shape — architecture, shard
count, tensor count over all shards, every `Config` field, and bytes per tensor type in GiB sorted
descending — and make every other argument list print one usage line and exit with status 2.

## 2. Assumptions

- Everything lives in `src/main.zig` (the task names that file); no new module, no `build.zig`
  change — `zig build run -- inspect <path>` already forwards arguments to `app` (verified:
  `build.zig` uses `addPassthruArgs`).
- "The architecture" is printed as `model_config.architecture_name` (`"qwen4exp"`), because
  `from_metadata` returns `error.UnsupportedArchitecture` unless the file's own
  `general.architecture` entry equals that string; the printed name is therefore the file's name.
- The report goes to **stdout**; the usage line goes to **stderr** (convention for usage), and
  exit status 2 is reached with `std.process.exit(2)` after a `flush()` — `zig build run` does not
  translate exit codes (verified).
- A path-shaped argument that is not the first shard (`--help`, shard 2, a directory, a missing
  file) is **not** usage: it is handed to `gguf_model.open`, which answers
  `InvalidShardName` / `IsDir` / `FileNotFound` and the process exits 1 with a Zig error trace.
  Only the argument *shape* decides usage. Tests pin that `--help` is treated as a path.
- Config values are printed with `{d}` (decimal): verified output for the two f32s is
  `layer_norm_rms_epsilon = 0.000001` and `rope_freq_base = 10000000`.
- Tensor bytes come from `gguf.tensor_info.byte_count`, so inter-tensor padding is excluded and
  the total is "bytes of tensor data", not file size.
- Splitting the task is not needed: 184 added lines of code and 293 of tests, one file, and the
  design below is already compiled, tested, and measured end to end.

## 3. Files

- `src/main.zig` — the only file that changes. It replaces the placeholder `main` with argument
  parsing (`parse_args`), the report (`inspect`, `count_tensors`, `collect_type_bytes`,
  `add_tensor_bytes`, `sort_type_bytes`, `print_config`, `print_type_bytes`), the constants those
  share, and 9 tests. **Keep the 9 `test { _ = @import(...) }` anchor blocks at the bottom** —
  `gguf/cursor.zig` and `gguf/builder.zig` are not reachable from the new code, and without their
  anchors `zig build test` silently stops running their tests. Delete only
  `test "the product builds and its test step runs"`.
- Nothing under `src/gguf/`, `src/model/`, `tests/`, `bench/`, `build.zig`, `build.zig.zon`.

## 4. Design

The whole design below was applied to a scratch copy of this tree, compiled, and run against the
real model; the code is the measured version, so copy it rather than re-deriving it. (Zig 0.17
details that cost corrections: `init.arena` is a `*std.heap.ArenaAllocator`, so
`args.toSlice(init.arena.allocator())`; `@typeInfo(T).@"struct"` has `field_names`/`field_types`,
not `.fields`; `for (1..n)` **panics with "integer overflow" when n is 0 or 1**, so the sort loops
are `while` loops over a `u8` index.)

### Constants (file scope, each with units)

| name | value | units |
|---|---|---|
| `command_inspect` | `"inspect"` | — |
| `argument_count_inspect` | `2` | arguments (command + path) |
| `exit_status_usage` | `2` | exit status |
| `gib_bytes` | `1 << 30` | bytes |
| `gib_bytes_f64` | `@floatFromInt(gib_bytes)` | bytes, the divisor of the GiB column |
| `usage_message` | `"usage: app inspect <path-to-first-shard.gguf>\n"` | bytes, newline included |
| `type_slot_count_max` | `13` | slots — one per `TensorType` in `tensor_type.zig`'s table |

`type_slot_count_max` is read by `TypeTotals.slots`, by the guards in `add_tensor_bytes`, and by
the asserts in `sort_type_bytes`/`print_type_bytes`; it is pinned to the type table in the file's
`comptime` block, so it cannot go stale and is not inert.

```zig
comptime {
    // The capacity is the size of the type table, not a guess at it: a type added to
    // `tensor_type.zig` without raising this limit breaks the build here, not in the report.
    assert(type_slot_count_max == @typeInfo(TensorType).@"enum".field_names.len);
    assert(gib_bytes == 1_073_741_824); // 2^30, the divisor of every GiB figure printed below.
    assert(usage_message[usage_message.len - 1] == '\n'); // one line, newline and all
    assert(command_inspect.len > 0); // an empty command would match an empty argument
}
```

### Types

```zig
/// What an argument list asks for. `usage` is an answer rather than an error: the task prescribes
/// an exit status for it, not a failure to report.
const Action = union(enum) {
    inspect: []const u8, // the first shard's path, a view into `arguments`
    usage, // anything else at all
};

/// Bytes of tensor data of one tensor type, as counted over every shard.
const TypeBytes = struct {
    tensor_type: TensorType,
    bytes: u64, // units: bytes, inter-tensor padding excluded (`tensor_info.byte_count`)
};

/// The per-type totals of one model: `slots[0..used]` are the types seen, in the order their
/// shards gave them until `sort_type_bytes` orders them. The slots past `used` are undefined.
const TypeTotals = struct {
    slots: [type_slot_count_max]TypeBytes = undefined,
    used: u8 = 0, // units: slots, never over `type_slot_count_max`
};
```

Invariant of `TypeTotals`: `used <= type_slot_count_max`, and `slots[0..used]` holds **distinct**
`tensor_type` values. The whole model fits without allocation: at most 13 slots × 16 bytes.

### Functions (all file-local; `main` is the only `pub` one)

```zig
fn parse_args(arguments: []const []const u8) Action;
fn add_tensor_bytes(totals: *TypeTotals, info: *const TensorInfo) !void;
fn sort_type_bytes(totals: *TypeTotals) void;
fn collect_type_bytes(totals: *TypeTotals, model: *const ModelFiles) !void;
fn count_tensors(model: *const ModelFiles) u64;
fn print_config(out: *Writer, config: *const Config) !void;
fn print_type_bytes(out: *Writer, totals: *const TypeTotals) !void;
fn inspect(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !void;
```

`Writer` is `std.Io.Writer` (aliased at the top), `ModelFiles` is `gguf_model.ModelFiles`,
`TensorInfo`/`TensorType` come from `gguf/tensor_info.zig` and `gguf/tensor_type.zig`, and
`Config` from `model/config.zig`. `parse_args` takes the command line **without** the program name
(see `main`), and never copies or frees the path: the returned `[]const u8` views the arena.

```zig
/// The command to run for `arguments` — the command line with its program name removed. The
/// count is checked before the command's name, and the name before the path, so a list of the
/// wrong length is never read for its content.
fn parse_args(arguments: []const []const u8) Action {
    if (arguments.len != argument_count_inspect) return .usage; // 0, 1, or 3 arguments
    if (!std.mem.eql(u8, arguments[0], command_inspect)) return .usage; // another command
    if (arguments[1].len == 0) return .usage; // an empty path names no file
    // The path is the caller's bytes, a view `open` reads while it opens shards: nothing here
    // copies or frees it, so there is no length or content claim left to check.
    return .{ .inspect = arguments[1] };
}
```

`parse_args` carries **no asserts on purpose**: every claim it could make is about a
caller-supplied value that already has a documented answer (`.usage`), and asserting there turns a
refusal into a panic. Its three guards are pinned by tests instead (§7).

```zig
/// Add this tensor's bytes to its type's slot, opening a slot for a type not seen yet. A tensor
/// whose row is not a whole number of blocks, or past the element limit, is the error
/// `tensor_info.byte_count` reports — a parsed shard cannot hold one, a hand-assembled info can.
fn add_tensor_bytes(totals: *TypeTotals, info: *const TensorInfo) !void {
    assert(totals.used <= type_slot_count_max); // Precondition: the invariant of this struct.
    const bytes: u64 = try gguf_tensor_info.byte_count(info);

    for (totals.slots[0..totals.used]) |*slot| {
        if (slot.tensor_type != info.tensor_type) continue;
        const before: u64 = slot.bytes;
        slot.bytes += bytes;
        // The type was matched, so the old total is still in the new one: an assignment instead
        // of an add, or bytes counted into a slot of another type, fails here.
        assert(slot.bytes - bytes == before);
        return; // one slot per type, whatever else follows
    }
    assert(totals.used < type_slot_count_max); // Precondition: a new type needs a free slot.
    totals.slots[totals.used] = .{ .tensor_type = info.tensor_type, .bytes = bytes };
    totals.used += 1;
    assert(totals.slots[totals.used - 1].bytes == bytes); // Postcondition: the slot landed.
}
```

```zig
/// Order `slots[0..used]` by descending `bytes`, the order the report prints them in. Insertion
/// sort: at most `type_slot_count_max` slots, so the two loops run at most 13 and 12 times, and
/// it is stable, so two types holding the same number of bytes keep their first-appearance order.
fn sort_type_bytes(totals: *TypeTotals) void {
    assert(totals.used <= type_slot_count_max); // Precondition: the array bound.
    var position: u8 = 1; // units: slots; slot 0 alone is already in order
    while (position < totals.used) : (position += 1) { // bounded by `used`, at most 13 times
        const moved: TypeBytes = totals.slots[position];
        var shift: u8 = position;
        while (shift > 0 and totals.slots[shift - 1].bytes < moved.bytes) : (shift -= 1) {
            totals.slots[shift] = totals.slots[shift - 1]; // at most `position` shifts
        }
        totals.slots[shift] = moved;
    }
    // Postcondition, over the pairs the report reads: neighbours descend. An implementation that
    // compared the other way round, or sorted the wrong range, trips here.
    var pair: u8 = 1; // units: slots
    while (pair < totals.used) : (pair += 1) {
        assert(totals.slots[pair - 1].bytes >= totals.slots[pair].bytes);
    }
    assert(totals.used <= type_slot_count_max); // Paired: sorting moves slots, never adds one.
}
```

```zig
/// The bytes of every tensor of every **registered** shard, summed per type. `open`'s invariant
/// is that `files[0..shard_count]` are the shards and the other slots are `empty_file`, so the
/// loop bound is what keeps an unregistered slot out of the totals.
fn collect_type_bytes(totals: *TypeTotals, model: *const ModelFiles) !void {
    assert(model.shard_count <= gguf_model.shard_count_max); // Invariant `open` maintains.
    for (model.files[0..model.shard_count]) |*shard| {
        for (shard.tensors) |*info| try add_tensor_bytes(totals, info);
    }
    assert(totals.used <= type_slot_count_max); // Paired: the array's own capacity, unfilled
}

/// Tensors over all registered shards. The bound is `header.zig`'s per-shard ceiling times
/// `model_files.zig`'s shard ceiling, two limits this file reads but does not set.
fn count_tensors(model: *const ModelFiles) u64 {
    assert(model.shard_count <= gguf_model.shard_count_max); // Invariant `open` maintains.
    var total: u64 = 0; // units: tensors
    for (model.files[0..model.shard_count]) |*shard| {
        // Paired with the shard bound above, and the reason the total below cannot overflow: the
        // array `parse` built holds at most one shard's worth of infos.
        assert(shard.tensors.len <= gguf_header.tensor_count_max);
        total += @intCast(shard.tensors.len);
    }
    assert(total <= gguf_header.tensor_count_max * gguf_model.shard_count_max); // the bound
    return total;
}
```

```zig
/// Every `Config` field, one per line, as `name = value`. The names come from the struct itself,
/// so a field added to `Config` is printed without editing this function — and the count below
/// says it was printed.
fn print_config(out: *Writer, config: *const Config) !void {
    var printed: u8 = 0; // units: lines
    inline for (@typeInfo(Config).@"struct".field_names) |name| {
        // `{d}` is decimal for `u32` and for `f32`: a field of any other type is a format error
        // at compile time, never a line printed wrong.
        try out.print("{s} = {d}\n", .{ name, @field(config, name) });
        printed += 1;
    }
    assert(printed == 25); // the 25 hyperparameters of `docs/ROADMAP.md`, counted as printed
}

/// The report's tensor-type table: GiB with two decimals, largest first.
fn print_type_bytes(out: *Writer, totals: *const TypeTotals) !void {
    assert(totals.used <= type_slot_count_max); // Precondition: the slots are the array's.
    var previous: u64 = std.math.maxInt(u64); // units: bytes; nothing precedes the first slot
    for (totals.slots[0..totals.used]) |slot| {
        // Paired with `sort_type_bytes`'s postcondition, at the place the reader sees: printing a
        // table that was never sorted, or sorted the other way round, stops here.
        assert(slot.bytes <= previous);
        previous = slot.bytes;
        const gib: f64 = @floatFromInt(slot.bytes);
        try out.print("{s} = {d:.2} GiB\n", .{ @tagName(slot.tensor_type), gib / gib_bytes_f64 });
    }
}
```

```zig
/// `app inspect <path>`: open every shard, read the first shard's config, print the report.
fn inspect(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !void {
    var model: ModelFiles = try gguf_model.open(io, allocator, path);
    defer gguf_model.close(&model, io); // unmaps every shard, whatever the printing does
    assert(model.shard_count >= 1); // Postcondition of `open`: it never hands back no shards.
    // The 26 entries of this model are in the first shard, and `open` puts shard 1 in slot 0.
    const config: Config = try model_config.from_metadata(&model.files[0]);

    var buffer: [4096]u8 = undefined;
    var stdout: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    const out: *Writer = &stdout.interface;

    // The architecture is the one `from_metadata` proved the file declares: it refuses any file
    // whose `general.architecture` entry says otherwise, so this prints the model's own name.
    try out.print("architecture = {s}\n", .{model_config.architecture_name});
    try out.print("shard_count = {d}\n", .{model.shard_count});
    try out.print("tensor_count = {d}\n", .{count_tensors(&model)});
    try print_config(out, &config);

    var totals: TypeTotals = .{};
    try collect_type_bytes(&totals, &model);
    sort_type_bytes(&totals);
    try print_type_bytes(out, &totals);
    try out.flush(); // the whole report is buffered until here
}

pub fn main(init: std.process.Init) !void {
    const argv: []const [:0]const u8 = try init.minimal.args.toSlice(init.arena.allocator());
    // `toSlice` puts the program name first, and an empty command line has no entry at all.
    const no_arguments: [0][]const u8 = .{};
    const arguments: []const []const u8 = if (argv.len == 0) &no_arguments else argv[1..];

    switch (parse_args(arguments)) {
        .usage => {
            var buffer: [128]u8 = undefined;
            assert(usage_message.len <= buffer.len); // One write, never a partial flush.
            var stderr: std.Io.File.Writer = .init(.stderr(), init.io, &buffer);
            try stderr.interface.writeAll(usage_message);
            try stderr.interface.flush(); // flushed before the exit, or the line is lost
            std.process.exit(exit_status_usage);
        },
        .inspect => |path| {
            assert(path.len > 0); // `parse_args` refuses an empty path
            try inspect(init.io, init.gpa, path);
        },
    }
}
```

Ownership: `argv` and its `[:0]u8` elements live in `init.arena` for the process's life, so the
`Action.inspect` view stays valid through `open`. `model`'s arrays come from `init.gpa` and are
freed by `gguf_model.close`; `totals` is a stack frame and nothing outlives `inspect`. No new
allocation site is added in product code (measured `allocation_sites` stays 2).

Test helper (`test_info`) and the tests themselves are in §7.

## 5. Template

- `src/main.zig` (the placeholder being replaced): the buffered-writer shape — `var buffer: [N]u8`,
  `std.Io.File.Writer.init`, `interface.print`/`writeAll`, `interface.flush`, and the
  `assert(message.len <= buffer.len); // One write, never a partial flush.` comment.
- `src/gguf/model_files.zig:open` — the `files[0..shard_count]` iteration and the "the other slots
  are `empty_file`" invariant that `count_tensors` and `collect_type_bytes` copy.
- `src/model/config.zig:from_metadata` — module-doc style, `key_*`-style named constants, and
  `assert` pairs before/after a loop; `architecture_name` is the constant the report prints.
- `src/gguf/tensor_info.zig:byte_count` — the function whose error set
  (`NotBlockAligned`, `TooManyElements`) `add_tensor_bytes` propagates unchanged; do not re-check.
- Nothing to copy for the writer-capture test; the std pattern is
  `std.Io.Writer.fromArrayList` / `std.Io.Writer.toArrayList` (`std/Io/Writer.zig:2483,2497`).

## 6. Steps

1. Replace `src/main.zig`'s module doc with the one above; keep `const std` / `const assert` and
   add the six `@import`s plus the type aliases. Keep the file's existing 9 anchor `test {}` blocks
   at the bottom untouched.
2. Add the seven constants and the `comptime` block; check every line is ≤ 98 columns
   (`awk 'length>98' src/*.zig src/*/*.zig` prints nothing) — `zig fmt` does not wrap.
3. Add `Action` and `parse_args`. Check: `zig build` compiles (the anchor blocks keep the rest of
   the tree's tests alive).
4. Add `TypeBytes`, `TypeTotals`, `add_tensor_bytes`, `sort_type_bytes`. Check with
   `zig build test` after step 6's tests exist.
5. Add `collect_type_bytes`, `count_tensors` (they read `model.files[0..model.shard_count]`, never
   all 8 slots), then `print_config`, `print_type_bytes`, `inspect`, and the new `main`.
6. Add the 9 tests of §7 (and the `test_info` helper). Run `zig build test`; expected
   `114 pass (114 total)` — 106 before, minus the deleted placeholder test, plus 9.
7. `zig fmt src` and run the acceptance command; compare against §8's measured output:
   `zig build run -- inspect /home/erik/Documents/gits/Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
   (takes ~0.3 s; it maps, it does not copy).
8. Exercise the argument paths and record the statuses in the report —
   `"$TMPDIR/zig-out/bin/app"` (install with `zig build --prefix "$TMPDIR/zig-out"`, since `/tmp`
   is read-only in the sandbox):
   `app` → `2`; `app inspect` → `2`; `app inspect a.gguf b.gguf` → `2`;
   `app bogus x.gguf` → `2`; `app inspect <second-shard-path>` → `1`, `error: InvalidShardName`.
9. `fitness/run.sh . "$TMPDIR/fitness"` — every gate must pass.
10. Do **not** run mutants; the evaluator does that.

## 7. Tests

All in `src/main.zig`. Fixtures are hand-built `TensorInfo`s and hand-assembled
`gguf.File`/`ModelFiles` values — no file is read, per `AGENTS.md`. Helper:

```zig
fn test_info(dimensions: [4]u64, count: u8, tensor_type: TensorType) TensorInfo
```
returns `.name = "t"`, `.offset = 0`, `dimensions`, `dimension_count = count`, `tensor_type`; it
asserts `count >= 1` and `count <= dimensions.len` (the two preconditions `tensor_info` requires
of a parsed info). Dimension slots past `count` hold `1`, so no test trips the "spare slots must
be 1" contract.

Byte arithmetic for the fixtures, stated so no expected number is guessed
(`row_bytes(type, n) = ceil(n / block_elements) * block_bytes`, from `tensor_type.zig`):

- `.q4_k` block = 256 elements / 144 bytes: `{256, 2}` → 2 × 144 = **288**; `{256, 1}` → **144**.
- `.q8_0` block = 32 / 34: `{256}` → 8 × 34 = **272**.
- `.iq3_s` block = 256 / 110: `{512, 3}` → 2 × 110 × 3 = **660**.
- `.f16`/`.bf16` block = 1 / 2: `{256}` → **512** each (a deliberate tie).
- `.f32` block = 1 / 4: `{402_653_184}` → **1_610_612_736** = 1.5 GiB; `{536_870_912}` of `.f16`
  → **1_073_741_824** = 1.0 GiB; `{288}` of `.q8_0` → 9 × 34 = **306** bytes → prints `0.00`.
- `.q6_k` `{256}` → **210** (used only for the unregistered shard).

1. **`test "inspect with a path is the inspect command, and its path is the caller's own bytes"`**
   — `{"inspect", "models/IQ3_S/model-00001-of-00002.gguf"}` → `.inspect`;
   `expectEqualStrings` on the path, and `@intFromPtr(arguments[1].ptr) == @intFromPtr(path.ptr)`
   (the path is a view, not a copy — `open` reads it while it opens shards). Also the shortest
   accepted path `{"inspect", "m.gguf"}` and the file literally named `inspect`
   (`{"inspect", "inspect"}`), which must **not** be confused with the command.
2. **`test "no arguments, a bare inspect, and an unknown command are all usage"`** — a table of
   nine lists, each answered `.usage`: `{}`; `{"inspect"}`; `{"inspect","a.gguf","b.gguf"}`;
   `{"inspect","a.gguf","b.gguf","c.gguf"}`; `{"inspector","a.gguf"}` (kills a
   `startsWith`/prefix mutant); `{"INSPECT","a.gguf"}` (kills a case-insensitive compare);
   `{"","a.gguf"}`; `{"open","a.gguf"}`; `{"a.gguf","inspect"}` (the path where the command
   belongs). Together these pin the count guard against both wrong counts (1 and 3) and the name
   guard against the right count with a wrong name.
3. **`test "an empty path is usage; a flag is passed on as the path it is spelled like"`** —
   `{"inspect", ""}` → `.usage` (the boundary: `len == 0`, the only content guard);
   `{"inspect","x"}` → `.inspect` (the byte just inside); `{"inspect","--help"}` → `.inspect`
   with the path `"--help"`, which pins that the CLI does **not** swallow flags — `open` reports
   it as the bad path it is (exit 1). The `.usage`/`.inspect` answers distinguish the guards, and
   an empty path reaching `.inspect` is the mutant that guard's absence.
4. **`test "tensor bytes are summed per type, one slot per type"`** — four infos
   (`q4_k 288`, `q8_0 272`, `iq3_s 660`, `q4_k 144`): asserts `used == 3`, and slot by slot
   `q4_k/432`, `q8_0/272`, `iq3_s/660` in first-appearance order. `used == 3` is what kills an
   implementation that appends a slot per tensor instead of matching the type.
5. **`test "types are ordered by descending bytes, ties keeping their first appearance"`** —
   the 288/272/660 case sorted to `iq3_s, q4_k, q8_0` with their byte counts, and `used == 3`
   unchanged; then the `.f16`/`.bf16` tie (both 512 bytes) sorted with `f16` first, which kills
   `<` → `<=` in the shift comparison; then one-type and zero-type totals, where
   `sort_type_bytes` must not panic (a `for (1..used)` over `used == 0` does panic in Zig 0.17)
   and leaves `used` at 1 and 0.
6. **`test "all 13 tensor types fit one TypeTotals"`** — one info per `TensorType`, each
   `{256}` (256 is a whole number of blocks for block sizes 1, 32, 64 and 256, so all 13 size and
   none is refused): asserts `used == type_slot_count_max` after the adds, that each slot's type
   is the type added at that index, and that `used` is still 13 after sorting. This is the limit
   case of the fixed-size array — the 13th add must succeed, and the capacity claim comes from
   the comptime assert tying `type_slot_count_max` to the enum.
7. **`test "a tensor row that cannot be sized is refused, not summed"`** —
   `{255}` `.q4_k` → `error.NotBlockAligned`, and `used == 0` afterwards (no slot opened, no
   partial bytes); `{maxInt(u64)}` `.f32` → `error.TooManyElements`, `used` still 0. Two
   different error codes for two different corruptions, both from `byte_count`, neither caught.
8. **`test "only the registered shards are counted, in tensors and in bytes"`** — a
   hand-assembled `ModelFiles` with three shards in `files[0..3]` (2 tensors, 1 tensor, 1 tensor
   of `.q6_k`) but `shard_count = 2`: `count_tensors == 3` (so the third shard's tensor is out),
   `collect_type_bytes` gives `used == 3` (no `q6_k` slot at all), and the three slot bytes sum
   to **1220** (288 + 272 + 660). Each hand-built `File` sets `.alignment =
   gguf_file.alignment_default`, `.bytes = &.{}`, `.data_start = 0`, `.entries = &.{}` — empty
   `entries` is what kills a mutant that reads `shard.entries` instead of `shard.tensors`.
   Then a default `ModelFiles{}` (`shard_count == 0`): `count_tensors == 0` and `used == 0`, the
   degenerate bound of the shard loop.
9. **`test "the report prints GiB with two decimals and the sorted order"`** — capture
   `print_type_bytes` into a `std.ArrayList(u8)` via `Writer.fromArrayList` (after
   `ensureTotalCapacity(allocator, 512)`), take the text back with `Writer.toArrayList` (which
   is what hands the buffer's bytes back; reading `out.buffer` after that call is empty), and
   `expectEqualStrings` the whole output:
   `"f32 = 1.50 GiB\nf16 = 1.00 GiB\nq8_0 = 0.00 GiB\n"`. One comparison pins the `{d:.2}`
   format, the `" GiB"` suffix, the `{s}` tag names, the descending order, and the divisor:
   dividing by 1e9 instead of 2^30 prints `1.61`, and one decimal prints `1.5`.

Not unit-tested, by the task's own shape (the plan says so rather than pretending): the exit
status and the stderr line are `main`'s, reached only by running the binary — Step 8 runs them;
the exact 25 config lines and the 13 type lines of the real model are Step 7's comparison.

## 8. Fitness risks

- **`tests-never-shrink` (gate, `no_decrease` from 106)** — the biggest trap. Deleting the
  placeholder test drops the count by 1, and dropping the 9 anchor `test {}` blocks would drop
  the *number of tests that run* (cursor.zig and builder.zig become unreachable) even though the
  declaration count looks fine. With 9 new tests the metric is 114.
- **`assertion-density` (gate ≥ 2, measured baseline 2.5467)** — ten new ≥5-line functions drag
  it to 2.4881. Do not "help" by restating a guard as an assert: `parse_args` deliberately has
  none, because all three of its conditions already answer `.usage` and an assert on
  caller-supplied input turns a documented refusal into a panic (the T-005/T-006/T-007 nit).
  Every assert below is on state this file owns: `totals.used`, a slot's bytes, a shard's array
  length, a printed count. No `comptime`-true-by-construction assert (the T-009 nit on
  `builder.zig:155`).
- **`no-recursion` (gate)** — calls resolve by *name* across files, so no function here may share
  a name with a function it calls: `inspect` calls `open`/`close`/`parse`, and the new names
  (`sort_type_bytes`, `collect_type_bytes`, `count_tensors`, …) must not be shortened to
  `sort`, `collect`, `close`, `parse`. Measured `recursive_fns == 0`.
- **`bounded-loops` (gate)** — the insertion sort's two `while` loops are bounded by `used ≤ 13`
  and `position`; say so in the comments. Do not "simplify" them back to `for (1..used)`: it
  panics at `used == 0` and `used == 1` (integer overflow in the range length).
- **`line-length` (gate ≤ 100, TigerStyle keeps it at 98)** — the longest lines here are the
  `out.print` calls and `const argv: []const [:0]const u8 = try init.minimal.args.toSlice(…)`;
  measured 98. `zig fmt` will not wrap them; check with the `awk` command in Step 2.
- **`function-length` (gate ≤ 70)** — unchanged at 40; `inspect` is 24 lines and does not need
  splitting.
- **`explicit-int-sizes`** — `usize_count` stays 0: the counters are `u8`, byte totals `u64`,
  dimensions `u64`. Note `for (a..b)` gives a `usize` variable, which is another reason the sort
  loops use `u8` counters.
- **`allocation-sites` (track)** — no product allocation; the only allocation is a test's
  512-byte `ArrayList` for the captured output.
- **`build`/`tests`/`format`/`parse-errors`/`todo-markers`** — measured green.

Measured on a scratch copy of this tree with the design above applied
(`fitness/run.sh . "$TMPDIR/fit-scratch"`, all gates pass), over the whole `src/` tree:

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fn_lines_max": 40, "line_length_max": 98, "assert_density": 2.4881, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "dependencies": 0, "parse_errors": 0, "tests": 114, "usize_count": 0, "allocation_sites": 2, "todo_count": 0, "loc": 5644}
```

Runtime tests measured with `zig build test --summary all`: `114 pass (114 total)` (baseline
`106 pass (106 total)`).

Measured real-model output of Step 7, which the implementer and the evaluator should diff against
(`architecture`, `shard_count`, `tensor_count`, 25 config lines, 13 type lines — 41 lines total):

```
architecture = qwen4exp
shard_count = 2
tensor_count = 1224
block_count = 48
context_length = 262144
embedding_length = 2560
head_count = 24
head_count_kv = 2
attention_key_length = 256
attention_value_length = 256
layer_norm_rms_epsilon = 0.000001
rope_dimension_count = 64
rope_freq_base = 10000000
expert_count = 512
expert_used_count = 10
expert_feed_forward_length = 640
expert_shared_feed_forward_length = 640
full_attention_interval = 4
ssm_conv_kernel = 4
ssm_state_size = 128
ssm_group_count = 16
ssm_time_step_rank = 48
ssm_inner_size = 6144
hyper_connection_count = 4
hyper_connection_low_rank = 320
indexer_head_count = 4
indexer_key_length = 128
indexer_top_k = 2048
iq4_nl = 44.00 GiB
iq3_xxs = 10.17 GiB
iq2_s = 10.01 GiB
iq3_s = 6.71 GiB
q2_0 = 1.98 GiB
q6_k = 1.75 GiB
bf16 = 1.42 GiB
iq4_xs = 1.30 GiB
q5_k = 0.32 GiB
q4_k = 0.19 GiB
f32 = 0.01 GiB
q8_0 = 0.00 GiB
f16 = 0.00 GiB
```

Every acceptance number in the task appears: 2 shards, 1224 tensors, `block_count = 48`,
`embedding_length = 2560`, `expert_count = 512`, `expert_used_count = 10`,
`full_attention_interval = 4`. The GiB column sums to ≈ 77.9 GiB, which is the two shards'
83.6 GB minus metadata and padding — a sanity check that the per-type sums are complete.

## 9. Out of scope

- No new files, no new module (`src/app/…`, `src/cli/…`), no changes to `src/gguf/*`,
  `src/model/config.zig`, `build.zig`, `build.zig.zon`, `tests/`, `bench/`, `docs/`, or
  `fitness/`. In particular do not add a getter to `config.zig` or a `to_string` to `tensor_type`.
- No flag parsing (`--help`, `-h`, `--json`), no subcommand table, no second command, no colored
  or aligned output, no `MiB` column, no percentages, no sorting by name.
- No reading tensor *data*, no `find_tensor`, no inference code, no warm-up of the page cache.
- No error-message formatting for `open`/`from_metadata` failures: they propagate and exit 1 with
  a Zig trace, as they do today.
- No unit test that opens a file or the real model; no golden file under `tests/golden/`.
- No mutation runs (the evaluator's job), no asserts added to reach the density number, no
  `catch {}`.
- Do not delete or rename the 9 anchor `test {}` blocks, and do not add a `TODO`/`FIXME` marker.
