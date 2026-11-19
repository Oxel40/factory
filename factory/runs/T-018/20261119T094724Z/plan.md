# T-018 plan — memory-map the model shards

## 1. Goal

Give `src/gguf/model_files.zig` the I/O half of opening a model: `open` memory-maps the first
shard read-only, parses it with T-007, and maps every sibling its `split.count` declares;
`close` is its mirror — unmap, then close the handle, then free the two parsed arrays.

## 2. Assumptions

The task names the two entry points and their behaviour; everything it leaves open is decided
here, each with the reason.

1. **`ModelFiles` grows two fields** (`maps`, `allocator`). The task gives `close(files, io)` no
   allocator, so `open` records the one `parse` used; and a shard cannot be unmapped unless the
   `MemoryMap` is stored somewhere. The struct stays fixed-size and allocation-free.
2. **`split.count` is read as the `uint16` variant only**, and nothing else is cross-checked.
   Measured on the real model just now (reading only the metadata region of both shards):
   shard 1 `tensor_count 1223, metadata_count 67`; shard 2 `tensor_count 1, metadata_count 3`;
   both hold `split.no` (type id 2 = uint16), `split.count` (type id 2, value **2**),
   `split.tensors.count` (type id 5 = int32, 1224). So `uint16` matches `docs/GGUF.md` and the
   file on disk. Any other type is `error.InvalidSplitCount` — decoding an int32 into a u16
   would silently truncate a count that then decides which files get opened.
3. **Three new error names at most.** `InvalidSplitCount` is new (a `split.count` of the wrong
   type, or 0); `TooManyShards` (already this file's) covers a declared count over
   `shard_count_max`; `PathTooLong` (already this file's) covers an over-long path. `open`'s
   operating errors are std's own (`File.OpenError`, `File.StatError`, `MemoryMap.CreateError`),
   passed through, not renamed. `split.no` and `split.tensors.count` are **not** read; the task
   does not ask, and T-010 prints the shard count from what `open` actually opened.
4. **`.populate = false`.** `MemoryMap.CreateOptions.populate` defaults to **true**, and on Linux
   it becomes `MAP_POPULATE` (`std/Io/Threaded.zig`, `.POPULATE = populate`). Faulting in
   54.8 GB + 28.8 GB before a byte is parsed is a hang, not a speed-up. This is the one option
   that must be spelled out at the call site.
5. **A directory is refused by `openFile`, not by a `stat.kind` check**: `.{ .allow_directory =
   false }` yields std's own `error.IsDir` at the open, before a mapping or a fallback read is
   attempted. No new error name for it.
6. **No unit test opens a file** (the task's acceptance: T-010's CLI covers it against the real
   model). A unit test would also need a new `gguf_builder` entry for a `uint16` metadata value,
   which the builder does not have today — more reason to leave it to the CLI.
7. `path_bytes_max = 4096` bounds the buffer a sibling name is derived into; it is applied to the
   path `open` is handed as well, so the limit is uniform instead of only-affecting-siblings.

## 3. Files

| File | Change |
|---|---|
| `src/gguf/model_files.zig` | The only file that changes. Add `@import("metadata.zig")`, the `MemoryMap`/`Value` aliases, `OpenError`, `path_bytes_max`, `key_split_count`, `open_shard`, `split_count`, `pub fn open`, `pub fn close`; add two fields to `ModelFiles`; extend the file's header comment (it currently says "No file I/O… that is T-018's job"). |

Nothing else may change: not `build.zig`, not `src/main.zig` (no CLI here — that is T-010), not
`src/gguf/file.zig`, not `builder.zig`.

## 4. Design

New imports/aliases at the top of `model_files.zig` (aliases are how this file already spells
`find_tensor_info = gguf_file.find_tensor`; keep them, the no-recursion check resolves calls by
the name they are written under):

```zig
const gguf_metadata = @import("metadata.zig");
const MemoryMap = std.Io.File.MemoryMap; // one shard's bytes, mapped read-only
const Value = gguf_metadata.Value;
```

`ModelFiles` gains two fields, both defaulted so the existing tests' `var files: ModelFiles =
.{}` keeps compiling:

```zig
pub const ModelFiles = struct {
    files: [shard_count_max]File = @splat(empty_file),
    maps: [shard_count_max]?MemoryMap = @splat(@as(?MemoryMap, null)),
    shard_count: u16 = 0, // how many slots hold a real parsed file
    allocator: ?std.mem.Allocator = null, // what `open` parsed with; `close` then needs none
};
```

Invariant to state in the doc comment: **`maps[0..shard_count]` hold the live maps of
`files[0..shard_count]`, slot for slot**; `maps[shard_count..]` are null, and the `bytes` of
`files[i]` view `maps[i].memory` (nothing is copied). A counted shard with a null map is a
`ModelFiles` assembled by hand — which the `find_tensor` tests in this very file do build — so
`close` skips those rather than panicking on them.

Constants and limits (units last):

| Name | Type | Value | Read by |
|---|---|---|---|
| `path_bytes_max` | `u64` | 4096 | the guard in `open`, and the sibling buffer in its loop |
| `key_split_count` | `[]const u8` | `"split.count"` | `split_count` |
| `shard_count_max` | `u16` | 8 (already there) | `split_count`, both loops, both arrays |

```zig
/// Everything `open` can fail with: this file's request refusals (`Error`, which is
/// `shard_path`'s), `InvalidSplitCount`, whatever `gguf_file.parse` reports for a corrupt shard,
/// and the operating errors of opening, stat-ing and mapping a file.
pub const OpenError = error{InvalidSplitCount} || Error || gguf_file.Error ||
    std.Io.File.OpenError || std.Io.File.StatError || MemoryMap.CreateError;
```

`comptime` block (new constants only; both fire on a wrong literal, not on their own definitions):

```zig
comptime {
    assert(path_bytes_max > shard_suffix_bytes); // it must hold the shortest name `shard_path` takes
    assert(path_bytes_max <= 65_536); // a stack buffer, and longer than any real path
    assert(key_split_count.len > 0); // an empty key would match the wrong entry
}
```

### `fn open_shard(io, allocator, path, slot, map_slot) OpenError!void`

```zig
fn open_shard(
    io: std.Io,
    allocator: std.mem.Allocator,
    path: []const u8,
    slot: *File,
    map_slot: *?MemoryMap,
) OpenError!void
```

Ordered body (the order is the design; the `errdefer`s are the cleanup contract):

1. `var handle: std.Io.File = try std.Io.Dir.cwd().openFile(io, path, .{ .allow_directory = false });`
   — `cwd()` + `openFile` takes absolute *and* relative paths (`openFileAbsolute` asserts
   absoluteness, so it is the wrong call for a CLI argument).
2. `errdefer handle.close(io);` — this frame owns the handle until the map does.
3. `const stat: std.Io.File.Stat = try handle.stat(io);`
4. `var mapped: MemoryMap = try handle.createMemoryMap(io, .{ .len = @intCast(stat.size),
   .protection = .{ .read = true, .write = false }, .populate = false });`
5. `errdefer mapped.destroy(io);` — registered *after* step 2, so on any error it runs first:
   unmap, then close. `MemoryMap.destroy` unmaps (or `rawFree`s the fallback buffer) and leaves
   `mm.*` undefined, but **never closes the handle** — that is why step 2's `errdefer` exists.
6. `slot.* = try gguf_file.parse(allocator, mapped.memory);` — `mapped.memory` is
   `[]align(page_size_min) u8`, which coerces to `[]const u8`; `parse` copies nothing, so the
   parsed `File` now borrows the map. `parse`'s own `errdefer` frees its two arrays if it fails.
7. Asserts (see below), then `map_slot.* = mapped;` as the **last** statement: neither out-param
   is written unless the whole shard parsed, so a caller that fails here has nothing to release
   and `open`'s `shard_count` never counted it.

Assertions (≥2, all fireable — none restates the line above it):

```zig
    assert(slot.bytes.ptr == mapped.memory.ptr); // the shard views this map's first byte
    assert(slot.bytes.len == mapped.memory.len); // and all of it, not a truncated view
```

Both compare **two different objects** (`slot.*` written by `parse`, `mapped` written by `create`);
they fire the moment a refactor hands `parse` a copied or shortened buffer, which is exactly the
use-after-free `close` would then cause.

### `fn split_count(file: *const File) OpenError!u16`

```zig
fn split_count(file: *const File) OpenError!u16 {
    const value: Value = gguf_file.find_metadata(file, key_split_count) orelse return 1;
    if (std.meta.activeTag(value) != .uint16) return error.InvalidSplitCount;
    const count: u16 = value.uint16;
    if (count < 1) return error.InvalidSplitCount; // a model of no shards cannot be opened
    if (count > shard_count_max) return error.TooManyShards; // the ceiling `shard_path` enforces
    return count;
}
```

Guard order is prose-worthy: the key's absence is answered before its type is looked at, the tag
before the value, and the count is refused **before any sibling is opened** — opening eight
shards to discover the name is unreadable is work the answer already knows is wasted. No asserts
here: every candidate would restate a guard two lines above.

### `pub fn open(io: std.Io, allocator: std.mem.Allocator, path: []const u8) OpenError!ModelFiles`

```zig
pub fn open(io: std.Io, allocator: std.mem.Allocator, path: []const u8) OpenError!ModelFiles {
    if (@as(u64, path.len) > path_bytes_max) return error.PathTooLong; // nothing opened yet
    var files: ModelFiles = .{ .allocator = allocator };
    errdefer close(&files, io); // every shard registered so far, and no other

    try open_shard(io, allocator, path, &files.files[0], &files.maps[0]);
    files.shard_count = 1; // from here `close` owns shard 1
    assert(files.maps[0] != null); // a registered shard has its map beside it

    const count: u16 = try split_count(&files.files[0]);
    for (2..(count + 1)) |number| { // `count <= shard_count_max`, so this range cannot wrap
        var buffer: [path_bytes_max]u8 = undefined;
        const sibling: []const u8 = try shard_path(&buffer, path, number, count);
        const slot: u16 = number - 1; // shard numbers are 1-based, array slots are 0-based
        try open_shard(io, allocator, sibling, &files.files[slot], &files.maps[slot]);
        files.shard_count = number; // registered only once that shard parsed whole
    }

    assert(files.shard_count == count); // every declared shard was opened
    assert(files.shard_count >= 1); // and `open` never hands back an empty model
    return files;
}
```

State the arithmetic out loud, because it is where mistakes hide: `count` shards occupy slots
`0 .. count-1`; shard **number** `n` (1-based, the number `shard_path` takes) lives in slot
`n - 1`; the loop runs `count - 1` times (numbers `2 .. count`), so for the real model
(`count == 2`) it runs once, for number 2, slot 1, and `shard_count` ends at 2. `count + 1`
cannot overflow because `count <= shard_count_max == 8` was checked inside `split_count`. The
buffer is declared **inside** the loop: `sibling` is a view into it and is consumed by
`open_shard` before the next iteration reuses it — say that in the comment.

`shard_path` is what refuses a path that is not the first shard's (`model-00002-of-00002.gguf`
→ `error.InvalidShardName`), and a path with no shard field while `count > 1` — both already
tested by T-008. `open` does not repeat that validation for `count == 1`.

### `pub fn close(files: *ModelFiles, io: std.Io) void`

```zig
pub fn close(files: *ModelFiles, io: std.Io) void {
    assert(files.shard_count <= shard_count_max); // the count bounds both fixed arrays
    for (files.maps[0..files.shard_count], 0..) |*slot, index| {
        if (slot.*) |*mapped| {
            assert(files.files[index].bytes.ptr == mapped.memory.ptr); // same slot, both arrays
            assert(files.files[index].bytes.len == mapped.memory.len); // and none of it truncated
            const handle: std.Io.File = mapped.file; // read it before `destroy` blanks the map
            mapped.destroy(io);
            handle.close(io);
        }
        slot.* = null;
    }
    if (files.allocator) |allocator| {
        for (files.files[0..files.shard_count]) |*shard| gguf_file.deinit(shard, allocator);
    }
    files.shard_count = 0; // last: the two loops above had to see every shard
}
```

Order facts the implementer must keep: `mapped.file` is read **before** `destroy` (std sets
`mm.* = undefined`); `destroy` before `close` (the mapping is the thing that holds the file's
pages); the `deinit` loop before `shard_count = 0`; and `shard_count = 0` makes a later
`find_tensor` return null rather than walk unmapped memory — the same trick `gguf_file.deinit`
uses with its two lengths. The `if (slot.*)` and `if (files.allocator)` tolerances exist for a
`ModelFiles` assembled by hand (the `find_tensor` tests build one); comment that, so the branch
is not read as dead code.

## 5. Template

- `src/gguf/file.zig:parse` — allocate/`errdefer`-free pairing, the "guards before the arithmetic"
  comment style, and the three postcondition asserts at the end of the function.
- `src/gguf/file.zig:deinit` — release, then zero the lengths so a later lookup finds nothing.
- `src/gguf/model_files.zig:find_tensor` — the invariant assert at the top
  (`files.shard_count <= shard_count_max`) and the pointer-range asserts that pin *which* buffer
  a returned view came from; `close`'s pairing asserts are the same idea from the other side.
- `src/gguf/model_files.zig:shard_path` — guard-order prose ("refused before the name is read").

## 6. Steps

1. Add the import and the three aliases; add `maps` and `allocator` to `ModelFiles`; extend its
   doc comment to say who owns the bytes now (the map, not the caller). `zig build test` → 106
   pass unchanged.
2. Add `path_bytes_max`, `key_split_count`, `OpenError`, and the `comptime` block. `zig fmt`.
3. Add `open_shard` with its two `errdefer`s in the order of §4 (handle registered first, map
   second, so unmap happens before close) and its two postcondition asserts.
4. Add `split_count`, then `open`, then `close`, each with the §4 asserts.
5. Rewrite the file's header paragraph that says "Nothing here opens a file" and the sentence
   "Each `File` **borrows** its `bytes` (a memory map, as of T-018)" — it now describes what the
   code does rather than what it will do.
6. `zig fmt src`, then `zig build test` (106 pass), then `fitness/run.sh . "$TMPDIR/f"` and
   compare with §8's prediction. Check `awk 'length($0)>98'` finds nothing: `zig fmt` never
   wraps a long line.
7. Sanity-check the real thing by hand (not a test): `zig build test` proves nothing here, so run
   the open path once against the real model with a throwaway `zig run` of the file? No — there
   is no CLI yet (T-010). Instead the evaluator checks the reasoning: `.populate = false`, the
   read-only protection, the unmap-before-close order, and `shard_count` as the only record of
   how many shards are live.
8. Delete the scratch. Do not commit anything outside `src/gguf/model_files.zig`.

## 7. Tests

**No new test declaration is written for `open`, `close`, `open_shard` or `split_count`.** The
task's acceptance says file opening is covered by T-010's CLI against the real model, and a unit
test would have to put GGUF files on disk and grow `gguf_builder` with a `uint16` metadata entry
it does not have. The plan states the negative space in prose instead, so T-010 and the
evaluator can check it against a run:

- an over-long path is `PathTooLong` **before** `openFile` runs;
- a `split.count` of a type other than `uint16`, or of 0, is `InvalidSplitCount`; over 8 is
  `TooManyShards`, with only shard 1 opened and then unmapped by `open`'s `errdefer`;
- a path naming the second shard, or an unsplit name with a `split.count` over 1, is
  `InvalidShardName` from `shard_path` — reached only after shard 1 parsed, and shard 1 is
  unmapped on the way out;
- a directory is `error.IsDir` from `openFile` (`.allow_directory = false`), never a mapping of
  fd 0;
- `close` after `open` leaves `shard_count == 0`, so `find_tensor` answers null rather than
  reading unmapped pages;
- against the real model: 2 shards mapped (54,817,524,224 and 28,800,138,432 bytes),
  `shard_count == 2`, and `find_tensor("per_layer_token_embd.weight")` resolving in slot 1.

What must not break: the 106 existing tests. The `ModelFiles` fixtures in this file are built
with `.{}` and stay valid because both new fields have defaults; `maps` stays all-null and
`find_tensor` never looks at it. `tests-never-shrink` is satisfied at 106.

## 8. Fitness risks

- **line-length (gate, 100):** the two `errdefer` lines and the `createMemoryMap` call are the
  long ones; `zig fmt` does not wrap them. Every line ≤ 98 by hand — the whole tree sits at 98.
- **assertion-density (gate, 2.0):** baseline measured this session on the untouched tree is
  **2.591549295774648** over 71 functions of ≥5 lines (184 asserts). Three new functions of ≥5
  lines with 7 asserts between them keep the average above 2.5. No assert restates a guard two
  lines above; `split_count` deliberately has none rather than padding.
- **no-recursion (gate):** `open`'s `errdefer close(&files, io)` is a bare call, so it is an edge
  `open → close` — fine as long as `close` never calls anything named `open` in this file. Do not
  name the helper `open_shard` and call a bare `open(` from it: `openFile` (one identifier) is
  what saves that. `handle.close(io)` and `mapped.destroy(io)` carry a value qualifier, which the
  analyzer does not resolve.
- **function-length (gate, 70):** `open` ≈ 22 lines, `open_shard` ≈ 20, `close` ≈ 16; the current
  maximum in the tree is 40.
- **explicit-int-sizes (advisory, no_increase; baseline 0):** `CreateOptions.len` is `usize`, so
  write `@intCast(stat.size)` and never name `usize` in code; the only `usize` in the design is
  inside std's own type. Measured 0 with the sketch in place.
- **allocation-sites (advisory, track; baseline 2):** `createMemoryMap` is not one of the
  analyzer's `allocating_methods` names (it matches `create`, not `createMemoryMap`), and the
  allocations that do run are `parse`'s two per shard — at startup, which is what TigerStyle
  wants. Measured unchanged at 2.
- **bounded-loops (gate):** the sibling loop is a `for` over `2..(count + 1)` with `count ≤ 8`.
- **handled-errors (gate):** no `catch {}`; the only `catch`-shaped constructs are `orelse return`
  and `if (slot.*)`.
- **memory, the resource that matters here:** two read-only mappings of 83.6 GB total, mapped
  lazily (`.populate = false`). Opening with the default `populate = true` would fault in every
  page and look like a hang; that is the single most dangerous line in the change.
- **todo-markers (gate):** no TODO/FIXME; the "no unit test yet" note belongs in this plan and in
  T-010's acceptance, not in a comment.

Measured on a scratch copy of this tree with the sketch of §4 applied and compiled
(`fitness/run.sh` there): build/test/fmt pass, 106 tests, `fn_lines_max` 40,
`assert_density` 2.56, `recursive_fns` 0, `usize_count` 0, `allocation_sites` 2, `loc` 5158.
Four lines in that sketch were 99–100 columns and must be shortened (§6 step 6); with them
shortened `line_length_max` returns to the tree's 98.

```fitness-prediction
{"fn_lines_max": 40, "line_length_max": 98, "assert_density": 2.55, "tests": 106, "loc": 5150, "usize_count": 0, "allocation_sites": 2, "recursive_fns": 0}
```

## 9. Out of scope

- No CLI, no argument parsing, no printing: that is T-010. `src/main.zig` is not touched.
- No new test, no golden file, no temp-file fixture, no change to `gguf_builder` (a `uint16`
  entry method would be new product code for a test-only need; add it when a task needs it).
- No reading of `split.no`, `split.tensors.count`, `general.file_type`, or the config; no
  cross-check that the shard a path names matches the count it declares, and no check that a
  sibling's own `split.count` agrees with the first shard's. The task asks for none of it and
  names no error for it.
- No write access, no `MemoryMap.read`/`write`/`setLength`, no madvise, no `mlock`, no
  huge pages, no partial/windowed mapping of the 54.8 GB shard.
- No change to `find_tensor`, `shard_path`, `write_shard_digits`, `Tensor`, `empty_file`, or the
  existing tests' expectations.
- No error-name renaming, and no new error for a path that is a directory (`IsDir` from std is
  enough) or for a file that is too large to map (`FileTooBig`/`OutOfMemory` from std).
