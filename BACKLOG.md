# Backlog

The factory picks the **first** task whose status is `todo`. File order is priority: move a
section up to prioritize it.

Humans own the order and text of tasks. The factory changes only the `status:` lines:
`todo` → `in-progress` → `done`, or `blocked` (waiting for your answer in
`factory/questions/<task>.md`).

How to write a good task (the planner works from it):

- One task, one reviewable change: at most a few hundred changed lines. Split anything bigger.
- Say *what* and *why*, and give **acceptance criteria** the evaluator can check.
- Name limits and edge cases you care about. The model is weakest at arithmetic and state over
  time, so spell those out.
- Point to existing code to copy when there is some.

Template:

```markdown
## T-NNN: Short imperative title
status: todo

What and why, in a few sentences.

### Acceptance
- Observable behaviour 1
- Tests cover: ...
```

---

## T-001: GGUF byte cursor
status: done

Milestone M0 (GGUF loading); see `docs/ROADMAP.md` and `docs/GGUF.md`. Every GGUF parser in the
following tasks reads through this cursor, so it must be bounds-checked and simple.

Add `src/gguf/cursor.zig` with `pub const Cursor = struct { bytes: []const u8, position: u64 }`
and these methods, all little-endian:

- `read_u8`, `read_u16`, `read_u32`, `read_u64`, `read_i8`, `read_i16`, `read_i32`, `read_i64`,
  `read_f32`, `read_f64`
- `read_bool`: one byte; 0 is false, 1 is true, anything else is `error.InvalidBool`.
- `read_string`: a `u64` length, then that many bytes, returned as a slice into `bytes` (no
  copy). Longer than `string_length_max = 1 << 20` is `error.StringTooLong`.
- `skip(count: u64)`

When fewer bytes remain than a read needs, it returns `error.Truncated` and **leaves `position`
unchanged**, for every method. Reference this file from the test block in `src/main.zig`.

### Acceptance
- Tests: a sequence of mixed reads at known offsets; `error.Truncated` for every width when one
  byte is missing, with `position` unchanged afterwards; an empty string; a string at exactly
  `string_length_max` and one byte over; `read_bool` with 0, 1 and 2.

## T-002: GGUF header
status: done

Milestone M0. Parse the fixed GGUF header (`docs/GGUF.md`, "Layout") with the cursor from T-001.

Add `src/gguf/header.zig`: `pub const Header = struct { version: u32, tensor_count: u64,
metadata_count: u64 }` and `pub fn parse(cursor: *Cursor) !Header`.

- The magic is the 4 bytes `G G U F` (`u32` 0x46554747): otherwise `error.InvalidMagic`.
- `version` must be 3: otherwise `error.UnsupportedVersion`.
- Limits: `tensor_count_max = 4096` (our model has 1,223), `metadata_count_max = 1024` (it has
  67). Over a limit: `error.TooManyTensors` or `error.TooManyMetadata`.
- Truncated input passes `error.Truncated` through from the cursor.

### Acceptance
- Tests: a valid header built byte by byte in the test; a wrong magic; version 2; each count at
  its limit and one over; input truncated inside each field.

## T-003: GGUF metadata entries
status: done

Milestone M0. Parse one metadata entry: a key and a typed value (`docs/GGUF.md`, "Metadata value
types").

Add `src/gguf/metadata.zig`:

- `pub const ValueType = enum(u32)` with the 13 ids from `docs/GGUF.md` (0 = uint8 ... 12 =
  float64). An unknown id is `error.InvalidValueType`.
- `pub const Value = union(enum)` with one variant per scalar type, `string: []const u8`, and
  `array: Array`, where `Array = struct { element_type: ValueType, count: u64, bytes: []const u8 }`.
  An array is **not decoded**: `bytes` is the raw slice of its elements, so the 248,320-entry
  tokenizer arrays cost nothing to parse.
- `pub const Entry = struct { key: []const u8, value: Value }` and
  `pub fn parse_entry(cursor: *Cursor) !Entry`.
- To find an array's end: fixed-size element types take `count × size` bytes; for string
  elements, walk each one (`u64` length plus bytes). A nested array is `error.NestedArray`.
  More than `array_count_max = 1 << 24` elements is `error.ArrayTooLong`.

### Acceptance
- Tests: one entry of every scalar type; a string; an array of u32 and an array of strings,
  checking `count` and that `bytes` covers exactly the elements; the cursor's position after
  each entry; an unknown type id; a nested array; truncation inside an array of strings.

## T-004: GGUF tensor types
status: done

Milestone M0. The tensor types our model uses, and their exact block sizes.

Add `src/gguf/tensor_type.zig`:

- `pub const TensorType = enum(u32)` with exactly the 13 types in the table in `docs/GGUF.md`
  ("Tensor types in our model"), with those ids. `pub fn from_u32(id: u32) !TensorType` returns
  `error.UnsupportedTensorType` for any other id.
- `pub fn block_elements(t: TensorType) u32` and `pub fn block_bytes(t: TensorType) u32`: the
  values from that table, copied exactly.
- `pub fn row_bytes(t: TensorType, elements: u64) !u64`: `elements` must be a multiple of
  `block_elements` (otherwise `error.NotBlockAligned`).
- Add `comptime` assertions for the layouts the sizes come from, e.g. Q8_0 = 2 + 32,
  Q4_K = 2 + 2 + 12 + 128, Q2_0 = 2 + 64 / 4.

### Acceptance
- Tests: every type's block elements and bytes against the table; `row_bytes` for a 2560-element
  row of Q4_K (1440 bytes) and of Q8_0 (2720 bytes); a non-multiple; unknown ids 2 and 43.

## T-005: GGUF tensor infos
status: done

Milestone M0. Parse one tensor info (`docs/GGUF.md`, "Layout").

Add `src/gguf/tensor_info.zig`:

- `pub const TensorInfo = struct { name: []const u8, dimensions: [4]u64, dimension_count: u8,
  tensor_type: TensorType, offset: u64 }`. Unused dimensions are 1.
- `pub fn parse(cursor: *Cursor, alignment: u32) !TensorInfo`: a dimension count outside 1-4 is
  `error.InvalidDimensionCount`; a zero dimension is `error.ZeroDimension`; an offset that is
  not a multiple of `alignment` is `error.MisalignedTensor`.
- `pub fn element_count(info: *const TensorInfo) u64` and `pub fn byte_count(info: *const
  TensorInfo) !u64`: `row_bytes(type, dimensions[0])` times the product of the other dimensions,
  with overflow checked (`error.Overflow`).
- `pub fn data_start(position: u64, alignment: u32) u64`: `position` rounded up to a multiple of
  `alignment`.

### Acceptance
- Tests: a 2-D Q4_K tensor `[2560, 512]` (byte count 737,280); a 3-D expert tensor
  `[2560, 640, 512]` IQ3_S (`2560 / 256 × 110 × 640 × 512` bytes); each error; `data_start` at,
  just below and just above a multiple of 32.

## T-006: GGUF test builder
status: done

Milestone M0. Later tests need small but complete GGUF files in memory. Add a writer that
builds them, used only by tests.

Add `src/gguf/builder.zig`: `pub const Builder` that writes into a caller-provided buffer
(`[]u8`; no allocation) and returns `error.BufferFull` when it runs out:

- `init(buffer: []u8, tensor_count: u64, metadata_count: u64)` writes the header.
- `add_u32(key, value)`, `add_string(key, value)`, `add_string_array(key, values: []const []const u8)`.
- `add_tensor(name, dimensions: []const u64, tensor_type: TensorType, offset: u64)`.
- `finish(alignment: u32, data: []const u8) ![]const u8` pads to the alignment, appends `data`,
  and returns the written bytes.
- It asserts that exactly `metadata_count` entries and `tensor_count` tensors were added before
  `finish`.

### Acceptance
- Tests round-trip through the parsers of T-002, T-003 and T-005: a file with 3 metadata entries
  (one a string array) and 2 tensors parses back to the same values, and the data section starts
  at a multiple of the alignment. `error.BufferFull` when the buffer is one byte short.

## T-007: GGUF file
status: done

Milestone M0. Parse a whole GGUF file from bytes, and look things up in it.

Add `src/gguf/file.zig`: `pub const File` and
`pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) !File`. It allocates the arrays of
`Entry` and `TensorInfo` once, sized by the header counts, and never again.

- Alignment is `general.alignment` (u32) when present, otherwise 32.
- `pub fn find_metadata(file: *const File, key: []const u8) ?Value` and
  `pub fn find_tensor(file: *const File, name: []const u8) ?TensorInfo`.
- `pub fn tensor_data(file: *const File, info: *const TensorInfo) ![]const u8`: the slice of the
  tensor's bytes. Data beyond the end of `bytes` is `error.TensorOutOfBounds`, checked for every
  tensor in `parse`.
- `deinit(file: *File, allocator)`.

### Acceptance
- Tests, with files from the T-006 builder: lookups of present and missing keys and tensors; a
  custom `general.alignment = 64`; a tensor whose bytes run past the end; `tensor_data` returns
  exactly the bytes the builder wrote.

## T-008: Model shard names and tensor lookup
status: done

Milestone M0. The pure half of opening the real model (`docs/GGUF.md`, "Split files"). Split
from the original T-008, whose planner ran out of time: memory mapping is now T-018. Everything
here is unit-testable without touching a file.

Add `src/gguf/model_files.zig`:

- `pub fn shard_path(buffer: []u8, first: []const u8, index: u16, count: u16) ![]const u8`:
  given the first shard's path, return the path of shard `index` (1-based) by replacing
  `-00001-of-0000N.gguf` with `-0000K-of-0000N.gguf` (5 digits each). A path that doesn't end in
  that pattern while `count > 1` is `error.InvalidShardName`; `count` over
  `shard_count_max = 8` is `error.TooManyShards`; a `buffer` too short is `error.PathTooLong`.
- `pub const ModelFiles` holding up to `shard_count_max` parsed `File`s (T-007) with their bytes,
  and `pub fn find_tensor(files: *const ModelFiles, name: []const u8) ?Tensor`, where
  `Tensor = struct { info: TensorInfo, data: []const u8 }`. It searches every shard in order.
- No file I/O and no memory mapping in this task.

### Acceptance
- Tests for `shard_path`: shard 1 and shard 2 of a two-shard name, the last shard of an 8-shard
  name, a non-split name with `count == 1` returned unchanged, a malformed name, `count` 9, and a
  buffer one byte short.
- Tests for `find_tensor` over a `ModelFiles` of two shards built in memory with the T-006
  builder: a tensor found in each shard, its `data` slice is the right bytes, and a missing name
  is `null`.

## T-018: Memory-map the model shards
status: done

Milestone M0. The I/O half of the original T-008, on top of T-008's `shard_path` and
`ModelFiles`.

In `src/gguf/model_files.zig`, add
`pub fn open(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !ModelFiles`:

- Memory-map `path` read-only (`std.Io.File.MemoryMap`) and parse it with T-007.
- If its metadata has `split.count` (u16) greater than 1, open and map each sibling from
  `shard_path` too.
- `close(files: *ModelFiles, io)` unmaps everything; on an error part-way through `open`, every
  shard mapped so far is unmapped.

### Acceptance
- Opening files is covered by T-010's CLI against the real model, not by unit tests. Plan only
  `open` and `close`: a signature and prose are enough, with no prototype or mutants for code no
  unit test can reach.

## T-009: Model configuration
status: done

Milestone M0. Read the `qwen4exp` hyperparameters from metadata into a validated struct. Every
later layer reads its shapes from here.

Add `src/model/config.zig`: `pub const Config` and
`pub fn from_metadata(file: *const gguf.File) !Config`. `general.architecture` must be
`qwen4exp` (otherwise `error.UnsupportedArchitecture`). Read these keys, each prefixed with
`qwen4exp.`; a missing one is `error.MissingKey`:

`block_count`, `context_length`, `embedding_length`, `attention.head_count`,
`attention.head_count_kv`, `attention.key_length`, `attention.value_length`,
`attention.layer_norm_rms_epsilon` (f32), `rope.dimension_count`, `rope.freq_base` (f32),
`expert_count`, `expert_used_count`, `expert_feed_forward_length`,
`expert_shared_feed_forward_length`, `full_attention_interval`, `ssm.conv_kernel`,
`ssm.state_size`, `ssm.group_count`, `ssm.time_step_rank`, `ssm.inner_size`,
`hyper_connection.count`, `hyper_connection.low_rank`, `attention.indexer.head_count`,
`attention.indexer.key_length`, `attention.indexer.top_k`.

- Integer keys go through one helper, `get_u32`, that accepts any GGUF integer type and returns
  `error.OutOfRange` when the value doesn't fit in a u32. The file's exact types are not fixed.
- Validate relationships with errors, not assertions (it's input): `head_count` is a multiple
  of `head_count_kv`; `expert_used_count <= expert_count`; `block_count` is a multiple of
  `full_attention_interval`.
- `pub fn is_full_attention(config: *const Config, layer: u32) bool`: true for layers 3, 7, 11,
  ... (`(layer + 1) % full_attention_interval == 0`).

### Acceptance
- Tests with a T-006-built file holding the real model's values (`docs/ROADMAP.md`): every
  field; a missing key; a wrong architecture; a value over u32; a broken relationship.
  `is_full_attention` for layers 0-7 and 47.

## T-010: `inspect` command
status: in-progress

Milestone M0, the last task: the first command that touches the real model.

Make `src/main.zig` parse its arguments: `app inspect <path-to-first-shard.gguf>` opens the
model with T-018, reads the config with T-009, and prints:

- the architecture, shard count, and total tensor count over all shards;
- every `Config` field, one per line, as `name = value`;
- bytes per tensor type over all shards, in GiB with 2 decimals, sorted by bytes, descending.

Any other arguments print a one-line usage message and exit with status 2.

### Acceptance
- A test of argument parsing: `inspect` with a path, no arguments, and an unknown command.
- On the real model (`AGENTS.md` has the path), `zig build run -- inspect <path>` prints 2
  shards, 1,224 tensors, `block_count = 48`, `embedding_length = 2560`, `expert_count = 512`,
  `expert_used_count = 10`, `full_attention_interval = 4`. The implementer and the evaluator
  both run it.

## T-011: Follow up the evaluator nits from T-001
status: todo
origin: nits of T-001

The evaluator approved T-001 (GGUF byte cursor) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `cursor.zig:44` — `assert(left <= length)` is implied by the assert on the line above plus
>    unsigned arithmetic; it is the weakest of the set. It reads as the style's "pair the
>    assertion", so keep it, but do not treat this pattern as license for more of the same in
>    T-002+.
> 2. `cursor.zig:39-41` — `available()` asserts `position <= bytes.len`. Today `position` is only
>    ever moved by the cursor itself, so that is a programmer-error assert and is correct. It
>    becomes a panic path the moment T-002/T-003 set `position` from an offset read out of the
>    file. Whatever helper does that must validate first (or the cursor must return
>    `error.Truncated`); carry this forward in the T-002 plan rather than changing it here.
> 3. `cursor.zig:52,148` — slicing with `u64` indices relies on u64 being the target's index
>    width. The implementer flagged it and the target is one x86_64 machine; if a 32-bit build ever
>    matters, this is where it breaks.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-012: Follow up the evaluator nits from T-002
status: todo
origin: nits of T-002

The evaluator approved T-002 (GGUF header) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `src/gguf/header.zig:46` — `assert(header_size_bytes == 4 + 4 + 8 + 8)` restates the
>    constant's own definition verbatim, so it is textually a tautology as written (it caught the
>    off-by-one only because the mutation rewrote one site). `assert(header_size_bytes == 24)`
>    pins the byte count itself.
> 2. `src/gguf/header.zig:110` — `write_header`'s round-trip assert re-reads offset 0 with the
>    same endianness it just wrote, so it checks std's `readInt`/`writeInt` pair rather than the
>    layout. Asserting `target[0] == 'G'`, or the round-trip at all four widths/offsets, would
>    make the helper's own contract explicit. (The layout is still covered: mutant M13 died.)
> 3. `src/gguf/header.zig:90-92` — the three postcondition asserts restate the four checks three
>    lines above; they are deliberate future-refactor guards (plan §8) and cost nothing, but a
>    reader could mistake them for independent coverage.
> 4. `src/gguf/header.zig:238` — the truncation list's length `0` is "before any field", not
>    "inside magic"; the comment labels it as cutting the magic. Cosmetic.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-013: Follow up the evaluator nits from T-003
status: todo
origin: nits of T-003

The evaluator approved T-003 (GGUF metadata entries) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `src/gguf/metadata.zig:65` — `array_header_size_bytes` is declared and documented but
>    referenced nowhere (the parser reads the header through the cursor; the tests hard-code 12).
>    Delete it, or use it in an assert about where `first` sits relative to the array header.
> 2. `src/gguf/metadata.zig:231-233` — three asserts restate the two lines above them: `bytes.len ==
>    cursor.position - first` and `bytes.ptr == cursor.bytes.ptr + first` follow from
>    `bytes = cursor.bytes[first..cursor.position]`, and `count <= array_count_max` restates the
>    guard at :206. None can ever fail. The independent one is :234 (`bytes.len == count * width`);
>    the properties themselves are pinned properly by the tests (`buffer + 28`, the literal element
>    bytes). Replace the two tautologies with something independent — e.g. assert `first` equals the
>    entry head plus the array header, computed from `key.len` — or drop them.
> 3. `src/gguf/metadata.zig:456-469` — the test says nesting is refused "whatever its count says",
>    but both cases hand the cursor a complete 8-byte count, so moving the `NestedArray` check after
>    `read_u64` **survives** my mutation run. Add a case whose buffer stops right after the element
>    type id (21 bytes for key `"k"`): `NestedArray`, not `Truncated`.
> 4. `src/gguf/metadata.zig:586,593` — the comment claims bool array elements are not validated, but
>    the buffer is `@splat(0)`, so an implementation that validated them (`read_bool` per element)
>    also passes (survives). Fill that buffer with `0xff` instead.
> 5. Comment accuracy — `src/gguf/metadata.zig:10` and `:387` say a string array costs "twelve bytes
>    of parsing": true for fixed-size elements (one `skip`), but a string array costs one length read
>    per element (~2 MB of reads for the 248,320-token array; still trivial, just not twelve bytes).
>    And `:268`'s comment says "the low byte of the length is 0" while the assert compares against
>    `@truncate(length)`, which is 1 for `string_length_max + 1`.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-014: Follow up the evaluator nits from T-004
status: todo
origin: nits of T-004

The evaluator approved T-004 (GGUF tensor types) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `tensor_type.zig:161-165` — the plan makes guard order (limit, then divisor, then remainder) a
>    design point, but no test distinguishes it: moving the `TooManyElements` check after the
>    alignment check survives the suite (verified). One line in test 6 would pin it:
>    `row_bytes(.q4_k, row_elements_max + 1)` must be `error.TooManyElements`, not
>    `error.NotBlockAligned`. Cheap insurance for T-005, which will reorder this code.
> 2. `tensor_type.zig:243` — test name says "for every type" but the loop covers 8 of 13 types
>    (plan-specified). Either name it `"... for the types with 1, 32, 64 and 256 element blocks"` or
>    loop all 13; the current title overclaims slightly, and comments are supposed to be true.
> 3. `tensor_type.zig:40,43,47` — `block_elements_max`, `block_bytes_max`, `element_bytes_max` are
>    `pub` but have no reader outside this file; `metadata.zig:60` sets the precedent of making the
>    analogous internal bound (`element_size_bytes_max`) private. Make them `pub` when T-005 wants
>    them.
> 4. `tensor_type.zig:253` — `aligned_max` doesn't say what it counts; `aligned_max_elements` would
>    follow the units-last rule.
> 5. `tensor_type.zig:163-164` — the two `elements_per_block` asserts restate `block_elements`'s own
>    pair. Defensible as pair-across-a-boundary, but they are the least independent asserts here.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-015: Follow up the evaluator nits from T-005
status: todo
origin: nits of T-005

The evaluator approved T-005 (GGUF tensor infos) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `src/gguf/tensor_info.zig:166` — `byte_count`'s factor guard `bytes > maxInt(u64) / factor`
>    survives a `>=` mutation: `maxInt/493_447` = 37,383,435,452,459 > `row`, so the `fits` case cannot
>    tell the two apart. The false-positive band is a byte total within `factor` of `maxInt(u64)`, which
>    no real tensor reaches, so this is not worth a case; note it so a later task does not read the
>    `factor_max` pair as pinning the comparison form.
> 2. `:137` and `:146` — deleting the spare-slot loop, or `element_count`'s
>    `dimension_count <= dimension_count_max` precondition, changes no test outcome. Both are live
>    guards (each fires when its own expectation is flipped), and asserting programmer contracts is
>    what TigerStyle asks for, so keeping them is right; they are simply not exercised by data.
> 3. `:143` — `element_count`'s doc says a hand-built info past the limit "is the caller's bug", but
>    `product` at `:149` is the unchecked four-way multiply: calling it on the `huge` info this file
>    itself hand-builds at `:565` (`{element_count_max, element_count_max, 1, 1}`) panics with an
>    integer overflow rather than tripping an assert. Unchanged from round 1 and harmless today; if
>    T-009 hand-builds infos, give it a real bound then.
> 4. `parse` uses an inferred error set, so its five validation tags
>    (`InvalidDimensionCount`, `ZeroDimension`, `MisalignedTensor`, plus the inherited
>    `TooManyElements`/`UnsupportedTensorType`) are named nowhere in one place, unlike
>    `header.zig:20`/`metadata.zig:25` (though `tensor_type.zig` matches `parse`'s form). The task text
>    specifies `!TensorInfo`, so this is the plan's call, not the implementer's; worth a line in T-007
>    where the caller has to name them.
> 5. Carried from round 1 and outside these paths: `alignment == 0` is an `assert` here on a
>    file-derived value, and T-007 owns refusing it. Put that in T-007's task text so the precondition
>    is not inherited silently.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-016: Follow up the evaluator nits from T-006
status: todo
origin: nits of T-006

The evaluator approved T-006 (GGUF test builder) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> - `factory/runs/T-006/.../round-1/implementer.md`, "Deviations from the plan": the report says
>   the plan called `finish(example_alignment, data)`; plan §7.1 actually writes
>   `builder.finish(alignment, data)`, which is what the code does. Report bookkeeping only.
> - `finish` can be called twice on one builder (a second call would pad and append again rather
>   than fail). Harmless for a test-only writer and unspecified by the task; if T-007 ever builds
>   files for real, consider asserting `finished == false` once a caller appears.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-017: Follow up the evaluator nits from T-007
status: todo
origin: nits of T-007

The evaluator approved T-007 (GGUF file) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `tensor_data`'s `data_start > length` guard (file.zig:209) is pinned by no test: replacing it
>    with `if (false)` passes all 81 (measured). The mutant underflows `length - file.data_start`
>    at :210 and then panics slicing at :216 — the same hand-assembled-`File` panic surface as the
>    round-1 alignment-assert nit (:207, which also divides by zero when `alignment == 0`), and it
>    sits directly under the module doc's promise that this file re-checks "because a `File` can
>    also be assembled by hand". One hand-assembled `File` over a small buffer
>    (`data_start = 4_096`) expecting `error.TensorOutOfBounds` would pin it; whether
>    `:207`'s assert should become `error.MisalignedTensor` is a plan decision, not this round's.
> 2. The §4-mandated tautologies stay (`:142`/`:143` restate the guards at :139-141, `:123`
>    restates `check_data`'s guard, `:159` restates `byte_count`'s postcondition, `:229`/`:230`
>    restate the two assignments above). Density floor (2.5 vs 2.604) blocks deleting them, so the
>    plan has to replace them with independent postconditions — the retro owns that, as round 1
>    said.
> 3. `assert(many_names.len == many_offsets.len)` (file.zig:327) compares two adjacent literals of
>    the same length; it can only fire if a future edit desynchronizes them. Harmless, but it is
>    decoration rather than a check.
> 4. The module doc claims "allocates exactly twice" (file.zig:2); no test pins that (a counting
>    allocator wrapper would). The code visibly has two `alloc`s and two `free`s and both
>    `errdefer` paths are leak-tested, so this is a missing claim, not a defect.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-019: Follow up the evaluator nits from T-009
status: todo
origin: nits of T-009

The evaluator approved T-009 (Model configuration) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> - `src/model/config.zig:383` — `assert(fixture_specs.len == fixture_entry_count)` is the verbatim
>   mirror of the comptime assert at `:333`, so it can never fire: the comptime copy fails the build
>   first. Measured free: deleting it leaves `assert_density` at **2.5385** (still ≥ 2.5) and all 95
>   tests pass. Round-1 feedback said to keep "`fixture_entry_count == fixture_specs.len`", which is
>   the `:333` one; a future task may drop the runtime twin if it needs density room.
> - `src/model/config.zig:150` — `assert(file.entries.len >= 26)` restates the 26 successful lookups
>   a few lines above; a `find_metadata` that ignored the key would still reach it with 26 entries,
>   so it detects nothing the tests do not. Inside a function body, so the 2.5 floor makes deletion
>   awkward; leave it, but do not copy the shape.
> - `src/model/config.zig:165` and `:189` — `assert(name.len == architecture_name.len)` and
>   `assert(widened <= 4_294_967_295)` restate a guard two lines above (`:164`, `:187`). The bound
>   mutant dies to `:188`, not to `:189`. Already noted in round 1; kept for the thin density margin.
> - `src/gguf/builder.zig:155-156` — both `add_int` asserts are comptime-true by construction (the
>   switch maps every `T` to a same-width unsigned type). Carried over from round 1 by instruction;
>   T-010 should not imitate it.
> - The density floor is now the binding constraint (2.5538 vs 2.5): the implementer's note that one
>   more assertion-free 5-line function would breach it is correct, and belongs to the next plan.
> - Plan §7 says 12 tests; the file has 13. The plan file is outside the implementer's paths, so the
>   discrepancy is documentary only.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-020: Follow up the evaluator nits from T-008
status: todo
origin: nits of T-008

The evaluator approved T-008 (Model shard names and tensor lookup) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> - `src/gguf/model_files.zig:630-633`: the reflowed comment strands three words — "…but is **not**"
>   / "registered, so a" / "search that ran past…". Reflow the sentence so no comment line ends on a
>   connector; `zig fmt` will not do it.
> - `src/gguf/model_files.zig:397`: `assert(count > shard_count_max)` inside the loop over
>   `{ shard_count_max + 1, 9, 100, maxInt(u16) }` is a fixture-shape assert that can only fire if
>   `shard_count_max` changes. Legitimate (it names the negative space of the table), but it is the
>   weakest assert in the file; keep or drop as the retro prefers.
> - For the record, strengthening round 1's acceptance of `catch unreachable`: its precondition is
>   enforced upstream at `src/gguf/tensor_info.zig:99` as well as `check_data`, so T-018 can keep the
>   `?Tensor` signature with confidence, or revisit it when it owns construction.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-021: Follow up the evaluator nits from T-018
status: todo
origin: nits of T-018

The evaluator approved T-018 (Memory-map the model shards) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `src/gguf/model_files.zig:333` — `slot.* = null; // so a second 'close' releases nothing
>    twice` overstates: `files.shard_count = 0` at the end is what makes a second `close` a no-op
>    (dropping `slot.* = null` changed nothing across two `close` calls in a run). Keep the line —
>    it maintains the doc's own invariant that `maps[shard_count..]` are null — and say that instead.
> 2. `:300` — `number_from_range` → `number` → `slot` is two `@intCast`s where plan §4 needed one.
>    `for (1..count) |slot_index|` with `const number: u16 = @intCast(slot_index + 1);` keeps the
>    index/count distinction the feedback asked for in one conversion. Cosmetic.
> 3. `:86` — the anchor is redundant the moment T-010's CLI calls `open`; delete it then rather
>    than leaving a reference that looks like dead code.
> 4. `:83` `assert(key_split_count.len > 0)` fires only if the key literal becomes `""`. Consistent
>    with `file.zig:71`, so fine as it stands.
> 5. Coverage boundary, for T-010 to inherit (task-sanctioned, not a REVISE item): no gate covers
>    `.populate = false`, the read-only protection, or the unmap-before-close order — I checked
>    those by hand this session. T-010's CLI must print `shard_count`, each shard's mapped length,
>    and a tensor resolving in the last shard, and be run against the real model, or a future
>    regression in exactly those three facts goes unnoticed.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.
