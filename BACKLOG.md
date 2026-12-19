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
status: done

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

## T-022: Kill or explain every surviving mutant in M0
status: done

Milestone M0 is done; before M1 builds on it, make its tests pin what the code does. Until now
mutants were planted by hand, a few per task. `fitness/mutate.sh` now plants them mechanically
(bounds, negations, `and`/`or`, operands, guard deletion and order, limits). Over all of `src/`
on 2026-11-19 (before T-018), 17 of the 183 that compiled survived. Among them:

- `model/config.zig:201`: `value < 0` survives as `value <= 0`: no integer key is tested at 0.
- `gguf/model_files.zig:129`: `digit > '9'` survives as `>= '9'`: no count field contains a 9.
- `gguf/file.zig:140` and `gguf/tensor_info.zig:130`: swapping adjacent guards survives.
- `gguf/file.zig:209`: deleting `tensor_data`'s `data_start > length` guard survives (a
  hand-assembled `File` with `data_start` past the end, expecting `error.TensorOutOfBounds`).
- `gguf/tensor_info.zig:171`: `>` survives as `>=` in `byte_count`'s overflow guard.
- `main.zig:230` (added by T-010): negating `if (argv.len == 0) &no_arguments else argv[1..]`
  survives every test. A test that reaches `main`'s argument handling, or one line on why none can.

Also still open from earlier reviews, which the operators cannot plant:

- `gguf/metadata.zig`: moving the `NestedArray` check after the count read passes every test; a
  buffer that stops right after the element type id must answer `NestedArray`, not `Truncated`.
- `gguf/metadata.zig`: the "bool array elements are not validated" test uses `@splat(0)`, so a
  parser that validates them passes too; fill it with `0xff`.

Some survivors are equivalent (`file.zig:162`: at `offset == capacity` the next guard refuses
the same input) or sit in test-only code; those are explained, not tested.

### Acceptance
- `FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh . "$TMPDIR/mutation"` over all of `src/`
  (no base revision): every survivor is killed by a new test, or the implementer's report lists
  it with one line on why it is equivalent or unreachable from a test.
- The two metadata cases above are tests.
- Only tests and test fixtures change; no product behaviour does.

## T-023: Remove M0's vacuous asserts, stale workarounds and history comments
status: done

Clean-up before M1, so the next tasks copy good patterns:

- **Vacuous asserts:** the `no-vacuous-asserts` gate lists 8 (`file.zig:229,230,593,694-696`,
  `header.zig:46`, `tensor_type.zig:59`). Replace each with an assert that can fire (a byte size
  measured on built bytes, a postcondition the caller relies on), or delete it if
  `assertion-density` stays at or above 2.0.
- **Stale aliases:** `file.zig` aliases `parse_header`/`parse_tensor_info` and `model_files.zig`
  aliases `find_tensor_info`/`find_tensor_data`, each with a comment saying the no-recursion check
  would flag `module.name(` as recursion. It has not since the analyzer resolves `alias.name(`
  through `@import` (verified: `recursive_fns` stays 0 with the direct calls). Call the functions
  by their module names and delete the aliases and their comments.
- **History in comments:** `docs/TIGER_STYLE.md` now says comments describe the code as it is.
  Remove task ids and review history from `src/` comments ("T-018's job", "as of T-018", "counted,
  not derived", what an evaluator found), keeping the *why* where there is one.
- **From T-018's review:** `model_files.zig` `close`: the comment on `slot.* = null` should say
  it keeps `maps[shard_count..]` null (the `shard_count = 0` below is what makes a second `close`
  a no-op); the slot loop needs one `@intCast`, not two; delete the `open` anchor now that the
  `inspect` command (T-010) calls `open`.
- **From T-010's review:** `main.zig`: put `main` first in the code section, above its helpers
  (TigerStyle: important things near the top). `assert(path.len > 0)` in `inspect` restates
  `parse_args`'s empty-path guard a few lines up; keep it only as the pair across the `Action`
  boundary, with a comment saying so, or delete it.

### Acceptance
- `vacuous_asserts` is 0 and `recursive_fns` stays 0. Once it merges, the retro moves
  `no-vacuous-asserts` in `fitness/manifest.json` from `no_increase` to `<=` 0, so the count
  cannot drift back.
- `grep -nE 'T-[0-9]{3}' src -r` finds nothing.
- No test is removed, and no product behaviour changes.

## T-024: Follow up the evaluator nits from T-022
status: done
origin: nits of T-022

The evaluator approved T-022 (Kill or explain every surviving mutant in M0) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `src/gguf/model_files.zig:288` (boundary, guard-delete) and `:65` (limit): the report's reason
>    — "needs real GGUF files on disk" — is wrong for these three. `open`'s length guard runs
>    before any filesystem access, so the distinguishing input is a 4097-byte path plus any
>    `std.Io` and *no file at all*. The honest reason is the plan's ban on `std.Io` in tests; say
>    that, so the file-I/O backlog task knows these three cost one call, not a fixture on disk.
> 2. `src/model/config.zig:844` — T10 pins `head_count == 24` and `expert_used_count == 10` in the
>    plain fixture but not `expert_count == 512` (cf. `:516`); pinning it would show that the
>    *second* replacement is what creates the second broken relation, which today only the byte-map
>    test proves indirectly.
> 3. `src/gguf/metadata.zig:492,500` — the two `position == 0` checks restate the existing
>    "consumes nothing" test at `:454`; the ordering claim this test exists for is the error name.
> 4. `src/model/config.zig:408,425` — the comment "the third key a test may rewrite, in a file of
>    its own" is duplicated verbatim and restates the line it sits on; keep one, delete the other.
> 5. `src/gguf/file.zig:494,497` — `@as(u64, 288)` against `@as(u64, empty.bytes.len)`: the second
>    cast is noise (`@intCast(empty.bytes.len)` reads better, and the literal already does the
>    pinning).

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-025: Follow up the evaluator nits from T-023
status: done
origin: nits of T-023

The evaluator approved T-023 (Remove M0's vacuous asserts, stale workarounds and history comments) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `src/gguf/model_files.zig:113-115` — "the 20 below is the whole length of the shard name that
>    document spells out": 20 is the length of the shard **suffix** (`-00001-of-00002.gguf`), not of a
>    shard name, which `docs/GGUF.md:81` writes as `<prefix>-00001-of-00002.gguf`. Say "the whole
>    `-00001-of-00002.gguf` suffix that document spells out".
> 2. Three comments still point at an external document by the veiled noun "the acceptance":
>    `src/gguf/builder.zig:307` ("this is the file the acceptance names"), `:372` ("The acceptance's
>    requirement"), `src/gguf/tensor_info.zig:690` ("The three cases the acceptance names"). Same
>    class as round 1's "the task names", though here it reads as the fixture's own name ("the
>    acceptance file", `acceptance_*` constants, test names), which the plan forbids renaming. Not
>    worth a round; a retro grep candidate (`the acceptance`) for the next clean-up.
> 3. `src/gguf/tensor_type.zig:55` — "its id limit is the table's own **widest** tag": `q2_0` is the
>    *highest* tag (42), not the widest (all are `u32`). "highest tag" is the word.
> 4. Nothing distinguishes `deinit`'s two limits (see the surviving swap above), and nothing in the
>    suite calls `open`/`close`, so the loop rewrite and `slot.* = null` rest on the real-model CLI
>    run. Accepted: same shape as `find_tensor`'s invariant assert, and the plan forbids file-reading
>    tests. Worth a backlog entry for a CLI-level holistic check if the factory grows one.
> 5. `src/gguf/file.zig:735,752` still spell `192` twice (`var buffer: [192 + data.len]`,
>    `expectEqual(@as(u64, 192), file.data_start)`) while `second_offset` names the same number.
> 6. After §4.1(b), nothing pins `alignment_max == 4_096` except the refused literals in the
>    negative-space test. Conscious (a constant against its own literal is the flagged shape); record
>    it so nobody re-adds one, and note that `assert(std.math.isPowerOfTwo(alignment_max))` is a
>    diagnostic assert — the loop's own parse errors would also catch a bad ceiling.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-026: Comments say what the code does, not where it came from
status: done

The `no-history-comments` fitness function (`history_refs`) counts `src/` comments that narrate
how the code came to be: backlog task ids, mutants, the factory's roles (the planner, the
evaluator, the reviewer), task documents (this task, the acceptance), and quoted declarations.
It measures 11 on main, all of them "the acceptance": test fixtures named after a task's
acceptance criteria ("the acceptance file", "the case the acceptance names"). A reader of
`src/` has never seen that document. T-025 may already have fixed up to three of them; fix
whatever remains.

- Say what the fixture or case *is*: "the example file" (two entries, two tensor infos, padding
  to 32), "the one-byte-short case". Rename the `acceptance_*` constants and the test names the
  same way; this task allows it.
- Change comments and names only. No behaviour, no test removed (`tests` must not drop).
- The fitness table lists every offender under `no-history-comments`.

### Acceptance
- `history_refs` is 0, and `tests` is at least what it was.
- No `src/` comment refers to a backlog task, a task document or a factory role.
- Once it merges, the retro moves `no-history-comments` in `fitness/manifest.json` from
  `no_increase` to `<=` 0, so the count cannot drift back.

## T-027: Golden dequantization data for the 13 weight formats
status: done

Milestone M1 (quant formats; see `docs/ROADMAP.md`) tests every dequantizer bit-exact against
golden data: real blocks of each weight format, and the f32 values ggml dequantizes them to.
This task writes the generator and checks in its output. It adds no dequantizer to `src/`.

The goldens are M1's measuring instrument, so every value must come from ggml, never from
our own code:

- Add `tests/golden/gen/dequant.c` and `tests/golden/gen/run.sh`. `run.sh` compiles
  `dequant.c` with `zig cc` against Strata's ggml sources at
  `/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml` (read them in place; `build.zig`
  never references them) and runs it. Use Strata's ggml, not upstream: `Q2_0` (type 42) is
  Strata's own format.
- Dequantize only through ggml's functions (`ggml_get_type_traits(type)->to_float`, or the
  `dequantize_row_*` functions in `ggml-quants.c`), and cite them in a comment. No dequantization
  arithmetic in `dequant.c` itself.
- Inputs come from the real model, read in place (83.6 GB: read only the blocks you need). For
  each of the 13 formats (F32, F16, BF16, Q8_0, Q2_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS,
  IQ3_XXS, IQ3_S, IQ2_S), take two samples of 4096 elements (or the whole tensor, if smaller):
  one from the start of the first tensor of that type in tensor-info order, and one from the
  middle of the largest tensor of that type. Find the tensors by parsing the GGUF header
  (`docs/GGUF.md`) or with ggml's `gguf.cpp`.
- For F16 and BF16, add a third, synthetic sample with +0, -0, +inf, -inf, a NaN, the smallest
  subnormal and the largest finite value, converted with `ggml_fp16_to_fp32` and
  `ggml_bf16_to_fp32`.
- Output: one file per format, `tests/golden/quant/<format>.bin`, holding samples back to back.
  A sample is `u32 type_id, u32 element_count, u64 byte_count` (little-endian), then
  `byte_count` raw block bytes, then `element_count` f32 values (little-endian).
  `tests/golden/quant/README.md` documents that layout and lists every sample: format, source
  tensor name, element offset, the ggml function used, and Strata's commit
  (`git -C /home/erik/Documents/gits/Strata rev-parse HEAD`).
- Wire the files into `zig build test` (`build.zig` may add an import for them) with a test that
  reads every file and checks its framing against `src/gguf/tensor_type.zig`: the type id
  matches the file's format, `byte_count` equals `element_count / block elements * block
  bytes`, and the samples cover the file exactly. Tests embed the golden files; they never read
  the model.

### Acceptance
- Thirteen `.bin` files and the README exist; all of them together are under 1 MB.
- Running `tests/golden/gen/run.sh` again reproduces them byte for byte
  (`git diff --exit-code tests/golden/quant` after the run).
- `dequant.c` calls ggml for every value it writes; the evaluator checks this by reading it.
- `zig build test` checks the framing of every file; `tests` grows by at least one.
- No file under `src/` changes, except whatever the framing test needs.

## T-028: Follow up the evaluator nits from T-027
status: done
origin: nits of T-027

The evaluator approved T-027 (Golden dequantization data for the 13 weight formats) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `tests/golden/framing_test.zig:110` — `assert(count * header_bytes <= all.len)` cannot fire:
>    every sample the walk counts consumed at least `header_bytes`, so the sum is always ≤
>    `all.len`. Deleting it changed nothing (survivor), unlike its sibling at `:95`. Drop it, or
>    pin something an input can actually violate.
> 2. Model-sample *contents* are unprotected: a flipped block byte or value byte in any of the 26
>    model samples, or a swapped sample pair, passes the whole suite (5 data survivors). The task
>    scoped this test to framing, so this is not blocking — but the goldens are M1's instrument.
>    The cheapest content guard that checks something independent of the writer is the F32 rule:
>    in `f32.bin` the value bytes must equal the block bytes of each sample.
> 3. `tests/golden/gen/dequant.c:142` `assert(ne[dim] >= 1)` and
>    `dequant.c:109` `assert(elements >= 1)` are the generator's only aborts. `gguf.cpp`
>    does accept a zero-element tensor (the block-size guard passes at 0), so a malformed shard
>    would abort rather than take the message-and-nonzero-exit path used everywhere else. Loud
>    either way for a generator run on two known files; convert if it ever sees untrusted input.
> 4. `tests/golden/gen/dequant.c:176-179` `model_ggml_call` returns "ggml gives F32 no to_float …" for
>    *any* type whose `to_float` is NULL; only the `assert(type == GGML_TYPE_F32)` in
>    `emit_model_sample` (`dequant.c:219`) keeps that README text honest. Word it from the type at hand.
> 5. `tests/golden/framing_test.zig:251` — `expectEqual(@as(u64, 538_260), total)` restates the
>    sum of the thirteen `file_bytes` literals the same loop just pinned against `bytes.len`; only
>    the following `total < file_bytes_max` is a real bound. (Dictated by plan §4.3.)

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-029: Follow up the evaluator nits from T-026
status: done
origin: nits of T-026

The evaluator approved T-026 (Comments say what the code does, not where it came from) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> - Nothing to fix in this change. For the retro's flip to `<= 0`: the analyzer's phrase list at
>   `fitness/analyzer/src/main.zig` counts `the acceptance` but not the new `the example file`
>   naming, which is correct — the new phrases describe the fixture; noted only so the flip is not
>   mistaken for over-permissiveness.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-030: Dequantize F32, F16 and BF16, and the golden harness
status: done

Milestone M1 (quant formats; see `docs/ROADMAP.md`): dequantize each of the 13 weight formats to
f32, **bit-exact** against the golden samples in `tests/golden/quant/` (layout in its
`README.md`). This first task sets up the pattern the next seven copy: one file per format under
`src/quant/`, one dispatch, and one golden test.

- Add `src/quant/dequantize.zig` with
  `pub fn dequantize(tensor_type: TensorType, blocks: []const u8, out: []f32) !void`. `blocks`
  must be exactly `row_bytes(tensor_type, out.len)` bytes (`error.SizeMismatch` otherwise). A
  format with no dequantizer yet is `error.UnsupportedTensorType`; the following tasks remove
  that case one format at a time.
- `src/quant/float.zig`: F32 (a copy), F16 and BF16. Reproduce ggml exactly, including NaN
  payloads and subnormals: cite `ggml_fp16_to_fp32` and `ggml_bf16_to_fp32`
  (`ggml/src/ggml-impl.h`) in a comment.
- Golden test: `tests/golden/dequantize_test.zig` walks every sample of a golden file, runs its
  block bytes through `dequantize`, and compares each value **by bit pattern** (`@bitCast` to
  `u32`), so that NaN and -0 count. On a mismatch it reports the sample, the element index, and
  both bit patterns. Today it covers `f32.bin`, `f16.bin` and `bf16.bin`, the synthetic samples
  included. Zig modules cannot import files outside their root's directory, so `build.zig` may
  add a module rooted in `src/` (for example `src/quant.zig`) for the test module to import, as
  it already does for `tensor_type`.
- Reference `src/quant/` from the test block in `src/main.zig`.

### Acceptance
- `zig build test` runs the golden test over all three files, and it passes bit for bit.
- A unit test per error: blocks one byte short, and a format that is not implemented yet.
- The golden test fails if one value byte of `f16.bin` is flipped. The evaluator checks this in
  a scratch copy.

## T-031: Dequantize Q8_0 and Q2_0
status: done

Milestone M1. Two block formats of the form "one f16 scale times a small integer", on the
pattern of T-030.

- `src/quant/q8_0.zig`: port `dequantize_row_q8_0`. `src/quant/q2_0.zig`: port
  `dequantize_row_q2_0` (2 bits per element, `00 = -1, 01 = 0, 10 = +1, 11 = +2`, 64 elements
  per block). Q2_0 is Strata's own format: port it from
  `/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src/ggml-quants.c`, not from
  upstream ggml. The block structs are in `ggml-common.h` next to it.
- **Bit-exact means the same float operations in the same order.** Convert to float where ggml
  does and multiply in ggml's order. Don't use `@mulAdd` and don't reassociate. The goldens were
  verified to follow plain C float semantics, with no fused multiply-add.
- Add both formats to `dequantize` and to the golden test (`q8_0.bin`, `q2_0.bin`).

### Acceptance
- The golden test passes bit for bit on both files.
- Unit tests on hand-built blocks: Q8_0 at q = -128 and 127; Q2_0 with each of the four 2-bit
  codes in each of the four positions of a byte.

## T-032: Dequantize Q4_K and Q5_K
status: done

Milestone M1. The 256-element K-quants with 6-bit scales and mins, on the pattern of T-030.

- `src/quant/k_quants.zig`: port `get_scale_min_k4`, `dequantize_row_q4_K` and
  `dequantize_row_q5_K` (`ggml-quants.c`). The scale unpacking is the error-prone part: 12 bytes
  hold 8 six-bit scales and 8 six-bit mins, and sub-blocks 0-3 and 4-7 are packed differently.
  Unit-test it by itself.
- Keep ggml's operation order exactly: `d1 = d * sc`, `m1 = dmin * m`, then `d1 * q - m1`. No
  `@mulAdd`.
- Add both formats to `dequantize` and to the golden test.

### Acceptance
- The golden test passes bit for bit on `q4_k.bin` and `q5_k.bin`.
- A unit test of the scale unpacking for all 8 sub-blocks, with scales and mins at 0 and 63.

## T-033: Dequantize Q6_K
status: done

Milestone M1. On the pattern of T-032: port `dequantize_row_q6_K` (`ggml-quants.c`) into
`src/quant/k_quants.zig`. Each element has 4 low bits in `ql` and 2 high bits in `qh`, and the
signed 8-bit scales come one per 16 elements. Follow ggml's index arithmetic over the two
128-element halves exactly: this is where a port goes wrong.

### Acceptance
- The golden test passes bit for bit on `q6_k.bin`.
- A unit test on a hand-built block whose element `i` decodes to a value that identifies `i`, so
  any mixed-up index shows which one.

## T-034: Dequantize IQ4_NL and IQ4_XS
status: done

Milestone M1. The two non-linear 4-bit formats share the 16-entry table `kvalues_iq4nl`
(`ggml-common.h`).

- `src/quant/iq4.zig`: the table, `dequantize_row_iq4_nl` (32-element blocks, one f16 scale)
  and `dequantize_row_iq4_xs` (256-element blocks, 6-bit scales split into `scales_l` and
  `scales_h`, with an offset of 32).
- Copy the table exactly and cite its source.
- Add both formats to `dequantize` and to the golden test.

### Acceptance
- The golden test passes bit for bit on `iq4_nl.bin` and `iq4_xs.bin`.
- A unit test of IQ4_XS's scale reconstruction for sub-blocks 0 and 7, at both ends of the
  6-bit range.

## T-035: Dequantize IQ3_XXS, with checked lookup tables
status: done

Milestone M1. The IQ formats decode through large lookup tables from `ggml-common.h`. A typo
in a table entry that no golden sample touches would pass every test, so this task also gives
tables a golden of their own.

- Extend `tests/golden/gen/dequant.c` to write each table the IQ formats use, straight from
  ggml's arrays, to `tests/golden/quant/tables/<name>.bin` (raw little-endian elements):
  `ksigns_iq2xs`, `kmask_iq2xs`, `iq3xxs_grid`, `iq3s_grid` and `iq2s_grid`. `run.sh` must
  still reproduce every file byte for byte. Document the files in the README it writes.
- `src/quant/iq_tables.zig`: the tables the IQ dequantizers need, copied exactly. A test
  compares every Zig table, entry for entry, with its golden file.
- `src/quant/iq3_xxs.zig`: port `dequantize_row_iq3_xxs` (`ggml-quants.c`): `iq3xxs_grid`
  (256 × u32), signs from `ksigns_iq2xs` and `kmask_iq2xs`, and the scale from the top 4 bits of
  `aux32`, as `d * (0.5f + (aux32 >> 28)) * 0.5f`, in that order.
- Add it to `dequantize` and to the golden test.

### Acceptance
- The golden test passes bit for bit on `iq3_xxs.bin`.
- The table test fails if any one entry is changed. The evaluator checks this in a scratch copy.
- `tests/golden/gen/run.sh` reproduces `tests/golden/quant/` byte for byte, tables included.

## T-036: Dequantize IQ3_S
status: done

Milestone M1. On the pattern of T-035: port `dequantize_row_iq3_s` (`ggml-quants.c`) into
`src/quant/iq3_s.zig`, with `iq3s_grid` (512 × u32) added to `src/quant/iq_tables.zig` and to
its table test if T-035 didn't add it. The 9-bit grid index takes its high bit from `qh`, and
the signs come from `signs` directly. Port the two-halves loop exactly as ggml writes it.

### Acceptance
- The golden test passes bit for bit on `iq3_s.bin`.
- The table test covers `iq3s_grid`.

## T-037: Dequantize IQ2_S
status: done

Milestone M1. On the pattern of T-035: port `dequantize_row_iq2_s` (`ggml-quants.c`) into
`src/quant/iq2_s.zig`, with `iq2s_grid` (1024 × u64) added to `src/quant/iq_tables.zig` and to
its table test if T-035 didn't add it. The 10-bit grid index takes its high bits from `qh`, and
each 16-element half has its own 4-bit scale: `db = d * (0.5f + (scale & 0xf)) * 0.25f`.

### Acceptance
- The golden test passes bit for bit on `iq2_s.bin`. With this, all 13 golden files are covered.
- `dequantize` returns `error.UnsupportedTensorType` for no type in `TensorType`. Delete that
  case, and the test of it from T-030, if nothing can reach it any more.

## T-048: Fix the evaluator nits from T-030 to T-036
status: done
origin: nits of T-030, T-031, T-032, T-033, T-034, T-035, T-036

The evaluator approved each of these tasks with non-blocking nits. One task for all of them,
because a cycle per comment fix costs more than the fixes. Do item 1 first: it is the only
nit that changes what a check can measure. Then fix the others that still hold, and drop the
rest with a reason. Line numbers are from when each nit was written, and later tasks moved
them: find each place by its text, not its number.

1. The `quiet` flag (from T-031): give `compare_sample` in `tests/golden/dequantize_test.zig`
   a `quiet: bool`, true for the corrupt-input tests that assert only that *some* value
   disagrees, so a green `zig build test` prints no `sample N element M:` lines.

### Nits from T-030 (Dequantize F32, F16 and BF16, and the golden harness)

> 1. `src/quant/float.zig:172` — false fact: `0x0100` is not bf16's smallest normal and is not 2⁻¹²⁶.
>    bf16's exponent field is bits 14..7, so `0x0100` carries exponent field 2 → `0x0100_0000` →
>    2⁻¹²⁵; the smallest normal bf16 is `0x0080` → `0x0080_0000` → 2⁻¹²⁶. Rewrite the clause, or
>    switch the case to `0x0080` and its literal. Rename the local at `src/quant/float.zig:177`
>    `subnormal`: `0x0100` has a nonzero exponent field, so it is subnormal in neither format (the
>    `0x0001` row of §4.5, `0x0001_0000`, is the subnormal one).
> 2. `tests/golden/dequantize_test.zig:171-173` — the comment claims "a printed mismatch names the
>    format it was made from". It does not: `compare_sample` prints sample index, element index and
>    both patterns only (`sample 0 element 12: expected 3af30000, dequantized 3af20000`). Reword to
>    say that the loop walks each file as the kind its name names, or pass `file.kind` into
>    `compare_sample` and print it.
> 3. `tests/golden/dequantize_test.zig:83` — `byte_count != block_bytes` survives becoming `>`. Add
>    to test 14 a header with `elements = 4096` (`.f16`) and `byte_count = 8_191`, one short of
>    `row_bytes(.f16, 4096) = 8_192`, expecting `error.ByteCountMismatch`; with `>` that input falls
>    through to `error.TruncatedSample` instead.
> 4. `tests/golden/dequantize_test.zig:78,79` — two refusals no input reaches. Add both to test 14:
>    a 16-byte header with `elements = 0`, `byte_count = 0` → `error.EmptySample` (without the guard
>    the walk returns `Walk{ .samples = 0, .elements = 0 }`); and a copied buffer long enough that
>    only the limit refuses — e.g. `samples_f32` in a `[file_bytes_max]u8` with its first header
>    rewritten to 4097 elements and `byte_count = 16_388` — → `error.TooManyElements` (without the
>    guard the same input walks past it and answers `TruncatedSample` or `ValueMismatch`).
> 5. `tests/golden/dequantize_test.zig:126` — `error.SampleCountTooLarge` is never reached. Walk a
>    four-sample buffer, e.g. `const doubled = samples_f16 ++ samples_f16;` (98 368 bytes, static)
>    with `check_file(&doubled, .f16)` → `error.SampleCountTooLarge`; without the guard that input
>    returns a walk of six samples.

### Nits from T-031 (Dequantize Q8_0 and Q2_0)

> - `src/quant/q8_0.zig:37` and `src/quant/q2_0.zig:48` — `const unwritten: f32 = ...` sits at
>   container scope in product code but is read only by the tests below it. Open its doc comment with
>   `Test helper:` (the marker the analyzer's product/test split already knows) or move the
>   declaration into the file's first test, so a reader of the product section sees no constant that
>   product logic never touches.
> - `tests/golden/dequantize_test.zig:105` (`compare_sample`, printing at `:112`) — the two corrupt-input tests print
>   every mismatch they *expect*: a green `zig build test` writes 81 `sample N element M: expected
>   …` lines to stderr, which is what made this round's implementer report a false "Concerns" entry
>   and takes real instrumentation to attribute. Give `compare_sample` a `quiet: bool` (true for the
>   flipped-value and flipped-block tests, which assert only that *some* value disagrees) so only the
>   walk test prints.

### Nits from T-032 (Dequantize Q4_K and Q5_K)

> 1. `src/quant/dequantize.zig:150-151` — the comment "A dispatch above the size check would answer
>    `UnsupportedTensorType` here instead" became false in this very change: `.q4_k` now has an arm, so
>    a dispatch above the size check would call `dequantize_q4_k`, whose assert on `blocks.len` panics
>    on 143 bytes. Say that, or use `.q6_k` (256 elements price 210 bytes, so `blocks[0..143]` is
>    still a wrong count) if the intent is to keep the format refusal as the wrong alternative.
> 2. `src/quant/k_quants.zig:440` — "Adding the 5th bit after the multiply would give 53.5 instead of
>    76.75" omits this fixture's own `m1 = 0.25 * 3 = 0.75`: the element under that mutation is
>    `37.5 + 16 - 0.75 = 52.75`. Write 52.75, or name 53.5 as the product before `m1` is subtracted.
> 3. `src/quant/k_quants.zig:500` — `// group 1 has no qs byte of its own` is false: every group owns
>    32 bytes of `qs` (group 1's are block bytes 80..111); the fixture merely leaves them zero. Write
>    "0.0: element 64 reads qs byte 80, which is zero, and qh[0] bit 2 is clear".
> 4. `src/quant/k_quants.zig:352-353` — rewrap left a doubled word: "Block 1 starts at / at byte 144".
>    Drop one "at".
> 5. `src/quant/k_quants.zig:211-212, 253-254, 289-290, 328-330` — these fixture comments name
>    scale-section offsets ("bytes 0..3", "bytes 4..7", "bytes 8..11") while the code they describe
>    writes block bytes 4..7 and 12..15, and the same words in `scale_min`'s own doc
>    (`:83`) do mean section bytes. Give one of them the second coordinate once ("scale bytes, 4 on in
>    the block"), or set the fixtures through `blocks[2 * half_bytes ..][0..scale_min_bytes]` so
>    comment and code count from the same byte.

### Nits from T-033 (Dequantize Q6_K)

> - `src/quant/k_quants.zig:658-661`: the comment above `seen` restates the test's opening comment
>   almost word for word ("3 times the smallest scale here, 129, is past any int8 scale" appears at
>   :640 and again at :660). Keep one: leave :636-644 as the argument and cut :658-661 down to the
>   sentence that says how the check works ("`seen` is indexed by the product itself, so `distinct`
>   counts the different products").
> - `src/quant/k_quants.zig:279`: the doc comment wraps mid phrase — "…is the block's 16 scales. A
>   code is" / "read as `code - 32`, so both factors…". Rewrap the sentence to a break at a clause
>   boundary (the line has 47 columns of slack); `zig fmt` will not do it.

### Nits from T-034 (Dequantize IQ4_NL and IQ4_XS)

> - `src/quant/iq4.zig:293-294` — the test 5 comment says "Without the offset of 32 every value below
>   is zero, because code 0 times anything is zero". False for two of the five asserted elements:
>   sub-block 7 holds code 63, so with the bias dropped its pair would be `63·-127 = -8001` and
>   `63·113 = 7119`, not zero — only elements 0, 16 and 32 (sub-blocks 0 and 1, code 0) go to zero.
>   Rewrite as: "Without the offset of 32 the three values that come from code 0 are zero; sub-block
>   7's two become 63 times the table entry instead." (The bias mutant is killed either way —
>   elements 0/16/32 mismatch first — so this is about what the comment teaches, not about coverage.)

### Nits from T-035 (Dequantize IQ3_XXS, with checked lookup tables)

> - `src/quant/iq_tables.zig:439-442` — `test { _ = &first_difference; _ = &iq2s_grid; }` is a dead
>   declaration: the file is already reachable from product code (`iq3_xxs.zig:31` imports it, and
>   the tables are read at `iq3_xxs.zig:71,84,85`), so the anchor pins nothing, and it counts as one
>   of the 185 `tests` (`tests-never-shrink`'s new floor) while asserting nothing. Verified in
>   scratch: deleting those four lines leaves `zig build test` exit 0, and moving the two
>   `_ = &…;` lines into the existing `comptime` block at `:417` also leaves it exit 0. Do the move
>   (the lesson's rule is that an anchor is not a test), or delete them; leave
>   `src/main.zig:546` alone, that import is AGENTS.md's house rule for a new file.

### Nits from T-036 (Dequantize IQ3_S)

> - `tests/golden/dequantize_test.zig:67` and `:70`: the per-file comments say "as the other four
>   quantized files" and "as the other five quantized files". Both are false — the `golden` table walks
>   9 quantized files, so from either comment's own file there are eight others — and they now sit two
>   lines from the correct "other eight" wording this change wrote at `:74` and `:77`. Make both read
>   "eight" (or state the count once above the `comptime` block instead of repeating it per file), so
>   the next format added has one place to update rather than four drifting numbers.

### Acceptance
- A passing `zig build test` prints no expected-mismatch lines.
- Every other nit above is fixed, or dropped with a reason in the report.

## T-038: Dequantize rows of a model tensor
status: done

Milestone M1, the last task: the API that M2's reference ops read weights through.

In `src/quant/dequantize.zig`, add
`pub fn dequantize_rows(tensor: gguf.Tensor, first_row: u64, out: []f32) !void`, where
`gguf.Tensor` is the `Tensor` from `model_files.zig`. A row is `dimensions[0]` elements, and
`out.len` must be a whole number of rows (`error.NotWholeRows`). Rows past the tensor's last row
are `error.RowOutOfRange`. Compute every offset with overflow checking: the largest tensor has
over 2^32 elements.

Then add an `app dequantize <path-to-first-shard.gguf> <tensor> <row>` command that prints the
first 8 values of that row (`{e}` formatting).

### Acceptance
- Tests on tensors built with the T-006 builder: the first row, the last row, several rows at
  once, one row past the end, and an `out` that isn't a whole number of rows. Use at least two
  formats.
- On the real model, the implementer and the evaluator both run
  `zig build run -- dequantize <path> blk.0.attn_gate.weight 0`. The values must equal the first
  8 values of the first sample in `tests/golden/quant/q4_k.bin`, which comes from that same row.

## T-052: Each area registers its own tests
status: done

Today every new file adds a line to the test block of `src/main.zig`, so 10 of the last 20
tasks changed `main.zig`, and it changed together with `src/quant/dequantize.zig` in 7 of them
(`factory/hotspots.sh report`). A new file should change only its own area.

- Each area gets a root file next to its directory that references every file in the area from
  one `test { ... }` block: `src/gguf.zig` for `src/gguf/`, `src/quant.zig` (which exists: add
  the block, keep its re-exports) for `src/quant/`, and `src/model.zig` for `src/model/`.
- The test block of `src/main.zig` references only those area roots.
- Nothing else changes: no product behaviour, no file moves.

### Acceptance
- `zig build test` runs exactly the tests it ran before: the `tests` metric is unchanged, and
  the report shows the test count of `zig build test --summary all` before and after.
- `grep -c '_ = @import' src/main.zig` equals the number of areas.
- The evaluator adds a file with one failing test to `src/quant/` in a scratch copy, references
  it only from `src/quant.zig`, and shows `zig build test` failing on it.

## T-039: Test opening a two-shard model from a temporary directory
status: done

`model_files.open` and `close` (`src/gguf/model_files.zig`) are covered only by the `inspect`
run on the real model, so 9 to 11 mutation survivors sit in `open` and `open_shard`: the mmap
options, the path ceiling, the loop that opens the sibling shards, and the unmapping on errors.
Unit tests may now use `std.Io` with a temporary directory (`std.testing.tmpDir`). They still
never read the real model.

- Build a two-shard model with the T-006 builder (`split.count = 2`, shard names from
  `shard_path`), write both shards into a temporary directory, then `open` the first one.
- Tests: a tensor found in each shard with its exact bytes; `close` twice is safe; a path over
  the length limit fails before any file is touched; a missing second shard is an error, the
  first shard is unmapped again, and the testing allocator reports no leak.

### Acceptance
- `fitness/mutate.sh` over `src/gguf/model_files.zig` leaves no survivor in `open`,
  `open_shard` or `close`. The implementer's report lists any that remain with one line on why
  no test can tell them apart.
- Only tests change; no product behaviour does.

## T-040: Give `main` a testable front
status: done

`src/main.zig:70`, `if (argv.len == 0) &no_arguments else argv[1..]`, survives every
mutation: no test can reach `main`'s argument handling. Move everything after the argument
vector into `pub fn run(io: std.Io, gpa: std.mem.Allocator, argv: []const []const u8) !u8`
returning the exit status, so that `main` only gathers its inputs and calls `run`.

Put `run` and the commands in `src/cli/`: `src/cli/run.zig` for `run` and the argument
parsing, and one file per command (`src/cli/inspect.zig`, `src/cli/dequantize.zig`), each with
its own tests. `src/main.zig` keeps only `main` and its test block. `main.zig` is the top hotspot
of the product (`factory/hotspots.sh report`): 10 of the last 20 tasks changed it, because it
holds the CLI and the test registry, and every new command would make that worse.

### Acceptance
- Tests call `run` with no arguments at all (an empty `argv`), with only the program name, and
  with an unknown command. Each returns exit status 2 and does not crash.
- `zig build run -- inspect <path>` on the real model still prints exactly
  `fitness/holistic/inspect.expected` (the `real-model-inspect` gate checks this).
- The `main.zig:70` mutant is killed.

## T-053: Fail every allocation of the GGUF file parser
status: done

TigerStyle: handle every error, out of memory included. `src/gguf/file.zig` is the only product
file that allocates (`parse` allocates the metadata and tensor-info arrays), and no test fails
those allocations, so the `allocation-failure-tests` fitness function counts it (1 file).

- Add a test that runs `parse` on a small two-tensor file from the T-006 builder under
  `std.testing.checkAllAllocationFailures`: every allocation fails once, and each run must return
  `error.OutOfMemory` without leaking (the testing allocator checks).
- If a failure leaks or leaves a half-built `File`, fix `parse` so that it frees what it
  allocated before the failure (`errdefer`).

### Acceptance
- `alloc_untested_files` is 0.
- The evaluator deletes one `errdefer` in `parse` in a scratch copy and shows the new test failing
  with a leak.

## T-054: Fuzz the GGUF parser
status: done

The GGUF parser reads an 83.6 GB file that nobody checked by hand, and its tests only feed it
inputs someone thought of. Fuzzing feeds it inputs nobody thought of. The `fuzz` fitness function
runs a `zig build fuzz` step whenever the product has one, with a fixed number of inputs per fuzz
test (`--fuzz=50K`), and fails on any crash.

- Add a `fuzz` step to `build.zig` whose test artifact is built with `.use_llvm = true`: Zig's
  own x86 backend emits no fuzzing coverage, and the fuzzer then fails with "pcs_len was zero".
  Its root is `src/gguf.zig` (T-052), so the step runs only the parser's tests.
- Fuzz tests (`std.testing.fuzz`, inputs from `std.testing.Smith`) for: the cursor's reads,
  `header.parse`, `metadata.parse_entry`, `tensor_info.parse` and `file.parse` on arbitrary
  bytes. Each asserts what must hold for every input: it returns an error or a value, never
  panics, and a cursor's position never passes the end of its bytes.
- Seed each fuzz test's corpus with one valid input from the T-006 builder, so the fuzzer starts
  from a real file shape.
- `zig build test` keeps running each fuzz test once on its corpus, as it does today for any test.

### Acceptance
- `zig build fuzz --fuzz=50K` passes, and `fuzz_tests` is at least 5.
- The evaluator removes the bounds check of one cursor read in a scratch copy and shows
  `zig build fuzz --fuzz=50K` crashing on it.

## T-049: One golden-sample reader for every golden test
status: done

`tests/golden/framing_test.zig` and `tests/golden/dequantize_test.zig` each hold their own copy
of the sample framing: `Sample`, `Progress`, `read_sample` and its guards. A guard fixed in one
copy stays broken in the other, and M2's op goldens would make a third copy. Before that
happens, keep exactly one.

- Add `tests/golden/sample.zig` with the sample header layout, `Sample`, `read_sample` and the
  walk over a file, and the tests of every guard it holds (each refusal reached by an input,
  as T-048 asks for the dequantize copy).
- Both golden test files import it instead of their copy. `build.zig` wires the shared file into
  both test modules; how is the plan's choice, but it adds no new test step and no dependency.
- No file under `src/` changes.

### Acceptance
- `grep -n 'fn read_sample' tests/` finds exactly one definition.
- `zig build test` passes, and `tests` does not shrink: tests of the removed copies move to the
  shared file or are dropped as exact duplicates, named in the report.
- The golden checks still fail when they should: the evaluator flips one byte of a sample's
  values and one byte of a header in a scratch copy and shows `zig build test` failing on each.

## T-050: Golden data for the first reference ops: RMSNorm, matvec and SwiGLU
status: done

Milestone M2 (CPU reference ops; see `docs/ROADMAP.md`) tests every op against golden output
from Strata's ggml, as M1 did for the formats (T-027). This task writes the generator for the
first three ops and checks in its output. It adds no op to `src/`.

The goldens are M2's measuring instrument, so every output value must come from ggml:

- Extend `tests/golden/gen/` with `ops.c`, built by `run.sh` like `dequant.c` (the same flags:
  `-mcpu=baseline -ffp-contract=off`, so the output does not depend on the machine). It computes
  each op with ggml's own CPU implementation, through a small ggml graph on one thread, and
  cites the function it calls. Read Strata's ggml in place, as `dequant.c` does.
- **RMSNorm:** `ggml_rms_norm` with the model's epsilon from the GGUF metadata, then
  `ggml_mul` by a real 2560-element norm weight of block 0 (find its name with `app inspect`).
  Inputs: two 2560-element vectors, one of them with values around 1e3, so a sum of squares
  in f32 would lose precision.
- **Matvec:** `ggml_mul_mat` of 16 real rows of one tensor of each of these formats: Q4_K,
  Q6_K, IQ3_S, IQ4_XS and BF16, times one f32 input vector. ggml quantizes the input vector to the
  format's `vec_dot_type` first, so record that output **and** a second, exact one: each row
  dequantized with the format's `to_float`, dotted with the input in `double`, written as f32.
  That `double` dot product is the only arithmetic behind a value `ops.c` writes; say so in a
  comment.
- **SwiGLU:** `silu(gate) * up` with ggml's ops (`ggml_swiglu_split`, or `ggml_silu` then
  `ggml_mul` if this ggml lacks it), on two 640-element vectors (the expert size) that include
  large positive and negative values.
- Inputs are deterministic: a fixed-seed generator written into `ops.c`, its seed in the README.
- Output: `tests/golden/ops/<op>.bin` and a `README.md` that documents the layout, every case
  (op, source tensor, rows, the ggml function) and Strata's commit. Lay each case out as a
  header naming the op and its shapes, then its inputs, then its outputs, all little-endian.
  The plan specifies it exactly.
- A framing test reads every file and checks its layout, as `framing_test.zig` does for the
  quant samples, through the shared reader from T-049.

### Acceptance
- The files and the README exist; all of them together are under 1 MB.
- Running `tests/golden/gen/run.sh` again reproduces every file under `tests/golden/` byte for
  byte (`git diff --exit-code tests/golden` after the run).
- `ops.c` calls ggml for every value it writes, except the documented `double` dot product. The
  evaluator checks this by reading it.
- The README states, per matvec format, the largest relative difference between ggml's output
  and the exact one, measured by the generator. M2's matvec tolerance will be set from it.

## T-051: Follow up the evaluator nits from T-037
status: done
origin: nits of T-037, T-038, T-052, T-039, T-040, T-050

The evaluator approved T-037 (Dequantize IQ2_S) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `src/quant/iq_tables.zig:9` — `//! The grid entries hold four element values packed
>    little-endian into one integer` is false for one of the three grids the paragraph above it now
>    names (`each of the three grids below is read by the dequantizer of its own format`): an
>    `iq2s_grid` entry is a `u64` holding **eight** values, read as eight bytes at
>    `src/quant/iq2_s.zig:99-100`. Scope the count to the widths — e.g. `The u32 grids hold four
>    element values packed little-endian into one integer, and `iq2s_grid`'s u64 entries hold eight;
>    ggml reads them back as a `const uint8_t *` …` — and keep the following sentence's
>    `iq3xxs_grid`/elements 0..3 example as the u32 case.
> 2. `tests/golden/dequantize_test.zig:68` and `:71` — `as the other four quantized files` and
>    `as the other five quantized files` describe the same set as `:75` and `:78`, which this change
>    rewrote to `the other nine`; ten quantized sample files are walked, so all four copies mean
>    nine and now print three different numbers. Either make all four read `the other nine
>    quantized files`, or state the count once above the `samples_q8_0.len` assert and drop it from
>    the other three comments.

### Nits from T-038 (Dequantize rows of a model tensor)

> - `src/quant/dequantize.zig:683-686` — the comment states three false numbers about the overflow
>   boundary it is defending. `2^32` rows of *68* bytes is 292 GB (272 GiB), not "275 gigabytes"
>   (275 GB is `2^32 × 64`, the very stride this design refuses). `maxInt(u64) × 68` does not "wrap
>   to 92, well inside the tensor": with Zig's checked `*` in a Debug build it traps with
>   `panic: integer overflow` — that is exactly how my multiply-first mutant died — and were it to
>   wrap the product would be 2^64 − 68 = 18446744073709551548, still past the 204-byte tensor.
>   Restate the mechanism truthfully, e.g.: `2^32` rows of 68 bytes is 292 gigabytes past a
>   204-byte tensor, `2^40` is 75 terabytes, and `maxInt(u64)` is what a byte offset worked out
>   before the comparison traps on ("integer overflow"); the guard divides first so that product is
>   never formed.

### Nits from T-052 (Each area registers its own tests)

> 1. `src/quant.zig:4` — "`main.zig` imports the same files directly" is false from this change on:
>    at the base `main.zig` named all ten `src/quant/` files (its anchor block, `9a1946e:src/main.zig` lines 693–702); now it names only `quant/dequantize.zig` plus `quant.zig`. The clause is
>    dangerous in the safe-looking direction: an implementer who deletes this file's block sees a green
>    build (measured: 194 → 127 declarations, exit 0). Fix: drop the clause, or restate it as what is
>    true now — `main.zig` imports `quant/dequantize.zig` for its product code and this root for the
>    tests of the area. Put no counts in the replacement.
> 2. `src/gguf.zig:4-5` — "and the tests of `src/gguf/` run because of them" over-claims: with all
>    eight blocks deleted only 8 of the 90 test declarations under `src/gguf/` disappear; the rest reach
>    the build through `main.zig`'s product imports and the area's own imports. Fix: scope the sentence
>    to the case the preceding clause names ("a file no other file names"), as `src/quant.zig:6-7` and
>    `src/model.zig:3-4` already do, so the three roots make the same claim.

### Nits from T-039 (Test opening a two-shard model from a temporary directory)

> - `src/gguf/model_files.zig:294` — the sibling loop's `shard_path(&buffer, path, number, count)`
>   survives swapping its two `u16` arguments (hand plant: 215/215 tests pass), because every
>   fixture in this file declares two shards, where `number == count == 2` for the only iteration.
>   It is **not** an equivalent mutant: with a three-shard model the swapped call asks for index 3
>   of count 2 and `shard_path` answers `error.InvalidShardIndex` (line 136), so `open` fails
>   instead of mapping three shards. Do: add a third shard file to the two-shard fixture (the
>   helper already takes `shards: u16` at line 904; give shard 3 a tensor no other shard holds),
>   declare 3, and assert `model.shard_count == 3`, the third map's `memory.len`, and that tensor's
>   bytes. That also runs the loop's second iteration — the one the comment at 291–292
>   ("before the next iteration overwrites them") describes but no test exercises.

### Nits from T-040 (Give `main` a testable front)

> - `src/cli/inspect.zig:188-190` and `src/cli/dequantize.zig:66-67` both say a test-level negative
>   that their own file disproves. `dequantize.zig:67` says "no test of this file reads a model file",
>   but `src/cli/dequantize.zig:225-262` writes a whole one-shard GGUF with `gguf/builder.zig` to a
>   `tmpDir` and has `print_row` map, parse and bound it; `inspect.zig:190` says "No test of this
>   file reads a model" one line after saying the command-level call "opens a whole one-shard model
>   that `gguf/builder.zig` wrote into a temporary directory". A reader who trusts either sentence
>   believes the file's fixtures are all in memory and misses the one test that reaches `open`. Fix
>   both copies in one edit to what is true: no test of these files opens one of the **real** model
>   files under `models/`; each has one command-level test that opens a shard this repository built.

### Nits from T-050 (Golden data for the first reference ops: RMSNorm, matvec and SwiGLU)

> - `tests/golden/ops_test.zig:346` — the comment `operand a, 1 440 more than the file gives that
>   case` is false. 2 816 elements × 16 rows is 45 056 elements = 176 q4_K blocks × 144 bytes =
>   25 344 bytes, against the 160 blocks = 23 040 bytes the first matvec case really has: the
>   difference is **2 304** bytes (144 is one row's extra block, 1 440 is what one 2 560-element row
>   costs). Write `2 304 more than the file gives that case`, or `one more 144-byte block per row`.
> - `tests/golden/sample.zig:157-158` — `Most cases one op file may hold. Units: cases.
>   \`matvec.bin\` holds one case per format the product covers` is false: the product covers
>   thirteen formats (the same diff says "the thirteen the product knows" at
>   `tests/golden/ops_test.zig:293`, and `framing_test.zig` holds thirteen quant files), while
>   `matvec.bin` holds five. Say it names five: "one case for each of the five formats the matvec
>   goldens start with: q4_K, q6_K, iq3_s, iq4_xs and bf16."

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-060: One GGUF test fixture for every area that opens a model file
status: done

`src/cli/inspect.zig` and `src/cli/dequantize.zig` each hold a byte-identical copy of the
one-shard fixture: `fixture_tensor_name`, `fixture_row_elements`, `fixture_shard_name`,
`tmp_subdirectory` and `build_shard`. `src/gguf/model_files.zig` holds a third
`tmp_subdirectory`, and the next CLI command would add a fourth copy of all of them. The fixture
builds a GGUF file, so it belongs to the `gguf` area, which every area that opens a model may
import.

- Add `src/gguf/testing.zig`, referenced from `src/gguf.zig` like the area's other files, holding
  the fixture: the constants, `tmp_subdirectory`, `build_shard`, and the path join that
  `model_files.zig`'s tests use to name a file under `std.testing.tmpDir`.
- The three files use it and lose their copies. No test changes what it asserts, and no product
  line changes.
- Its declarations are test helpers: nothing outside test code references them (say so in the
  file's `//!` comment, the way `src/gguf/builder.zig` does).

### Acceptance
- `grep -n 'fn build_shard\|tmp_subdirectory: \[\]const u8 =' src/` finds one definition of
  each, in `src/gguf/testing.zig`.
- The `tests` count does not drop, and every fitness gate passes.
- Only `src/gguf/testing.zig`, `src/gguf.zig`, `src/gguf/model_files.zig`, `src/cli/inspect.zig`
  and `src/cli/dequantize.zig` change.

## T-055: Kill or claim every surviving mutant in `src/quant/dequantize.zig`
status: done

The `no-surviving-mutants` gate mutates only the lines a task changes, so survivors in code
written before the gate existed stay hidden until a later task edits next to them, and that task
then fails on a mutant it did not cause. T-038's evaluator already judged two of them in
`src/quant/dequantize.zig` equivalent: the `run_end <= data_end` postcondition in
`dequantize_rows`, and `@divExact` → `/` on the row count under its `%` guard. Neither is claimed.

- Run `fitness/mutate.sh` with the whole of `src/quant/dequantize.zig` counted as changed: name the
  file after the base, `fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/dequantize.zig`.
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents.
- Tests and the claims file change; product code does not.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/quant/dequantize.zig`. The report
  lists every claim with its reason, and the evaluator checks each one.
- Only `tests/` and the test blocks of `src/quant/dequantize.zig` change.

## T-056: RMSNorm, the first reference op
status: done

M2 starts here (`docs/ROADMAP.md`). This task places the `ops` area: `src/ops/` with its root
file `src/ops.zig`, layered above `quant` and below `model` (`fitness/analyzer/src/layers.zig`
already lists it). `src/main.zig` references the new root, as it does the others.

- `src/ops/rms_norm.zig`: `pub fn rms_norm(out: []f32, x: []const f32, weight: []const f32,
  epsilon: f32) void`, ported from ggml's `ggml_compute_forward_rms_norm_f32` (`ggml-cpu/ops.cpp`)
  followed by the `ggml_mul` by the weight, with the same accumulator type and the same order of
  operations, citing both. `epsilon` is a parameter: `ops` may not import `model`.
- Assert the shapes (all four slices the same length, above 0) and that `epsilon` is positive and
  finite.
- `tests/golden/ops_test.zig` (or the file T-050 created for its framing test) checks the op
  against both RMSNorm cases of `tests/golden/ops/`, through the shared sample reader from T-049.

### Acceptance
- Both golden cases match **bit for bit**. The generator follows plain C float semantics
  (`-ffp-contract=off`), so a mismatch is a porting difference: find it rather than add a
  tolerance. If one is truly needed, the planner asks with `NEEDS_GUIDANCE`.
- Unit tests cover: a zero vector (the result is 0, not NaN), a length-1 vector, and the
  large-value case where an f32 accumulator would lose precision.

## T-057: SwiGLU reference op
status: done

`src/ops/swiglu.zig`: `pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void`,
`silu(gate) * up` element by element, ported from ggml's `ggml_vec_swiglu_f32` (or `ggml_silu_f32`
and the multiply, whichever T-050's generator called), citing it.

`silu` uses `exp`, and Zig's `@exp` need not round like the C library's `expf`, so this op cannot
promise bit equality. The plan measures the largest difference in ULPs against both SwiGLU golden
cases of `tests/golden/ops/` and the test pins that bound: at most 4 ULPs per element. If it is
larger, port ggml's `exp` approximation instead of using `@exp`.

### Acceptance
- Every element of both golden cases is within the pinned ULP bound, which is at most 4. The test
  prints the worst element's index and its ULP difference when it fails.
- Unit tests cover: large positive gates (silu(x) → x), large negative gates (silu(x) → -0 or a
  tiny negative, never NaN), `gate = 0`, and mismatched lengths refused by an assert.

## T-058: Quantized matvec reference op
status: done

`src/ops/matvec.zig`: `out[r] = row(r) · x` for the rows of a quantized tensor, the plain
reference that M5's fast kernels are tested against. Each row is dequantized with
`quant.dequantize_rows` into a caller-owned scratch buffer of one row, then dotted with `x` in
`f64` in index order, and the sum rounded to f32 once. That is the "exact" output T-050's
generator writes, so the two agree bit for bit.

- Signature: `pub fn matvec(out: []f32, tensor: Tensor, first_row: u64, x: []const f32,
  scratch: []f32) !void`, or what fits `dequantize_rows` best; the plan decides. No allocation.
- Refuse a shape mismatch (`x.len` not the row length, `scratch` shorter than a row, rows out of
  range) with an error, not a crash, as `dequantize_rows` does.

### Acceptance
- For each of the five formats in `tests/golden/ops/`, every row matches the exact golden output
  bit for bit, and ggml's own output within the bound T-050's README measured for that format.
- Unit tests cover: one row, the last row of a tensor, `first_row` past the end, and a
  mismatched `x`.

## T-063: Pin the SIMD width of the golden generator
status: done

`tests/golden/gen/run.sh` builds ggml with `-mcpu=baseline`, and this toolchain no longer
accepts that flag (`printf '\n' | zig c++ -mcpu=baseline -E -dM -` fails with `unsupported
option '-mcpu='`). So the goldens cannot be regenerated, and nothing pins which SIMD path ggml
takes. That matters: the SwiGLU golden's 640 output words are exactly the SSE2
`ggml_v_expf`/`ggml_v_silu` polynomial's. A build that defaults to AVX2 or AVX-512 would take
another polynomial and move every SwiGLU output byte. Do this before any new golden is
generated.

- Replace `-mcpu=baseline` with flags that the toolchain accepts and that pin the SIMD width to
  SSE2 on x86-64 (for example `-mno-avx -mno-avx2 -mno-avx512f -mno-fma`). Check with
  `zig c++ <flags> -E -dM -` that `__AVX__` and `__FMA__` are not defined.
- Fix the comments at `run.sh:21` and `:40`: x86-64 always takes the `__SSE2__` branch of
  `ggml_vec_swiglu_f32`, and say so instead of "no SIMD path".
- Regenerate. The quant and op goldens must come out byte for byte as checked in. If any byte
  moves, stop and report which file and why; do not commit changed goldens.

Decided by the humans (T-057 proposal): the SwiGLU op keeps its ULP tolerance. We do not port
ggml's SSE2 polynomial, because the runtime will have its own SIMD and GPU paths. The bound of
4 ULP stays as long as the goldens do not change.

### Acceptance
- `tests/golden/gen/run.sh` runs on the factory host and reproduces every checked-in file under
  `tests/golden/` byte for byte (`git status --porcelain tests/golden` prints nothing after it).
- The README and the `run.sh` comments name the flags and the SIMD path they select.
- Only `tests/golden/gen/` and `tests/golden/ops/README.md` change.


## T-066: One golden test file per op
status: done

`tests/golden/ops_test.zig` is the second hotspot of the last 20 tasks (1 073 lines, five tasks),
because every M2 op task appends its comparison tests to it. Three more op goldens come next
(T-059, T-064, T-065). Split the file before they land, so that an op task changes its own test
file plus, at most, one shared helper.

- `tests/golden/ops_test.zig` keeps what is about the op files as files: the case tables, the
  byte budget, the framing refusals, the bit-for-bit pins of files and output sections, and the
  README checks.
- Each op's comparison tests move to its own file: `tests/golden/rms_norm_test.zig`,
  `tests/golden/swiglu_test.zig`, `tests/golden/matvec_test.zig`.
- The comparison helpers they share (`f32_values`, `count_differences`, `unwritten`,
  `ulp_order`, `ulp_difference`, `worst_ulp_difference`, `UlpReport`, and whatever else more
  than one op file uses) move to one shared file, `tests/golden/compare.zig`, reached by a
  relative `@import` (see the module notes in `AGENTS.md`).
- Move the code; do not rewrite it. Every test keeps its name and its body, apart from the
  imports and the names of helpers that become `pub`.
- While here: the op case header's `output_values` has no named limit (T-050 proposal). It is
  safe today because it is widened to `u64` and then bounded by the buffer. Give it a named
  maximum in `tests/golden/sample.zig` like `case_row_count_max`, refuse a larger value before it
  is used, and test both sides of the bound.

### Acceptance
- `zig build test` passes, and the `tests` metric goes up only by the new bound tests: no test
  is lost or counted twice.
- No op's comparison test is left in `tests/golden/ops_test.zig`, and no op test file defines a
  helper that another op test file also needs.
- Only `tests/golden/` and `build.zig` change.


## T-059: Golden data for mRoPE
status: done

The fourth M2 op golden, the way T-050 did the first three: extend `tests/golden/gen/ops.c` and
check in `tests/golden/ops/mrope.bin`, with its README section and framing tests. No op is added
to `src/`. T-059 first asked for three ops in one task. Its two implementer attempts read ggml
for over two hours and wrote nothing, so it is now three tasks: this one, T-064 (router top-k)
and T-065 (causal conv1d). Each new task's planner works only from its own task text.

**mRoPE:** `ggml_rope_multi` as the attention layers call it, on a query of 24 heads and a key of
2 heads, 256 dims per head, at token positions 0, 1, 4096 and 131071. Strata's call is
`src/models/qwen4exp.cpp:822-831` in Strata's llama.cpp. The earlier attempt's planner resolved
these values; check each against the source and the GGUF metadata (`app inspect`), and cite the
file and line of each in `ops.c` and the README:

| parameter | value | source found |
|---|---|---|
| `n_rot` | 64 | `qwen4exp.rope.dimension_count` |
| sections | 11/11/10/0 | `qwen4exp.rope.dimension_sections` |
| mode | `GGML_ROPE_TYPE_IMROPE` (40) | `ggml.h:254`, `llama-model.cpp:3069-3070` |
| `freq_base` | 1e7 | `qwen4exp.rope.freq_base` |
| `n_ctx_orig` | 262144 | `qwen4exp.context_length`, via `llama-context.cpp:136-138` |
| `freq_scale` | 1.0 | `llama-hparams.h` default; no GGUF key |
| `ext_factor` | 0.0 | `llama-context.cpp:173`, the scaling type is not YaRN |
| `attn_factor` | 1.0 | `llama-hparams.h:160` |
| `beta_fast` / `beta_slow` | 32 / 1 | `llama-hparams.h:161-162` |

The existing case framing gives operand `b` the length of one row of `a`, and RoPE's operands
(a query of 24 576 values, 4 positions) do not fit it. Add a second, documented framing to
`tests/golden/sample.zig` next to the first. It keeps the first one's properties: a 16-byte
header, sections back to back, lengths derived rather than stored as byte counts, a walk that
ends exactly at the end of the file, and a checksum per case. Its header names the op instead of
a tensor format. T-064 and T-065 reuse it.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte.
- The op goldens together stay under `op_file_bytes_max` (1 MiB, `tests/golden/ops_test.zig`):
  the budget is per group, not for all of `tests/golden/`.
- The README names the Strata source lines the op follows and every parameter's value and
  source.
- `ops.c` calls ggml for every value it writes; the evaluator checks this by reading it.
- The new framing has refusal tests like the first one's (short header, unknown op, too many
  values, the walk ends only at the end of the file), and every count in its header has a named
  maximum that is checked before the count sizes anything.
- The mRoPE comparison tests live in their own file under `tests/golden/`, as T-066 set up.


## T-064: Golden data for the MoE router's top-k gating
status: done

The fifth M2 op golden, through the framing T-059 added. No op is added to `src/`.

The router is a BF16 matvec of the 2560-element hidden vector over all 512 experts, then the
gating. T-058 already covers the matvec, and the 512 × 2560 BF16 weight matrix (2.6 MB) fits no
golden budget, so this golden **starts from the 512 logits**: it records the logits, the 10
expert ids in order, and their weights. Follow the gating exactly as Strata applies it for
`qwen4exp`: `src/models/qwen4exp.cpp:989-1003`, and `llama-graph.cpp` around `:2043`
(`ggml_soft_max`), `:2109` (`ggml_argsort_top_k`), `:2123` (`ggml_get_rows`) and `:2137-2151`
(`sum_rows`, `clamp`, `div`, the optional scale). Check whether
`qwen4exp.expert_weights_scale` is present in the GGUF (`app inspect`); if it is absent, the
scale step does not apply, and the README says so.

- Case 0: the logits of a real token, computed by `ops.c` with ggml from the model's
  `blk.0.ffn_gate_inp.weight` and a hidden vector from the generator's splitmix64 stream. Record
  only the logits and the outputs, not the weights.
- Case 1: crafted logits with an exact tie between two experts at the boundary of the top 10.
  Record which one ggml keeps, and state it in the README.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte, and the op goldens stay under
  `op_file_bytes_max`.
- The README names the Strata source lines and every parameter's value and source (expert count
  512, experts used 10, gating function, normalization, scale).
- `ops.c` calls ggml for every value it writes.


## T-065: Golden data for the DeltaNet causal conv1d
status: done

The sixth M2 op golden, through the framing T-059 added. No op is added to `src/`.

`ggml_ssm_conv` with kernel 4, as Strata calls it in `src/models/qwen4exp.cpp:910-920` (the
window it takes is `ggml.c:5666-5673`). The conv runs over 10 240 channels; record the first
128 (one DeltaNet head, `qwen4exp.ssm.state_size`), with the kernel taken from the model's
`blk.0.ssm_conv1d.weight`, so the file stays small.

- Case 0: one token after a zero state.
- Case 1: one token after three earlier tokens, drawn from the generator's splitmix64 stream.
- Each case records the state before, the input token, the output, and the state after: the
  last three columns of the window, the way `build_conv_state_at` stores them.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte, and the op goldens stay under
  `op_file_bytes_max`.
- The README names the Strata source lines and every parameter's value and source.
- `ops.c` calls ggml for every value it writes.
- A test shows the golden is causal: changing a value after the current token leaves the
  recorded output unchanged.


## T-061: Fuzz the GGUF writer through the parser
status: done

`src/gguf/fuzz.zig` fuzzes the parsers with bytes. The writer, `src/gguf/builder.zig`, is
checked only by the examples its tests chose. Fuzz it the other way round: let
`std.testing.fuzz` choose a file's shape (entry count, metadata value types and lengths, tensor
count, dimensions, tensor types, alignment), build it with `Builder` into a fixed buffer, and parse
it back with `gguf/file.zig`'s `parse`.

- A shape the writer accepts must parse, and every entry, tensor info and offset must read back
  as written. A shape it refuses must fail with `error.BufferFull` or a writer error, never an
  assertion.
- Bound every count and length with a named constant, the way `fuzz.zig` does.
- Show that the inputs reach the code: print the `Coverage:` line of `zig build fuzz` before and
  after in the report, and pin each kind of shape with a counter asserted above 0 (see the T-054
  lesson in `factory/lessons.md`).

### Acceptance
- `zig build fuzz` runs the new test and `fuzz_tests` goes up by at least one.
- Deleting the round-trip comparison of one field (for example the tensor offset) makes the fuzz
  step fail. The evaluator checks this by planting it.
- Only `src/gguf/` and `build.zig` change.

## T-062: Fix the evaluator nits of recent tasks
status: done
origin: nits of T-056, T-057, T-058, T-063, T-059, T-064, T-065, T-061

The evaluator approved each task below with non-blocking nits. Fix the ones that
still hold; drop the others with a reason. Line numbers are from when each nit was
written, and later tasks move them: find each place by its text.

### Nits from T-056 (RMSNorm, the first reference op)

> - `tests/golden/ops_test.zig:609`: the value of `rms_norm_epsilon` is pinned by nothing, and the
>   comment above it ("the op is handed the value `ops.c` handed ggml") reads as if the golden
>   validated it. Measured in this session's scratch copy: changing the constant to `1.0e-4` —
>   100× the recorded epsilon — leaves `246/246 tests passed`, exit 0, because for this row
>   `epsilon / mean = 3e-12` (the plan measured the same for four variants). The output is insensitive
>   to it, so no op-side test can pin it; the independent source is already in the file. Fix in
>   `tests/`: read the epsilon out of the embedded `ops_readme` (`:23`; `README.md:50` records
>   `Epsilon: \`9.99999997e-07\``), `std.fmt.parseFloat` it, and
>   `expectEqual(@as(u32, @bitCast(rms_norm_epsilon)), @as(u32, @bitCast(recorded)))` — then that
>   plant fails. Pre-existing at the base in the sense that the op case header carries no epsilon;
>   T-059's format work may make it moot.

### Nits from T-057 (SwiGLU reference op)

> - `tests/golden/ops_test.zig:747` — nothing pins `report.worst_index`, so weakening
>   `if (apart > report.worst_ulp)` to `>=` survives (planted in a copy: `zig build test` exits 0),
>   even though two comments (lines 695 and 819) state the element as a fact ("3 ulps at element
>   585"). Add `try std.testing.expectEqual(@as(u32, 585), report.worst_index);` beside the
>   `worst_ulp`/`differing_elements` pins in the SwiGLU walk test: 585 is measured (the bound-lowered
>   run prints it), and it kills that plant and pins the index the failure print reports.
> - (The `-mcpu=baseline` nit about `tests/golden/gen/run.sh` moved to its own task, T-063.)

### Nits from T-058 (Quantized matvec reference op)

> - `src/ops/matvec.zig:256-257`: "No other input in the suite hands `matvec` an `x` longer than one
>   row" is false as written — `matvec(&made, empty_row, 0, &short_x, &empty)` at
>   `src/ops/matvec.zig:318` hands a 7-element `x` to a tensor whose rows hold 0 elements. The
>   conclusion survives, so state that instead: no other input *reaches the length comparison* with
>   a long `x`, because that call is answered `NotWholeRows` at line 40, before line 51. Suggested
>   wording: "No other input in the suite reaches that comparison with an `x` longer than one row -
>   the zero-element row case is refused as `NotWholeRows` first - so this test's crash is what
>   kills the weakening."

### Nits from T-063 (Pin the SIMD width of the golden generator)

> - `tests/golden/gen/run.sh:137-138` (written out at `tests/golden/ops/README.md:18-19`): "each pair
>   is a different polynomial" is false for the `__m256` pair — `ggml_v_expf` at `vec.h:1215` and at
>   `vec.h:1278` use the identical coefficient set and the identical sequence, differing only in that
>   the `__m256` one fuses (`_mm256_fmadd_ps`) while the `__m128` one expands `MADD128`/`NMADD128` to
>   `_mm_add_ps(_mm_mul_ps(…))` when `__FMA__` is off (`vec.h:1266-1272`); the pair that really is a
>   different polynomial is `__m512` (`vec.h:1172`, `_mm512_scalef_ps` instead of the `k`/`s1`/`s2`
>   scaling). The implementer's own rebuild agrees: 0 of 640 words differ under `-mavx2 -mfma`, 3 of
>   640 under `-mavx512f -mavx512dq`. Say that instead — the `__m512` pair is another polynomial and
>   moves words, the `__m256` pair is the same polynomial with fused multiply-add — then regenerate
>   `tests/golden/ops/README.md` and re-run the hash loop.

### Nits from T-059 (Golden data for mRoPE)

> - `tests/golden/gen/ops.c:466` prints, and `tests/golden/ops/README.md:118` therefore records,
>   `n_rot: … passed at src/models/qwen4exp.cpp:823`. That is one line off: `grep -n "n_rot, sections,
>   rope_type" src/models/qwen4exp.cpp` prints `824` (and `830` for the key call), and `plan.md:24`,
>   `:393` and `:791` all say `824`. Line 823 is `ctx0, Qcur, inp_pos, nullptr,`. Put `:824` in the
>   literal (or cite the whole call, `822-826`) and regenerate `tests/golden/ops/README.md` with
>   `tests/golden/gen/run.sh` rather than editing the README by hand, since the README is that
>   generator's stdout.
> - `tests/golden/sample.zig:390` bounds the walk with `if (self.walked == op_case_count_max)`, and
>   `tests/golden/mrope_test.zig:510-520` tries only 2 cases (must drain) and 4 cases (must refuse);
>   `op_case_count_max` is 3, so nothing pins that a file of exactly 3 cases is accepted. Measured this
>   session: planting `if (self.walked == op_case_count_max - 1)` leaves `zig build test` at exit 0,
>   294/294. Add to that test a drain of `mrope_bin ++ mrope_bin[0..196_688]` — three cases, exactly
>   `sample.op_case_count_max`, which must drain with `walk.rest.len == 0` and `walk.walked ==
>   sample.op_case_count_max` — so the limit is pinned from both sides and `op_case_count_max`'s "most
>   cases one file may hold" means what it says.

### Nits from T-064 (Golden data for the MoE router's top-k gating)

> - `tests/golden/router_test.zig:260` — `assert(is_kept(ids, id));` sits inside `for (ids) |id|`, so
>   `id` is one of the array `is_kept` scans: the assert cannot ever fire, and its comment ("each id
>   of the section is one of the ten") reads like a check. `tests/golden/router_test.zig:268` —
>   `assert(id_at(got.aux, 0) != id_at(got.aux, experts_used - 1)); // not ten of one expert` is
>   entailed by the pairwise-distinct loop three lines above (`:263`). Delete both: `is_kept` stays
>   for its two real uses (`:391` and the tie test's `!is_kept(ids, tied_second)`), and the range and
>   distinctness pins at `:257-258` and `:262-264` carry this test's negative space.

### Nits from T-065 (Golden data for the DeltaNet causal conv1d)

> - `tests/golden/conv1d_test.zig:500-512`: the needle list pins the tuple of that generated sentence
>   but not the three section counts it goes on to state, so the same `printf` can still contradict
>   itself. Measured: `tests/golden/gen/ops.c:1487`'s fifth argument
>   (`conv_window_elements`, "the first section holds the %u values") → `conv_head_channels` makes
>   `README.md:233` read "section holds the 128 values of the window ggml read" while line 232 still
>   says `{2, 512, 512, 128}`, and a fully cold `zig build test` (fresh `.zig-cache`, fresh
>   `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`) passes 72/72 and exits 0; the control plant above
>   shows the same tree does fail for a removed needle. Add two more needles taken verbatim from
>   `README.md:233-234` — `"section holds the 512 values of the window ggml read"` and
>   `"the third the 128 values ggml wrote"`. The same class covers the rest of the paragraph's
>   generated numbers: `ops.c:1481` (the paragraph's `%u channels`, `%u columns`) and the per-case
>   table row `ops.c:1557-1560` (`README.md:250-251`, `` `128` | `4` | `512` | `512` ``) are numbers
>   no needle reads; one needle for the row text covers both cases.

### Nits from T-061 (Fuzz the GGUF writer through the parser)

> - `src/gguf/fuzz.zig:1102-1103` — `counts.data_bytes += 1` sits outside the comparison, so this is the
>   one round-trip comparison in the section whose comparison can be deleted with nothing failing: I
>   replaced :1103 with `_ = byte; _ = at;` and `zig build fuzz` exited 0 with 112/112 tests passing (the
>   same tree fails for plants 1, 3 and 5, so the copy is not at fault). Do it as one counted call
>   instead, `try compare_u64(&counts.data_bytes, data_byte(item.offsets[index] +% at), byte);`, so the
>   increment and the comparison cannot be pulled apart — which is what the `Counts` doc comment at
>   `src/gguf/fuzz.zig:722` ("Every counter moves inside the same call as the comparison it belongs to")
>   claims and today is false for this one field.
> - `src/gguf/fuzz.zig:966-974` — nothing pins that the two comparison helpers compare anything:
>   replacing `compare_u64`'s `expectEqual(expected, actual)` with `expectEqual(expected, expected)`
>   (which neuters every numeric round-trip check in the 1132-line section, counters still moving) left
>   `zig build fuzz` at exit 0, 112/112. Pin the helpers at one call site, e.g. at the top of
>   `test "fuzz the GGUF writer through the parser"`, before `run_sweep()`:
>   `try std.testing.expectError(error.TestExpectedEqual, compare_u64(&counts.built, 1, 2));` and the
>   matching `expectError(error.TestExpectedEqualSlices, compare_bytes(&counts.built, "a", "b"));`.
> - `src/gguf/fuzz.zig:1381,1386,1441` — the corpus entry's `.alignment = 256` never reaches a declared
>   `general.alignment`: `draw_shape` (`src/gguf/fuzz.zig:629`) takes the declared arm only when the
>   word's bit 0 is set, and 256 is even, so the replayed shape declares none. The comment at :1381
>   ("six tensors, and an alignment entry") is false, and `alignment_keys`/`alignment_values`/
>   `declared_alignments` are pinned only by the sweep, never by fixed bytes — the implementer's own
>   dump shows it (`declared_alignments` stays 13 across the replay; `default_alignments` 60 -> 62).
>   Either write a word that lands on the declared arm (17 -> `(17 >> 1) % 13 == 8` -> 256) or restate
>   the comment as "no alignment entry: the 13 alignment rows of `sweep_shapes` are what reach it".
> - `src/gguf/fuzz.zig:872` — the `assert(item.lengths[index][element] <= string_bytes_max)` loop runs
>   before this entry's element lengths are written (they are written at :876-886), so it judges the
>   previous entry's lengths and never the entry it documents; the last entry's lengths are never
>   checked. Move the loop after the writes, or delete it and let `element_length`'s `@min` at :790
>   carry the claim.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

## T-079: mRoPE reference op
status: done

The fourth M2 op. Its golden is `tests/golden/ops/mrope.bin` (T-059). The README section "mRoPE"
lists all nine parameters with their sources. Port the rotation of `ggml_rope_multi` in
`GGML_ROPE_TYPE_IMROPE` mode, as the attention layers call it (Strata's
`src/models/qwen4exp.cpp:822-831`). The CPU kernel is the mrope/imrope path of
`ggml_compute_forward_rope_f32` in `ggml-cpu/ops.cpp`, with its cache of `theta` values.

- `src/ops/rope.zig`: rotate `heads × 256` values of one token in place, or out of place if the
  plan prefers. The parameters come in a struct (`n_rot`, `sections`, `freq_base`, `freq_scale`,
  `ext_factor`, `attn_factor`, `beta_fast`, `beta_slow`, `n_ctx_orig`), and each token has 4
  positions. `ops` may not import `model`, so the caller passes the values in.
- Assert the shapes, and assert that the sections sum to at most `n_rot / 2`. Only the first
  `n_rot` dims of a head rotate: test that the other 192 pass through unchanged.

### Acceptance
- Both cases of `mrope.bin` (24 query heads, 2 key heads, positions 0, 1, 4096 and 131071) match
  bit for bit. If Zig's `sin`, `cos` or `pow` differ from the C library's, the report names the
  call, and the test uses the smallest ULP bound that covers it, as T-057 did for SwiGLU.
- Unit tests cover: position 0 is the identity, and the sections pick the positions the way IMROPE
  interleaves them.

## T-080: MoE router top-k reference op
status: done

The fifth M2 op. Its golden is `tests/golden/ops/router.bin` (T-064). From 512 expert logits,
keep the top 10 by softmax probability and normalize their weights. The steps follow
`build_moe_ffn` (Strata's `src/llama-graph.cpp:2043-2149`), which the README section "MoE router
gating" lists step by step: softmax over all 512 logits, `ggml_argsort_top_k`, then get rows of
the kept experts, sum, clamp the sum to at least `6.10351562e-05`, and divide. There is no scale
step and no group path.

- `src/ops/router.zig`: `pub fn route(ids: []u32, weights: []f32, logits: []const f32,
  scratch: []f32) void`, or what fits. No allocation. `k` is `ids.len`.
- Ties: the second golden case has two equal logits, experts 9 and 10. The order must be the order
  `ggml_argsort_top_k` gives (`ggml-cpu/ops.cpp`). Read that order there and test it, don't assume
  it.

### Acceptance
- Both cases of `router.bin` match: the ids exactly, the weights bit for bit (or with a ULP bound
  for `exp`, as in T-079).
- Unit tests cover: `k` equal to the expert count, all logits equal, and one dominant logit.

## T-081: DeltaNet causal conv1d reference op
status: done

The sixth M2 op. Its golden is `tests/golden/ops/conv1d.bin` (T-065). For one token, each channel
dots its 4-column window with its 4 kernel taps. The README section "DeltaNet causal conv1d" gives
the exact layout: channel `j` at `4 * j`, oldest column first, and an `f32` sum in tap order 0 to
3, as `ggml-cpu/ops.cpp:9741-9750` does it (not `f64`). No activation: `silu` is applied later in
the layer.

- `src/ops/conv1d.zig`: a step function that takes the state (3 columns per channel), the new
  token's column, and the kernel. It writes one output per channel and the state the next token
  reads (columns 1 to 3).
- Assert that the state, token, kernel and output lengths agree. The kernel width comes from the
  caller (4 for this model) and is checked against a named maximum.

### Acceptance
- Both cases of `conv1d.bin` match bit for bit, including the first case's all-zero starting state.
- Unit tests cover: the state after two steps equals the last three inputs, and a one-hot kernel
  copies the matching column.

## T-077: One golden generator file and one golden test file per op
status: done

The CPU op goldens are the tree's top hotspots: `tests/golden/gen/ops.c` (1975 lines, about 430
new lines per op golden), `tests/golden/ops_test.zig` (9 of the last 20 tasks),
`tests/golden/sample.zig` (8), and `build.zig`, which changed together with each of them in 4 to 7
tasks (`factory/hotspots.sh report . 20`). Every new op golden edits all four. Split them so the
next op golden adds its own files and one `build.zig` entry. This is a pure refactor: no golden
byte changes.

- `tests/golden/gen/ops.c` becomes one C file per op (`rms_norm.c`, `swiglu.c`, `matvec.c`,
  `mrope.c`, `router.c`, `conv1d.c`) over one shared helper file for gguf reading and README
  writing. `tests/golden/gen/run.sh` builds and runs each of them.
- Each op's sections of `tests/golden/ops_test.zig`, and the framing code of
  `tests/golden/sample.zig` that only that op uses, move into that op's own `*_test.zig`. Only
  what two or more ops share stays in `sample.zig` and `compare.zig`.
- `build.zig` declares the golden test modules from one list (name, root file, imports) and
  loops over it, instead of one near-identical block each (T-066 proposal 3).

### Acceptance
- `tests/golden/gen/run.sh` regenerates every `.bin` under `tests/golden/ops/` byte for byte
  (`git status --porcelain tests/golden/ops/` is empty after a run), and the README's numbers
  are unchanged.
- `zig build test` runs the same number of golden tests as before, or more. The report gives
  both counts.
- No `tests/golden/gen/*.c` file is over 600 lines, and `tests/golden/ops_test.zig` holds only
  tests that cover more than one op (or is gone).
- `src/` does not change.

## T-082: Golden data for the DeltaNet recurrent step
status: done

The first M2 golden with no op behind it yet. Like T-059, T-064 and T-065, it adds a generator
and a golden file, with no op in `src/`. The op is the one-token gated delta rule of the 36
recurrent layers: `build_delta_net_autoregressive` in Strata's
`src/models/delta-net-base.cpp:289-372`. Build exactly that graph of plain ggml ops (scale, exp,
mul, sum_rows, sub, transpose, repeat, add, permute), not Strata's fused GDN op. That graph is the
reference. The step's inputs come from `build_layer_attn_linear` (`src/models/qwen4exp.cpp:861-986`):
`q` and `k` after the L2 norm, `v`, the gate `g` (`softplus(alpha + dt) * a`, a log decay) and
`beta` after the sigmoid. Record those inputs as drawn values, not computed from weights.

- Shapes: head size 128 (`ssm.state_size`), 16 key heads (`ssm.group_count`), 48 value heads
  (`ssm.time_step_rank`). One state is 128 × 128 f32 per value head. Record fewer heads than the
  model has, enough to pin which key head each value head reads: at least 2 key heads and 3 value
  heads per key head. The repeat at `qwen4exp.cpp:948-952` tiles the key heads. The README must say
  which key head value head `h` reads, and why.
- Record at least two cases: a zero starting state (the first token of a sequence) and a drawn
  one. Each case holds the inputs, the starting state, the output `o` and the state after.
- The state is large. The op goldens share `op_file_bytes_max` in `tests/golden/ops_test.zig`,
  and this task may raise it from 1 MiB to 4 MiB. The README notes the new total.
- If T-077 has merged, the generator for this op is its own C file. Otherwise it is a new section
  of `tests/golden/gen/ops.c`.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte.
- The README cites the source lines of every step and every shape, and names the head mapping.
- The tests read the file and check its framing, in their own test file under `tests/golden/`.

## T-083: DeltaNet recurrent step reference op
status: done

The op behind T-082's golden. `src/ops/delta_net.zig` does one token of the gated delta rule for
each value head: scale `q` by `1/sqrt(128)`, decay the state by `exp(g)`, compute
`d = beta * (v - state·k)`, add `k ⊗ d` to the state, and output `state·q`. The order of
operations follows `build_delta_net_autoregressive` (Strata's `delta-net-base.cpp:289-372`), and
the head mapping follows T-082's README. The state is updated in place, in a buffer the caller
owns. No allocation.

### Acceptance
- Every case of T-082's golden matches, the output and the state after. It is bit for bit if the
  order of operations allows it. Otherwise the test uses a ULP bound that the report justifies
  (`exp`, or a different summation order in `sum_rows`).
- Unit tests cover: `beta = 0` leaves the state only decayed, `g = 0` with `beta = 0` leaves it
  unchanged, and a zero state outputs zero.

## T-084: Golden data for gated dense attention, one query token
status: done

The 12 full-attention layers attend densely in Strata whenever its sparse attention (QSA) would
select every cached token anyway. `build_qsa_top_k` keeps `min(n_kv, indexer_top_k + ratio - 1)`
tokens (`src/models/qwen4exp.cpp:682`), and `build_layer_attn` falls back to dense attention when
there is no indexer cache (`:786`). So M2 and M3 need only the dense path, and the indexer is M7
work. Record the core of that path for one query token: given Q (24 heads × 256) after its norm
and rope, and K and V (2 heads × 256 × `n_kv` tokens), compute the masked softmax of
`Q·Kᵀ × kq_scale`, multiply by V, then apply the output gate: multiply by `sigmoid(gate)`
(`qwen4exp.cpp:830-856`). `kq_scale` is `1/sqrt(256)` unless the metadata sets
`attention.scale`. Use the non-flash path of `build_attn_mha` (`src/llama-graph.cpp`) on f32 K
and V.

- Record which query head reads which KV head (24 over 2: the broadcast of `ggml_mul_mat`), and
  cite where that is decided.
- Cases: `n_kv` of 1 (the first token), a small `n_kv` such as 7 with the query at the last
  position, and one case where a mask hides the later tokens.
- The README also records, for M3, what Strata's serve profile uses: the K/V cache type and
  whether flash attention is on. M3's parity tolerance depends on both. Find them in
  `/home/erik/Documents/gits/Strata/strata-iq3_s.json` and Strata's defaults, and cite them.
- Generator and test placement as in T-082.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte.
- The README cites the source lines of every step, the head mapping, and the profile's cache type
  and attention path.

## T-085: Gated dense attention reference op
status: done

The op behind T-084's golden. `src/ops/attention.zig` computes one query token over `n_kv`
cached tokens: scores `Q·Kᵀ × scale` with the KV head mapping of T-084's README, a masked
softmax (with the max subtracted, as ggml's `soft_max` does), the weighted sum of V, and the
`sigmoid(gate)` multiply. The caller passes scratch for the scores. No allocation.

### Acceptance
- Every case of T-084's golden matches, bit for bit or within a ULP bound that the report
  justifies.
- Unit tests cover: `n_kv = 1` returns V times the gate, a masked token has no effect, and equal
  scores average V.

## T-086: Golden data for the hyper-connection mix and combine
status: done

Every block wraps its mixer and its FFN in hyper-connections. The residual is 4 streams of 2560
(`hyper_connection.count`, low rank 320). Record `build_hc_mix` (the non-fused path,
`src/models/qwen4exp.cpp:267-321`) and `build_hc_combine` (the non-fused path, `:323-350`) for
one token, with the real weights of `blk.0.hc_attn_*`. The mix does a grouped RMSNorm per stream
times `hc_attn_norm`, then a down projection, `silu(x / 4)`, an up projection, then gates each
stream with `sigmoid(gate)` and averages the 4 streams. It also outputs the `inject` projection.
The combine adds the block output to each stream, scaled by `2 × sigmoid(inject / 4)`.

- The projection weights are megabytes, too large for a golden. Record the values at the stage
  boundaries instead: the normed streams, the result of each `ggml_mul_mat`, the mixed vector,
  `inject`, and the combine's output. The op is tested on the elementwise steps between the
  matvecs, and T-058 already covers the matvecs.
- Also record the final mixer (`:448-452`), which has no inject and acts as the model's output
  norm.
- Generator and test placement as in T-082.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte.
- The README cites each step, and the order in which the 4 streams are summed.

## T-091: One ULP comparison harness for every golden op test
status: done

Refactoring (hotspots and four retros: T-080, T-082, T-083, T-085). Six golden test files each
define their own copy of the same harness: `ulp_order`, `ulp_difference`, `within_ulp_bound`,
a `Report`/`UlpReport` struct and `worst_ulp_difference` (`swiglu_test.zig`, `mrope_test.zig`,
`router_test.zig`, `gdn_step_test.zig`, `dense_attn_test.zig`, `hc_mix_test.zig`, and any
golden test file added since). Each new op copies it again, and with it the same defects: a
`print` behind `if (report.worst_ulp > <op>_ulp_max)` that can never run because an assert or `expect` fires first (T-079, T-080 nits),
and `Report` fields nobody reads (T-086 nit).

Move one copy into `tests/golden/compare.zig`, which already holds `f32_at`, `f32_values`,
`unwritten` and `count_differences` for the whole area:

- `pub fn ulp_difference(made: f32, golden: f32) u32` (with `ulp_order` private or public, as
  the tests need) and `pub const Report = struct { worst_ulp: u32, worst_index: u32,
  differing_elements: u32 }`.
- `pub fn worst_ulp_difference(made: []const f32, golden: []const u8) Report`. When it reports
  anything it prints *before* any assertion, so a drifting element is named. The bound is the
  caller's: each test keeps its own `<op>_ulp_max` constant and its comment, and compares
  `report.worst_ulp` against it after the call.
- Each of those files calls these and deletes its copy. A test that pins `worst_index` or
  `differing_elements` keeps pinning it; a test that pins neither does not need to.

Keep every bound, measured literal and expected value unchanged: this task moves code, it does
not re-measure anything.

### Acceptance
- `grep -n 'fn ulp_order\|fn ulp_difference\|fn worst_ulp_difference' tests/golden/` finds only
  `compare.zig`.
- `zig build test` runs the same number of tests or more, and every golden test that failed on a
  flipped golden bit before still fails (the report shows one flipped bit per file, measured in
  a scratch copy).
- Tests in `compare.zig` cover `ulp_difference` across -0.0/+0.0 (1), adjacent floats (1),
  a sign change, and a NaN against a finite value (over two billion).
- `usize_count` does not rise.

## T-092: One table for the golden op set
status: done

Refactoring (hotspots: `tests/golden/ops_test.zig` changed in 11 of the last 20 tasks,
`tests/golden/sample.zig` in 8, both coupled to `build.zig`; retros of T-082 and T-084). A new
golden op file today is registered by hand in `tests/golden/gen/run.sh`, `build.zig`'s
`golden_modules`, an `op_id_*` constant in `sample.zig` or in the op's own test file,
`ops_test.zig` (an `@embedFile`, a length assert, a term of the byte total, README needles),
and a byte total typed into a C `printf` (`tests/golden/gen/hc_mix.c:569`, "2 837 244 bytes in
all") that the README then repeats. T-084 needed four rounds because one of these was missed.

Put the set in one table, `tests/golden/ops/ops.zig` or a file beside `compare.zig` (reached by a
relative `@import`, see "A file belongs to one module" in `AGENTS.md`). Each entry has the op's
name, its `op_id`, its embedded bytes and its expected length. Then:

- `ops_test.zig` checks the lengths, the byte budget and the README needles with one loop over
  the table, and no longer names any op file itself.
- Every `op_id_*` constant (`sample.zig`, `router_test.zig`, `conv1d_test.zig`,
  `gdn_step_test.zig` and the rest) is read from the table.
- The README's byte total is computed, not typed: `run.sh` sums the `.bin` sizes it just wrote
  (`wc -c` or `stat`) and writes that sentence, and no generator prints a total any more.

### Acceptance
- Adding a golden op means a row in the table, a name in `run.sh`'s `ops_gen` list and a row in
  `build.zig`'s `golden_modules`, and no change to `ops_test.zig` or `sample.zig`. The report
  lists the places, checked by `grep`ping a new op name through the tree.
- `grep -rn '2 837 244\|2_837_244' tests/` finds one owner at most (the generated README).
- `bash tests/golden/gen/run.sh` still reproduces every `.bin` byte for byte (show the
  sha256s before and after), and the README differs only in the generated total sentence, if at
  all.
- `zig build test` passes with the same test count or more.

## T-093: `run.sh` writes the goldens into an output directory
status: done

Prerequisite for a `golden_regen_ok` fitness function (retros of T-077, T-062, T-084): a gate
that regenerates every golden in a scratch directory and compares it with the committed tree.
Today `tests/golden/gen/run.sh` writes straight into `tests/golden/ops/` and
`tests/golden/quant/`, and it truncates `tests/golden/ops/README.md` before the generator loop,
so a generator that aborts leaves a damaged committed file (T-084). A `"wb"` open before a
`return 1` in `ops_common.h` does the same to a `.bin` (T-077 nit).

- `run.sh --out DIR` writes the whole generated tree (`ops/*.bin`, `ops/README.md`,
  `quant/*.bin`, `quant/README.md` if any) under `DIR` with the same relative paths. Without
  `--out` it behaves as today.
- In both modes everything is generated into a temporary directory first and copied into place
  only after every generator exited 0. A failing run leaves the destination unchanged and exits
  non-zero, naming the generator that failed.
- Compiled objects stay cached where they are cached today, so a second run is as fast as now.

### Acceptance
- `bash tests/golden/gen/run.sh --out "$TMPDIR/golden" && diff -r "$TMPDIR/golden/ops"
  tests/golden/ops && diff -r "$TMPDIR/golden/quant" tests/golden/quant` is silent; the report
  shows it and the wall time of a warm run.
- With one generator made to fail (in a scratch copy), `git status --porcelain tests/golden/` stays
  empty after `run.sh` with and without `--out`, and the exit status is non-zero.
- The T-077 nits in T-090 about `ops_common.h` opening `<op>.bin` too early are fixed here, and
  the report says so (T-090 then drops them).

## T-094: Explicit integer sizes in the golden test files
status: done

`usize_count` went from 0 to 189 in five tasks (T-082 to T-086), all of it in
`tests/golden/gdn_step_test.zig`, `tests/golden/dense_attn_test.zig` and
`tests/golden/hc_mix_test.zig`, copied from one file to the next. `src/` has none. TigerStyle prefers explicitly sized integers, and `usize` belongs only
where std forces it at an API boundary. `explicit-int-sizes` is now a gate (`no_increase`), so
this task brings the count back down and keeps it there.

Replace each `usize` in those files (and in any golden test file added since) with `u32` or
`u64`, whichever the value's range calls for, and convert with `@intCast` at the one place a
slice index or std API needs `usize`. Do not change any value, bound or expected result.

### Acceptance
- `usize_count` is 0, or each remaining site is listed in the report with the std API that forces
  it.
- `zig build test` passes with the same test count.

## T-087: Hyper-connection reference ops
status: done

The ops behind T-086's golden. `src/ops/hyper.zig` provides the grouped norm, the gate and mean
step of the mix, and the combine. Each is a separate function that the model layer will call
around the matvecs. They match T-086's stage boundaries, so each can be tested alone.

### Acceptance
- Every stage of T-086's golden matches, bit for bit or within a ULP bound that the report
  justifies (`exp` in `sigmoid` and `silu`).
- Unit tests cover: an all-zero inject makes the combine a plain residual add (the comment at
  `qwen4exp.cpp:331` says so), and 4 equal streams mix to that stream gated.

## T-088: Golden data for the PLE n-gram row lookup
status: done

The model's per-layer embedding (PLE) gathers 16 rows per token from the 28.8 GB second shard.
Which rows it gathers is pure integer arithmetic over the token ids: n-grams of the previous
tokens, multiplied by the layer multipliers, combined with xor, taken modulo each head's vocab
size, plus the head's offset. Sequence starts are padded with the EOS token. See
`src/models/qwen4exp.cpp:1038-1130` and the metadata read at `:65-126`. Record token sequences
and the row indices Strata computes for them. No weights are needed.

- Cases: a sequence shorter than the n-gram size (padding), a long one, and token ids near the
  vocabulary's top.
- Every metadata value used (n-gram size, heads per n-gram, the multipliers, head offsets and vocab
  sizes, the EOS id) is read from the GGUF and cited. The multipliers and per-head arrays are
  recorded in the golden itself, so the test does not read the model.
- Generator and test placement as in T-082. If this is simpler in C without ggml, call Strata's
  function or port it into the generator, and say which.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte.
- The README cites the source lines and every metadata value.

## T-089: PLE n-gram row lookup reference op
status: done

The op behind T-088's golden. `src/ops/ple_rows.zig` computes the 16 row indices of one token
from that token and the tokens before it, given the PLE parameters as a struct that the model
area fills from the metadata. It uses integer arithmetic only, with the overflow behaviour of
Strata's `uint64_t` (wrapping multiply, xor, modulo), written explicitly with Zig's wrapping
operators.

### Acceptance
- Every case of T-088's golden matches exactly.
- Unit tests cover: the first token of a sequence (padding), every index stays inside its head's
  range, and the largest token id.

## T-067: Move the quant test fixture out of `src/quant/dequantize.zig`
status: done

`src/quant/dequantize.zig` is the top hotspot of the last 20 tasks (8 tasks, 841 lines now). It
changes together with `src/main.zig` and `tests/golden/dequantize_test.zig` in five tasks each. About
300 of its lines are a test fixture inside a product file: the byte-map constants from
`attn_name` to `fixture_file_bytes`, `write_fixture_data`, `build_fixture_file`, `Fixture`,
`parse_fixture`, `unwritten` and the `expect_*` helpers, plus the `dequantize_rows` tests that
use them. That forced T-055's scope to say "only the test blocks of `dequantize.zig`", and its
seven `limit` mutants of fixture constants come back as `invalid` in every mutation run of the
file.

- Move the fixture to `src/quant/testing.zig`, the pattern `src/gguf/testing.zig` already uses:
  a file only tests import, registered from `src/quant.zig`'s test block. Its helpers keep their
  `/// Test helper` comments, so the mutation tool leaves them alone.
- Move the `dequantize_rows` tests that are built on the fixture with it, or next to it; the
  planner decides which, and says why.
- Move the code; do not rewrite it. Every test keeps its name and its body.
- Do not merge it with `src/gguf/testing.zig` or with `src/model/config.zig`'s `build_fixture`.
  All three already build through `gguf/builder.zig`, and their shapes differ (T-060 proposal 5,
  decided).

### Acceptance
- `zig build test` passes with the same `tests` count.
- `src/quant/dequantize.zig` holds `dequantize`, `dequantize_rows` and the tests that need no
  fixture, and is at least 250 lines shorter.
- A mutation run of the file, `fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/dequantize.zig`,
  plants no mutant in fixture code and leaves no unclaimed survivor.
- Only `src/quant/`, `src/quant.zig` and `tests/equivalent_mutants.jsonl` change.


## T-068: Kill or claim every surviving mutant in the GGUF cursor, header and tensor types
status: done

The `no-surviving-mutants` gate mutates only the lines a task changes. These files were written
before the statement-delete, limit, guard-swap, shift, mask and endian operators existed
(`8fff92a`), so those operators have never run on them. T-055 did the same for
`src/quant/dequantize.zig`; follow it.

- Run `fitness/mutate.sh . "$TMPDIR/m" HEAD src/gguf/cursor.zig src/gguf/header.zig src/gguf/tensor_type.zig` with a `timeout` of its own (about 100 s per file).
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents. A claim needs a reason a
  reader can check, not "no test reaches it".
- Also pin the shared fixture's element type (T-060 proposal 1): changing `.f32` to `.f16` in
  `src/gguf/testing.zig`'s `build_shard` passes every test today, because each test that uses the
  fixture asserts a refusal. Add one test that opens the shard through `model_files.open` and
  asserts the tensor's type and the length of its bytes. A gguf test cannot decode values: quant
  sits above gguf in the layering.
- Tests and the claims file change; product code does not, unless a survivor shows a real bug.
  Then fix the bug, and say so first in the report.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/gguf/cursor.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig`. The report quotes the
  run's summary line and lists every claim with its reason, and the evaluator checks each one.
- Only `tests/`, the test blocks of the named files and of `src/gguf/testing.zig`, and
  `tests/equivalent_mutants.jsonl` change (or the product fix the report names).


## T-095: One list of golden test modules, and one case-record prefix
status: done

Two pieces of the golden test area still have to be edited by hand for every new golden op, and
the hotspot report shows it: `build.zig` changes together with `tests/golden/ops_test.zig` and
`tests/golden/sample.zig` in 7 of the last 20 tasks, and `dense_attn_test.zig`, `gdn_step_test.zig`
and `hc_mix_test.zig` (5 tasks, 700-1 000 lines each) top the churn table. The M3 layer goldens
will copy whatever pattern is here, so fix it before they start (T-092 proposal 4, T-094
proposal 3).

1. **The module list.** `build.zig`'s `golden_modules` (`build.zig:77-91`) lists every
   `tests/golden/*_test.zig` by hand with a `takes_ops` flag. Give the list one owner, so a new
   golden test is one new file plus at most one row next to the op's own table entry
   (`tests/golden/ops_table.zig`). For example, every golden test module may get the `ops`
   module, or the list may come from a table that `build.zig` imports. Choose what keeps the
   `registered-files` and `referenced-files` gates meaningful: a test file that no root reaches
   must still fail them.
2. **The case record.** `dense_attn_test.zig:143`, `gdn_step_test.zig:72` and
   `hc_mix_test.zig:103` each declare a private `const Case` that starts with the same
   `first_byte: u64, last_byte: u64`, and each walks it with its own copy of the byte-range
   check. Move the shared part, the fields and the walk, into `tests/golden/compare.zig` or
   `sample.zig`, whichever already owns the byte ranges, and leave only the op-specific fields
   in each test file.

No test may lose a check: every assertion a golden test makes today is still made, against the
same bytes.

### Acceptance
- Adding a golden op test needs no edit to `build.zig` beyond at most one row, and the plan shows
  this with the diff a hypothetical new op would need.
- No `tests/golden/*_test.zig` declares `first_byte`/`last_byte` fields of its own or its own copy
  of the byte-range walk.
- `zig build test` runs the same number of tests or more, and `golden-regen` still passes.
- `registered-files` and `referenced-files` still fail for a golden test file nothing reaches
  (the plan shows the probe: add an unreferenced `tests/golden/probe_test.zig` and see the gate
  fail).

## T-096: Adding a `Config` field changes one table, not four pinned counts
status: done

Milestone M3. Split out of the first T-096 (model configuration for every layer), whose planner
timed out twice: every new `Config` field also moves four hand-pinned numbers, so the next two
tasks (T-106, T-107) would each pay for them. Make them follow from the tables they count:
- `assert(@typeInfo(Config).@"struct".field_names.len == 25)` (`src/model/config.zig:149`) and
  the "25 reads" in the comments around `from_metadata`;
- `fixture_entry_count = 26` (`src/model/config.zig:333`) and the fixture's byte arithmetic in the
  test near `:468-475` (`1_184`), which must come from `fixture_specs`, not from a constant;
- `print_config` (`src/cli/inspect.zig:132-145`) prints every `Config` field and counts them. Give
  it an explicit list of the fields `app inspect` prints today, in today's order, so a field added
  later (an array such as `[4]u32` included) changes neither the output nor this function, and
  `fitness/holistic/inspect.expected` (`real-model-inspect`) stays byte-identical.

No new field and no new metadata key in this task.

### Acceptance
- A scratch probe in `$TMPDIR` that adds one `u32` field to `Config` and one entry to
  `fixture_specs` compiles and passes `zig build test` with no other edit; the plan shows it.
- `app inspect` on the real model prints exactly what it prints today.

## T-106: Layer kinds and the PLE scalars in the model configuration
status: done

Milestone M3. Needs T-096. Add to `Config` what the layers need beyond what it reads today (it
already has the MoE, DeltaNet, hyper-connection and attention sizes):
- `layer_kind(il)`: DeltaNet or attention. Port Strata's rule (`qwen4exp.cpp:127-135`): with no
  `attention.recurrent_layers` key (the real model has none), layer `il` is recurrent unless
  `(il + 1) % full_attention_interval == 0`; an interval of 0 is an error naming the key. A file
  that has the `recurrent_layers` key is refused with an error naming it (not supported yet).
- The PLE scalars, read when the file has the `ple.layers` key (`qwen4exp.cpp:64-102`):
  n-gram size, heads per n-gram, conv kernel, EOS token id, the optional image token id (EOS when
  absent), and `embedding_length_per_layer_input`; the derived head count
  `(ngram_size - 1) * heads_per_ngram`, with Strata's range checks (`:97-102`). The array keys
  (`ple.layers` itself, head offsets and vocab sizes, layer multipliers) are T-107's.

Only the keys this task reads: no array reader, no builder change.

### Acceptance
- Every new field is read from the synthetic fixture, and each missing or out-of-range key fails
  with an error naming it.
- Tests pin `layer_kind` for a 4-layer and an 8-layer config. A probe in `$TMPDIR` on the real
  model shows attention at layers 3, 7, ..., 47 and DeltaNet everywhere else (36 layers).

## T-107: The model configuration's array keys, and where PLE injects
status: done

Milestone M3. Needs T-106. Read the array-valued keys Strata reads (`qwen4exp.cpp:31` and
`:64-125`), checked when read:
- `rope.dimension_sections`: 4 `int32`, the last 0 on the real model (11, 11, 10, 0);
- `ple.layers`: exactly one layer, below `block_count` (Strata refuses more), and
  `injects_ple(il)` from it;
- `ple.head_offsets` and `ple.head_vocab_sizes` (`uint64` in the file, one per PLE head) with
  Strata's int32 range check per head (`:115-121`), and `ple.layer_multipliers` (one per n-gram
  position).

The fixture writer cannot write an integer array yet: add one to `src/gguf/builder.zig`, with
tests, beside `add_string_array`. The parser already reads arrays.

### Acceptance
- Each array is a `Config` field read from the synthetic fixture. A wrong element type, a wrong
  length, or a value out of range fails with an error naming the key.
- `injects_ple` is true for exactly the layers Strata's `is_ple` sets: a probe on the real model
  in `$TMPDIR` shows which layer that is (layer 1), and that it is a DeltaNet layer.
- `app inspect`'s output does not change.

## T-097: Bind a layer's weights by name
status: done

Milestone M3. Add `src/model/weights.zig`: typed structs whose fields are the tensors one layer
uses, each an `ops.Tensor` view into the memory-mapped shards. Resolve them by name (`blk.N.*`)
and check their shapes against the config (T-106, T-107). Needs T-107. Keep one struct per concern: the DeltaNet mixer,
the attention mixer, the FFN (router, expert stacks, shared expert and its gate), the two
hyper-connection mixes, and PLE. A `Model` also binds `token_embd`, `output` (the tied
`token_embd` when `output` is absent) and `hc_head_*`.

The names and shapes are in Strata's `load_arch_tensors`
(`third_party/strata-llama/src/models/qwen4exp.cpp:150-259`). Reading a tensor reads nothing:
binding only resolves offsets.

### Acceptance
- Binding a synthetic GGUF of two layers (one DeltaNet, one attention, built with the GGUF test
  builder) yields every field. A missing tensor and a misshaped tensor each fail with an error
  naming the tensor and the layer.
- The plan shows binding all 48 layers of the real model succeeding (a probe in `$TMPDIR`
  through the product's own API), and how long it takes. Binding must not read tensor data.
- No `std.mem.eql` chain over names in a hot path: names are resolved once, at bind time.

## T-098: The layers' glue ops: L2 norm, gated RMSNorm, softplus and the sigmoid gates
status: done

Milestone M3. The small elementwise steps the layers need between the M2 ops. Port each from
Strata, operation for operation, with the epsilon in the same place:
- the L2 norm of DeltaNet's q and k (`build_gdn_l2_norm`, in Strata's delta-net base graph);
- the gated RMSNorm after the recurrent step (`build_norm_gated`, `qwen4exp.cpp:476`);
- softplus and the decay of DeltaNet's dt/alpha/beta gates (`build_layer_attn_linear`,
  `qwen4exp.cpp:861`);
- the PLE gate `sigmoid(sign(s) * sqrt(clamp(|s|, 1e-6, inf)))` (`build_ple`,
  `qwen4exp.cpp:1206`).

Put them in `src/ops/`, one concern per file.

### Acceptance
- Unit tests pin each op on hand-computed values, including zero and negative inputs, an input
  whose L2 norm is 0 (show what Strata does there), and softplus of large and very negative
  inputs (no overflow).
- Each function cites the Strata line it ports.

## T-108: Move the config fixture and tests out of `src/model/config.zig`
status: done

`src/model/config.zig` is the top hotspot of the last 20 tasks (3 tasks, 1,861 lines changed,
2,383 lines now). Only about 600 of those lines are product code. From `const Spec = struct`
(line ~599) to the end, it is the synthetic-GGUF fixture (`fixture_specs`, `array_specs`,
`Fixture`, `build_fixture`, `write_entry`, `write_array_entries`, `parse_fixture`, the byte-map
constants) and the tests built on it. Every task that adds a config key regenerates the whole
file: T-107's plan reproduced 2,164 lines to add about 220. This is the same move T-067 made for
quant.

- Move the fixture to `src/model/testing.zig`, a file only tests import, as
  `src/quant/testing.zig` and `src/gguf/testing.zig` do. Its helpers keep (or get) their
  `/// Test helper` comments, so the mutation tool leaves them alone.
- Move the tests that use the fixture to `src/model/config_test.zig`. Tests that need no fixture
  may stay next to the code they test; the planner decides which, and says why.
- Register both files in `src/model.zig`'s test block.
- Move the code; do not rewrite it. Every test keeps its name and its body. The test-only imports
  of `config.zig` (`gguf_builder`, `gguf_tensor_info`, `gguf_header`) move with it.
- A private name the tests need becomes `pub` in `config.zig`, and only that.
- Do not touch `src/model/weights.zig`; its own fixture is a later task.

### Acceptance
- `zig build test` passes with the same `tests` count as the base.
- `src/model/config.zig` is at most 700 lines and holds no `test` block that uses the fixture,
  and no fixture declaration.
- A mutation run of the file, `fitness/mutate.sh . "$TMPDIR/m" HEAD src/model/config.zig`, plants
  no mutant in fixture code and leaves no unclaimed survivor.
- Only `src/model/`, `src/model.zig` and `tests/equivalent_mutants.jsonl` change.

## T-109: One `Config.validate` that every consumer of a `Config` can rely on
status: done

`Config` is documented as a plain struct a caller may build by hand (`config.zig:33`), but its
range checks run only inside `from_metadata`: the PLE head ranges (`check_ple_head_ranges`), the
PLE lengths and counts, and the three relations of the private `validate`. So every consumer that
indexes an array by a config count, or multiplies counts into a dimension, has to repeat those
guards or panic. T-097's `Binder.derived()` (`src/model/weights.zig`) repeated part of them, and
both nits of its approval are the part it missed. Measured at T-097's base: a hand-built `Config`
with PLE `head_count = 100` panics with `index out of bounds: index 64, len 64`, and
`head_offsets[0] = maxInt(u64)` panics with `integer overflow`. The MoE, DeltaNet and PLE tasks
ahead (T-100 to T-103) all consume a `Config`, so settle this before them.

- Make `pub fn validate(config: *const Config) Error!void` the one place every relation and range
  of a `Config` is checked: the three relations it checks today, plus every check
  `from_metadata`'s helpers make on values after they are read (PLE head count against the array
  lengths, head ranges, ngram size, PLE layer index against `block_count`). Checks of the file's
  shape (a missing key, a wrong type, a value no `u32` holds) stay where they are.
- `from_metadata` calls it last, as now, so a `Config` it returns has passed it.
- `weights.zig`'s binder calls `validate` before `derived()` prices anything, and drops each guard
  of its own that `validate` now covers. It keeps `dimension_range` and `product`: those price a
  tensor, which is the binder's concern.
- Every operating error stays an error; no new `@intCast` on a config count without a guard
  before it.

### Acceptance
- Tests build a `Config` by hand (no GGUF), call `validate`, and get the named error, never a panic,
  for each check: the two measured inputs above, PLE `head_count` one past the arrays, a head
  range whose sum wraps `u64`, a PLE layer at `block_count`, and each of today's three relations.
  A valid hand-built `Config` passes.
- `derived()` on a `Config` that `validate` refuses is never reached in the binder; a test shows
  the binder answering `validate`'s error.
- The two T-097 nits in T-090 (`ple_dim` and `ple_conv_kernel` priced with a bare `@intCast`) are
  fixed by this task; say so in the report, and T-090 drops them.
- Only `src/model/` and `tests/equivalent_mutants.jsonl` change.

## T-110: Fix the nine bad source citations
status: done

`fitness/citations.sh . /home/erik/Documents/gits/Strata` reports 9 bad citations, all of them
older than the gate that now stops the count rising (`citations-never-grow`). Fixing them brings
that gate's floor to 0, so every later bad citation fails it.

```
src/ops/delta_net.zig:43             ggml/src/ggml-cpu/ops.cpp:1479-1488   line 1479 is blank
src/ops/hyper.zig:15                 qwen4exp.cpp:284                      line 284 is blank
src/ops/ple_rows.zig:39              src/models/qwen4exp.cpp:94            line 94 is blank
src/ops/rope.zig:119                 ops.cpp:6063-6080                     line 6080 is blank
tests/golden/gdn_step_test.zig:173   ggml/src/ggml-cpu/ops.cpp:1479-1488   line 1479 is blank
tests/golden/gen/dense_attn.c:334    ggml/src/ggml-cpu/ops.cpp:5645-5683   line 5645 is blank
tests/golden/gen/dense_attn.c:549    ggml/src/ggml-cpu/ops.cpp:5645-5657   line 5645 is blank
tests/golden/gen/gdn_step.c:100      src/models/qwen4exp.cpp:912-913       line 912 is blank
tests/golden/ops/README.md:428       ggml/src/ggml-cpu/ops.cpp:5645-5657   line 5645 is blank
```

For each one, read the cited lines and the sentence that cites them, and point the citation at the
lines that say what the sentence claims. Where a short name (`ops.cpp`, `qwen4exp.cpp`) matches two
files in the reference trees, write the longer path that names one. Change nothing but citations:
if a sentence turns out to be false, fix the sentence too and say so in the report.

### Acceptance
- `fitness/citations.sh` reports `bad 0`, and `citations_bad` is 0.
- The report lists each citation before and after, with the line the new one points at.
- Only comment and Markdown lines change; `tests/golden/gen/*.c` changes leave the golden files
  byte-identical (`golden-regen` passes).

## T-111: Find why `hc_mix_test` fails in ReleaseSafe
status: done

T-107's retro measured `zig build test -Doptimize=ReleaseSafe` failing at that task's base:
`hc_mix_test`'s golden comparison is off by up to 5 ULP against its ±1 limit. The same test passes
in Debug, which is all the fitness gates run. The golden values come from ggml's CPU code, so a
mode that changes our float results (fused multiply-add, vectorized reduction order, a different
`exp`) means either the op is not computing what ggml computes, or the bound only holds by luck in
Debug. Later tasks will run the model in ReleaseFast, where the same drift would look like a
wrong layer.

- Reproduce it at this task's base, in ReleaseSafe and ReleaseFast. Name every golden test that
  fails in either mode, not only `hc_mix_test`.
- Find the cause for each: which operation's result differs between modes, and why (a fused
  `@mulAdd` the optimizer forms, a reduction it reorders, a library function it swaps).
- Fix it so the op computes the same arithmetic in every mode, as ggml's scalar path does (for
  example, an explicit order of operations, or `@setFloatMode(.strict)` in that function), without
  loosening any ULP limit. If a limit truly has to change, stop and ask in
  `factory/questions/T-111.md` with the measurements.

### Acceptance
- `zig build test` passes in Debug, ReleaseSafe and ReleaseFast. The report quotes all three.
- The report names the cause of each failure, with the measured ULP difference before and after.
- No ULP limit changes.

## T-119: `Config.validate` checks the PLE head count against the n-gram counts
status: done

From T-109's review. `validate` bounds `ple.head_count` by the arrays' length but never checks it
against the two counts it is derived from, `(ngram_size - 1) * heads_per_ngram`, so a hand-built
`Config` can carry an inconsistent set (T-109's own baseline fixture does). T-100 to T-103 will
index arrays by these counts and must be able to trust `validate`. Separately,
`check_ple_head_ranges` is `pub` and asserts `head_count <= head_offsets.len`: a caller that
reaches it without `validate` gets a panic instead of an error, the class T-109 set out to end.

- `validate` refuses a PLE block whose `head_count` differs from
  `(ngram_size - 1) * heads_per_ngram`, with an error of its own, after the `ngram_size` guard
  (so the subtraction cannot underflow) and before any walk of the per-head arrays.
- `check_ple_head_ranges` either answers `PleHeadCountInvalid` for a head count past the arrays'
  length, or stops being `pub`. Choose by its callers (`grep -rn check_ple_head_ranges src`): if
  nothing outside `config.zig` needs it, make it private.
- Fix fixtures that carry an inconsistent set, so each states a real model shape.

### Acceptance
- A hand-built `Config` with `head_count` one more and one less than the derived count is refused
  with the new error; one that matches passes. A `Config` with `ngram_size` 0 or 1 still answers
  `PleNgramSizeInvalid`, not the new error.
- No input reaches a panic in `check_ple_head_ranges`: either a test shows the error, or the
  function is no longer `pub`.
- `app inspect` on the real model is unchanged (`real-model-inspect` passes).

## T-120: Move the weight binder's fixture and tests out of `src/model/weights.zig`
status: done

`src/model/weights.zig` (1,543 lines) is the third hotspot, and `Binder.derived` is 69 lines
against TigerStyle's fixed 70-line cap: the next tensor M3 prices will break that gate. Do for this
file what T-108 did for `config.zig`.

- Move the test fixture builders (`fix_*`) and the `test` blocks into
  `src/model/weights_test.zig`, registered in `src/model.zig`'s test block, with shared helpers in
  `src/model/testing.zig` where `config_test.zig` already keeps its own.
- Split `derived` into named steps (for example one per group of tensors it prices) so that no
  function is over 50 lines, without changing what it computes.
- Move code without rewriting it: comments that move stay as they are (T-114 sweeps them).

### Acceptance
- `src/model/weights.zig` holds no `test` block and no `fix_*` function; the moved tests all run
  (`tests` does not fall) and pass.
- No function in `src/model/weights.zig` is longer than 50 lines.
- Only `src/model/` and `src/model.zig` change; `app inspect` on the real model is unchanged.

## T-112: Comments in `src/ops/`, part 1: fewer, and cite functions, not lines
status: done

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the first half of `src/ops/` to that standard. Later work in this area copies its style.

Files:
- `src/ops/attention.zig`
- `src/ops/conv1d.zig`
- `src/ops/delta_net.zig`
- `src/ops/delta_net_gates.zig`
- `src/ops/hyper.zig`
- `src/ops/l2_norm.zig`
- `src/ops/norm_gated.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.

### Acceptance
- `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' <file>` prints 0 for every file listed.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.

## T-113: Comments in `src/ops/`, part 2: fewer, and cite functions, not lines
status: done

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the second half of `src/ops/` and its root to that standard. Later work in this area copies its style.

Files:
- `src/ops/matvec.zig`
- `src/ops/ple_gate.zig`
- `src/ops/ple_rows.zig`
- `src/ops/rms_norm.zig`
- `src/ops/rope.zig`
- `src/ops/router.zig`
- `src/ops/swiglu.zig`
- `src/ops.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.

### Acceptance
- `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' <file>` prints 0 for every file listed.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.

## T-114: Comments in `src/model/`: fewer, and cite functions, not lines
status: done

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings `src/model/` to that standard. Later work in this area copies its style.

Files:
- `src/model/config.zig`
- `src/model/config_test.zig`
- `src/model/testing.zig`
- `src/model/weights.zig`
- `src/model/weights_test.zig` (T-120 creates it)
- `src/model.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.

### Acceptance
- `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' <file>` prints 0 for every file listed.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.

## T-115: Comments in the golden test harness, part 1: the shared harness: fewer, and cite functions, not lines
status: done

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the shared golden harness to that standard. Later work in this area copies its style.

Files:
- `tests/golden/compare.zig`
- `tests/golden/sample.zig`
- `tests/golden/ops_table.zig`
- `tests/golden/framing_test.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.

### Acceptance
- No comment cites a line number: with string literals blanked,
  `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`
  prints 0 for every file listed. A `path:N` inside a string literal is test data (the README
  needles that pin a golden's source) and stays: this task changes no code.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.


## T-129: Comments in the golden test harness, part 2: fewer, and cite functions, not lines
status: done

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the ops, conv1d and DeltaNet-step golden tests to that standard. Later work in this area copies its style.

Files:
- `tests/golden/ops_test.zig`
- `tests/golden/conv1d_test.zig`
- `tests/golden/gdn_step_test.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.

### Acceptance
- No comment cites a line number: with string literals blanked,
  `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`
  prints 0 for every file listed. A `path:N` inside a string literal is test data (the README
  needles that pin a golden's source) and stays: this task changes no code.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.


## T-130: Comments in the golden test harness, part 3: dense attention: fewer, and cite functions, not lines
status: done

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the dense attention golden test to that standard. Later work in this area copies its style.

Files:
- `tests/golden/dense_attn_test.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.

### Acceptance
- No comment cites a line number: with string literals blanked,
  `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`
  prints 0 for every file listed. A `path:N` inside a string literal is test data (the README
  needles that pin a golden's source) and stays: this task changes no code.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.

## T-126: Split `src/model/config_test.zig` in two
status: done

`src/model/config_test.zig` is the #1 hotspot in `factory/hotspots.sh`: 1,446 lines and 54 tests,
changed by four tasks in a row. Every task that touches it pastes it whole into its plan, and
T-114's planner needed two attempts partly because of it. It holds two kinds of tests: ones that
build a GGUF fixture and parse a `Config` from it, and ones that build a `Config` by hand and test
`validate` and the derived values. Move the second kind into `src/model/config_validate_test.zig`
and register it in `src/model.zig`'s test block next to `config_test.zig`. A fixture helper both
files need goes in `src/model/testing.zig`, or stays where it is and is imported.

This is a move. Change no test, assertion or helper body, and add none.

### Acceptance
- `src/model/config_test.zig` and `src/model/config_validate_test.zig` are each under 900 lines.
- The `tests` metric is unchanged, and each of the 54 test names appears exactly once across the
  two files: `grep -h '^test "' src/model/config*_test.zig | sort | uniq -d` prints nothing.
- Every moved test is byte-identical to the base: `diff` of each test block shows only the move.
- Every gate passes, and the mutation score of `src/model/config.zig` does not fall.

## T-116: Comments in the remaining golden op tests, part 1: fewer, and cite functions, not lines
status: done

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the router, hyper-connection, SwiGLU and RMSNorm golden tests to that standard. Later work in this area copies its style.

Files:
- `tests/golden/router_test.zig`
- `tests/golden/hc_mix_test.zig`
- `tests/golden/swiglu_test.zig`
- `tests/golden/rms_norm_test.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.

### Acceptance
- No comment cites a line number: with string literals blanked,
  `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`
  prints 0 for every file listed. A `path:N` inside a string literal is test data (the README
  needles that pin a golden's source) and stays: this task changes no code.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.


## T-121: Comments in the remaining golden op tests, part 2: fewer, and cite functions, not lines
status: done

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the mRoPE, PLE row, matvec and dequantization golden tests to that standard. Later work in this area copies its style.

Files:
- `tests/golden/mrope_test.zig`
- `tests/golden/ple_rows_test.zig`
- `tests/golden/matvec_test.zig`
- `tests/golden/dequantize_test.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.

### Acceptance
- No comment cites a line number: with string literals blanked,
  `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`
  prints 0 for every file listed. A `path:N` inside a string literal is test data (the README
  needles that pin a golden's source) and stays: this task changes no code.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.

## T-127: `inspect --metadata`: print every metadata key of the real model
status: done

Planners and evaluators keep needing to know what the real shards' metadata holds. In T-114 both
roles wrote their own scratch GGUF parsers to find out, and the implementer's read an 8 MiB window
and produced the false sentence that cost a round. T-100 to T-103 index arrays by the PLE counts,
and no command prints them.

Add a `--metadata` flag to `app inspect`. With it, `inspect` prints one line per metadata key of the
first shard, in file order: `key: type = value`. A string value prints quoted. An array prints its
element type, its length and its first 8 elements: `key: [u32; 48] = 0, 1, 2, 3, 4, 5, 6, 7, ...`.
It reads through the existing GGUF parser, not a new one.

Without `--metadata`, the output is byte-identical to today's: the `real-model-inspect` gate
compares it with `fitness/holistic/inspect.expected`. Once this lands, the humans pin the
`--metadata` output as a second holistic file.

### Acceptance
- `app inspect --metadata` on the real model lists every key of shard 1, including
  `qwen4exp.ple.ngram_size` and `qwen4exp.ple.heads_per_ngram`. The report pastes those two lines
  and the line count.
- Tests on a synthetic GGUF from `src/gguf/builder.zig` cover each value type, an empty string, an
  empty array, an array of exactly 8 elements (no `...`) and one of 9 (with `...`).
- `app inspect` without the flag prints exactly what it printed before. `real-model-inspect` passes.
- Every gate passes.

## T-128: `error.ShapeOutOfRange` names the quantity that is out of range
status: done

The weight binder in `src/model/weights.zig` prices its tensor groups one after another
(`price_stream`, `price_attention`, `price_delta_net`, `price_experts`, `price_ple`), and
`dimension_range` and `product` return `error.ShapeOutOfRange` without saying which quantity
failed. A `Config` with two out-of-range counts is refused either way, so no test can pin the
order of the checks: T-120's evaluator reordered the five calls and every test still passed.
T-100 to T-103 add groups to this chain.

Record the failing quantity the way the binder already records `last_missing`: a field in the
binder's trace naming the dimension or product that went out of range, written on every
`ShapeOutOfRange` return path. Tests read it.

### Acceptance
- Every `return error.ShapeOutOfRange` in `src/model/weights.zig` writes the quantity first.
- One test per pricing group: a `Config` whose only bad count is in that group, expecting
  `ShapeOutOfRange` with that group's quantity in the trace.
- One test with bad counts in two adjacent groups for each pair in call order, expecting the
  earlier group's quantity (`factory/lessons.md`: a chain of n guards needs n−1 such inputs).
- Every gate passes, and the mutation score of `src/model/weights.zig` does not fall.

## T-131: An `expf` that matches the reference bit for bit
status: done

Zig's runtime `@exp` on `f32` is compiler-rt's port of musl's older `expf`
(`/usr/lib/zig/compiler_rt/exp.zig`). The golden generator links glibc 2.44's `expf` (`-lm` in
`tests/golden/gen/run.sh`), a different algorithm: T-111 measured a 1-ulp difference, which a
cancellation in the hyper-connection combine amplifies to 8,192 ulps at element 8,160 of
`hc_mix`'s combine section, and the same drift shows in `swiglu` (3 ulps) and `gdn_step` (worst
4,096). T-099 compares the whole forward pass with llama.cpp and will meet it at every layer. The
ops should compute what the reference computes, so that a tolerance measures a real difference.

Add `src/ops/exp.zig` with `expf(x: f32) f32`, and use it in place of `@exp` in every op whose
reference path calls scalar `expf`. glibc's and current musl's `expf` share one algorithm (ARM's
optimized-routines, table `exp2f_data`); Zig ships musl's table at
`/usr/lib/zig/libc/musl/src/math/exp2f_data.c` (MIT). Whether a port of it, or `@exp` in `f64`
rounded to `f32`, matches glibc on every input is a fact to measure, not to reason out: compare
each candidate with the C library on all 2^32 inputs in a scratch program in `$TMPDIR` (not a
test), and paste the count of inputs that differ.

Some reference paths call ggml's `ggml_v_expf` SIMD polynomial instead (the softmax in
`tests/golden/gen/dense_attn.c` says so). Those stay as they are in this task: name each one.

### Acceptance
- `expf` equals glibc's `expf` on every `f32` input: the report pastes the scratch program's
  count of differing inputs (0) and the command that printed it.
- Tests pin `expf` on inputs written as bit patterns: the operand at `hc_mix` element 8,160, ±0,
  the smallest and largest finite inputs, the overflow and underflow thresholds and one input on
  each side of them, a denormal result, NaN and ±inf.
- Every `@exp` on an `f32` under `src/ops/` whose reference calls scalar `expf` calls `expf`
  instead. The report lists every `@exp` that `grep -rn '@exp' src` prints with its verdict, and
  names the `ggml_v_expf` sites it left alone.
- Each changed op's golden ulp tolerance is set to its new measured worst, pinned by equality
  (`factory/lessons.md`), with the before and after worst in the report. `hc_mix`'s combine
  section falls from 8,192 ulps.
- Every gate passes, `tests-releasesafe` included.

## T-132: Split `src/model/config.zig`: reading the metadata apart from the rules of a `Config`
status: done

`src/model/config.zig` is the top churn-times-size row of `factory/hotspots.sh`: six of the last 20
tasks changed it, 3,710 lines in all, and M3's tasks (T-100 to T-103) add configuration to it.
It holds two concerns, the way T-126 found its tests do: reading a `Config` out of GGUF metadata
(`from_metadata`, the key tables, `read_ple` and the typed getters), and what a `Config` is and
what holds of one (`Config`, `Ple`, `Layer_kind`, `validate`, `layer_kind`, `is_full_attention`,
`injects_ple` and their helpers). Move the second into `src/model/config_rules.zig`, so a change
to what is read and a change to what is allowed touch different files. `config_validate_test.zig`
already tests the second concern alone.

`from_metadata` calls `validate`, so `config.zig` imports `config_rules.zig` and never the other
way: the types and the error set `validate` returns move with it (`no-import-cycles`). This is a
move. `config.zig` re-exports every public name that moved, so no caller changes. Change no
function body, and add no function.

### Acceptance
- Each moved declaration is byte-identical to the base: `diff` of each shows only the move.
- `config_rules.zig` imports nothing from `src/model/`, and every caller outside
  `src/model/config.zig` and `src/model.zig` is unchanged.
- No file changes but `src/model/config.zig`, `src/model/config_rules.zig`, `src/model.zig`
  (registration) and `tests/equivalent_mutants.jsonl` (claims that name a moved line, appended).
- The `tests` metric is unchanged, and every gate passes.

## T-099: `app forward --check`: run the model and compare it with the reference, layer by layer
status: done

Milestone M3. The harness every later M3 task is measured with. `fitness/holistic/m3/README.md`
describes the reference: one forward pass of llama.cpp's CPU `qwen4exp` graph (the same ggml
arithmetic as the M2 op goldens) for token 760 at position 0. It holds the wide residual before
layer 0 and after every layer, the experts each layer routed to with their weights, and the
logits. The files are outside the repository; the README gives their path, format and sha256.

Add `app forward --check DIR`:
1. Bind the model (T-097).
2. Look up the embedding row of the first reference token: dequantize one row of `token_embd`.
3. Build the wide residual as `hc` copies of the embedding (`qwen4exp.cpp:389-392`).
4. Run every layer that is implemented. In this task none is: each layer reports `missing`.
5. After each step, compare the residual with the reference and print one line per checkpoint
   (input, layer 0 .. 47, logits): the max absolute difference, the relative L2 error, and
   `missing` where the step does not exist yet.

With `--json`, print the same as one JSON object per line
(`{"checkpoint": "layer", "layer": 0, "max_abs": ..., "rel_l2": ...}`), so that the humans' fitness
function can read it. Position 0 only: more positions need state, which is M4.

### Acceptance
- On the real model, the `input` checkpoint matches the reference (the plan states the measured
  error), and every layer reports `missing`.
- The reader refuses a reference with the wrong size or sha256, naming the file.
- Tests cover the reader and the comparison on synthetic files, including a NaN in either side
  (it must report a failure, never a match).

## T-100: The MoE FFN for one token
status: done

Milestone M3. Port `build_layer_ffn` (`qwen4exp.cpp:988`) for one token, reusing the M2 ops:
1. The router picks 10 of 512 experts (`ops.route`).
2. Each chosen expert's gate, up and down rows go through `ops.matvec` and `ops.swiglu`.
3. The expert outputs are summed with the router weights.
4. The shared expert is added, scaled by its sigmoid gate (`ffn_gate_inp_shexp`).

Read only the 10 chosen experts' rows of the expert stacks, never the whole stack.

### Acceptance
- Unit tests on synthetic weights of a few experts, including two experts with equal scores.
- On the real model, layer 0's routing for `hc_init.bin`'s first stream (ten expert ids and ten
  weights) is pinned in a test as a regression line: our output, not the reference's. The equality
  with the reference's routing dump is T-102's (`factory/questions/T-100.md`).
- Wired into `app forward` so the next tasks can use it, even though no layer matches yet: one
  line per layer, `ffn <N> route <id> x 10`, after the input line and before the `layer` lines.

## T-101: The DeltaNet mixer for one token
status: done

Milestone M3. Port `build_layer_attn_linear` (`qwen4exp.cpp:861-987`) for one token from a zero
state: the qkv and gate projections, the causal conv1d over a zero history (`ops.conv1d`), the L2
norm of q and k, the dt/alpha/beta gates (T-098), `ops.recurrent_step`, the gated RMSNorm, and
the output projection. Keep the state in a struct the caller owns: M4 carries it between tokens.

### Acceptance
- Unit tests on synthetic weights of one small head, including a zero input.
- Wired into `app forward` for DeltaNet layers.

## T-102: One whole layer: hyper-connections around the mixer and the FFN
status: done

Milestone M3. Assemble a DeltaNet layer as Strata's layer loop does (`qwen4exp.cpp:394-443`):
1. `hc` mix with the attention weights.
2. The mixer (T-101).
3. `hc` combine.
4. `hc` mix with the FFN weights.
5. The FFN (T-100).
6. `hc` combine.

Use the M2 hyper-connection ops. `app forward` runs layer 0 for real.

### Acceptance
- **`app forward --check` reports layer 0 within tolerance of the reference.** The humans fix the
  tolerance from the measured error (the plan states it). The reference residual after layer 0
  is the target, and the input is our own embedding.
- The experts layer 0's router picks at position 0, from the FFN input this task produces, equal
  the reference's routing dump `ffn_moe_topk-0.bin` (`fitness/holistic/m3/README.md`): moved here
  from T-100, which had no FFN input to give the router (`factory/questions/T-100.md`).
- Layers 1 and 2 run too, and the plan reports their errors (PLE is missing at layer 1, so that
  one may not match yet).
- A unit test runs the whole layer on a synthetic two-stream, small-width model.

## T-133: Split `src/cli/forward.zig`, with one synthetic model-image builder
status: done

A refactoring task, with no change in behaviour. `src/cli/forward.zig` is the tree's worst
hotspot: 1,986 lines on main before T-102 (about 2,800 after it), and 2,188 lines changed over
the last 3 tasks. T-103, T-104 and T-105 each add to it next. The retros of T-101, T-100 and
T-102 all asked for this split.

1. **One synthetic model-image builder.** Move `Image_row`, `image_file` and the `image_*` row
   builders out of `forward.zig` into `src/model/testing.zig`, beside `build_fixture`. Make them
   one builder that writes metadata, tensor infos and aligned tensor data. Drive
   `src/model/weights_test.zig`'s `fix_file` from it too, and delete that file's own writer.
   (`src/quant/testing.zig:build_fixture_file` stays: `quant` is below `model`.)
2. **Tests apart from the command.** Move `forward.zig`'s tests, and the capture fixtures they
   use, into `src/cli/forward_test.zig`, as T-108, T-120 and T-126 did for their files.
3. `forward.zig` keeps the command, the walk and the report. If it is still over 1,000 lines,
   the plan proposes where the report splits off.

### Acceptance
- No behaviour change: on the real model, `app forward --check` prints the same bytes before
  and after. The plan pastes both outputs.
- `forward.zig` is under 1,000 lines and holds no GGUF writer. The tree has one synthetic
  model-image writer in `src/model/`, and the `quant` fixture.
- The test count does not drop, and every gate passes.

## T-140: Replace the asserts that restate a guard
status: done

The fitness row `no-guarded-asserts` (advisory) lists asserts that are the exact complement of an
`if (condition) return ...;` guard just above them, such as `if (count > limit) return
error.TooMany;` then `assert(count <= limit);`. They can never fire, so they test nothing; they
only keep `assert_density` above its floor. On main there were 4: `src/gguf/file.zig`
(`read_alignment`) and `src/model/config_rules.zig` (`validate` twice, `layer_kind`).

For each assert the row lists when this task starts: delete it, or replace it with an assert that
can fire. A good replacement is a postcondition on what the function computes or returns, or a
precondition its caller must keep. Do not swap it for another restatement the analyzer cannot
see (a guard's condition with its operands reworded is still a restatement).

### Acceptance
- `guarded_asserts` is 0, and `assert_density` stays at 2 or above.
- Each replacement assert names, in the plan, an input or state that would make it fire.
- After this task, the humans make `no-guarded-asserts` a gate.

## T-134: Golden data for ggml's matvec in every format the model uses
status: done

Milestone M3; see "Tolerance" in `fitness/holistic/m3/README.md`. Our `ops.matvec` dots
dequantized rows in f64. ggml first quantizes the input vector to the format's `vec_dot_type`
and dots in integers. `tests/golden/ops/README.md` measured that gap at up to 9.4 % per row, and
T-102 measured 1 % at layer 0 and a swapped expert pair. T-134 to T-138 port ggml's arithmetic,
so the product computes what the reference computes. This task writes the goldens. It adds no
code to `src/`.

- `tests/golden/gen/matvec.c` records `ggml_mul_mat` for Q4_K, Q6_K, IQ3_S, IQ4_XS and BF16.
  Add a case for every other format the model's tensors use: IQ4_NL, IQ3_XXS, IQ2_S, Q2_0, Q5_K,
  Q8_0, F16 and F32 (`app inspect` lists the tensors; take real rows). A format whose tensors
  are short gets the rows it has.
- For every case, also record the input vector **as ggml quantized it**: the `vec_dot_type`
  blocks that `from_float` in that type's CPU traits writes. Then T-135 can test the quantizer
  apart from the dot.
- Keep the existing flags and pins (`run.sh`: x86-64 baseline, `-ffp-contract=off`).

### Acceptance
- Running `tests/golden/gen/run.sh` again reproduces every file under `tests/golden/` byte for
  byte.
- The table in `tests/golden/ops/README.md` lists every format the model uses, with its
  `vec_dot_type` and the largest relative difference between ggml's output and the exact one.
- The framing test reads the new layout, and the existing `matvec_test.zig` still passes.

## T-135: Quantize the input vector as ggml does: Q8_K and Q8_0
status: done

Milestone M3. Port the two quantizers ggml-cpu runs on a matvec's input vector: Q8_K's and
Q8_0's `from_float`, on the path T-134's goldens pin (no SIMD). Put them in `src/quant/`, next to
the formats' dequantizers. Cite each ported function once.

Be careful with the arithmetic. Copy ggml's order of operations: the reciprocal it multiplies by,
the round-to-nearest it uses, and how the Q8_K block's sums of 16 are formed. Layouts: a Q8_K
block is an f32 scale, 256 `i8` and 16 `i16` sums; a Q8_0 block is an f16 scale and 32 `i8`.
No allocation: the caller owns the output.

### Acceptance
- For every case in T-134's goldens, the quantized input equals ggml's byte for byte.
- Unit tests cover an all-zero block (scale 0), a block whose largest magnitude is negative,
  values that round to exactly ±127, and an input whose length is not a whole block (refused
  with an error).

## T-136: ggml's dot product for the K-quants, Q8_0, Q2_0 and the float formats
status: done

Milestone M3. One row of a weight format dotted with one quantized input row, as ggml-cpu's
`vec_dot` for that format computes it on the path the goldens pin: integer sums per block,
scaled in ggml's float order. Formats: Q4_K, Q5_K, Q6_K (input Q8_K); Q8_0, Q2_0 (input Q8_0);
and BF16, F16, F32. ggml converts the input to BF16 or F16 first for those two formats; find
which accumulator type ggml uses. Put the dot products in `src/ops/` (the plan picks the files).
Cite each ported function once.

### Acceptance
- For each of these formats, the T-134 input, quantized by T-135 and dotted row by row, equals
  ggml's golden output bit for bit.
- Unit tests cover one block, the last block of a row, and a row of several blocks.

## T-137: ggml's dot product for the IQ formats
status: done

Milestone M3. As T-136, for IQ4_NL (input Q8_0) and IQ4_XS, IQ3_XXS, IQ3_S and IQ2_S (input
Q8_K). Use the grids and sign tables in `src/quant/iq_tables.zig`. Do not add second copies.

### Acceptance
- For each of these formats, the T-134 input, quantized by T-135 and dotted row by row, equals
  ggml's golden output bit for bit.
- Unit tests cover one block, the last block of a row, and a row of several blocks.

## T-138: The model's matvec computes what ggml computes
status: done

Milestone M3. `ops.matvec` quantizes `x` once per call to the format's `vec_dot_type` (T-135),
then dots each row with T-136's or T-137's dot product. This replaces dequantize + f64. Every
caller (the FFN, the DeltaNet mixer, the layer) gets the new arithmetic through `ops.matvec`.
The quantized input goes in a caller-owned scratch buffer, and the op still allocates nothing.
Drop the dequantize scratch if nothing needs it any more.

### Acceptance
- The matvec golden test compares every format with ggml's output bit for bit. The exact column
  stays in the goldens as documentation only.
- On the real model, `app forward --check` reports layer 0 at `rel_l2 <= 1e-3`, and its route
  line says `match`. Paste the whole output. If this is not reached, answer `NEEDS_GUIDANCE`
  with the numbers (see "Tolerance" in `fitness/holistic/m3/README.md`).

## T-104: The attention mixer for one token
status: done

Milestone M3. Port `build_layer_attn` (`qwen4exp.cpp:775-860`) for one token at position 0, as a
mixer of its own with unit tests. T-139 wires it into the layer and `app forward`.
1. The q, k and v projections.
2. The q and k RMSNorm.
3. Partial mRoPE (`ops.mrope`).
4. Dense attention over one cached token (`ops.attention`; the QSA indexer selects every token
   below about 2050, see `docs/ROADMAP.md`).
5. The output gate and projection.

Keep the KV cache in a struct the caller owns, for M4.

### Acceptance
- Unit tests on synthetic weights of one query head and one KV head, with the arithmetic of each
  step checked against the M2 ops it composes.
- No change to `src/cli/`.

## T-103: PLE injection
status: done

Milestone M3. Port `build_inp_ple` and `build_ple` (`qwen4exp.cpp:1185-1294`) for one token:
1. Look up the token's n-gram rows (`ops.ple_token_rows`), reading only those rows of
   `per_layer_token_embd` from the second shard.
2. Compute the key, value and gate.
3. Apply the grouped norms and the conv over a zero history.
4. Add the result to the residual before the layer's mixer, at every layer `injects_ple` names.

### Acceptance
- `app forward --check` compares every PLE stage of block 1 with its file in the reference, one
  line per stage (and in `--json`), and each is within `rel_l2 <= 1e-3`. Layer 0 is within the
  tolerance in `fitness/holistic/m3/README.md`, and the routes of blocks 0, 1 and 2 `match`.
  Layers 1 and 2 are reported, not judged: T-156 owns their gap (humans, 2026-12-12). Paste the
  whole output.
- The plan states how many bytes of the PLE shard one token reads.
- Unit tests on a synthetic table of a few rows.

## T-157: Split `src/cli/forward.zig`: the checkpoint report apart from the walk
status: done

A refactoring task, with no change in behaviour. `src/cli/forward.zig` is the tree's top refactor
hotspot (5 tasks, 5,510 lines changed, complexity 61), changes together with `src/model.zig` in 4
tasks, and is the only file that has ever failed the `function-length` gate (twice). T-103 leaves
`check_model` at exactly 70 lines, and T-156 and T-139 both add to the walk next. T-103's retro
asked for this split.

1. Move the comparison of a checkpoint with its capture file and its printing, text and `--json`
   (`print_checkpoint`, `print_route`, `print_stage` and what only they use), into a file of its
   own in `src/cli/` (the plan picks the name), registered in `src/cli.zig`. `forward.zig` keeps
   the walk.
2. Split `check_model` so that it, and every function in both files, is at most 55 lines: the next
   two tasks need the room.

### Acceptance
- No behaviour change: on the real model, `app forward --check` and `app forward --check --json`
  print the same bytes before and after. The plan pastes `cmp` of both pairs.
- Each file holds one concern, and no function in either is over 55 lines.
- The test count does not drop, and every gate passes.

## T-156: Compare every node of blocks 0 and 1 with the capture
status: done

Milestone M3. T-103 measured layer 0 at `rel_l2` 8e-8 and every PLE stage of block 1 at rounding
size, but layer 1 at 1.19e-3 and layer 2 at 3.3e-3, over the M3 tolerance of `1e-3`
(`fitness/holistic/m3/README.md`). The reference holds every named node of blocks 0 and 1 in
`nodes/`, in the order llama.cpp's graph computed them (the README lists them). This task builds
the instrument that compares them; T-158 finds and fixes the cause with it (humans, 2026-12-13:
the first attempt built the instrument in 5 rounds and never reached a fix, so the task is split).

1. Make `app forward --check` compare each node of `nodes/` that the walk computes with its file,
   one line per node and in `--json` (`"node"`), in the capture's order, each file checked against
   `nodes/SHA256SUMS` (a list of its own: the top one stays flat). A node the walk has no buffer
   for prints `missing`; the plan says which and why.
2. A reference the reader refuses prints the file and the error before the exit status 1: today a
   digest list with a path in it, or one over 32 KiB, exits 1 with no output at all.

### Acceptance
- `app forward --check` prints a line for each of the 106 nodes, compared or `missing`, and layers
  0 to 2, the PLE stages and the routes of blocks 0 to 2 as before. Layers 1 and 2 are reported,
  not judged. Paste the node lines of blocks 0 and 1.
- A refused reference (a digest list over 32 KiB, a digest list naming a path, an empty
  `nodes/index.tsv`) prints one line naming the file and the error, and exits 1; a test covers each.
- No invalid capture reaches an assertion: every refusal is an error with a test.

## T-159: Move the tests of `src/model/reference.zig` into their own file
status: done

A refactoring task, with no change in behaviour. `src/model/reference.zig` is the top refactor
hotspot with no split task (4 of the last 20 tasks, about 1,000 lines changed, complexity 71,
coupled with `src/cli/forward.zig` in 4 tasks), and T-156 adds the node reader to it: about 350
lines of readers sit above about 660 lines of tests and capture fixtures. Move the tests and
their fixtures to `src/model/reference_test.zig`, as T-108 did for the config, registered in
`src/model.zig` (T-157's retro, proposal 3). Since 2026-12-18 the `allocation-failure-tests` gate
counts a `<name>_test.zig` sibling's `checkAllAllocationFailures` tests for the file it tests, so
the three allocation-failure tests move with the rest (the answer in `factory/questions/T-159.md`).

### Acceptance
- No behaviour change: on the real model, `app forward --check` prints the same bytes before and
  after. The plan pastes `cmp` of both.
- `src/model/reference.zig` holds no `test` block and no fixture; the test count does not drop, and
  every gate passes.

## T-158: Match ggml bit for bit where block 1 drifts
status: done

Milestone M3. T-156's node table (humans read it on 2026-12-13, from T-156's branch) shows block 0
almost bit-exact: every matvec node equals the capture exactly, and the only nodes off, by about
1e-7, are the elementwise ones: `conv_output_silu`, `q_conv`/`k_conv`, `gate`, `new_state`,
`final_output`, `hc_combine`, `hc_norm`, `ffn_swiglu`. In block 1 the error grows by matvecs that
round their input first: `hc_norm-1` is 1.1e-7 off and `hc_gate-1` (a BF16 matvec, its input
rounded to bf16) 8.3e-6; `hc_mixed-1` is 2.4e-6 off and the shared expert's `ffn_gate-1` (IQ4_XS,
its input quantized to Q8_K) 3.2e-4; `ffn_moe_out-1` 3.4e-3. A tiny difference in a matvec's input
flips the rounding of some of its elements to the next quantization step, so each such matvec
multiplies the error. The humans' reading, to be checked, not assumed: the ops are right and the
seeds are the cause. The product's silu (`src/ops/hyper.zig`, `src/ops/swiglu.zig`) and softmaxes
(`src/ops/router.zig`, `src/ops/attention.zig`) use Zig's `@exp`, where ggml's x86-64 baseline
build takes `ggml_v_expf` and `ggml_v_silu` (`ggml-cpu/vec.h`), and a norm may sum in another
order than ggml's.

1. **Prove the ops.** For each op of block 1 whose output node is off while it computes on
   quantized input (`hc_gate-1`, `ffn_moe_logits-1`, the shared expert's `ffn_gate-1` and
   `ffn_up-1`, and the routed experts), run the product's op on the capture's own input node and
   compare with the capture's output node. Equal bits mean the op is right. An op that is not equal
   on the capture's own input is a bug: fix it, with a test that fails before.
2. **Remove the seeds.** Port `ggml_v_expf` and `ggml_v_silu` (the SSE2 path the capture's build
   takes; see `tests/golden/gen/run.sh` for the flags), and use them wherever the capture's graph
   does. Make each norm sum the way ggml's does. Each change gets a unit test against values the
   plan computes from ggml's code.
3. Keep `ops/exp.zig`'s `expf`, the scalar `libm` port, where the graph calls `expf`.

### Acceptance
- **Every compared node of block 0 equals the capture bit for bit (`max_abs 0e0`)**, and
  `app forward --check` reports layers 0, 1 and 2 within `rel_l2 <= 1e-3`. Paste the node lines of
  blocks 0 and 1 before and after.
- The plan's step 1 table: each op, its input node, and `max_abs` on the capture's own input.
- If every op is bit-exact on the capture's own input and a node of block 0 still is not, or layers
  1 and 2 stay over the tolerance with block 0 exact, answer `NEEDS_GUIDANCE` with the node table.

## T-139: `app forward` runs every layer: the attention mixer in the walk
status: in-progress

Milestone M3. Run T-104's attention mixer (T-144 gave it any position and a growing KV cache) in
the session (T-146) and so in `app forward`'s walk, so that every layer of the model runs for one
token at position 0. Today the session carves the twelve KV caches and runs no attention mixer,
and `--check` prints `missing` for blocks 3, 7, ..., 47.

The first attempt (2026-12-14, branch `factory/T-139-20261214T025054Z`) wired the mixer into the
walk that T-146 has since rebuilt. Build on main, not on that branch; its plan and its evaluations
(`factory/runs/T-139/20261214T025054Z/`) say what it measured: 48 of 48 layer lines with numbers,
32 routes matching in order, layers 0 to 2 unchanged, and the 33 other layers the old walk ran
closer to the capture.

Block 1 is over the 1e-3 tolerance (`layer 1` rel_l2 1.194e-3) on main with no attention block
run before it, so that error is T-167's and T-168's, not this task's.

### Acceptance
- `app forward --check` prints numbers on every one of the 48 layer lines (none `missing`) and a
  route line for every block. Layers 0, 1 and 2 print the same bytes as before, and no layer the
  walk ran before moves further from the capture. Paste the whole output, before and after.
- A unit test runs an attention block on the synthetic model image (T-133). The image holds the
  attention norms the way the real model stores them, rank 1 (`blk.3.attn_q_norm.weight` and
  `attn_k_norm.weight` are `n_dims 1, dims [256]`; the image writer today writes four dimensions
  for every tensor), and that block's `layer N` line carries numbers.
- A model with more blocks than the capture records is refused with an error that names both
  counts, and a test covers it: `write_report`'s `assert(checkpoints.len <= 48)` must not fire on a
  number read from the model file.
- `attention.cache_elements` is `pub` and asserts `rows >= 1`. Where the session passes it a row
  count read from the model or chosen by a caller, that case is an error with a test; otherwise it
  loses `pub` and stays internal to `attention.zig` (T-104 retro).
- A ULP bound a golden test pins is listed beside the others in that golden set's README: the first
  attempt pinned softmax bounds (240, and 50 per branch) in a new test that no README listed.

## T-105: The output head: logits for the first token
status: done

Milestone M3. Port the head (`qwen4exp.cpp:445-455`):
1. The final hyper-connection mix with `hc_head_*`, which is also the output norm.
2. The output projection to 248,320 logits (`output`, or the tied `token_embd`).

`app forward --check` compares the logits with the reference's.

### Acceptance
- **M3 is done:** for the reference token, the top-1 token equals the reference's and the logits are
  within the tolerance the humans fix (the plan reports the max absolute difference, and the KL
  divergence of the softmaxes).
- `app forward` without `--check` prints the top 10 tokens and their logits.
- The plan states the wall time and peak memory of one forward pass, cold and warm.

## T-144: The attention mixer at any position: a KV cache that grows
status: done

Milestone M4. T-104 runs the attention mixer at position 0 over one cached token. Generation runs
it at every position `p`, so the mixer must:
1. Rotate q and k with partial mRoPE at position `p` (for text, every mRoPE section takes the
   same position `p`).
2. Write the token's k and v into row `p` of the layer's KV cache, as f32: the M4 reference keeps
   them unrounded (`fitness/holistic/m4/README.md`).
3. Attend over rows `0..p` (`ops.attention`, causal: row `p` is the newest key).

The cache lives in the caller-owned struct T-104 gave, allocated once for a fixed capacity
(`max_positions`, chosen at init). QSA selects every token below
`top_k + compress_ratio - 1` = 2051 (`docs/ROADMAP.md`), so dense attention is exact there: refuse a
capacity above 2051 with an error that names M7, and refuse a position at or past the capacity.

### Acceptance
- Unit tests on synthetic weights of one query head and one KV head, run over at least 3
  positions: position `p`'s output equals attention recomputed by hand over the `p + 1` cached
  rows, and row `p` of the cache holds the rotated k of token `p`.
- Tests cover: the last position the capacity allows, the position past it (error), and a
  capacity of 2052 (error).
- Position 0 still gives T-104's bytes: `app forward --check` prints the same output before and
  after. Paste both.

## T-145: PLE across tokens: the n-gram predecessors and the conv history
status: done

Milestone M4. T-103 injects PLE for one token at position 0, with no predecessors and a zero conv
history. From position 1 on, both come from the tokens before it. Port the rules of
`build_inp_ple` (`qwen4exp.cpp`) and `llama_kv_cache::get_prev_tokens` (`llama-kv-cache.cpp`):

1. **Predecessors.** The n-gram of token `t` is `t` and the `ple_ngram_size - 1` tokens before it,
   newest first. A predecessor before the start of the sequence reads as `ple_eos_token_id`.
   An EOS among the predecessors cuts the window: it and everything older read as EOS. The
   token's own EOS does not cut its own n-gram.
2. **Conv history.** The PLE conv is depthwise, causal and dilated by `ple_ngram_size`: tap `k`
   reads `(kernel - 1 - k) * ngram_size` positions back. Keep the last
   `(kernel - 1) * ngram_size` inputs of every PLE layer in a caller-owned ring, zero at the
   start of a sequence.

Both are state the caller owns and resets, next to the DeltaNet and KV state.

### Acceptance
- Unit tests with a synthetic table: the n-gram rows looked up at positions 0, 1, 2 and 5; an EOS
  as the token itself, as its first predecessor and as its second; the conv history after more
  tokens than it holds (the oldest input drops out at the right position).
- Position 0 still gives T-103's bytes: `app forward --check` prints the same output before and
  after. Paste both.

## T-141: Split `src/model/testing.zig`: the config fixture apart from the model-image writer
status: done

A refactoring task, with no change in behaviour. `src/model/testing.zig` is the tree's top
refactor hotspot (874 lines, 3 tasks, complexity 127). T-133 put a second, unrelated family in
it: next to the config-metadata fixture (`Spec`, `Fixture`, `build_fixture`, `parse_fixture`,
`config_of`, `expect_config_error`) it now holds the synthetic model-image writer (`Image_row`,
`Image`, `image_*`, `zero_row`), its `fork`-based abort probes and its tests, and T-103, T-104
and T-139 add fixtures to it before this runs. M4's session tasks add more. T-133's retro asked
for this split.

1. Move the image writer, its probes and its tests into a file of its own in `src/model/` (the
   plan picks the name), registered in `src/model.zig`.
2. `testing.zig` keeps the config fixture. Each caller imports the file that holds what it uses.
3. Put `tiny_mixer` with whichever family uses it, or say in the plan why it stays.

### Acceptance
- No behaviour change: on the real model, `app forward --check` prints the same bytes before and
  after. The plan pastes both outputs.
- Neither file holds the other's family, and each is under 600 lines.
- The test count does not drop, and every gate passes.

## T-142: Split `src/cli/forward_test.zig` by concern
status: done

A refactoring task, with no change in behaviour. `src/cli/forward_test.zig` is 1,911 lines with
three concerns (T-133's round-2 Concerns named them): the report and capture-file tests with
their capture writers (`write_capture`, `write_routing`, `write_digest_list`, ...), the tables of
the two-block model image (`image_*_rows`, `image_specs`, `image_file`, `image_paths`), and the
tests that walk that image end to end through `check_model`. T-103 and T-139 add walk tests here
before this runs, and T-147 adds more after it.

1. Split the file along those three concerns. The plan picks the file names and says which
   helpers two files share and where they live.
2. Every new file is reachable from `src/cli.zig`'s test roots (the `registered-files` and
   `referenced-files` gates).

### Acceptance
- The same tests run, and the test count does not drop. The plan lists each test's new file.
- Each file is under 1,000 lines and holds one concern.
- Every gate passes.

## T-146: A session: the whole model for one token at the next position
status: done

Milestone M4. Gather every piece of per-sequence state into one struct the caller owns: the
DeltaNet conv and recurrent state of the 36 DeltaNet layers, the KV cache of the 12 attention
layers (T-144), the PLE predecessors and conv history (T-145), and the next position. Its
memory is allocated once, at init, for a capacity of positions (TigerStyle: no allocation after
init).

`Session.forward(token)` runs the embedding, every layer and the head (T-105) for that token at
the session's next position, returns the logits and advances the position. `Session.reset()`
starts a new sequence. `app forward` runs through it.

### Acceptance
- The plan states the bytes of state per layer kind and the total for the capacity it picks.
- A unit test on the synthetic model image (T-133): feeding tokens `a, b` to one session gives,
  for `b`, logits different from `b` at position 0 of a fresh session, and after `reset()`
  feeding `a` gives the same logits as the first time, bit for bit.
- A test that a session at full capacity refuses the next token with an error, and keeps its
  state.
- `app forward --check` on the real model prints the same output as before. Paste it.

## T-160: Q8 activation quantizers: no panic on tiny or non-finite blocks
status: done

From the 2026-12-18 review. `src/quant/q8_0.zig` and `src/quant/q8_k.zig` quantize activations,
which are data, not invariants. A block whose largest magnitude is about 1e-38 makes a subnormal
`scale`, so `1.0 / scale` is +inf and `@intFromFloat(@round(value * reciprocal))` panics
("integer part of floating point value out of bounds"); in Q8_K the same block fails the
assertion in `nearest_int`. A NaN or an infinity in the input does the same: NaN never wins the
`amax` comparison, and `NaN * reciprocal` reaches `@intFromFloat`. In ReleaseFast both are
undefined behaviour. ggml's reference (`quantize_row_q8_0_ref`, `quantize_row_q8_K_ref`) takes
the `d == 0` path only for an exact zero, and casts garbage otherwise.

Do what ggml means, and never assert on a data value:
- A block whose scale does not survive its storage (Q8_0 stores an f16: below its smallest
  subnormal the stored scale is 0), or whose reciprocal is not finite, is stored as scale 0 and
  all-zero quants, exactly as an all-zero block is.
- A non-finite input value is an error the quantizer returns (`error.NonFiniteActivation`), and
  its callers return it, so a NaN that reaches a matvec stops the forward pass with a message,
  not a panic.
- Every quant stays within ±127 by construction (clamp after rounding, as ggml's `MIN(127, ...)`
  for Q8_K), so the assertion that remains is about the code, not the input.

### Acceptance
- Tests for each format: a block of 1e-38 values, a block of f32 subnormals, a block with one NaN,
  one +inf and one -inf element. The tiny blocks give scale 0 and zero quants; the non-finite
  ones return the error, in Debug and in ReleaseSafe.
- The goldens under `tests/golden/quant/` and every existing test pass unchanged.
- `app forward --check` on the real model prints the same output as before. Paste it.

## T-161: The attention mixer refuses a step before it changes the cache
status: done

From the 2026-12-18 review. `step` in `src/model/attention.zig` writes the token's key and value
row into the cache and increments `cache.written` before it calls `ops_attention.attention`,
which can fail (`error.AllKeysMasked` for a mask that hides every key). A failed step leaves the
cache one row ahead of the session, and a retry of the same position then fails with
`PositionOutOfOrder`. T-146's session promises that a refused token keeps its state.

Check everything that can refuse first (position, mask, capacity), and change the cache only once
nothing can fail; or write the row and advance `written` only after the attention succeeded.

### Acceptance
- A test: a step whose mask hides every key returns the error, and afterwards `cache.written` and
  every byte of the cache equal what they were before the call; the same position then steps
  successfully with a valid mask.
- The existing attention tests and goldens pass unchanged.

## T-169: The fork-based refusal tests cannot disturb the test runner
status: todo

From T-146's and T-160's retros. Four test helpers run a call that must die on an assert in a
forked child: `dot_refuses` in `src/ops/vec_dot_float.zig`, `src/ops/vec_dot_q8_0.zig` and
`src/ops/vec_dot_k_quants.zig`, and the probe in `src/model/image_writer.zig`. In rounds of T-146
and T-160 an otherwise green `zig build test` printed `panic: reached unreachable code` from
`dot_refuses`, `failed command:` lines and once `internal test runner failure`, in 2 of about 20
runs, with every rerun green. A flaky `test_ok` makes every red one ambiguous.

The suspect, to be shown, not assumed: under `zig build test` the test binary talks to the build
runner over its stdin and stdout, and a forked child inherits both, so a child that panics or
prints can write into that channel.

1. Show the mechanism: a probe that fails the same way every time at the base (for example, a
   child that writes to stdout before it dies), in `$TMPDIR`, not in the tree.
2. Make the children harmless, in one helper the four call sites share (the plan picks where it
   lives; mind the layering: `model` may import `ops`, not the other way): the child cannot write
   to the parent's stdout or read its stdin, and its panic output does not reach the build runner
   as a test result.

### Acceptance
- The probe of step 1 fails at the base and passes after the change. Paste both.
- 20 consecutive `zig build test` runs print no `panic:`, `failed command` or `internal test runner
  failure` line. Paste the loop and its counts.
- Each refusal test still fails when the assert it expects is deleted (plant one per helper).

## T-170: Delete the declarations nothing uses
status: todo

The analyzer counts dead declarations since 2026-12-18 (`dead_declarations`): non-`pub` file-scope
`const`, `var` and `fn` declarations whose name no other token of their file holds. The compiler
never analyzes them, so no test sees them. Main has 5:
`src/cli/forward.zig` `model_forward`, `src/cli/forward_image.zig` `closed_bytes` and `open_mixer`,
`src/model/layer.zig` `show`, and `src/ops/vec_dot_iq.zig` `iq4_pair_sum_max`.

Delete each one, or use it where the code means it to be used (a bound that names a limit is
asserted where the limit holds), and say which in the report. When this is merged, the humans make
`dead-declarations` a hard-zero gate.

### Acceptance
- `dead_declarations` is 0 in the fitness run, and every gate passes.
- No behaviour change: on the real model, `app forward --check` prints the same bytes before and
  after. Paste `cmp` of both.

## T-167: `app forward --check` measures each block from the capture's own input
status: todo

Milestone M3. The check chains the walk: block N reads the product's own output of block N - 1,
so every layer's `rel_l2` carries the error of every layer before it, and no line says where an
error is born. T-139's first attempt measured layer 1 at 1.19e-3 and most later layers worse, and
its evaluator could not tell a wrong op from compounding.

Add a mode (the plan names it, e.g. `--per-block`) in which every block reads the capture's own
residual before it, `hc_init.bin` for block 0 and `l_last-(N-1).bin` for block N, with fresh
sequence state (position 0, as M3 is), and its line reports that block's error alone. Block 1's
PLE injection reads `l_last-0.bin` too. The chained walk stays the default, byte for byte.

### Acceptance
- On the real model, the new mode prints one line with numbers for every block that runs. Paste the
  whole output, and a table of the five blocks with the largest `rel_l2`.
- A test on a synthetic capture: a block whose weights differ from the capture's in block 2 only
  shows the error at layer 2 alone in the new mode, and at layer 2 and after in the chained one.
- Without the new flag, `app forward --check` prints the same bytes as before. Paste `cmp`.

## T-168: Find where block 1's FFN error comes from
status: todo

Milestone M3. Block 0 is near bit-exact since T-158, and block 1 leaves the tolerance in its FFN,
not in its mixer. Measured by T-139's evaluator on 2026-12-14 (`factory/questions/T-139.md`): the
DeltaNet chain stays under 5e-6 (`0074-attn_output-1` 4.2e-6) and the router is small
(`0084-ffn_moe_logits-1` 1.2e-5, `0089-ffn_moe_weights_norm-1` 5.3e-5), but the FFN path lands at
`0095-ffn_moe_out-1` 3.4e-3, `0099-ffn_shexp-1` 3.2e-3 and `0103-ffn_out-1` 3.3e-3, and
`l_last-1` at 1.19e-3. Block 1 uses weight formats block 0 does not (`fitness/holistic/m3/README.md`:
`ffn_gate_exps` and `ffn_up_exps` IQ2_S, `ffn_down_exps` Q2_0, `ffn_gate_shexp` IQ4_XS,
`ffn_up_shexp` Q4_K). T-158's step 1 compared only the elementwise ops on the capture's own
inputs, never these matvecs; and its probe found `hyper.combine` for block 1 off on every element
(max_abs 0.25), which it left open (`factory/runs/T-158/20261213T215512Z/plan.md`).

1. **Prove the matvecs.** Run each of block 1's FFN matvecs (routed experts' gate, up and down; the
   shared expert's gate, up and down) on the capture's own input node, and compare with the
   capture's output node: equal bits mean the op is right. An op that is not equal on its own input
   is a bug: fix it, with a test that fails before.
2. **Explain the rest.** If every op is bit-exact on its own input, measure how much each stage
   amplifies its input's error (the node lines before and after), and say whether quantizing a
   slightly different input to Q8_K explains it.
3. Settle T-158's open `hyper.combine` pairing for block 1: a probe that paired the wrong nodes, or
   an op that differs.

### Acceptance
- The plan's table: each matvec, its weight format, its input node, and `max_abs` on the capture's
  own input.
- Either `app forward --check` reports layers 0, 1 and 2 within `rel_l2 <= 1e-3` (paste the node
  lines of block 1 before and after), or `NEEDS_GUIDANCE` with the table and the amplification
  numbers, so the humans can set the tolerance from a measurement.
- The logits' `max_abs`, `rel_l2` and `kl` are pasted with the final output, for the logits'
  tolerance the humans set after this task (`fitness/holistic/m3/README.md`).

## T-147: `app forward --check` over a whole prompt, position by position
status: todo

Milestone M4. **Needs the M4 reference** (`fitness/holistic/m4/README.md`, written by the humans):
llama.cpp's CPU graph, as M3's, run over a short prompt and its greedy continuation one token per
decode call, with the wide residual after every layer, the routes and the logits at every
position.

Extend `app forward --check DIR` to read the reference's token list and feed every token to one
session (T-146), comparing each position's checkpoints as it does position 0 today. Print the
position on each line, and in the JSON (`"position": p`). `--positions N` checks the first `N`
only, so that a run fits a command's time limit.

### Acceptance
- On the real model, every layer of every position is within the tolerance in the M4 README, every
  route `match`es, and the top-1 token of every position's logits equals the reference's. Paste
  the whole output and its wall time. If the tolerance is not reached, answer `NEEDS_GUIDANCE`
  with the numbers.
- The reader refuses a reference whose token list and checkpoint files disagree, naming the file.
- Tests on synthetic captures of two and three positions.

## T-162: Attention reads the value cache row by row
status: todo

From the 2026-12-18 review. In `src/ops/attention.zig` `attention`, the value-weighted sum loops
over the head's elements outside and the cache rows inside, reading
`v[kv_base + row * elements + element]`: a stride of one row (1 KiB) per load, and every row is
read again for each of the 256 elements. At the 120k-key context the roadmap aims for, that is
about 30 million cache-line loads per head per token, where one pass over the rows suffices.

Swap the loops: rows outside, and inside accumulate `weights[row] * v_row[element]` into the
head's output elements, then apply the gate. This is ggml's order (`ggml_vec_mad_f32`). Each
element's sum still adds the rows in ascending order, so every result is bit-identical.

### Acceptance
- Every golden under `tests/golden/ops/` and every test pass without regenerating anything.
- A measured time per call before and after for one head over 4,096 and 32,768 keys, in
  ReleaseFast, pasted in the report.

## T-148: The tokenizer's vocabulary, and ids back to text
status: todo

Milestone M4. The first file of the new `tokenizer` area (`src/tokenizer/`, root
`src/tokenizer.zig`; it sits just above `gguf` in the layer order and may import only `gguf`).

Read the vocabulary from the GGUF metadata, once, into tables the caller owns:
`tokenizer.ggml.tokens` (248,320 strings), `tokenizer.ggml.token_type`, `tokenizer.ggml.merges`
(247,587 pairs, each pair's rank is its index), and the BOS, EOS and padding ids. Refuse a
`tokenizer.ggml.model` other than `gpt2` or a `tokenizer.ggml.pre` other than `qwen35`, naming the
value.

Detokenize: map each id to its token string, and each character of it back to its byte through
GPT-2's byte-to-unicode table (`unicode_byte_to_utf8_map` in llama.cpp's `src/unicode.cpp`).
Control tokens (`token_type` 3) print as their text. Add `app detokenize ID...`.

### Acceptance
- Unit tests on a synthetic vocabulary of a few tokens built with the GGUF test builder: the
  byte table's 256 entries round-trip, a token holding `Ġ` gives a space, a multi-byte UTF-8
  character split over two tokens is rebuilt, a control token prints as its text, and an id past
  the vocabulary is an error.
- On the real model, `app detokenize 760` prints `The`. The plan states the bytes the tables take
  and the time to load them.
- The `listed-areas` metric stays 0.

## T-149: Golden tokenizations from llama.cpp
status: todo

Milestone M4. Add a generator, `tests/golden/gen/tokenize.cpp`, run by `tests/golden/gen/run.sh`
like the others: it loads only the vocabulary of the real model (`vocab_only`) with llama.cpp's
tokenizer from Strata's `third_party/llama.cpp`, tokenizes a fixed list of texts with
`parse_special = true` and without BOS (`add_bos_token` is false), and writes
`tests/golden/tokenizer/cases.jsonl`, one `{"text": ..., "ids": [...]}` per line, plus a README.

The texts cover, each in at least one case: plain English; `'s`, `'T`, `'re`, `'LL`, `'d` in both
cases; numbers (digits split one per token); runs of spaces, tabs, `\n`, `\r\n` and trailing
whitespace; punctuation runs; Swedish `åäö`, a CJK sentence, an emoji, a combining mark; the
special tokens of the chat template (`<|im_start|>`, `<|im_end|>`, `<think>`) between text; the
empty string; and one chat-formatted conversation of a few hundred bytes.

### Acceptance
- `tests/golden/gen/run.sh --out` reproduces `cases.jsonl` byte for byte (the
  `goldens-reproduce` gate).
- The README lists the Strata commit and what each case covers.

## T-150: Unicode categories for the pre-tokenizer
status: todo

Milestone M4. The qwen35 pre-tokenizer splits on Unicode letters (`\p{L}`), marks (`\p{M}`),
numbers (`\p{N}`) and whitespace (`\s`). Zig's standard library has no such tables. Port
`unicode_ranges_flags` and `unicode_set_whitespace` from llama.cpp's `src/unicode-data.cpp` into a
sorted range table in `src/tokenizer/`, with a lookup by binary search, and a UTF-8 decoder that
treats an invalid sequence the way llama.cpp's `unicode_cpts_from_utf8` does (the plan states
how).

### Acceptance
- A test checks the table is sorted with no overlaps, and samples one code point of each category
  at both ends of a few ranges (ASCII, Latin-1, CJK, an emoji, a combining mark), against values
  the plan takes from `unicode-data.cpp`.
- Tests of the decoder: 1- to 4-byte sequences, a truncated sequence, an overlong encoding and a
  lone continuation byte.

## T-151: The qwen35 pre-tokenizer
status: todo

Milestone M4. Split text the way the `qwen35` pre-tokenizer regex in llama.cpp's
`src/llama-vocab.cpp` does, by hand, with no regex engine:

```
(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

llama.cpp has a hand-written splitter for exactly this regex,
`unicode_regex_split_custom_qwen35` in `src/unicode.cpp`: port it, citing it. Special tokens are
matched first and never split (T-152 needs this): the splitter works on the text between them.

### Acceptance
- Unit tests, one per alternative of the regex, with its edge cases: a contraction at the start
  and in a word; a letter run with a leading punctuation char; `\s+(?!\S)` leaving the last space
  for the next word; `\r\n` runs; digits one per piece.
- A test splits the text of every case of `tests/golden/tokenizer/cases.jsonl` into pieces whose
  concatenation is the text (no byte lost or doubled).

## T-152: BPE: text to ids, and `app tokenize`
status: todo

Milestone M4. Encode each pre-token piece (T-151): map its bytes through the GPT-2 byte table
(T-148), then merge the adjacent pair of lowest rank until no pair is in the merges, as
`llm_tokenizer_bpe_session::tokenize` does in llama.cpp's `src/llama-vocab.cpp`. Pieces that are
a whole token skip the merges. Special tokens (`token_type` 3 and 4) in the text become their id
without passing through BPE. Add `app tokenize TEXT`, printing the ids, and `app tokenize --check
FILE`, which tokenizes every case of a `cases.jsonl` and prints `match` or the first differing
index per case.

### Acceptance
- On the real model, `app tokenize --check tests/golden/tokenizer/cases.jsonl` reports every case
  `match`. Paste the output.
- Unit tests on a synthetic vocabulary: merges applied by rank, not by position; a piece that
  is a whole token; a special token between text; the empty string.
- `detokenize(tokenize(text)) == text` for every golden case (a test on the real model's CLI
  output in the plan, and on the synthetic vocabulary in a unit test).

## T-153: The chat template, for text conversations
status: todo

Milestone M4. Render a conversation the way the model's `tokenizer.chat_template` does, for the
cases a text chat needs: system, user and assistant messages, `add_generation_prompt`, and
`enable_thinking` true or false. No tools, images or videos: refuse them. Write it in Zig as
fixed rules, not a Jinja interpreter; the plan quotes the parts of the template it follows.

Goldens: a generator `tests/golden/gen/chat_template.py` reads the template from the real model
with llama.cpp's `gguf-py` and renders a fixed list of conversations with `jinja2` (installed on
the host), writing `tests/golden/tokenizer/chat.jsonl`. Cover: one user turn; system + user; a
multi-turn conversation with earlier assistant turns that held thinking; generation prompt with
`enable_thinking` true and false; a message with newlines and special-token-like text.

### Acceptance
- Every golden conversation renders byte for byte, in a unit test that reads
  `chat.jsonl` (it holds no model data).
- `tests/golden/gen/run.sh --out` reproduces `chat.jsonl` byte for byte.

## T-154: `app generate`: greedy generation from a prompt
status: todo

Milestone M4. `app generate [--max-tokens N] TEXT`: tokenize the text (T-152), feed every token
to one session (T-146), then repeat: take the argmax of the logits (ties go to the lowest id, as
llama.cpp's greedy sampler), print its text as soon as it is a whole UTF-8 sequence, feed it back,
until `tokenizer.ggml.eos_token_id`, `N` tokens or the session's capacity. With `--chat`, wrap
the text in the chat template (T-153) as one user turn with `enable_thinking` false. At the end,
print the prompt and generated token counts, the wall time of each phase and tokens per second,
to stderr.

### Acceptance
- **M4 is done:** on the real model, `app generate` of the M4 reference's prompt prints the
  reference's greedy continuation, token for token. Paste the output with its timings.
- The plan also runs one `--chat` prompt and pastes it with Strata's greedy answer to the same
  prompt (`temperature 0`), and states where they diverge, if they do. Reported, not judged:
  Strata's GPU arithmetic is not ours.
- Unit tests: argmax ties, a token that ends in the middle of a UTF-8 sequence, stop on EOS, stop
  at capacity.

## T-155: `app chat`: a conversation on stdin
status: todo

Milestone M4. `app chat`: read a user message per line from stdin, answer each with greedy
generation (T-154) in the chat template, and keep one session across turns. Feed only the tokens
the session has not seen: the rendered conversation of the next turn starts with everything the
session holds, so only the new suffix runs. Strip the thinking block from earlier assistant turns
exactly as the template does, and when that changes the prefix, reset and re-feed (the plan
states when that happens). Ends at EOF.

### Acceptance
- On the real model, a piped two-turn conversation (`printf 'Name a colour.\nAnother one.\n' |
  app chat`) answers both turns, and the second turn feeds fewer tokens than the whole
  conversation. Paste the output with each turn's fed and generated token counts.
- Unit tests on the synthetic model image: the fed suffix of a second turn, and the reset path.

## T-163: `app forward` names what it failed on
status: todo

From the 2026-12-18 review. Outside the capture reader's own refusals (`forward: <file>: <error>`),
an error in `src/cli/forward.zig` (a missing model shard, a tensor the binder cannot bind, a shape
it refuses) propagates out of `main`: the process prints only Zig's `error: FileNotFound` and a
return trace (none in ReleaseFast), with no path or tensor name. The binder keeps a trace that
names the tensor it failed on (`Binder.trace`).

Catch these in the forward command and print one line to stderr, `forward: <what it was doing>:
<path or tensor>: <error>`, then exit 1, as `inspect` does for its own errors.

### Acceptance
- Tests through the CLI's own entry point: a missing model path and a model image with one tensor
  missing each print a line that names the path or the tensor, and exit 1.
- On the real model, `app forward --check` prints the same output as before. Paste it.

## T-164: GGUF: refuse duplicates, overlapping tensors and foreign shards
status: todo

From the 2026-12-18 review. The parser accepts files that ggml's `gguf.cpp` and llama.cpp's loader
refuse: a metadata key that appears twice, a tensor name that appears twice (in one file or across
the shards; lookups take the first), and tensors whose data overlap or leave gaps (ggml requires
each tensor's offset to equal the padded end of the one before it). `src/gguf/model_files.zig`
never reads `split.no` or `split.tensors.count`, so a stale or foreign second shard loads
silently; one of its tests even builds a name duplicated across shards.

Refuse each case with an error that names the key, the tensor or the shard, in `src/gguf/file.zig`
(within one file) and `src/gguf/model_files.zig` (across shards: shard `i` has `split.no == i`, the
same `split.count`, and the tensor counts sum to `split.tensors.count`).

### Acceptance
- A test per refusal, on files built with the GGUF test builder; the test that duplicates a name
  across shards now expects the refusal.
- `app inspect` on the real model still matches `fitness/holistic/inspect.expected`.

## T-165: K-quant dot products decode their scales once per block
status: todo

From the 2026-12-18 review, measured single-threaded in ReleaseFast on 2560x2560: Q4_K 0.45 GB/s
(1.27 ns per element), IQ3_S 0.97 GB/s, Q8_0 14.8 GB/s. In `src/ops/vec_dot_k_quants.zig`
`block_lanes`, every one of a block's 256 elements calls `k_quants.scale_min` (which unpacks the
12 packed scale bytes) and `k_code`/`q6_code` (with divisions and remainders). ggml's generic
`ggml_vec_dot_q4_K_q8_K_generic` unpacks the 8 scale and min pairs once per block and walks each
32-element sub-block with its scale in hand.

Do the same for every K-quant dot: scales once per block, codes per sub-block, and the per-element
asserts moved to per-block bounds where they prove the same thing. Keep the lane order (`index %
8`), so every result is bit-identical.

### Acceptance
- Every golden and test passes unchanged.
- GB/s before and after for each K-quant format, measured as above, pasted in the report: Q4_K at
  least 2x faster.

## T-143: One owner for the golden framing walk
status: todo

A refactoring task, with no change in behaviour. T-134 added one 4-byte field to the golden
header, and eight Zig files changed for it: four of them (`rms_norm_test.zig`,
`swiglu_test.zig`, `ple_rows_test.zig`, `ops_table.zig`) only to carry `vec_dot_bytes` in a walk
over the sections or to move a byte total. Each test module walks the framing itself, while
`tests/golden/compare.zig` already holds the per-case ranges and checksums. T-134's retro asked
for one owner.

Fold the section walk and the per-file byte totals into `compare.zig` (or `sample.zig`, the plan
decides), so that an op's test asks for its sections by name and never sums their sizes.

### Acceptance
- A change to the framing touches `sample.zig`, `compare.zig` and the test of the op whose
  sections changed, and no other test module. The plan shows this by naming the files a new
  header field would change.
- Running `tests/golden/gen/run.sh` reproduces every golden file byte for byte; no `.bin`
  changes.
- The test count does not drop, and every gate passes.

## T-166: DeltaNet test fixtures with gates the model can have
status: todo

From the 2026-12-18 review. The DeltaNet tests in `src/model/delta_net.zig` build their fixture
with `a = {1, 2, 3}`, while `src/ops/delta_net_gates.zig` documents `a` as always negative (so the
decay gate `g` is at most 0). With positive `a`, the second-token test pins a state that grows
without bound (values such as 1534694), and its expected numbers are what this code produced, not
what the model can produce. The walk fixtures in `src/cli/forward_test.zig` use all-zero
hyper-connection tensors, so the residual passes through every block unchanged and a broken mix
would not show.

Use negative `a` (and `dt_bias` values like the model's), derive each expected value from the
formula in the test's comment rather than from a run, and give the walk fixtures hyper-connection
weights that change the residual. Add an assertion in the gate op that `g <= 0` for the inputs the
model can produce, or document why it cannot hold.

### Acceptance
- No test expects a value above 1e3 in a DeltaNet state.
- A mutant that drops the hyper-connection mix in the walk is killed by a test.

## T-117: Comments in `src/quant/`, part 1: fewer, and cite functions, not lines
status: todo

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the K-quant, IQ2_S, float and Q8_0 dequantizers and the IQ tables to that standard. Later work in this area copies its style.

Files:
- `src/quant.zig`
- `src/quant/k_quants.zig`
- `src/quant/iq_tables.zig`
- `src/quant/iq2_s.zig`
- `src/quant/float.zig`
- `src/quant/q8_0.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata/source`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.
- Dictate the edits as ` ```diff ` appendices against the task base, not as whole files: a diff
  that applies to the base is the proof that only comments changed (T-116 dictated 1,698 fenced
  lines for 281 changed).

### Acceptance
- No comment cites a line number: with string literals blanked,
  `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`
  prints 0 for every file listed. A `path:N` inside a string literal is test data (the README
  needles that pin a golden's source) and stays: this task changes no code.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.


## T-122: Comments in `src/quant/`, part 2: fewer, and cite functions, not lines
status: todo

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the rest of `src/quant/` to that standard. Later work in this area copies its style.

Files:
- `src/quant/testing.zig`
- `src/quant/dequantize.zig`
- `src/quant/iq4.zig`
- `src/quant/iq3_s.zig`
- `src/quant/iq3_xxs.zig`
- `src/quant/q2_0.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata/source`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.
- Dictate the edits as ` ```diff ` appendices against the task base, not as whole files: a diff
  that applies to the base is the proof that only comments changed (T-116 dictated 1,698 fenced
  lines for 281 changed).

### Acceptance
- No comment cites a line number: with string literals blanked,
  `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`
  prints 0 for every file listed. A `path:N` inside a string literal is test data (the README
  needles that pin a golden's source) and stays: this task changes no code.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.

## T-118: Comments in `src/gguf/`, part 1: the fuzz harness: fewer, and cite functions, not lines
status: todo

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the GGUF fuzz harness and the area's root to that standard. Later work in this area copies its style.

Files:
- `src/gguf.zig`
- `src/gguf/fuzz.zig`
- `src/gguf/testing.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata/source`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.
- Dictate the edits as ` ```diff ` appendices against the task base, not as whole files: a diff
  that applies to the base is the proof that only comments changed (T-116 dictated 1,698 fenced
  lines for 281 changed).

### Acceptance
- No comment cites a line number: with string literals blanked,
  `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`
  prints 0 for every file listed. A `path:N` inside a string literal is test data (the README
  needles that pin a golden's source) and stays: this task changes no code.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.


## T-123: Comments in `src/gguf/`, part 2, and the CLI roots: fewer, and cite functions, not lines
status: todo

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the model shard files, header and tensor types, and the CLI roots to that standard. Later work in this area copies its style.

Files:
- `src/main.zig`
- `src/cli.zig`
- `src/cli/dequantize.zig`
- `src/gguf/model_files.zig`
- `src/gguf/header.zig`
- `src/gguf/tensor_type.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata/source`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.
- Dictate the edits as ` ```diff ` appendices against the task base, not as whole files: a diff
  that applies to the base is the proof that only comments changed (T-116 dictated 1,698 fenced
  lines for 281 changed).

### Acceptance
- No comment cites a line number: with string literals blanked,
  `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`
  prints 0 for every file listed. A `path:N` inside a string literal is test data (the README
  needles that pin a golden's source) and stays: this task changes no code.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.


## T-124: Comments in `src/gguf/`, part 3: fewer, and cite functions, not lines
status: todo

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the GGUF file parser, builder and cursor to that standard. Later work in this area copies its style.

Files:
- `src/gguf/file.zig`
- `src/gguf/builder.zig`
- `src/gguf/cursor.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata/source`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.
- Dictate the edits as ` ```diff ` appendices against the task base, not as whole files: a diff
  that applies to the base is the proof that only comments changed (T-116 dictated 1,698 fenced
  lines for 281 changed).

### Acceptance
- No comment cites a line number: with string literals blanked,
  `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`
  prints 0 for every file listed. A `path:N` inside a string literal is test data (the README
  needles that pin a golden's source) and stays: this task changes no code.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.


## T-125: Comments in `src/gguf/`, part 4, and the `inspect` and `run` commands: fewer, and cite functions, not lines
status: todo

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the GGUF metadata and tensor infos and the `inspect` and `run` commands to that standard. Later work in this area copies its style.

Files:
- `src/gguf/tensor_info.zig`
- `src/gguf/metadata.zig`
- `src/cli/inspect.zig`
- `src/cli/run.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata/source`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.
- Dictate the edits as ` ```diff ` appendices against the task base, not as whole files: a diff
  that applies to the base is the proof that only comments changed (T-116 dictated 1,698 fenced
  lines for 281 changed).

### Acceptance
- No comment cites a line number: with string literals blanked,
  `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`
  prints 0 for every file listed. A `path:N` inside a string literal is test data (the README
  needles that pin a golden's source) and stays: this task changes no code.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.

## T-069: Kill or claim every surviving mutant in the GGUF metadata and tensor infos
status: todo

The `no-surviving-mutants` gate mutates only the lines a task changes. These files were written
before the statement-delete, limit, guard-swap, shift, mask and endian operators existed
(`8fff92a`), so those operators have never run on them. T-055 did the same for
`src/quant/dequantize.zig`; follow it.

- Run `fitness/mutate.sh . "$TMPDIR/m" HEAD src/gguf/metadata.zig src/gguf/tensor_info.zig` with a `timeout` of its own (about 100 s per file).
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents. A claim needs a reason a
  reader can check, not "no test reaches it".
- Tests and the claims file change; product code does not, unless a survivor shows a real bug.
  Then fix the bug, and say so first in the report.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/gguf/metadata.zig`, `src/gguf/tensor_info.zig`. The report quotes the
  run's summary line and lists every claim with its reason, and the evaluator checks each one.
- Only `tests/`, the test blocks of the named files, and `tests/equivalent_mutants.jsonl` change
  (or the product fix the report names).


## T-070: Kill or claim every surviving mutant in the GGUF file parser and builder
status: todo

The `no-surviving-mutants` gate mutates only the lines a task changes. These files were written
before the statement-delete, limit, guard-swap, shift, mask and endian operators existed
(`8fff92a`), so those operators have never run on them. T-055 did the same for
`src/quant/dequantize.zig`; follow it.

- Run `fitness/mutate.sh . "$TMPDIR/m" HEAD src/gguf/file.zig src/gguf/builder.zig` with a `timeout` of its own (about 100 s per file).
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents. A claim needs a reason a
  reader can check, not "no test reaches it".
- Tests and the claims file change; product code does not, unless a survivor shows a real bug.
  Then fix the bug, and say so first in the report.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/gguf/file.zig`, `src/gguf/builder.zig`. The report quotes the
  run's summary line and lists every claim with its reason, and the evaluator checks each one.
- Only `tests/`, the test blocks of the named files, and `tests/equivalent_mutants.jsonl` change
  (or the product fix the report names).


## T-071: Kill or claim every surviving mutant in `src/gguf/model_files.zig`
status: todo

The `no-surviving-mutants` gate mutates only the lines a task changes. These files were written
before the statement-delete, limit, guard-swap, shift, mask and endian operators existed
(`8fff92a`), so those operators have never run on them. T-055 did the same for
`src/quant/dequantize.zig`; follow it.

- Run `fitness/mutate.sh . "$TMPDIR/m" HEAD src/gguf/model_files.zig` with a `timeout` of its own (about 100 s per file).
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents. A claim needs a reason a
  reader can check, not "no test reaches it".
- Tests and the claims file change; product code does not, unless a survivor shows a real bug.
  Then fix the bug, and say so first in the report.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/gguf/model_files.zig`. The report quotes the
  run's summary line and lists every claim with its reason, and the evaluator checks each one.
- Only `tests/`, the test blocks of the named files, and `tests/equivalent_mutants.jsonl` change
  (or the product fix the report names).


## T-072: Kill or claim every surviving mutant in the float, Q8_0, Q2_0 and K-quant dequantizers
status: todo

The `no-surviving-mutants` gate mutates only the lines a task changes. These files were written
before the statement-delete, limit, guard-swap, shift, mask and endian operators existed
(`8fff92a`), so those operators have never run on them. T-055 did the same for
`src/quant/dequantize.zig`; follow it.

- Run `fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/float.zig src/quant/q8_0.zig src/quant/q2_0.zig src/quant/k_quants.zig` with a `timeout` of its own (about 100 s per file).
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents. A claim needs a reason a
  reader can check, not "no test reaches it".
- Tests and the claims file change; product code does not, unless a survivor shows a real bug.
  Then fix the bug, and say so first in the report.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/quant/float.zig`, `src/quant/q8_0.zig`, `src/quant/q2_0.zig`, `src/quant/k_quants.zig`. The report quotes the
  run's summary line and lists every claim with its reason, and the evaluator checks each one.
- Only `tests/`, the test blocks of the named files, and `tests/equivalent_mutants.jsonl` change
  (or the product fix the report names).


## T-073: Kill or claim every surviving mutant in the IQ4 and IQ3 dequantizers
status: todo

The `no-surviving-mutants` gate mutates only the lines a task changes. These files were written
before the statement-delete, limit, guard-swap, shift, mask and endian operators existed
(`8fff92a`), so those operators have never run on them. T-055 did the same for
`src/quant/dequantize.zig`; follow it.

- Run `fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/iq4.zig src/quant/iq3_xxs.zig src/quant/iq3_s.zig` with a `timeout` of its own (about 100 s per file).
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents. A claim needs a reason a
  reader can check, not "no test reaches it".
- Tests and the claims file change; product code does not, unless a survivor shows a real bug.
  Then fix the bug, and say so first in the report.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/quant/iq4.zig`, `src/quant/iq3_xxs.zig`, `src/quant/iq3_s.zig`. The report quotes the
  run's summary line and lists every claim with its reason, and the evaluator checks each one.
- Only `tests/`, the test blocks of the named files, and `tests/equivalent_mutants.jsonl` change
  (or the product fix the report names).


## T-074: Kill or claim every surviving mutant in the IQ2_S dequantizer and the IQ tables
status: todo

The `no-surviving-mutants` gate mutates only the lines a task changes. These files were written
before the statement-delete, limit, guard-swap, shift, mask and endian operators existed
(`8fff92a`), so those operators have never run on them. T-055 did the same for
`src/quant/dequantize.zig`; follow it.

- Run `fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/iq2_s.zig src/quant/iq_tables.zig` with a `timeout` of its own (about 100 s per file).
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents. A claim needs a reason a
  reader can check, not "no test reaches it".
- Tests and the claims file change; product code does not, unless a survivor shows a real bug.
  Then fix the bug, and say so first in the report.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/quant/iq2_s.zig`, `src/quant/iq_tables.zig`. The report quotes the
  run's summary line and lists every claim with its reason, and the evaluator checks each one.
- Only `tests/`, the test blocks of the named files, and `tests/equivalent_mutants.jsonl` change
  (or the product fix the report names).


## T-075: Kill or claim every surviving mutant in the model configuration and the CLI front
status: todo

The `no-surviving-mutants` gate mutates only the lines a task changes. These files were written
before the statement-delete, limit, guard-swap, shift, mask and endian operators existed
(`8fff92a`), so those operators have never run on them. T-055 did the same for
`src/quant/dequantize.zig`; follow it.

- Run `fitness/mutate.sh . "$TMPDIR/m" HEAD src/model/config.zig src/cli/run.zig` with a `timeout` of its own (about 100 s per file).
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents. A claim needs a reason a
  reader can check, not "no test reaches it".
- Tests and the claims file change; product code does not, unless a survivor shows a real bug.
  Then fix the bug, and say so first in the report.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/model/config.zig`, `src/cli/run.zig`. The report quotes the
  run's summary line and lists every claim with its reason, and the evaluator checks each one.
- Only `tests/`, the test blocks of the named files, and `tests/equivalent_mutants.jsonl` change
  (or the product fix the report names).


## T-076: Kill or claim every surviving mutant in the `inspect` and `dequantize` commands
status: todo

The `no-surviving-mutants` gate mutates only the lines a task changes. These files were written
before the statement-delete, limit, guard-swap, shift, mask and endian operators existed
(`8fff92a`), so those operators have never run on them. T-055 did the same for
`src/quant/dequantize.zig`; follow it.

- Run `fitness/mutate.sh . "$TMPDIR/m" HEAD src/cli/inspect.zig src/cli/dequantize.zig` with a `timeout` of its own (about 100 s per file).
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents. A claim needs a reason a
  reader can check, not "no test reaches it".
- Tests and the claims file change; product code does not, unless a survivor shows a real bug.
  Then fix the bug, and say so first in the report.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/cli/inspect.zig`, `src/cli/dequantize.zig`. The report quotes the
  run's summary line and lists every claim with its reason, and the evaluator checks each one.
- Only `tests/`, the test blocks of the named files, and `tests/equivalent_mutants.jsonl` change
  (or the product fix the report names).

## T-078: Move the GGUF shape fuzz harness into its own file
status: todo

`src/gguf/fuzz.zig` grew from 411 to 1605 lines in T-061. It now holds two unrelated harnesses:
the five byte-level fuzz tests (lines 1 to 430) and the shape harness (`Shape`, `Fixture`,
`draw_shape`, `write_file` and the rest). Move the shape harness to `src/gguf/fuzz_shape.zig`,
reached from the same fuzz root as `fuzz.zig` (see `build.zig`'s `fuzz` step and
`src/gguf.zig`'s test block), so the next GGUF fuzz task changes one of the two files.

### Acceptance
- `zig build test` and `zig build fuzz --fuzz=10000` run the same fuzz tests as before. The
  report quotes both test counts and the `Coverage:` line.
- Neither file is over 1000 lines, and `fuzz.zig` holds no shape-harness declaration.
- Only `src/gguf/fuzz.zig`, `src/gguf/fuzz_shape.zig`, `src/gguf.zig` and `build.zig` change.

## T-090: Fix the evaluator nits of recent tasks
status: todo
origin: nits of T-079, T-080, T-077, T-083, T-084, T-086, T-087, T-091, T-092, T-093, T-088, T-089, T-068, T-095, T-107, T-097, T-098, T-108, T-109, T-110, T-119, T-120, T-112, T-113, T-111, T-130, T-126, T-116, T-127, T-128, T-131, T-132, T-099, T-100, T-133, T-135, T-136, T-137, T-138, T-104, T-103, T-156, T-158, T-105, T-144, T-145, T-141, T-142, T-146, T-160, T-161

The evaluator approved each task below with non-blocking nits. Fix the ones that
still hold; drop the others with a reason. Line numbers are from when each nit was
written, and later tasks move them: find each place by its text.

### Nits from T-079 (mRoPE reference op)

> - `src/ops/rope.zig:103` — the cap on the section-2 arm is never false for any input the suite
>   tries: dropping the whole conjunct `and sector < 3 * claims[2]` leaves `zig build test` at 23/23
>   steps and exit 0 (plant 4 above), while the same drop on `:101` and `:105` fails 2 and 1 tests
>   (plants 5, 6). Add a unit test in the §7.3/§7.4 style with `sections .{1, 1, 0, 1}`, `n_rot 8`,
>   `head_elements 16`, `positions .{0, 3, 7, 11}` and the `1..16` input: the cycle is three places, so
>   pair 2 sits at `sector 2`, is refused by section 2's empty claim, and must come out as
>   `x[2]*@cos(11*s*s) - x[10]*@sin(11*s*s)` with `s = std.math.pow(f32, 10_000_000.0, -2.0/8.0)` —
>   under the dropped conjunct it is `7*s*s` instead, which fails. That test also makes the closing
>   sentence of the second claim in `tests/equivalent_mutants.jsonl:8` ("so a dropped conjunct fails a
>   test") true; as written it is false for arm 2, though the equivalence verdict itself stands.
> - `tests/golden/rope_test.zig:134-139` (now `tests/golden/mrope_test.zig`; T-091 may already
>   have removed this block) — dead diagnostic: every walked element passes
>   `try_report`, which asserts `within_ulp_bound(apart)` at `:148`, so the guard
>   `if (report.worst_ulp > mrope_ulp_max)` below the loop can never be true. Measured: with a bit
>   flipped in the golden output the test dies at `:152` and the `print` never runs. Delete the block,
>   or move the bound check after the `print` so the diagnostic actually names the drifting element the
>   way §8 promises.

### Nits from T-080 (MoE router top-k reference op)

> - `src/ops/router.zig:15-16` — "and its `expert_groups` is 1 (`tests/golden/gen/ops.c:820`)" is
>   false: `tests/golden/gen/ops.c:809` sets `router->expert_groups = 0;` and :820 asserts `<= 1u`, and
>   `tests/golden/ops/README.md:162` records `expert_group_count: 0` (no metadata key, read as 0). Write
>   0 as the value and keep :820 as the `<= 1` bound that keeps `build_moe_ffn`'s group path out of
>   these bytes.
> - `tests/golden/moe_router_test.zig:11` — "`ggml_v_expf` (`ggml-cpu/vec.cpp:549`, the `__SSE2__`
>   branch of `ggml_vec_soft_max_f32`)" points at the wrong branch: `vec.cpp:549` sits inside
>   `#elif defined(__AVX2__) && defined(__FMA__)` (541-550), which `tests/golden/gen/run.sh:26` refuses
>   outright; the SSE2 branch starts at 552 and `ggml_v_expf`'s `__m128` definition is `vec.h:1278` —
>   the two numbers already used at `src/ops/router.zig:20` and `:25`. Fix both copies in one edit
>   (`src/` was corrected, this one was not).
> - `tests/golden/moe_router_test.zig:109-115` — dead code: `add_weight` asserts
>   `within_ulp_bound(apart)` at :82, so `report.worst_ulp > router_ulp_max` is never true and this
>   `std.debug.print` never runs. Measured: flipping the golden's read to `.little` → `.big` at :98
>   fails as `panic: reached unreachable code` from `add_weight`, and the diagnostic the block exists to
>   print is silent. Either delete the block, or move the print into `add_weight` before its assert (or
>   report and then assert) so an out-of-bound weight names its slot and bits.
> - `tests/golden/moe_router_test.zig:271` — the comment claims "the model case's first weight, bits
>   0x3E28_5107"; that pattern is `0.16437160`, a different f32. Case 0 slot 0 is `0.164161116` = bits
>   `0x3E28_19DA` (read from `router.bin`). Put the real bits, or drop the hex.
> - `tests/golden/moe_router_test.zig:170` — the pin that the kept set outranks every dropped expert
>   reads `logit_at(case.input, ids[experts_used - 1])`, and planting that index to `ids[0]` survived
>   all 357 tests: the loop silently degrades to comparing against the *strongest* kept logit.
>   `try std.testing.expect(tenth < logit_at(case.input, ids[0])); // `tenth` is the weakest kept`
>   added after :170 keeps the copy green (measured) and kills that plant (measured).

### Nits from T-077 (One golden generator file and one golden test file per op)

> - `tests/golden/gen/ops_common.h:617` — `run_first_framing` opens `<op>.bin` with `"wb"` (which
>   truncates) *before* the tensor-ref loop that can `return 1` at `:633` and `:641`. Base opened each
>   stem's file at the first case it was about to write (`ops.c:1772`), so a refused run left every
>   `.bin` byte-identical; now a run that cannot resolve a tensor name leaves `rms_norm.bin`,
>   `matvec.bin` or `swiglu.bin` at zero bytes in the repo, and the two `return 1`s also skip
>   `fclose(out)`. Move the `snprintf`/`fopen` block below the ref loop and close `out` on those two
>   returns; the check is that a run whose shard list cannot answer a `case_spec.tensor` still leaves
>   `git status --porcelain tests/golden/ops/` empty.
> - Same function, `ops_common.h:617` — the `--accuracy` run truncates and rewrites `matvec.bin`,
>   which the first matvec run already wrote correctly, so a ggml failure in that second run leaves a
>   partial golden behind the good one. `plan.md:246` asks for this explicitly ("opens its output file
>   only when `!accuracy`"); implement it (open the file and take the write path only for a run that
>   writes rows), then re-run `run.sh` and show the six `.bin` sha256s unchanged.
> - `src/ops/router.zig:16`, `src/ops/router.zig:36`, `src/ops/matvec.zig:5`,
>   `src/ops/matvec.zig:6`, `src/ops/rms_norm.zig:72` — five product doc comments now cite
>   `tests/golden/gen/ops.c`, which this change deletes, so a reader cannot resolve any of them.
>   Repoint them: `router_sum_minimum` at `tests/golden/gen/router.c:39`, `exact_dots` at
>   `tests/golden/gen/ops_common.h:523`, `hidden_size` at `tests/golden/gen/ops_common.h:72`. (The
>   same sentence's *numbers* must be read off the new files, not shifted by hand.)

### Nits from T-083 (DeltaNet recurrent step reference op)

> - `src/ops/delta_net.zig:40` — the doc comment puts the state block layout at
>   "`src/models/qwen4exp.cpp:916`". The 4-D reshape that lays the block out is **:917**
>   (`state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);`); :916 is
>   `build_rs`, which hands over the flat tensor and fixes no layout. The tree's own owners of this
>   fact agree on :917 — `tests/golden/gen/gdn_step.c:201,357,366` and `tests/golden/ops/README.md:302,312`
>   all say "the reshape at :917". Change `:916` to `:917`. (Implementer report, Deviation 7's
>   defence "`:917` is the `cb(...)` line" is also off by one: :918 is `cb`.)
(A second T-083 nit, "restore 102" for the `@exp` count in `src/ops/delta_net.zig:25-27`, was
removed by the humans: the T-083 retro re-measured 100 in every build mode, so the merged
comment is right. Leave it as it is.)

### Nits from T-084 (Golden data for gated dense attention, one query token)

> - `tests/golden/gen/gdn_step.c:394` prints "the eight .bin files this run writes cost
>   2 391 716 bytes in all", and the generated `tests/golden/ops/README.md` repeats it. That is
>   false about the set: `tests/golden/gen/run.sh` writes 21 `.bin` files, thirteen of them under
>   `tests/golden/quant/` (measured: 13 there, 8 in `ops/`). The base sentence was true ("the
>   seven files of this directory cost …"). Print "the eight .bin files of this directory cost
>   %s in all" instead, regenerate with `bash tests/golden/gen/run.sh`, and leave
>   `tests/golden/ops_test.zig:195`'s needle (`"cost 2 391 716 bytes in all"`) matching — it
>   pins the number, not the set, so it survives the wording fix untouched.

### Nits from T-086 (Golden data for the hyper-connection mix and combine)

> - `tests/golden/sample.zig:293` — the doc comment of `op_id_hc_mix` says "Its input section holds
>   the four streams, the gamma row and the block output, and for the mix case the residual streams",
>   which puts the block output in **both** cases. Case 1's input section is 20 480 elements, streams
>   plus gamma only: `hc_mix_test.zig:161` asserts `assert(head_input_elements == block_at); // case
>   1 has no block row and no residual row`, and the generated README says "Those two rows are what
>   case 1 lacks: its section ends after the gamma row" (README:532-533) and the framing table says
>   "the four streams, the norm gamma row and - for the mix case - the block output and the residual
>   streams" (README:71). Deviation 8's third bullet ("case 1's input holds the block output too, its
>   2 560 values end the section at `block_at`") is the false belief behind it — `block_at` is where
>   case 0's block row *starts*. Write: "Its input section holds the four streams and the gamma row
>   and, for the mix case, the block output and the four residual streams the combine adds to".
> - `tests/golden/hc_mix_test.zig:609` — `assert(finite <= item.last_byte - item.first_byte); // one
>   value per four bytes` can never fire: `finite` accumulates to at most `(file_bytes - 32) / 4 =
>   111 374` while the smaller of the two case spans is 176 676 bytes (README:566), so a factor of
>   four sits between the two sides whatever the bytes are, and the fact it names is carried by the
>   same test's `expectEqual((file_bytes - 32) / 4, finite)` at `:613`. Do not just delete it
>   (`assert_density` sits at 2.0276 over a 2.0 gate): count per case inside the loop and assert the
>   equality the comment states, e.g. `assert(values * 4 == item.last_byte - item.first_byte - 16)`
>   with `values` the case's three sections, which fails if `section_of` ever reads across a case
>   boundary.
> - `tests/golden/hc_mix_test.zig:243,245,263,266` — `Report.differing_elements` and
>   `Report.worst_index` are written and never read: the increment deleted and `>` weakened to `>=`
>   at `:264` both leave the suite green (measured above, 19/19). `gdn_step_test.zig:429` pins the
>   same quantity with `expectEqual(measured_index[case_index], report.worst_index)`; either pin the
>   worst index of each comparison in this file the same way (a measured literal per section) or
>   drop both fields and the `assert(report.worst_index < made.len);` at `:268`, which restates the
>   loop bound (`index < made.len`) and cannot fire.
> - `tests/golden/ops/README.md:18` and `:99` — the committed README says run.sh "compiles
>   `tests/golden/gen/ops.c`" and that the seed is "the `rng_seed` constant of
>   `tests/golden/gen/ops.c`". No `ops.c` exists in `tests/golden/gen/` (the generators are
>   `rms_norm.c … hc_mix.c` plus `dequant.c`, and `rng_seed` is `ops_common.h:81`). Pre-existing at
>   the base, but this change re-wrapped the paragraph holding `:18`, so fix it where it is owned:
>   the two heredoc sentences in `tests/golden/gen/run.sh` (before the `ops_gen` loop, and the
>   `Seed:` line), then regenerate. Nothing needles those sentences, so no test needs to change.

### From the humans (T-085 retro, proposal 3)

- `src/ops/attention.zig`: a `NaN` in the mask passes `!isFinite(mask_top)` (`@max` skips NaN)
  and only aborts later at `assert(sum >= 1.0)`. Assert that no mask value is NaN where the mask
  is read, and say in the doc comment that this is the contract: the runtime builds the mask
  itself, and ggml asserts the same (`ggml-cpu/ops.cpp`, `assert(!isnan(wp[i]))`). A `+inf` mask
  value stays refused as it is today; rename nothing.
- Same function: `kv_heads` is inferred as `k.len / (mask.len * elements)`, which silently
  re-maps head rows when a caller passes a longer cache with a shorter mask. Take the KV head
  count as an explicit parameter (the model configuration has it), assert `k.len` and `v.len`
  equal exactly `kv_heads * keys * head_elements`, and add a unit test where the old inference
  would have picked a wrong head count.
- The `tests/golden/gen/ops_common.h` nits of T-077 (opening `<op>.bin` too early, the
  `--accuracy` rewrite of `matvec.bin`) belong to T-093; drop them here if T-093 fixed them.

### Nits from T-087 (Hyper-connection reference ops)

> - `src/ops/hyper.zig:219-220` — the comment is inverted: "with one mean over all four elements the
>   first row is a thousand times the second". Measured on this fixture (`x = {3, 4, 3000, 4000}`,
>   gamma 1, `epsilon_model`): one shared mean answers `0.0011999995` for the first row and
>   `1.1999771` for the second, so the first row is a **thousandth** of the second (the numbers three
>   lines below, `0.0011999995` and `0.0015999993` for the first stream, are already right). Say
>   "the first row is a thousandth of the second". Plan-dictated text (`plan.md:581`); the
>   deviation-4 pass corrected ten other plan comments and missed this one.
> - `src/ops/hyper.zig:15` — the citation `qwen4exp.cpp:284` points at a blank line; the down
>   projection that reads `xn` is `:285` (`ggml_tensor * lo = build_lora_mm(w_down, xn);`), with the
>   inject projection at `:316` and the mean at `:298` already correct. Cite `:285`.
> - `src/ops/hyper.zig:159-161` — the "scale the sum once" order is untested: replacing
>   `total += xn[at] * sigmoid(gate[at]); … out[element] = total * inverse;` with
>   `total += xn[at] * sigmoid(gate[at]) * inverse; … out[element] = total;` passes 436/436, because
>   `1/4` is a power of two and scaling each term is exact, so no four-stream input can tell the two
>   apart (which also makes the README's "not divided per stream" and `hc_mix_test.zig:546-548`
>   unpin-able at that count). Pin it with a three-stream case in the `gate_and_mean` tests: `xn =
>   {1e8, 3, 1}`, `gate = {0, 0, 0}`, `out.len = 1`, `stream_count = 3` — the sum-then-scale answer is
>   `16666667` (`0x4B7E_502B`) and the per-term answer is `16666668` (`0x4B7E_502C`), measured.

### Nits from T-091 (One ULP comparison harness for every golden op test)

> - `tests/golden/compare.zig:194-195, 203-206, 272-273`: three comments state distances that are
>   false as written. `ulp_difference`'s doc says "A quiet NaN carries the key of a huge negative,
>   which puts it over two billion steps from any finite value", and the test comment repeats it for
>   `unwritten`. Counter-input: `unwritten` (0xFFFF_FFFF, key -2_147_483_648) is **8 388 608** steps
>   from `-std.math.floatMax(f32)` (0xFF7F_FFFF, key -2_139_095_040), and the negative quiet NaN
>   0xFF80_0000 (key -2_139_095_041) is **1** step from it. `ulp_order`'s "the most negative float is
>   the most negative key" has the same hole. Rewrite the claim to what holds and is used: `unwritten`
>   is 2 147 483_648 steps from +0.0 and never closer than 8 388_608 steps to a *finite* value, which
>   is outside the widest bound the area names (`hc_mix_test.zig:80`, `hc_ulp_max = 20_480`), and
>   `ulp_order` orders the *finite* values that way. (Pre-existing wording at the base, in three
>   copies — this change makes it one, so fix it once here.)
> - Dead aliases, three lines, all plan-dictated "aliases the shared three" in files that use two:
>   `tests/golden/compare.zig:11` `const expect = std.testing.expect;` (0 uses in the file; all 16
>   checks are `expectEqual`), `tests/golden/swiglu_test.zig:21` `const Report = compare.Report;`
>   (0 uses), `tests/golden/hc_mix_test.zig:24` `const ulp_difference = compare.ulp_difference;`
>   (0 plain uses; its six calls are all `worst_ulp_difference`). Delete the three lines; the alias
>   comment in hc_mix ("the three the shared harness holds") should then say two.

### Nits from T-092 (One table for the golden op set)

> - `tests/golden/gen/run.sh:229-234`: the byte sum fails silently instead of stopping the run. With
>   one name in `ops_gen` whose `.bin` the run did not write (measured by extracting the block and
>   running it), `wc -c` errors on stderr, the arithmetic expansion leaves `bin_bytes` at its old
>   value, and `set -euo pipefail` does not stop the script: it writes
>   `The 10 .bin files this run writes cost 2837244 bytes in all.` and exits 0, so a wrong count and
>   total land in the committed README. Do the sum through a checked file, e.g. inside the loop
>   `[ -f "$out_ops/$op.bin" ] || { printf 'run.sh: %s wrote no %s.bin\n' "$op" "$op" >&2; exit 1; }`
>   before `bin_bytes=$((…))`. The Zig side does catch the wrong document afterwards
>   (`ops_test.zig:167`), but only once the bad README has been written.
> - `tests/golden/ops_table.zig:4-6` and `tests/golden/gen/run.sh:226-228`: the doc comment says a
>   new golden op is "a row here and a name in `tests/golden/gen/run.sh`'s `ops_gen` list", and
>   `run.sh:228` says "the list that built the programs above … owns both numbers". `ops_gen`
>   (run.sh:77) only *compiles* the nine programs; the files themselves are written by the two run
>   loops at `run.sh:218` (`rms_norm matvec swiglu`) and `run.sh:222` (`mrope router conv1d gdn_step
>   dense_attn hc_mix`), which name the set a second time — nit 1's plant is exactly what adding a
>   name to `ops_gen` alone produces. Say "a name in `ops_gen` and in the run loop of its framing",
>   and drop the claim that `ops_gen` owns the count of the set.

### Nits from T-093 (`run.sh` writes the goldens into an output directory)

> - `tests/golden/gen/run.sh:15-18` — the header says "A run that stops in the middle therefore leaves
>   its destination exactly as it found it". Measured false for a failure inside the copy step:
>   `--out "$DIR"` where `$DIR/ops` is mode 000 exits 1 (`cp: cannot stat …/ops/.: Permission denied`,
>   `run.sh: the copy into the destination failed`) **after** refreshing `$DIR/quant`: a stale 1-line
>   `quant/README.md` became the generated 81-line one while `$DIR/ops` stayed stale. Say "a run that
>   stops before the copy step leaves its destination exactly as it found it" — the wording :289-290
>   already uses — since the next task (`golden_regen_ok`) will build on this guarantee.
> - `tests/golden/gen/run.sh:28` — `gen='' # the phase this run is in; empty before the first one and
>   after the last`: the second half is false. `gen` is set to `'the copy into the destination'` at :291
>   and never cleared, so it is non-empty after the last phase — which is exactly what makes the trap
>   name the copy step when `cp` fails (measured: P1's `run.sh: the copy into the destination failed`).
>   Drop "and after the last", or clear it (`gen=''`) after the final `printf`.
> - `tests/golden/gen/run.sh:35` — `[ $# -lt 2 ]` is not the emptiness guard the plan claims: `--out ""`
>   passes it, so `dest=''`. Measured: the run does its full ~1.6 s of work and then dies at
>   `mkdir: cannot create directory '/quant': Read-only file system` (exit 1) — as root, or on a host
>   where `/` is writable, it would write the goldens into `/quant` and `/ops`. Fix in place:
>   `if [ $# -lt 2 ] || [ -z "$2" ]; then` with the same message and exit 2, before any work.

### Nits from T-088 (Golden data for the PLE n-gram row lookup)

> - `tests/golden/ops_table.zig:115-117` — the rewritten comment is false: "the rest by name in
>   `tests/golden/ops_test.zig`". `ops_test.zig` never calls `op_id_of` (grep: 0 hits); the other four
>   kinds are asked by name in the test file of the op that owns them (`router_test.zig:24`,
>   `conv1d_test.zig:22`, `gdn_step_test.zig:31`, `ple_rows_test.zig:33`). The base comment said
>   exactly that; restore that wording and name the four files, within 100 columns.
> - `tests/golden/ple_rows_test.zig:398` — "head 15 is the last head of the last token" is wrong for
>   the index it describes: `head_count - 1` = 15 is head 15 of **token 0** (309 928 373); the last
>   token's head 15 is index 47 (303 365 432). The assert below compares index 15 with index
>   `2*head_count - 1` = 31, i.e. token 1's head 15. Say "head 15 of the first token, compared with
>   head 15 of the second".
> - Off-by-one citation ranges, same family the round already fixed at `:1120-1121`: the window rule
>   is at `qwen4exp.cpp:1099-1109` (1109 is `ctx[s] = cut ? eos : t;`), not `:1099-1108`
>   (`ple_rows.c:13`, `:175`, `:331` → the regenerated README at `ops/README.md:650`, and
>   `ple_rows_test.zig:213`); and the mixing/reduction is `:1112-1121` (`for (n = 2…)` through the
>   cast), not `:1110-1122` ("verbatim", `ple_rows.c:194`) — 1110 is the window loop's `}`. Fix the
>   `.c`, then regenerate; the test's needles must move with it.

### Nits from T-089 (PLE n-gram row lookup reference op)

> - `src/ops/ple_rows.zig:39` cites `src/models/qwen4exp.cpp:94` for
>   `ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram`. That line is blank in the reference;
>   the assignment is at `:95` (`awk 'NR==95' third_party/strata-llama/src/models/qwen4exp.cpp`
>   prints it), and this repo's own `tests/golden/ple_rows_test.zig:40` cites `:95` for the same
>   formula. Change `:94` to `:95` in `src/ops/ple_rows.zig` (the wrong number also sits in
>   `plan.md:14` and `plan.md:310`; do not copy it further).

### Nits from T-068 (Kill or claim every surviving mutant in the GGUF cursor, header and tensor types)

> - `src/gguf/model_files.zig:1138-1139` — the comment's error list is false about the set it names:
>   `every other test that builds it asks open or a caller of it for an error (`MissingKey`,
>   `FileNotFound`, `TensorOutOfBounds`)`. Only two other tests build the shared fixture —
>   `src/cli/inspect.zig:264` expects `MissingKey`, and `src/cli/dequantize.zig:241`/`:249` expect
>   `TensorNotFound` and `RowOutOfRange`. `FileNotFound` and `TensorOutOfBounds` (`:1106`, `:1116`)
>   belong to the *split-shard* fixtures and to a test that never builds this one. Replace the
>   parenthetical with `MissingKey`, `TensorNotFound`, `RowOutOfRange`.

### Nits from T-095 (One list of golden test modules, and one case-record prefix)

> - `tests/golden/compare.zig:60-61` and `:66-68` — the check order plan §4.3 calls "part of the
>   contract" is unpinned at two adjacent-guard junctions: no fixture has a head range with
>   `last_byte == 0` *and* `first_byte != 0`, and none has an inner case that both overlaps and claims
>   no byte. Measured in a copy of this commit: moving the head `empty_case` guard above
>   `first_not_at_start`, and the loop's `empty_case` guard above the `overlap`/`gap` guards, leaves
>   `zig build test` at `29/29 steps succeeded`, exit 0 — no input in the suite tells the orders
>   apart. Fix: in the test at `:408` add a first element `.range = .{ .first_byte = 1, .last_byte = 0 }`
>   and expect `Cover.first_not_at_start`; in the test at `:428` add
>   `.{ .range = .{ .first_byte = 0, .last_byte = 100 } }, .{ .range = .{ .first_byte = 99, .last_byte = 99 } }`
>   and expect `Cover.overlap`.
> - `tests/golden/hc_mix_test.zig:587` — `assert(finite <= item.range.last_byte - item.range.first_byte);`
>   is dead: `finite` accumulates over both cases (`:578`) while the right-hand side is one case's byte
>   length, so the running maximum 111 374 never approaches the smaller case's 176 676. Measured at
>   this commit and pre-existing at the base (same operands): widening the bound by 1 000 000 leaves
>   the suite green, exit 0. Fix it per case, where it is exact: count the values of the case the loop
>   is inside and assert `case_values * 4 + sample.op_header_bytes <= item.range.last_byte -
>   item.range.first_byte` (`mix_case_bytes` and `head_case_bytes` are `16 + values * 4`,
>   `hc_mix_test.zig:69-70`), and change the trailing `// one value per four bytes` to say what the
>   guard now checks. The M3 goldens copy this loop, so a copied dead guard is worse than none.

### From the humans (2026-11-26)

- **The 9 citations `citations-bad` lists** (the fitness report's "Citations that point at no
  code" section, `fitness/citations.sh`): each cites a blank line or a range that starts or ends
  on one, e.g. `src/ops/delta_net.zig:43` cites `ops.cpp:1479-1488` where 1479 is blank and the
  loop starts at 1480. Open each cited file, cite the lines that hold what the sentence says, and
  fix every copy of the same citation in one edit (the generator's C, its README and the Zig test
  pin the same sentence: regenerate). `citations_bad` is 0 at the end.
- `src/quant/testing.zig:5-8` (T-067 proposal 3): "Every tensor these tests hand to
  `dequantize_rows` is read back out of a whole GGUF built here and parsed by `gguf/file.zig`" is
  false for the assembled tensors (rewritten `info.dimensions[0]`, windowed `data`). Say "The bytes
  every test hands".

### Nits from T-107 (The model configuration's array keys, and where PLE injects)

> - `src/model/config.zig:875`: the marker prefill is pinned in only one of its two directions.
>   Deleting `@memset(uint64_scratch, fixture_unwritten_u64);` from the `.int32_array` branch leaves
>   `zig build test` at exit 0 (measured this session, copy with warm cache), so an `int32` row broken
>   to `uint64` — `qwen4exp.rope.dimension_sections` or `qwen4exp.ple.layers` — still carries another
>   row's leftovers, which is the very non-determinism round 1's nit 3 was raised about. Do: extend
>   the test at `:2056` (or a sibling that shares its body) with a second `parse_fixture` using
>   `.broken_array_key = "qwen4exp.rope.dimension_sections"`, `.broken_array = .wrong_element_type`,
>   and assert the parsed array's element type is `int64`, its count is `4`, its payload is `4 * 8`
>   bytes, and each of its four elements read back as `18446744073709551615`
>   (`std.math.maxInt(u64)`), so both `@memset`s are pinned.
> - `src/model/config.zig:2300-2303`: the comment assigns the two tests the wrong jobs. It says "the
>   test below … is what keeps it from being a guard that only ever refuses", but the test below
>   (`:2352`) is a *refusal* case — what shows the `size >` half ever fires. What shows the half does
>   not over-refuse is this case at `:2304`, which is exactly what a `>=` widening trips (measured:
>   that mutant fails `'a head's offset and row count fit the row index the gather addresses'`).
>   Do: split the sentence — this file pins "the half does not refuse at the bound", the test at
>   `:2352` pins "the half refuses before the sum traps".
> - `src/model/config.zig:856-860`: the sweep asserting that no `array_specs` row holds either marker
>   runs at runtime over a compile-time table, so no test can pin it — deleting the whole loop leaves
>   `zig build test` at exit 0 (measured). That is the same class of fact this round moved into
>   `comptime { … }` at `:827-833` and `:216-218`. Do: move it to a `comptime { for (array_specs) … }`
>   block directly under `fixture_unwritten_i32` / `fixture_unwritten_u64` (`:839-840`), which keeps
>   the check and stops asserting at runtime what the compiler can refuse.

### Nits from T-097 (Bind a layer's weights by name)

> - `src/model/weights.zig:370-371` and `:376`: two counts in `derived()` still skip the range guard,
>   and one postcondition assert is reachable from a hand-assembled `Config`. Measured in the scratch
>   copy: with `config.ple.conv_kernel = 0` (same for `embedding_length_per_layer_input = 0`)
>   `derived()` succeeds with `ple_conv_kernel = 0` and `bind_layer(0)` answers `error.WrongShape`
>   (`PROBE bind_layer(0) with ple.conv_kernel=0 answers error.WrongShape`), while the doc comment
>   this change rewrote says a config outside the range a stored dimension can hold "never reaches a
>   lookup"; with `head_count = 1`, `head_offsets[0] = 0`, `head_vocab_sizes[0] = 0`, `derived()`
>   panics at `assert(out.ple_rows_min >= 1 or config.ple.head_count == 0)` (`panic: reached
>   unreachable code`, 337/338 with that one crash). Both are pre-existing at the round-1 tree, but
>   the round's new guard is exactly this hazard class. Fix in one place: price the two `@intCast`
>   counts through `dimension_range` (its own bound is already `value < 1`), and refuse `sum == 0`
>   with `ShapeOutOfRange` in `ple_rows_min` beside the existing `sum > element_count_max` guard, so
>   `:376` cannot be reached by any config.
> - `src/model/weights.zig:676`: the comment cites `src/models/qwen4exp.cpp:116-119` for "the
>   reference gathers by that same sum", but those lines are the *refusal* (`head_vocab_sizes[h] ==
>   0`, `head_offsets[h] + head_vocab_sizes[h] > INT32_MAX`, which `src/model/config.zig:399-407`
>   ports). The max over that same sum is at `:175` (`ple_rows = std::max(ple_rows, (int64_t)
>   hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);`) and the row gather at `:1121`.
>   Cite `:175` for the sum the function computes.

### Nits from T-098 (The layers' glue ops: L2 norm, gated RMSNorm, softplus and the sigmoid gates)

> - `src/ops/l2_norm.zig:98-100,108` — in the row-of-four test, the hand-arithmetic list "each answer
>   is x/5.477226: 0.18257418, 0.36514836, 0.54772256, 0.73029672" matches no quantity the sentence
>   names for two of its four values: the pinned f32 prints `0.18257418, 0.36514837, 0.5477226,
>   0.73029673` (probe of `l2_norm` itself, Debug), the exact `x/sqrt(30)` is `0.18257419, 0.36514837,
>   0.54772256, 0.73029674`, and the divisor the sentence writes, `5.477226`, gives `0.18257417,
>   0.36514834, 0.54772252, 0.73029669` (python). Element 3 quotes the exact value and element 1 the
>   f32, while `0.36514836` and `0.73029672` match neither. Quote the four printed f32 values (or
>   write the divisor as `sqrt(30)` and use the exact list). Same test: `try expect(out[3] > 0.73 and
>   out[3] < 0.731);` (`:108`) cannot fire once the exact pins at `:105-106` pass — my divisor-5 plant
>   failed at `:106` before that range check was reached — so it restates a weaker bound on a value the
>   line above already fixes bit-exactly. Delete it, or restate it against a quantity the pins do not
>   already fix.

### From the humans (2026-11-27, T-106 retro proposal 3)

> - The doc comment of `fixture_specs` (`src/model/config.zig`, or `src/model/testing.zig` after
>   T-108) says the fixture's values are "every one of them `uint32` or `float32` in the real
>   file". Two are not: `general.architecture` is a string, and `qwen4exp.ple.layers` is
>   `array<int32>`. Say "every one of them but `general.architecture`, a string, and
>   `qwen4exp.ple.layers`, `array<int32>` there". The T-097 nits on `ple_dim`, `ple_conv_kernel`
>   and `ple_rows_min` belong to T-109: drop them here once T-109 is done.

### Nits from T-108 (Move the config fixture and tests out of `src/model/config.zig`)

> - `src/model/config_test.zig:1-6` — the header says "every one builds a metadata-only GGUF with the
>   fixture of `testing.zig`, parses it with `gguf/file.zig`" and "Each test declares its own
>   `fixture_buffer_bytes` buffer"; both are false for 2 of the 41 tests in the file: `:185` ("row i
>   of `key_reads` names field i of `Config`, and the fixture holds every key") compares the two
>   tables through `has_fixture_key`/`arrays_named_by_reads` and builds no GGUF, and `:1198` ("a PLE
>   head size past the row index is refused before that sum is taken") hands a hand-assembled `Ple`
>   to `check_ple_head_ranges` and never reaches `from_metadata`. Verified by scanning each of the 41
>   bodies for `parse_fixture`/`build_fixture`/`config_of`/`expect_config_error`: 39 hit, 2 do not.
>   Scope the quantifier instead of deleting the sentence, e.g. "all but two tests build a
>   metadata-only GGUF …; those two ask about the fixture's tables, or about a `Ple` assembled by
>   hand." This fix contradicts plan-authored text — plan.md:1061 and plan.md:1064 (Appendix B's
>   fence) under §9's "no comment is re-flowed except the two `config.zig` header lines" — so the
>   follow-up task must say it is amending that sentence.

### Nits from T-109 (One `Config.validate` that every consumer of a `Config` can rely on)

> - `src/model/config_test.zig:1271` — `config.ple.heads_per_ngram = 3; // the count `read_ple` would
>   derive 6 heads from` is false, and is copied from `plan.md:2164`. `check_ple_counts` derives
>   `(ngram_size - 1) * heads_per_ngram` (`src/model/config.zig:478`), and this fixture's
>   `ngram_size` is 4, so 3 derives **9** heads, not the 6 the helper sets two lines below: the
>   baseline config is not one `read_ple` could produce, while its comment says it is. Set
>   `heads_per_ngram = 2` (`(4-1)*2 = 6`, comment kept true) — I applied exactly that in the scratch
>   copy and `zig build test` exits 0 with no other test touched — or drop the derive claim.
> - `tests/equivalent_mutants.jsonl:22` — the claimed-equivalent reason says
>   "`ple_rows_min` seeds least to `maxInt(u64)`". It does not: `src/model/weights.zig:697` is
>   `var least: u64 = 0;`, and the bound argument that follows (no sum reaches the seed) is not what
>   makes the mutant equivalent. Rewrite the reason to the argument that does hold: in a running-max
>   walk, `least = sum` when `sum == least` writes the value already there, so no config answers
>   differently; keep the file's one-line JSONL shape and append in place of that line.

### Nits from T-110 (Fix the nine bad source citations)

> - `src/ops/delta_net.zig:40` — the sentence Appendix A edited still says "the reshape at
>   `src/models/qwen4exp.cpp:916`", but 916 is `ggml_tensor * state =
>   build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);`; the reshape is
>   `:917 ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs)`, which this very
>   commit cites correctly at `tests/golden/gen/gdn_step.c:102`. Change `:916` to `:917`. Pre-existing
>   at the base (`git show 5af92f3:src/ops/delta_net.zig | sed -n 40p`); `plan.md:298-299` (§9) names it as a citation to
>   leave alone -- "`src/models/qwen4exp.cpp:916` … stay as the base has them - they resolve, and their
>   lines were read" -- and `plan.md:229` (§7 item 9) lists it among the citations "verified where they
>   are cited"; both are refuted by the line itself. Measured:
>   `citations.sh` reports `bad 0` both before and after the plant (my P3), so no gate can see it.
> - `tests/golden/gen/gdn_step.c:45` — "`ssm.group_count` for the key heads and
>   `ssm.time_step_rank` for the value heads (src/models/qwen4exp.cpp:34,36)" maps `group_count` to
>   34, but 34 is `ml.get_key(LLM_KV_SSM_INNER_SIZE, hparams.ssm_d_inner);`; `group_count` is read at
>   `:37` (`LLM_KV_SSM_GROUP_COUNT, hparams.ssm_n_group`), as this tree's own
>   `tests/golden/ops/README.md:252` already records ("group_count: `16` … read at
>   src/models/qwen4exp.cpp:37"). Change the pair to `:37,36`. Lines 44-45 are a plain comment, not a
>   `printf` argument, so regenerating leaves every golden byte identical. Pre-existing at the base
>   (`git show 5af92f3:tests/golden/gen/gdn_step.c | sed -n '44,45p'`), invisible to the gate
>   (P2/P3 above).

### Nits from T-119 (`Config.validate` checks the PLE head count against the n-gram counts)

> - `src/model/config.zig:562` — the zero-count marker next to the new guard is unpinned, so the suite
>   never says whether a block whose two factors are set but whose `head_count` is 0 is accepted as
>   "no PLE block" (the documented marker) or refused as a mismatch. Plant `if (ple.head_count == 0
>   and ple.ngram_size == 0) return;` in the copy described above: `683/683 tests passed`, exit 0 —
>   nothing distinguishes the two answers. Pre-existing at the base (`8dfa1c5` has the same early
>   return), but this change puts the mismatch guard four statements below it, and T-100..T-103 will
>   index by exactly this count. Fix: in `src/model/config_test.zig:1329` replace
>   `absent.ple.ngram_size = 0;` with `absent.ple.ngram_size = 3;` and add
>   `absent.ple.heads_per_ngram = 3;` (keeping `head_count = 0` and `try validate(&absent)` at
>   `:1333`, and correcting "an n-gram of no positions" at `:1325`); with that fixture edit the same
>   plant fails (`682/683 tests passed`, 1 failed), measured in the same copy.
> - `src/model/config_test.zig:1212-1214` — "The other five heads keep the baseline's pair, so the
>   walk runs over 6 heads and stops at the offending one rather than at a single-head block" is
>   false for this test: the offending pair is at index 0, the first slot the walk reads, so it stops
>   after one head and never reads the other five; the only thing here that speaks about six is
>   `expectEqual(@as(u32, 6), huge.ple.head_count)`, which pins the fixture. (The walk's upper bound
>   is pinned elsewhere: narrowing `for (0..ple.head_count)` to `for (0..1)` fails 2 tests, the
>   GGUF-fixture refusals that put a bad pair at index 7 — so the claim is not covering a hole, it is
>   describing this test wrongly.) Fix: either restate it as "the block declares the baseline's six
>   heads and the refusal comes at the first one", or move the pair to
>   `huge.ple.head_offsets[5]`/`head_vocab_sizes[5]` and leave index 0 at the baseline's `7 / 4`, which
>   makes the sentence true.

### Nits from T-120 (Move the weight binder's fixture and tests out of `src/model/weights.zig`)

> - `src/model/weights.zig:20` — the comment `// test-only: the writer the fixtures build with` now
>   sits above `const gguf_model_files = @import("../gguf/model_files.zig");`, because the two
>   declarations it described (`gguf_builder`, `gguf_file`) were deleted two lines below it in this
>   change. It now claims a product import is test-only, while the product uses it for `ModelFiles`,
>   `Tensor` and every `find_tensor` call. Delete the comment line; the true version already sits
>   where it belongs at `src/model/weights_test.zig:12`.
> - `src/model/weights.zig:161-162` — `Model`'s doc says `per_layer_token_embd` "is null exactly when
>   `config.ple.head_count` is 0, the same condition that makes `Layer.ple` null". The second half is
>   false: `bind_layer` prices the layer's PLE half on two conjuncts (`src/model/weights.zig:500-501`,
>   `head_count != 0 and model_config.injects_ple(...)`), and the task's own fixture refutes it —
>   `weights_test.zig:299` sets `ple.head_count = 2`, `:589` asserts `layer.ple == null` for a block
>   that injects nothing, and `:448` asserts a non-null `model.per_layer_token_embd`. Pre-existing at
>   the base (plan.md:106–107 repeats it as true), and Deviation 1 already dropped the same clause
>   from `bind_ple_table`'s doc, leaving the file contradicting itself. Delete the clause
>   "`the same condition that makes `Layer.ple` null`" (or write "null exactly when
>   `config.ple.head_count` is 0; a layer's own `ple` additionally needs `injects_ple`").

### Nits from T-112 (Comments in `src/ops/`, part 1: fewer, and cite functions, not lines)

> - `src/ops/attention.zig:35-36`: the public doc says the op is "bit for bit the reference's", which the
>   same comment block contradicts four lines earlier ("a plain-f32 version of it sits up to 3984 ulps
>   from ggml's bytes") and which the tree's own golden comparison measures false: `zig build test` prints
>   "dense attention op case 0: 5910 of 6144 values exact, worst 3 ulps", "case 1: 3653 of 6144 … worst
>   3760 ulps", "case 2: 4115 of 6144 … worst 3985 ulps" for `tests/golden/dense_attn_test.zig:821`, whose
>   `attention` is `@import("ops").attention` — this op. The phrase is inherited from `9af7d5f` unchanged,
>   so it is the one false claim the sweep did not reach. Replace it with what is true and checkable: the
>   op takes the reference's expressions and order (dot in element order, scale then mask, row maximum,
>   `ggml_float` sum, `ggml_vec_mad_f32`, sigmoid last), not ggml's bits.

### Nits from T-113 (Comments in `src/ops/`, part 2: fewer, and cite functions, not lines)

> - `src/ops/swiglu.zig:22-23` — the new doc clause "and finite operands give no NaN and no infinity"
>   is false as written: with `gate = 1e38`, `up = 1e38` (both finite) the product is `+inf`
>   (measured: `silu=1e38`, `product=inf`). The base sentence was hedged ("no input of any case
>   produces a NaN or an infinity while the operands are finite"); re-hedge it to the fixtures
>   ("no case below yields a NaN or an infinity") or delete the clause.
> - `src/ops/ple_gate.zig:59-60` — "both past the 1.0 a saturating gate stops at" is false:
>   `sigmoid(4) = 0x3F7B6541` (0.982) and `sigmoid(9) = 0x3F7FF7EA` (0.99988) are both *below* 1.0,
>   and a sigmoid never passes it. Say "both nearer 1.0 than the pair the test asserts", or drop the
>   clause; the two hex values are fine.
> - `src/model/weights_test.zig:813` — the only line citation in the tree that points into the swept
>   files, and this diff made it stale: it reads "which `src/ops/ple_rows.zig:27` prices at 64", but
>   line 27 is now `pub const Parameters = struct {` (`head_count_max` sits at :35). Re-point it to
>   "`head_count_max` of `src/ops/ple_rows.zig`". It is outside the task's file list, and the task's
>   sweep grep is confined to the listed files, so it needs its own change rather than this round's.

### Nits from T-111 (Find why `hc_mix_test` fails in ReleaseSafe)

> - `tests/golden/gdn_step_test.zig` has no terminating ReleaseFast compile, so
>   `zig build test -Doptimize=ReleaseFast` can never print a `Build Summary:` for the tree and every
>   future round burns 30+ minutes rediscovering it. Measured this session: that file alone was cut at
>   820 s (-j2, 19 s user), 800 s (-j4, 68 s user) and 300 s at -j1 with one `zig` process at 99.7 %
>   CPU and 449 MB RSS (running, not swapping) at the cut, while in the same ReleaseFast run the other
>   twelve golden modules each compiled in 9-18 s and the whole tree minus that one root passed
>   `655/655 tests passed` in 50 s. Bisect it in a scratch copy by keeping halves of the file's
>   test/derive blocks (`rederive_head:152`, `rederive_case:203`, the `operands_into:578` tests at
>   `:623` and `:667`, the count-limit tests at `:480` and `:512`) with
>   `zig build test -Doptimize=ReleaseFast`, then split or shrink the offending block so its ReleaseFast
>   compile lands in the same 20 s band as the other golden files, pins unchanged.
> - `fitness/run.sh:311` (`test_ok=$(run_step test … zig build test --summary failures)`) runs only
>   Debug, so the whole class this task was opened for is invisible to every gate: my plant
>   `tests/golden/hc_mix_test.zig:186` `*const volatile [4]u8` → `*const [4]u8` passes Debug
>   `404/404 tests passed` (exit 0) and fails ReleaseSafe `403/404 (1 failed)` (exit 1). Add a
>   ReleaseSafe test step and gate it: measured cost is 48 s wall for the full tree in ReleaseSafe
>   (29/29 steps, 683/683) against a Debug full-tree run of the same order, in the same warm global
>   cache.
> - `tests/golden/hc_mix_test.zig:182` — "`the pinned distances of the `measured_ulp` tables move with
>   it`" names the wrong table: `measured_ulp` (`:85`) is exactly the table that does *not* move, and
>   `measured_combine_ulp` (`:91`) is the only one that does. Measured: base Debug vs base ReleaseSafe
>   full tree differ in one `golden output` line only (the missing
>   `golden output[8160] bdbf6000 is 8192 ulps from bdbf8000, 1900 of 10240 differ`); the
>   `measured_ulp` distances 16, 23, 2, 2, 17408, 20480 print identically in both modes. Say
>   `measured_combine_ulp` moves (8 192 at runtime, 0 folded) and that `measured_ulp`'s pins do not,
>   and name the folded operand as the inject row (`output_at(case_index, inject_at + stream)`,
>   `:332`), not "a recorded gate" — the gate rows are `gate_at`, and their `sigmoid` does not move
>   today.

### Nits from T-130 (Comments in the golden test harness, part 3: dense attention: fewer, and cite functions, not lines)

> - `tests/golden/dense_attn_test.zig:742` — `var kept: [kv_values]f32 = undefined; // one KV head's
>   worth, to exchange the two with` is false by a factor of two: `kv_values == 3_584` is *both* KV heads
>   (`kv_head_count * rows * head_elements`, and the comptime block asserts `kv_values == 3_584`), which
>   is exactly what the next line pins with `expectEqual(kv_values, held)` and what `@memcpy(&kept, &k)`
>   copies. Base text, but the task orders false comments corrected, not kept: delete the trailing
>   comment, or write `// a copy of both KV heads, to exchange the two with`.
> - `tests/golden/dense_attn_test.zig:78` — `/// Each case's own worst difference, and the output element
>   where it was measured. Units: ulps.` documents two constants (`case_worst_ulp` at :79 and the
>   undocumented `case_worst_index` at :80) but now names only ulps, so the element counts read as ulps.
>   The base said `Units: ulps and elements`; restore that ending — no new line, same sentence.
> - `tests/golden/dense_attn_test.zig:70` and `:75` — `Units: ulps; the head test keeps the two equal`
>   and `Units: ulps; the gate test keeps the two equal` lost their referent when the sweep deleted the
>   one-line docs over `mirrored_worst_index` (:71) and `shifted_gate_worst_index` (:76): read alone,
>   "keeps the two equal" says `2_179_754_183 == 4_416`. Reword in place to name both, e.g. `keeps this
>   and the constant below equal to what the head test measures`, without adding a line.
> - `tests/golden/dense_attn_test.zig:437` — `// Every recorded operand is finite, and so is everything
>   the op wrote.` overstates the loop below it: it walks `k_at` and `v_at` only, and nothing in this
>   file checks `Q` or the gate section for finiteness. Base text, and the task owns false quantifiers:
>   drop `Every recorded operand` to `The `K` and `V` the case records are finite, and so is everything
>   the op wrote.`

### Nits from T-126 (Split `src/model/config_test.zig` in two)

> - `src/model/testing.zig:551-553` — the doc comment ends "The caller owns the buffer." That is false
>   at this declaration: `config_of(fixture)` takes no buffer; `var buffer: [fixture_buffer_bytes]u8`
>   is declared inside it at line 554 and dies with the call, and the `gguf.File` is deinits'ed at line
>   556 before `from_metadata`'s `Config` is returned. It is copied from `parse_fixture`'s comment at
>   `:534` ("The caller owns the buffer and deinits the file"), where it is true. Rewrite it to the
>   invariant that holds here — the returned `Config` borrows nothing (every `Ple` array is a fixed
>   `[N]u64`, `config.zig:169-172`), so it outlives the call.

### Nits from T-116 (Comments in the remaining golden op tests, part 1: fewer, and cite functions, not lines)

> - `tests/golden/hc_mix_test.zig:562-563`: `const file_checksum: u64 = 10_085_436_427_191_572_662;`
>   and `const gamma_not_one: u32 = 10_240;` lost both their base doc lines and, at `:402`, the
>   sentence saying why the count is taken ("a row of ones would make the scale step a no-op").
>   `gamma_not_one` is now a bare `10_240` sitting three lines under `const dim: u32 = streams *
>   width; // 10 240` at `:32`, so a reader can take the count for `dim`. Restore the two base doc
>   lines verbatim ("FNV-1a of the whole file, read off the generated bytes." and "Gammas of the
>   recorded norm rows that are not exactly 1.0, read off the generated row and stated in the README's
>   section for both cases. Units: elements."). The per-file sum goes 70 → 73 and the four-file total
>   160 → 163, still under the task's 191 and the plan's 175.
> - `tests/golden/router_test.zig:375`: `for ([_]u64{ 8, 16, 200, 2064, 2104 }) |end|` now carries no
>   comment, so nothing in the file says which byte offset is which cut, and the test's own name
>   ("refused before any section is sliced") is unattributed. The deleted base sentence was also
>   imprecise — it called all three of 200, 2064 and 2104 "section boundaries", but 200 is inside the
>   logits. Replace it with one line that decodes the list correctly against the case-0 map at `:55`
>   (`input 16..2064`, `aux 2064..2104`, `output 2104..2144`): 8 half a header, 16 a whole header and
>   no section, 200 cut inside the logits, 2064 with the logits and no ids, 2104 with the ids and no
>   weight.

### Nits from T-127 (`inspect --metadata`: print every metadata key of the real model)

> - `src/cli/inspect.zig:4`, `:208` and `:227` say the dump is "one line per metadata key/entry", and
>   the plan's §2 decision is that a string prints with no escaping — so on the real model that
>   sentence is false: the 67 entries of shard 1 occupy 250 lines because
>   `tokenizer.chat_template`'s value holds newlines (`tokenizer.chat_template: string = "{%- set
>   image_count = namespace(value=0) %}` starts one entry that runs to the end of the template). Do
>   two things: reword those three sentences to say one entry per entry, a string's own newlines
>   printing as the file holds them; and pin the no-escaping decision in the fixture, e.g. add
>   `try builder.add_string("dump.newline", "a\nb");` at `src/cli/inspect.zig:751` and a `dump_line`
>   expectation for it — measured gap: replacing the `.string` arm's value with
>   `value[0..std.mem.indexOfScalar(u8, value, '\n') orelse value.len]` (a "one line per entry" fix)
>   leaves `zig build test` at exit 0, 385/385 steps.
> - `src/cli/run.zig:122`: the flag guard's content boundary is pinned only on the short side. Replacing
>   `!std.mem.eql(u8, arguments[2], flag_metadata)` with
>   `!std.mem.startsWith(u8, arguments[2], flag_metadata)` exits 0 (385/385), so nothing refuses
>   `--metadata=x`; the §7.10 list at `src/cli/run.zig:375-380` refuses `--meta` and `-metadata` but
>   never a longer or differently-cased spelling, unlike the command name, which is pinned against
>   `inspector` and `INSPECT`. Add `&.{ "inspect", "m.gguf", "--metadata=x" }` and
>   `&.{ "inspect", "m.gguf", "--METADATA" }` to that `refused` set.

### From the humans (2026-11-29: T-130 retro, proposals 1, 3 and 4)

> - `tests/golden/dense_attn_test.zig`, the doc comment of `rederive_head`: it lists "the dot
>   scaled by `kq_scale`" among the steps of `ggml_compute_forward_soft_max_f32`. The scale is
>   there (`ggml_vec_scale_f32`); the dot is not: it is the generator's `ggml_mul_mat(k, q)`, which
>   the helper recomputes. Drop the words "the dot scaled by `kq_scale`," or say where the dot
>   comes from.
> - Four sentences the evaluators of T-115 and T-129 noted and no task carries: the doc comment of
>   `aux_bytes_per_value` in `tests/golden/sample.zig` (it names the rope, router and conv kinds,
>   and `read_op_case` prices more kinds at that constant); the `//!` header of
>   `tests/golden/ops_table.zig` (it leaves out the readers that kind the cases);
>   `tests/golden/gdn_step_test.zig`, "neither reads a second case" (nothing names the two); and
>   the `//!` header of `tests/golden/ops_test.zig`, "those files" (no referent). Make each say
>   what it means, or delete it.
> - One-line comments that stop mid-sentence: the plan check now flags a new one (T-130 shipped
>   six). These are the base's own, found by `comment_cut` on 2026-11-29; end each with its
>   punctuation, or delete it where the code says it:
>   `src/gguf/builder.zig` "signedness only; the bits written are the element's own",
>   `src/model/config_test.zig` "every key asked for is in one of the two fixture tables" and "the
>   group's keys too, or its reader reads a key nobody wrote", `src/model/weights.zig` "a tied
>   `output` reuses `token_embd`'s view, so one fewer name was bound",
>   `src/model/weights_test.zig` "the next tensor starts on an aligned byte" and "five fields plus
>   the PLE table", `tests/golden/gdn_step_test.zig` "the byte map, in the sentence the
>   regenerated README prints".

### Nits from T-128 (`error.ShapeOutOfRange` names the quantity that is out of range)

> - `src/model/weights.zig:283-300,344-425` — the 28 quantity strings, the only new semantic content,
>   are pinned for 4 of 27 distinct names (`embedding_length`, `attention_key_length`, `value_dim`,
>   `expert_count`); the mutation tool cannot reach them (its operators never touch string
>   literals), so `27 of 27 killed` says nothing about them. Plant run this session: exchange
>   `"attn_kv_columns"` and `"attn_v_columns"` at `src/model/weights.zig:368,369` → `zig build test`
>   in a scratch copy prints `29/29 steps succeeded`, nothing fails. The gap is not equivalent:
>   probe inputs run this session reach a name for each of 19 more quantities, so add one fixture per
>   reachable quantity in `src/model/weights_test.zig` (same shape as `fix_price` at :353) asserting
>   the literal name — measured pairs: `hyper_connection_count=0`, `hyper_connection_low_rank=0`,
>   `hc=2^24 & embedding_length=2^22` → `hc_dim`; `attention_value_length=0`, `head_count=0`,
>   `head_count=head_count_kv=2^23 & attention_key_length=2^23` → `attn_out_rows`, with key_length
>   `2^22` → `attn_q_columns`, and `head_count=head_count_kv=2^24 & key_length=1 &
>   attention_value_length=maxInt(u32)` → `attn_v_columns`; `indexer_key_length=0`,
>   `indexer_head_count=0`, `indexer_head_count=indexer_key_length=2^23` → `index_q_columns`;
>   `ssm_state_size=0`, `ssm_time_step_rank=0`, `ssm_conv_kernel=0`, `ssm_group_count=0`,
>   `ssm_state_size=ssm_group_count=maxInt(u32)` → `key_dim`, `ssm_state_size=2^23 &
>   ssm_group_count=2^22` → `conv_columns`; `expert_feed_forward_length=0`,
>   `expert_shared_feed_forward_length=0`. In the same edit, record that four names no input can
>   report — measured: `head_count_kv=0` → `HeadCountNotMultiple` with `out_of_range == ""`; the two
>   PLE counts as zero → their own `validate` errors, and a `u32` cannot pass `2^45`;
>   `attn_kv_columns` is never the first refusal because `head_count_kv` tiles `head_count` and
>   `attn_out_rows` and `attn_q_columns` are priced before it (probe with
>   `head_count=head_count_kv=2^24, key_length=2^21, value_length=2^21` answers `attn_q_columns`).
> - `src/model/weights.zig:718-719` — the comment's second clause is false as written: "a single count
>   is refused by being zero, and `validate` refuses that first" holds only for the two PLE counts.
>   For `embedding_length`, `head_count`, `ssm_state_size`, `ssm_conv_kernel`, `ssm_group_count` and
>   `expert_count`, zero is refused by `dimension_range` itself (the new test at
>   `src/model/weights_test.zig:795` proves the `embedding_length` case, and the probes above prove the
>   others), so read as-is the comment says `dimension_range`'s `value < 1` branch is dead when it is
>   the branch half the new tests exercise. Fix: qualify it, e.g. "Past a config count's own width, so
>   only a product of counts can leave the top of the range; a PLE count of zero is refused earlier, by
>   `validate` (`PleConvKernelZero`, `PleEmbeddingLengthZero`)."

### Nits from T-131 (An `expf` that matches the reference bit for bit)

> - `tests/golden/hc_mix_test.zig:133-135` states something false about a boundary now that the
>   derivation calls `ops.expf`: "an optimized build otherwise folds the derive it feeds, and its
>   `exp` of a recorded gate answers bits the `Debug` run of the same source does not -- the pinned
>   distances of the `measured_ulp` tables move with it". It does not hold for the shipped code.
>   In a copy, deleting `volatile` at `:140` (`const bytes: *const volatile [4]u8` →
>   `const bytes: *const [4]u8`) and re-running `zig build test -Doptimize=ReleaseSafe` leaves every
>   pinned distance identical to the baseline (`16`/`23`/`17408`/`20480` ulps,
>   `7680`/`8740`/`2434`/`2487` differing), exit 0, no new assertion prints; the Debug run with the
>   same plant is identical too. The claim is a leftover of the `@exp` derivation: with `volatile`
>   removed *and* `sigmoid` back to `@exp`, the same ReleaseSafe run fails
>   (`expected 2434, found 2429`, `expected 0, found 93`, exit 1). Do instead: keep the `volatile`
>   and reword the sentence to what a measurement supports — the load keeps the embedded sections
>   from being constant-folded into the derive — or, if the bit-moving claim is to be kept, re-run
>   the plant and paste the mode and numbers that show it. (`zig build test -Doptimize=ReleaseFast`
>   did not finish inside my 840 s budget: `not run`; that is the one mode where the claim might
>   still hold.)

### Nits from T-132 (Split `src/model/config.zig`: reading the metadata apart from the rules of a `Config`)

> - `src/model/config_rules.zig:13` — the doc line carried verbatim from base `config.zig:18`,
>   ``Every way `from_metadata` can fail.``, is false for one of the set's 18 members:
>   `FullAttentionIntervalZero` is returned at exactly one place in the tree,
>   `config_rules.zig:199` inside `layer_kind` (measured: `grep -rn 'return error.FullAttentionIntervalZero\b' src`
>   prints that one line), and `from_metadata` can never produce it — its `validate` refuses
>   `full_attention_interval == 0` earlier with `BlockCountNotMultiple` (`config_rules.zig:164`, via
>   `divides(count, 0)` returning false). The sentence is equally false at `b8477c2`, so this is not a
>   regression, but the move is what puts it in a file that never mentions `from_metadata` while naming
>   a function two files away. In a follow-up task (this one's byte-identity acceptance forbids it),
>   reword to what the set is: the errors the reader and these rules answer with, e.g. "Every error
>   these rules and the reader of `config.zig` answer with" — or keep the sentence and add that
>   `FullAttentionIntervalZero` comes only from `layer_kind`, which `config_validate_test.zig:330-331`
>   pins as the expected refusal.

### Nits from T-099 (`app forward --check`: run the model and compare it with the reference, layer by layer)

> - `src/cli/run.zig:119` (with `src/cli/forward.zig:119-124`, `src/cli/run.zig:7-8`, `:491-492`) —
>   `forward` now fails with no word printed at all for every error that reaches `check` before
>   `write_report` has a capture name: measured in my copy, `app forward --check /nonexistent-dir` and
>   `app forward --check <capture with SHA256SUMS removed>` each exit 1 with 0 bytes on stdout **and 0
>   bytes on stderr**, and `fitness/run.sh:85` merges both streams into one log, so the M5
>   `forward_m3` gate would read an empty log for a failed run. Do: in `check`
>   (`src/cli/forward.zig:124`), print the refusal line for every error that reaches it —
>   `forward: {s}: {t}` naming `request.reference` when `reference.trace` holds no name yet — and then
>   answer it, so the swallow at `run.zig:119` always follows a printed line. That also makes
>   `run.zig:7-8` true again ("A path-shaped argument that names no model (… a directory, a missing
>   file) is handed to `open`, which reports it as the bad path it is" — for `forward` nothing reports
>   it now) and makes the test comment at `:491-492` ("the refusal line the command printed") describe
>   the input that test actually feeds.
> - `src/cli/run.zig:78-80` — the two-line comment "…which is why its name is read before any count
>   is: these two equalities are what the parse order rests on" now sits above **three** asserts, the
>   first of which (`assert(exit_status_failure != exit_status_usage);`) is neither an equality nor
>   about counts. Move the new assert above that comment (directly after `assert(flag_check.len > 1 …)`
>   at `:77`), so the comment again touches only the two `argument_count_*` equalities at `:81-82` that
>   it names.
> - `src/cli/forward.zig:174-176` — the one call that compares our residual with the capture's is
>   pinned by no test: swapping its two same-typed arguments (`given`, `expected` → `expected`, `given`)
>   leaves `zig build test` at 29/29 steps green, while the same binary on the real model reports
>   `input max_abs 2.083206176788129e-2 rel_l2 1.000000000006163e0` — the capture's bytes compared
>   against a never-written stack buffer. Do: add a test that runs `check_model` end to end (it already
>   takes `model` as a parameter), over a synthetic shard built with `gguf/builder.zig:265 add_tensor`
>   — a small config whose relations `model/config_rules.zig` accepts (`ple.head_count == 0` skips the
>   PLE block at `:167`, the other guards are non-zero and exact-tiling checks) plus f32
>   `token_embd.weight`, `output_hc_norm.weight`, `output_hc_down.weight`, `output_hc_up.weight` at the
>   dimensions `derived()` prices — and a capture whose `hc_init.bin` row is that row repeated
>   `hc` times, asserting the whole report text. That pins the argument order at `:175-176`, the
>   `@intCast(config.block_count)` at `:174`, and `residual_width`/`init_wide_residual` feeding it.
>   Round 2 left this as a Note on the belief that T-102's fixture covers it; that belief does not
>   hold: T-102's unit test is of the layer ("A unit test runs the whole layer on a synthetic
>   two-stream, small-width model", `BACKLOG.md:2758`), not of `check_model`.

### Nits from T-100 (The MoE FFN for one token)

> - `src/model/ffn.zig:589-590` — the comment's last figure is false: "The same three adds in f64
>   reach 1073741902, which narrows to `0x4E80_0080`." Narrowing 1073741902 to f32 gives
>   `0x4E80_0001`, not `0x4E80_0080` (= 2^30 + 16384 = 1073758208). Measured in this session with
>   Zig itself: `@bitCast(@as(f32, @floatCast(@as(f64, 1073741902.0))))` prints `4E800001` (numpy
>   agrees: `np.float32(1073741902).view(np.uint32) == 0x4e800001`); the spacing at 2^30 is 128 and
>   the offset is 78, which rounds up to 2^30 + 128. Fix: write `0x4E80_0001` on :590, or drop the
>   clause — the test's own witness (`0x4E80_0000`, asserted at :598) is the f32-order answer and is
>   already pinned. The same wrong figure is in the round-3 evaluation's `## Notes` and is repeated
>   in this round's `## Deviations from the plan` (Deviation 4); the retro should not read it as
>   measured.

### Nits from T-133 (Split `src/cli/forward.zig`, with one synthetic model-image builder)

> - `src/model/testing.zig:868` — `assert(status >> 8 == 0); // and it never reached the exit, which
>   sets the high byte` is dead and its comment is wrong about the mechanism: the child's only exit
>   is `exit_group(0)` at `:862`, which leaves the whole status at 0, so the low-bits assert at `:867`
>   is what rejects reaching it (measured: deleting `:868` leaves `504/504` green, P5). Delete the
>   line — the density numerator is 911 asserts over 454 density functions
>   (454 × `2.0066079295154187` = 911.0), so 910/454 = 2.0044 still clears the 2.0 floor — or keep it
>   and comment it as what it actually guards, a group-stop (`status = (signo << 8) | 0x7f`).
> - `src/model/testing.zig:855-857` and `:864` — two comment clauses the code does not deliver.
>   "prints nothing" is false: the child's panic reaches stderr, so a green run of this tree prints
>   two `thread N panic: reached unreachable code` traces plus a `failed command: …/test` line
>   before `31/31 steps succeeded; 504/504 tests passed` (measured, `$TMPDIR/ship.txt:4,35,91,93`,
>   exit 0). And "Precondition: a child id, never a negated errno" describes a check `assert(pid > 0)`
>   cannot make: `std.os.linux.fork()` returns the raw syscall word (`/usr/lib/zig/std/os/linux.zig:1105`
>   → `syscall0(.fork)` → `/usr/lib/zig/std/os/linux/x86_64.zig:7-13`, `u64` from `rax`), so a failed
>   fork is `usize(-errno)` and passes `> 0`. Restate the comment to what is true (the child writes
>   no test-protocol bytes; its panic trace and a `failed command:` line do appear) and either drop
>   the errno clause or make the assert check the range, e.g. `assert(pid > 0 and pid < 0x8000_0000)`.
> - `src/model/testing.zig:625-626` — the two `dims[i] >= 1` guards have no input that reaches them
>   (deleting both leaves `504/504` green, P6), and the report's reason for not claiming them ("the
>   pairing assert two lines below already refuses a zero dimension (0 against 24 bytes)") does not
>   hold for a *self-consistent* zero-dim row: `.{ .name = "zero.weight", .dims = .{0,1,1,1},
>   .bytes = &.{} }` prices 0 bytes against 0 bytes, passes `:630`, passes the trailing
>   `used >= tensors.len * image_f32_bytes` at `:641` (148 ≥ 16 for the probe table plus that row),
>   and `src/gguf/builder.zig:273` guards only `dimensions.len` — so the mutant accepts the row where
>   the shipped code refuses it. Add one forked probe over a table holding that row (`probe_aborts`
>   already exists, so it is ~10 lines), or record the survivor in
>   `tests/equivalent_mutants.jsonl` with the reason that no caller builds a zero dimension, not the
>   pairing-assert reason.

### Nits from T-135 (Quantize the input vector as ggml does: Q8_K and Q8_0)

> - `src/quant/q8_0.zig:70-71` — the public doc comment carries a duplicated dangling fragment: "…do
>   not share a rounding step. A block of no" then "A block of no magnitude needs no branch of its
>   own…". Delete the first "A block of no" so the sentence reads "…rounding step. A block of no
>   magnitude needs no branch of its own: its scale and quants are all 0."
> - `src/quant/q8_0.zig:270-271` — "Q8_K signs its scale by the element and would answer the other
>   byte here" is false, and it is the same confusion the plan's §7 line 187 has. Measured:
>   `quantize_q8_k` on this fixture (`largest = -5.0`) stores `0x3D21_4285`, whose sign bit is clear,
>   because the stored scale is `1/(-127/largest)` = `-largest/127` — the element's sign *negated*, as
>   `src/quant/q8_k.zig:231-232` correctly says. Replace the sentence with the real contrast (Q8_K
>   stores an f32 signed `1/iscale` at the block's front, not the f16 of `amax/127`), or delete it.
> - `src/quant/q8_0.zig:329-331` — the stated mechanism is measured false for the code as written:
>   the reciprocal is taken from the **f32** scale (`0x3F808102`), giving `id = 0x3F7EFEFF`, equal to
>   `fl(127/127.5)` and not "a little over" it, and the largest product is exactly `127.0`
>   (`0x42FE0000`), not "a little over 127". Only a variant that inverted the *stored f16* answers
>   127.00389. Reword to what the code does — the f16 `0x3C04` (1.00390625) is below `amax/127`, and
>   the block's largest product is exactly 127 — keeping the true conclusion that no quant needs a
>   clamp.
> - `src/quant/q8_k.zig:3-4` — "16 signed sums, each one group of 16 quants added up, which is what a
>   dot that sums 256 products in one `i32` keeps its partial results in" misstates what the sums are
>   for: in the reference's Q8_K dots they are multiplied by the *other* operand's per-sub-block
>   scale/min (`ggml-quants.c`: `sumi += y[i].bsums[j] * mins[j/2]`, `summs += y[i].bsums[j] *
>   (sc[j] >> 4)`), not accumulators the dot keeps its partial results in. Drop that clause (or state
>   the min/scale compensation) — the T-136 dot implementer is this sentence's reader.

### Nits from T-136 (ggml's dot product for the K-quants, Q8_0, Q2_0 and the float formats)

> - `src/ops/vec_dot_k_quants.zig:380-382` — the comment's parenthetical is false as written:
>   "bytes 4..7 give those sub-blocks their mins (0x7F keeps 63 and, in its top two bits, the 48 that
>   sub-blocks 4..7 add)". A byte of 0x7F has top two bits `01`, and `scale_min` shifts them
>   `(0x7F >> 6) << 4 = 16` (probe: sub-blocks 4..7 answer min 31 = 0xF | 16 for this fixture), so
>   the contribution is 16, never 48 — 48 would need a byte ≥ 192, which a 6-bit field never is.
>   Rewrite the clause to give the measured figure ("… the 16 that lift sub-blocks 4..7's mins to
>   31") or drop the number; the fixture's expected values are unaffected because those mins multiply
>   groups 8..15, whose stored sums are 0.

### Nits from T-137 (ggml's dot product for the IQ formats)

> - `src/ops/vec_dot_iq.zig:37` — the doc comment over `subblock_count` says "every IQ4 and IQ3 format
>   keeps two indices per quant byte, IQ2_S one per element". False for both named formats: the code
>   and C consume 16 code bytes per 32-element IQ4 sub-block (2 indices/byte), 8 per IQ3_XXS and IQ3_S
>   sub-block (`sub * (2 * iq3_pair_count)` at `:403`, `:445`; C `q3 += 8`, `qs += 8`) and 4 per IQ2_S
>   (`sub * iq2s_index_count` at `:493`; C `qs += 4`), so IQ3 keeps one index per code byte (4 elements
>   each) and IQ2_S one per code byte (8 elements each). State those three counts, or drop the clause:
>   a next-task implementer porting IQ2_XS/IQ1_S reads strides off this sentence.
> - `src/ops/vec_dot_iq.zig:426` — "IQ3_S ends without the trailing factor IQ3_XXS and IQ2_S end with,
>   as its two `*_generic` kernels do." ggml has exactly one IQ3_S generic kernel
>   (`grep -rn "ggml_vec_dot_iq3_s_q8_K_generic" ggml/src` → one definition in `ggml-cpu/quants.c`, the
>   rest are callers), and the other reading (the two IQ3 kernels) is false too, because
>   `ggml_vec_dot_iq3_xxs_q8_K_generic` ends `*s = 0.25f * sumf`. Cite the one kernel: "as
>   `ggml_vec_dot_iq3_s_q8_K_generic` does, where IQ3_XXS and IQ2_S end with `0.25f` and `0.125f`".

### Nits from T-138 (The model's matvec computes what ggml computes)

> - `tests/golden/matvec_test.zig:41-43` — the comment kept from the base is now false: "and
>   `src/ops/matvec.zig` runs that second arithmetic, so its output is pinned bit against the second
>   half." The diff made the op run ggml's arithmetic and pinned it against `at.ggml`, the *first*
>   half (the test below was renamed to "writes ggml's rows … bit for bit"). A reader of this block
>   would believe the op is the exact dot. Fix: change the clause to say the op runs the first
>   (ggml) arithmetic and is pinned bit against it, and that the exact half is only the reference the
>   bound is measured between — the file header at :1-6 already says that correctly.
> - `src/ops/matvec.zig:157` — the new `/// Test helper` `untouched_bytes` is a comparison helper no
>   test pins, and the mutation pass reports it cannot reach it ("5 of the lines are in `/// Test
>   helper` functions, which are never mutated"). I planted it neutered (`if (byte !=
>   unwritten_byte) return true;`, so it always answers "untouched") and the whole tree stayed green:
>   `Build Summary: 31/31 steps succeeded`, 878/878, exit 0. Every use is a positive
>   `assert(untouched_bytes(...))` (:311, :331, :347), so those three claims ride entirely on this
>   helper. The base's f32 `untouched` (:148) has the same gap — the same plant there is also green,
>   pre-existing at the base. Fix inside `src/`: in the refusal test around :340-347, write one byte
>   of the buffer it already holds (`short[0] = 0;`) and `assert(!untouched_bytes(&short));`, so the
>   helper's false answer is pinned; the same two lines pin `untouched` for `f32` in the test at :330.

### Nits from T-104 (The attention mixer for one token)

> - `src/model/attention.zig:80-82` — the `shape` doc comment says "Each guard states a relation
>   between the file's dimensions that `derived` established, so it is asserted rather than answered
>   with an error: **no record that function returns breaks one**." That is false for the guard at
>   `:87`: `weights.zig:357-360` prices `attention_key_length` and `attention_value_length` through
>   `dimension_range` independently and `config_rules.zig:161-165` checks only that `head_count` is
>   tiled by `head_count_kv` — no relation between the two lengths. The tree proves the gap:
>   `src/model/weights_test.zig:239-240` is the fixture every weights test binds from, with
>   `attention_key_length 4` and `attention_value_length 6`, and `:278` asserts they differ, green.
>   So `derived()` returns a `Derived` that `shape` stops the process over. Fix: drop the umbrella
>   clause (delta_net's `shape` at `src/model/delta_net.zig:74-82` names the source per guard and
>   makes no such claim), or say which guards come from `derived`/`validate` and that `key_len ==
>   value_len` is one this file adds. plan.md:53-56 orders the assert itself and claims nothing about
>   `derived`, so rewording contradicts no plan line.
> - `src/model/attention.zig:219-220` — `Cache.from_slice`'s doc: "Nothing here is zeroed: every row
>   the mixer has not written is one the caller's mask hides." Measured false as a safety claim. In
>   the same copy I filled a 2-row cache run with NaN (what an unwritten `alloc` can hold) and ran one
>   `step` with mask `{0.0, -inf}`: `src/ops/attention.zig:102` `assert(sum >= 1.0)` fires, `564 pass,
>   1 crash`, exit 1 — a hidden row whose values are not finite makes the score NaN, the sum NaN, and
>   stops the process. Every test zeroes its cache (`std.mem.zeroes`), so nothing pins the boundary.
>   Fix either side: `@memset(memory, 0)` in `Cache.from_slice`, or state that the caller must hand a
>   zeroed (or at least finite) run and that `-inf` alone only neutralizes a finite score. This is
>   the caller `app forward`/M4 will be.
> - `src/model/attention.zig:336` — `assert(@as(u64, b.k.len) == s.kv_heads * width); //
>   postcondition: every head was normed` is the same class as the four round 2 deleted: `:326`
>   already asserts `b.k.len == s.kv_columns and s.kv_columns == s.kv_heads * width` in the same
>   function, and no slice length changes across `rms_norm`, so the assert can never fire — and what
>   its comment claims it proves ("every head was normed") is not what it states. Delete it: density
>   moves `1045 → 1044` of 516 functions, `2.0232`, still 12 asserts above the `>= 2` floor.

### Nits from T-103 (PLE injection)

> - `tests/equivalent_mutants.jsonl:45` — the new claim's reason carries two facts the code
>   contradicts, and it can never be the claim that matches. Wrong: "the sum of the same **13**
>   `parts_of` lengths" (`parts_of` at `src/model/ple.zig:124-145` returns **15** lengths — one per
>   field of `Buffers`, `src/model/ple.zig:147-161`, 15 fields by grep) and "whose whole error set is
>   `NoMemory` … and `BufferLengthMismatch`" (`from_slice` is declared `Error!Buffers`, and
>   `model_ple.Error` also names `TokenOutOfRange`; the argument needs "the two its body can return",
>   not "its whole error set"). Also inert: its `original` text is byte-identical to the claim at
>   `:31`, and the matcher keys on `file`+`operator`+`original`+`mutated`, so this round's survivor at
>   `src/cli/forward.zig:389` was recorded against `:31`'s reason, which describes `mixer_run`
>   (`round-1/fitness.md` prints that text for line 389). Do: give the comment at
>   `src/cli/forward.zig:389` text that names what it frees (e.g. `// the PLE stage's run: the carve
>   is the last step, and nothing owns the run before it`) so the claim can distinguish it from the
>   three siblings at 277/307/352, then re-claim with the corrected counts.
> - `src/model/layer.zig:204` — "`step` writes it and the wide row and nothing else" is false about
>   `ids`: the doc four lines above (`layer.zig:199-200`) says "`ids` receives the experts the FFN's
>   gating kept", and the body writes it. Do: name all three of the caller's outputs — "writes it, the
>   wide row and `ids`" — or drop the clause.

### Nits from T-156 (Compare every node of blocks 0 and 1 with the capture)

> - `src/cli/forward.zig:672-673` — a doc-comment fragment this task added, sitting above
>   `const Named_slot` (`:677`): "The hyper-connection nodes of a block: `occurrence` 0 names the mix
>   its mixer read and 1 the mix its feed-forward network read. `hc_combine` is the wide row after the
>   first combine, and" — it ends mid-sentence and documents something other than the declaration it is
>   attached to; the occurrence rule it trails off about is stated whole twice over, on
>   `node_occurrence` (`:654-657`) and on `layer_attn_slots` (`:688-691`). Delete `:672-673` and leave
>   `Named_slot`'s own sentence at `:674-676` as its doc comment.

### Nits from T-158 (Match ggml bit for bit where block 1 drifts)

> - `src/ops/exp.zig:282` - the wide branch's factor order is unpinned. Hand-planting
>   `(s2 * series + s2) * s1` -> `(s1 * series + s1) * s2` at `:182` leaves `936/936 tests passed`,
>   and it is not equivalent: in the C build of `vec.h`'s `ggml_v_expf`, exchanging `s1` and `s2`
>   differs at 3 464 inputs in `[-89, -87]` alone (sweep of 262 145), first at `0xC2AF_9D27` where the
>   reference gives `0x004F_F804` and the exchange gives `0x004F_F805`; the shipped Zig answers
>   `0x004F_F804` at that input (measured). Add one pin row, `.{ .x = 0xC2AF_9D27, .y = 0x004F_F804,
>   .why = "-87.80694, n of -127, the wide path" }`, so the multiply order the reference writes is
>   pinned by a bit pattern and not only by the sweep.
> - `src/ops/exp.zig:295-297` - the comment "exp is never negative, so a scale whose sign bit leaked is
>   caught here and not by the pairs above alone" is false: deleting the whole `for (pinned) ... assert(
>   ... & 0x8000_0000 == 0)` loop leaves `936/936 tests passed`, because `:294` already asserts the full
>   32 bits of every one of the same 18 inputs. Either delete the loop and its comment, or keep it and
>   drop the "not by the pairs above alone" clause. If the loop goes, re-measure `assert_density`
>   (2.007017543859649 against the floor 2); delete no other assert.
> - `tests/golden/router_test.zig:695` - the test name says "within 2 ulps of its weights" while the
>   bound it enforces is `router_ulp_max: u32 = 0` at `:579`, and `:717` asserts `router_ulp_max ==
>   worst_of_both`. Rename the block to say what it now proves (the ids ggml chose, and its weights to
>   the last bit); keep every assert and the bound-pinning rows at `:777-789`.
> - `tests/golden/moe_route_test.zig:1-5` and `:26-27` - the header says `moe_route_hc_init_0.bin` holds
>   "the weights it gives them" and the literals "are the numbers the `ffn 0 route` line of `app
>   forward --check` prints". They disagree now: the file's slot 9 (`0x3DCB_3C49` =
>   `0.09923607856035233`) is 2 ulps below the literal at `:32` (`0x3DCB_3C4B` = `0.09923609346151352`),
>   which is the `soft_max` change; the test never reads that section as data, it only checksums it at
>   `:82`. Reword the two comments to say what the file supplies to the test (the 512 logits and the ten
>   ids, plus a checksum over the weights section), so no claim in the file is falsified by the ten
>   literals at `:28-33`.

### Nits from T-105 (The output head: logits for the first token)

> - `src/model/output_head.zig:378` — the test comment says "a head row of 2 and 3: the logits are
>   4, 8, 11", and the assertion three lines below pins `{5, 10, 11}`, which is what the fixture's
>   rows give: rows `{1,1}`, `{2,2}`, `{1,3}` against `{2,3}` are `1*2+1*3=5`, `2*2+2*3=10`,
>   `1*2+3*3=11`, and plan §7 says `{5, 10, 11}`. Restate the comment as `{5, 10, 11}` or drop the
>   numbers and keep the sentence about the fixture.
> - `src/model/output_head.zig:58` — `total += part; // 32 000 for the real model, nowhere near
>   maxInt(u64)`. Measured on this tree: `app inspect <shard1> --metadata` prints
>   `embedding_length = 2560`, `hyper_connection_count = 4`, `hyper_connection_low_rank = 320`, so
>   `hc_dim = 10240`, `row_elements = 10240`, and `parts_of` (`gamma, xn, low, act, gate, mixed,
>   input_row`) sums `10240+10240+320+320+10240+2560+10240` = `44160` (`python3` printed `44160`),
>   not `32 000`. Write `44 160` or delete the figure — the sentence's point (nowhere near
>   `maxInt(u64)`) needs no number.

### Nits from T-144 (The attention mixer at any position: a KV cache that grows)

> - `src/model/attention.zig:72-73` — the `PositionOutOfOrder` doc gives a reason that is false for one of
>   the two inputs the tests pin: "a row inside the range this token attends would hold nothing any token
>   wrote". It holds for the hole (`:1474`, position 1 with nothing written) but not for the rewind
>   (`:1541`: position 0 after rows 0 and 1 are written, `written == 2` asserted at `:1540`) — there every
>   attended row *is* written, and the step is refused anyway. A reader who takes the doc as an exact
>   characterization will think a rewind is legal. Reword to what both cases share, e.g. "the position is
>   not the next row the cache offers: a step there either attends a row nothing wrote or writes a row
>   twice." (The sentence is carried from plan.md's §4 fence, so the follow-up plan should own the
>   rewording rather than treat it as implementer drift.)
> - From the evaluator's Notes, declined there and carried here by the T-144 retro (proposal 2):
>   `src/model/attention.zig:359-360`, "while `k`'s heads are strided by the cache's own row count":
>   `b.k`'s heads are contiguous at `head * width`; it is the *cache's* rows that are
>   `cache.rows * width` apart, so name the cache.
> - Same source, `src/model/attention.zig:235-236`, "every other row is one the caller's mask
>   hides": the mixer reads no unwritten row at all, so that clause is belt-and-braces, not the reason
>   nothing is zeroed. Say that the mixer reads only rows a token wrote, and drop the mask clause or
>   mark it as a second guard.

### Nits from T-145 (PLE across tokens: the n-gram predecessors and the conv history)

> - `src/model/ple.zig:319-320`: the `zero_state` doc comment says "`Buffers.from_slice` calls this on
>   the stage it carves, and the walk that starts a new sequence calls it again". No walk calls it:
>   `grep -rn zero_state src/` shows one product caller, `Buffers.from_slice` at
>   `src/model/ple.zig:249`; every other hit is in `src/model/ple_test.zig`. (`src/cli/forward.zig:492`
>   and `:591` clear the *DeltaNet* state, not the PLE ring — Deviation 2 removed the PLE call.) A
>   reader looking beside the DeltaNet clear will conclude a reused stage is re-cleared per sequence,
>   and T-148 is exactly the task that reuses one stage. Reword to what the tree does: the carve is the
>   only clear, and a walk that reuses a stage between sequences must call `zero_state` (and
>   `History.reset`) itself; or delete the clause.

### Nits from T-141 (Split `src/model/testing.zig`: the config fixture apart from the model-image writer)

> - `src/model/image_writer.zig:21` — `const Array_elements = model_testing.Array_elements;` is dead:
>   nothing in the file names it (`grep -c "Array_elements" src/model/image_writer.zig` → 1, the alias
>   line itself), and deleting the line leaves `zig build test` at exit 0 with the tests run (my plant
>   5). §4 asked for five aliases; four are used, this one is not — delete it.
> - `src/model/image_writer.zig:97` — `for (row.dims) |dimension| elements *= dimension;` is pinned for
>   dimensions 0-2 but not for `dims[3]`: my plant `row.dims[0..2]` fails at comptime (paired assert at
>   line 99) while `row.dims[0..3]` passes the whole suite, exit 0, because every `Image_row` in the
>   tree has `dims[3] == 1` — pre-existing at the base: `git grep -Fn 'dims = .{' a09188c -- src tests |
>   grep -Fv ', 1, 1 }'` lists exactly six rows (`src/cli/forward_test.zig:1219,1234,1239` as
>   `.{ 2, 2, 3, 1 }`, `src/model/weights_test.zig:61-63` as `.{ 8, 5, 3, 1 }` / `.{ 5, 8, 3, 1 }`) and
>   the same six now. Instead: give one row of `probe_rows` (`src/model/image_writer.zig:190-194`) a
>   fourth dimension > 1 — its `bytes` array, `probe_offsets` (line 214) and `probe_section_bytes`
>   (line 217) move with it — so `dims[3]` weighs something and the `row.dims[0..3]` mutant dies.
> - `src/model/image_writer.zig:53` — `tiny_ple`'s doc comment ends "The walk fixture below declares
>   the head these counts stand for." There is no walk fixture below it in this file: what follows is
>   `Image_row`, the writers, the `probe_*` fixtures and three tests; the fixture it means is
>   `ple_one_head` in `src/cli/forward_test.zig:2060`. False at the base too (the same sentence named
>   nothing below it in `testing.zig`), but this round put it in a file whose body it misdescribes.
>   Name the file (`cli/forward_test.zig`'s PLE walk fixture) or drop the positional word.

### Nits from T-142 (Split `src/cli/forward_test.zig` by concern)

> - `src/cli/forward_image.zig:17,18` (`const check_model = forward_module.check_model;`,
>   `const print_tokens_model = forward_module.print_tokens_model;`),
>   `src/cli/forward_fixture.zig:15` (`const write_report = report_module.write_report;`, whose only
>   other mention is the doc comment at `:96`), and `src/cli/forward_walk_test.zig:20`
>   (`const mixer_run = forward_module.mixer_run;`) are import aliases with no use in their file —
>   each name appears only in prose (`forward_image.zig:112,469,676`,
>   `forward_walk_test.zig:507`), and `forward_fixture.zig:12`'s `report_module` import exists only
>   to feed `:15`. I deleted all five lines in the scratch copy and `zig build test` reported
>   `649/649 tests passed` (exit 0): they are dead, and they mislead about what each file does — a
>   reader of `forward_image.zig` (which holds no test block) is told by `:15` that "the command every
>   test below runs" is used there. Delete the four aliases and `report_module`, and re-comment
>   `forward_image.zig:15` to say what that import supplies (`reference_token`, `top_count`).

### Nits from T-146 (A session: the whole model for one token at the next position)

> - `src/model/session.zig:5-6`: the file's header doc says everything is "allocated once at `init`,
>   sized for one positions". "one positions" is false for every session the CLI opens (capacity is
>   `min(cache_positions_max, context_length)`, the whole subject of §2's capacity table) and
>   ungrammatical. Re-word to "sized for `capacity` positions".

### Nits from T-160 (Q8 activation quantizers: no panic on tiny or non-finite blocks)

> - `src/quant/q8_0.zig:116` — the comment "ggml's cap on the way to the byte" attributes the cap to
>   the cited source, and it is not there: `quantize_row_q8_0_ref` in Strata's `ggml-quants.c` writes
>   `y[i].qs[j] = roundf(x0);` with no cap, and only `quantize_row_q8_K_ref` caps
>   (`y[i].qs[j] = MIN(127, v)`). Drop the source attribution at q8_0.zig:116 and name it as this
>   writer's own cap that keeps `@intFromFloat` total; keep the wording at `src/quant/q8_k.zig:113`,
>   where it is true.
> - Three fixture comments describe indices the code does not write: `src/quant/q8_0.zig:515`
>   `x[case * 15]` puts the non-finite value at 0, 15, 30 while the comment says "the first, a middle
>   and the last element of the block" (`block_elements` is 32, so the last is 31) — either write
>   `block_elements - 1` for the third case or fix the comment; `src/quant/q8_k.zig:456`
>   `case * 100` gives 0, 100, 200 of a 256-element block, not "the last element";
>   `src/quant/q8_k.zig:398` "32 blocks' worth of the smallest value f32 holds" — the row is
>   `block_elements` = 256 elements, one Q8_K block (32 is the Q8_0 count). Same pass:
>   `src/ops/matvec.zig:111` says "a value of `x` that is not a number as `NonFiniteActivation`"; the
>   refusal covers ±inf too, so "not a finite number".
> - The new Q8_0 guard's upper comparison is pinned on one side only. Plant `stored_scale &
>   f16_top_exponent >= 0x6400` at `src/quant/q8_0.zig:103` (zeroes every block whose stored f16 scale
>   is ≥ 1024, `amax ≥ 130_048`) and `zig build test` in a fresh copy of `src tests build.zig
>   build.zig.zon` prints `Build Summary: 31/31 steps succeeded; 1007/1007 tests passed`, exit 0.
>   plan.md:128-129 claims the smallest-subnormal test covers "the overflow comparison at 65504"; no
>   shipped test comes near that scale. Add the two neighbours to the overflow test at
>   `src/quant/q8_0.zig:479`: `x[0] = 8_321_000.0` (scale `65_519.68` → f16 `0x7BFF` = 65504, the
>   largest finite → quantized, quant 127) and `x[0] = 8_321_040.0` (scale `65_520.0` → f16 `0x7C00`
>   → the 34 zero bytes). Those straddle the guard exactly: 65520 is the first scale that rounds to
>   infinity.

### Nits from T-161 (The attention mixer refuses a step before it changes the cache)

> - `src/model/attention.zig:1685` — the third cache's comment says "the token's own row hidden
>   while a row below it is visible is a step, not a refusal", but the step it describes holds
>   `&.{ hidden, visible }` at position 1: the row below is hidden and the token's own row is
>   visible — the reverse. (The own-row-hidden case is the first cache at 1629, already commented
>   correctly.) Restate it as what this block pins: a hidden row below a visible own row is a step,
>   which is what a guard reading `mask[0]` alone would refuse.
> - `src/ops/attention.zig:32` — pre-existing at the base but now contradicted by the shipped
>   predicate right below it: the `AttentionError.AllKeysMasked` doc says "Every mask value is
>   hidden", yet the same guard refuses `{0.0, +inf}` too (new test case 5 walks `+inf` through
>   it). Restate the condition as the predicate's: "its largest value is not finite — every value
>   hidden, or one value `+inf`".

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.
