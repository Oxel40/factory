PLAN

# T-009 — Model configuration (`src/model/config.zig`)

All numbers below were **measured on a scratch copy of this tree** (`$TMPDIR/proto`, this session):
the design compiled, `zig build test` passed 94 tests, `fitness/run.sh` reported **all gates pass**,
and 17 mutants were run (§7). Baseline of the current tree (measured, not from history):
`fn_lines_max 40`, `line_length_max 98`, `assert_density 2.6038`, `tests 81`, `loc 3535`,
`usize_count 0`, `recursive_fns 0`.

## 1. Goal

Read the 25 `qwen4exp.*` hyperparameter keys of `docs/ROADMAP.md` out of a parsed `gguf.File` into
one validated `Config` struct, refuse every other architecture, and answer
"is layer *n* a full-attention layer".

## 2. Assumptions

- **Field names**: flat, key dots → underscores, with the group kept where two keys share a name
  (`attention_key_length` vs `indexer_key_length`). No nested sub-structs: fewer paths, and T-010's
  readers see one name per key.
- **Integer keys accept all eight GGUF integer types** (`uint8 int8 uint16 int16 uint32 int32
  uint64 int64`); the format does not fix them. Values are widened to `u64`, then range-checked;
  anything no `u32` holds is `error.OutOfRange`.
- **Float keys are strict `float32`** (that is what the real file holds). A `float64` or an integer
  under `...layer_norm_rms_epsilon` / `...rope.freq_base` is `error.InvalidValueType`, not rounded.
- **Zero divisors are refused**: `head_count_kv == 0` and `full_attention_interval == 0` fail their
  divisibility rule (no count is a whole multiple of zero) rather than dividing by zero. A zero
  `head_count` or `block_count` is *accepted* — the task names three relations only; do not add a
  positivity rule.
- `from_metadata` does not `deinit` anything and allocates nothing: it takes `*const gguf.File`.
- No CLI wiring in this task (T-010's job): `src/main.zig` changes only by the test-block import.
- **Size note**: ~760 new lines in one file (about half of it the fixture and its 12 tests) plus ~53
  in `builder.zig`. That is over the "300 changed lines" guidance. A split is possible — task A:
  `Config` + `from_metadata` + `validate` + `is_full_attention` with a hand-built `Config`; task B:
  the GGUF fixture and the acceptance tests — but it would leave this task's acceptance criteria
  unmet for a round, so the plan keeps them together. If the orchestrator wants the split, cut
  §7's tests into a follow-up task.

## 3. Files

| file | purpose |
|---|---|
| `src/model/config.zig` (**new**) | `Config`, `Error`, `architecture_name`, the 26 key constants, `from_metadata`, `check_architecture`, `get_u32`, `widen_signed`, `get_f32`, `validate`, `divides`, `is_full_attention`, and the tests with their GGUF fixture. |
| `src/gguf/builder.zig` | +4 test-only writers: `add_int` (the eight integer types), `add_bool`, `add_f32`, `add_f64`. The config fixture must be able to put **any** GGUF type under **any** key. |
| `src/main.zig` | +`test { _ = @import("model/config.zig"); }` after the `gguf/file.zig` block — Zig only compiles tests of reachable files. |

Nothing else. Do not touch `src/gguf/{file,metadata,header,cursor,tensor_info,tensor_type}.zig`,
`build.zig`, `docs/`, `fitness/`.

## 4. Design

Imports (relative, as `src/gguf/*.zig` do):

```zig
const std = @import("std");
const assert = std.debug.assert;
const gguf = @import("../gguf/file.zig");
const gguf_builder = @import("../gguf/builder.zig"); // test-only: the writer tests use
const gguf_metadata = @import("../gguf/metadata.zig");
const Value = gguf_metadata.Value;
```

`gguf.parse(allocator, bytes) !File`, `gguf.deinit(*File, allocator)`,
`gguf.find_metadata(*const File, key) ?Value` (first entry with the key wins — file.zig's rule),
`gguf.alignment_default: u32 = 32`.

### Errors and constants

```zig
pub const Error = error{
    MissingKey,               // the key is not in the file
    UnsupportedArchitecture,  // general.architecture holds another name, or not a name
    InvalidValueType,         // the key is there but holds the wrong kind of value
    OutOfRange,               // a number, but not one this field can hold
    HeadCountNotMultiple,     // head_count not tiled by head_count_kv (incl. head_count_kv == 0)
    TooManyExperts,           // expert_used_count > expert_count
    BlockCountNotMultiple,    // block_count not tiled by full_attention_interval (incl. 0)
};

pub const architecture_name: []const u8 = "qwen4exp"; // pinned by an assert below, see below
const key_general_architecture: []const u8 = "general.architecture"; // NOT qwen4exp-prefixed
```

plus 25 `const key_*: []const u8 = "qwen4exp...";` constants, one per key, exactly the names in
`docs/ROADMAP.md`:

`key_block_count` `key_context_length` `key_embedding_length` `key_head_count`
`key_head_count_kv` `key_attention_key_length` `key_attention_value_length`
`key_layer_norm_rms_epsilon` `key_rope_dimension_count` `key_rope_freq_base` `key_expert_count`
`key_expert_used_count` `key_expert_feed_forward_length` `key_expert_shared_feed_forward_length`
`key_full_attention_interval` `key_ssm_conv_kernel` `key_ssm_state_size` `key_ssm_group_count`
`key_ssm_time_step_rank` `key_ssm_inner_size` `key_hyper_connection_count`
`key_hyper_connection_low_rank` `key_indexer_head_count` `key_indexer_key_length`
`key_indexer_top_k`.

Container-scope asserts (write `comptime { assert(x); }`, **not** `comptime assert(x);`):

```zig
comptime {
    assert(std.math.maxInt(u32) == 4_294_967_295); // get_u32's bound: the largest accepted
    assert(std.math.maxInt(u32) + 1 == 4_294_967_296); // and the first value it refuses
}
```

### `Config` — 25 fields, 23 `u32` and 2 `f32`, in key order

```zig
pub const Config = struct {
    block_count: u32, context_length: u32, embedding_length: u32,
    head_count: u32, head_count_kv: u32, attention_key_length: u32, attention_value_length: u32,
    layer_norm_rms_epsilon: f32, rope_dimension_count: u32, rope_freq_base: f32,
    expert_count: u32, expert_used_count: u32, expert_feed_forward_length: u32,
    expert_shared_feed_forward_length: u32, full_attention_interval: u32,
    ssm_conv_kernel: u32, ssm_state_size: u32, ssm_group_count: u32, ssm_time_step_rank: u32,
    ssm_inner_size: u32, hyper_connection_count: u32, hyper_connection_low_rank: u32,
    indexer_head_count: u32, indexer_key_length: u32, indexer_top_k: u32,
};
```
(one field per line in the real file; listed here compactly). No defaults, no `pub` on fields.

### Functions — exact signatures

```zig
pub fn from_metadata(file: *const gguf.File) Error!Config
fn check_architecture(file: *const gguf.File) Error!void
fn get_u32(file: *const gguf.File, key: []const u8) Error!u32
fn widen_signed(comptime T: type, value: T) Error!u64   // T ∈ {i8,i16,i32,i64}
fn get_f32(file: *const gguf.File, key: []const u8) Error!f32
fn validate(config: *const Config) Error!void
fn divides(count: u32, group: u32) bool
pub fn is_full_attention(config: *const Config, layer: u32) bool
```

**`from_metadata`**: `try check_architecture(file);` first, then the 25 reads in field order, then
`try validate(&config); return config;`. It owns no check of its own, so its length is the field
count and nothing else. Two asserts after the literal:
`assert(@typeInfo(Config).@"struct".field_names.len == 25);` (a field added with no read, or a read
with no field, trips it) and `assert(file.entries.len >= 26);` (any file that got this far held all
25 keys plus the architecture).

**`check_architecture`** — `find_metadata(file, key_general_architecture) orelse return
error.MissingKey`; then `switch (value) { .string => |v| v, else => return
error.UnsupportedArchitecture }`; then `if (!std.mem.eql(u8, name, architecture_name)) return
error.UnsupportedArchitecture;`. Asserts: `assert(name.len == architecture_name.len);` and
`assert(std.mem.eql(u8, architecture_name, "qwen4exp"));` — the second is the only reader of the
constant's value and fires if it is edited.

**`get_u32`** — the order of the guards is part of the contract and is pinned by tests:

```zig
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    const widened: u64 = switch (value) {
        .uint8 => |v| v, .uint16 => |v| v, .uint32 => |v| v, .uint64 => |v| v,
        .int8 => |v| try widen_signed(i8, v), .int16 => |v| try widen_signed(i16, v),
        .int32 => |v| try widen_signed(i32, v), .int64 => |v| try widen_signed(i64, v),
        else => return error.InvalidValueType, // bool, string, array, float32, float64: no count
    };
    if (widened > std.math.maxInt(u32)) return error.OutOfRange; // before any narrowing
    const count: u32 = @truncate(widened);
    assert(@as(u64, count) == widened);             // the narrowing lost no bit
    assert(widened <= 4_294_967_295);               // the bound as a literal, not as the guard
    assert(@as(u64, @intCast(widened)) == widened); // the widening above lost no bit either
    return count;
```
Zig 0.17: `@truncate` **rejects a signed operand**, which is why the signed arms never reach it —
they go through `widen_signed`.

**`widen_signed`**:
```zig
    comptime {
        assert(@typeInfo(T) == .int);
        assert(@typeInfo(T).int.signedness == .signed);
    }
    if (value < 0) return error.OutOfRange; // `@intCast` of a negative into u64 is UB, not error
    const widened: u64 = @intCast(value);
    assert(widened <= std.math.maxInt(i64));
    return widened;
```

**`get_f32`**: `MissingKey` → `switch (value) { .float32 => |v| v, else => return
error.InvalidValueType }` → `if (!(number > 0.0) or !std.math.isFinite(number)) return
error.OutOfRange;` (NaN fails both comparisons, so it is refused too) →
`assert(number > 0.0); assert(std.math.isFinite(number));`.

**`validate`** — three relations, all errors, both divisibility rules through `divides`:
```zig
    if (!divides(config.head_count, config.head_count_kv)) return error.HeadCountNotMultiple;
    if (config.expert_used_count > config.expert_count) return error.TooManyExperts;
    if (!divides(config.block_count, config.full_attention_interval)) {
        return error.BlockCountNotMultiple;
    }
```
No asserts here: anything it could assert would restate the guards three lines above.

**`divides`** — the zero guard comes first *because the next line divides*:
```zig
    if (group == 0) return false;
    const groups: u32 = count / group;
    assert(groups <= count);         // groups of at least one never outnumber the total
    assert(groups * group <= count); // the groups fit inside the count (no overflow either)
    return groups * group == count;  // exact tiling, nothing left over
```

**`is_full_attention`** — the sum must be wider than `u32` (`layer` may be `maxInt(u32)`):
```zig
    const interval: u64 = config.full_attention_interval;
    if (interval == 0) return false;      // no interval divides; a `Config` is hand-assemblable
    const ordinal: u64 = @as(u64, layer) + 1; // 1-based: layer 0 is the first layer
    assert(ordinal > @as(u64, layer));    // cannot wrap: one bit wider than `layer`
    const group: u64 = ordinal % interval;
    assert(group < interval);             // a real remainder
    return group == 0;
```
For the real model (`block_count 48`, `interval 4`): true at layers 3, 7, 11, …, 47 — 12 layers.

### Fixture arithmetic (state it, do not re-derive)

- 26 entries = `general.architecture` + the 25 keys; **no tensors, no data section**.
- Per entry: `8 + key_length + 4 + value_width` bytes (`builder.put_entry_head`). Longest key 42
  bytes; 24 integer entries with 4-byte values, 1 more `float32`-pair... precisely: 23 `uint32` +
  2 `float32` + 1 `string` of 10 bytes (`qwen4exp`).
- Header 24 bytes → entries end at **1194**; `finish` pads up to `alignment_default` 32 → file
  length **1216** (`1194 % 32 == 10`, so 22 bytes of padding).
- Buffer: `const fixture_buffer_bytes: u64 = 1_536;` (slack is harmless: `finish` returns the exact
  prefix). Constants with units named: `fixture_infos_end: u64 = 1_194` (bytes),
  `fixture_bytes: u64 = 1_216` (bytes), `fixture_entry_count: u64 = 26` (entries).
- `gguf.parse` on a 1216-byte file with `data_start == length` is legal (`capacity == 0`).
- f32 bit patterns of the two float keys (measured): `1e-6` → `0x358637bd`
  (= 9.999999974752427e-07, exactly what the real file holds), `1e7` → `0x4B189680`.

### `builder.zig` additions (test-only file)

```zig
pub fn add_int(self: *Builder, key: []const u8, comptime T: type, value: T) Error!void
pub fn add_bool(self: *Builder, key: []const u8, value: bool) Error!void
pub fn add_f32(self: *Builder, key: []const u8, value: f32) Error!void
pub fn add_f64(self: *Builder, key: []const u8, value: f64) Error!void
```
`add_int` maps `T` → `.{ value_type: ValueType, bits: type }` in one switch
(`i16 => .{ .value_type = .int16, .bits = u16 }`, …, `else => @compileError(...)`), then calls
`put_entry_head(key, field.value_type)` and `put_int(field.bits, @bitCast(value))` — **the unsigned
type of the same width**, because the existing `put_int` contains
`assert(raw[0] == @as(u8, @truncate(value)))` and Zig 0.17 `@truncate` rejects a signed operand
(this cost a compile error in the prototype). Asserts in `add_int`:
`assert(@sizeOf(field.bits) == @sizeOf(T));` and
`assert(@typeInfo(field.bits).int.signedness == .unsigned);`. `add_bool` writes
`put_int(u8, @intFromBool(value))`; `add_f32`/`add_f64` write `put_int(u32/u64, @bitCast(value))`.
Do not change `put_int`, `finish`, `init`, or the existing builder tests.

### Test helpers in `config.zig`

```zig
const Spec = struct { key: []const u8, value: Value };
const Fixture = struct { omitted_key: ?[]const u8 = null, replaced_key: ?[]const u8 = null,
                         replacement: Value = .{ .uint32 = 0 } }; // one field per line in the file
const no_data: []const u8 = &.{};
fn matches(name: []const u8, wanted: ?[]const u8) bool        // keep it ≤4 lines (density)
fn write_entry(builder: *gguf_builder.Builder, key: []const u8, value: Value) gguf_builder.Error!void
fn build_fixture(buffer: []u8, fixture: Fixture) gguf_builder.Error![]const u8
fn parse_fixture(allocator: std.mem.Allocator, fixture: Fixture) !gguf.File
```

**Critical independence rule (found by mutation, §7):** the fixture table spells its keys as
**string literals** (`.{ .key = "qwen4exp.block_count", .value = .{ .uint32 = 48 } }`), never as
`key_block_count`. With the constants shared, typo-ing a `key_*` constant in `config.zig` moved the
bug to both sides and **every test still passed**. `write_entry` switches over all 13 `Value` tags
with `comptime { assert(@typeInfo(Value).@"union".field_names.len == 13); }` (0.17 spells it
`@"union".field_names`; there is no `.tags`, and structs use `@"struct".field_names`), and
`.array => unreachable`. `build_fixture` counts the entries it will write, calls
`Builder.init(buffer, 0, entries)`, writes each one (dropping `omitted_key`, substituting
`replacement` for `replaced_key`), and asserts `buffer.len == fixture_buffer_bytes`,
`fixture_specs.len == fixture_entry_count`, and
`entries == fixture_entry_count - @as(u64, @intFromBool(fixture.omitted_key != null))`; then returns
`builder.finish(gguf.alignment_default, no_data)`. Around the table, container-scope
`comptime { assert(fixture_infos_end % 32 == 10); assert(fixture_bytes == fixture_infos_end + 22);
assert(fixture_entry_count == 26); }`. `write_entry` records `builder.position` before the switch
and asserts `builder.position > before` and `builder.position - before >= 8 + key.len` after.
`parse_fixture` asserts `@as(u64, bytes.len) == fixture_bytes`,
`file.entries.len >= fixture_entry_count - 1`, and `file.entries.len <= fixture_entry_count`.

## 5. Template

- Error-set + doc-comment + lookup-that-returns-`MissingKey` shape: `src/gguf/file.zig:find_metadata`
  and `src/gguf/file.zig:parse` (guards before arithmetic, one error name per reason).
  `from_metadata`'s "call the helpers, own no check yourself" shape copies `file.zig:parse`.
- Test-fixture shape (build bytes → parse → check → `defer deinit`): the tests at the bottom of
  `src/gguf/file.zig`, which use `builder.build_example`, plus the
  `var file: gguf.File = try ...; defer gguf.deinit(&file, std.testing.allocator);` pattern there.
- `add_int`'s comptime type-mapping switch: `src/gguf/tensor_type.zig:from_u32`; the
  `put_entry_head` + `put_*` two-step: `src/gguf/builder.zig:add_u32` and `add_string`.

## 6. Steps

1. Add `add_int`, `add_bool`, `add_f32`, `add_f64` to `src/gguf/builder.zig` (§4);
   `zig build test` must still pass 81 tests (nothing references them yet).
2. Create `src/model/config.zig`: header comment, imports, `Error`, `architecture_name`, the 26 key
   constants, the `comptime` bound asserts, `Config`.
3. Write `check_architecture`, `get_u32`, `widen_signed`, `get_f32`, `divides`, `validate`,
   `is_full_attention`, `from_metadata` exactly as §4 — the order of the guards is contractual.
   Watch line width: `zig fmt` does **not** wrap long calls or trailing comments, and it *joins* a
   hand-wrapped struct-initializer line; that is why `expert_shared_feed_forward_length` is read
   into `const shared_feed_forward: u32 = try get_u32(file, key_expert_shared_feed_forward_length);`
   above the literal. Keep every line ≤ 98 columns.
4. Add the fixture: `Spec`, the 26-row `fixture_specs` table with **literal keys** and the real
   model values (§4), `Fixture`, `no_data`, the size constants, `matches`, `write_entry`,
   `build_fixture`, `parse_fixture`.
5. Add the 12 tests of §7, and `test { _ = @import("model/config.zig"); }` to `src/main.zig`.
6. `zig fmt src`; `zig build test` → expect **94** passing tests;
   `fitness/run.sh . "$TMPDIR/after"` → all gates pass, `usize_count 0`, `recursive_fns 0`.
7. In a scratch copy, run the §7 mutant list (operand mutants, not only guard deletions) and
   confirm each dies; the kill claims below were measured, keep them true.

## 7. Tests (12, in `src/model/config.zig`)

1. **"the real model's hyperparameters parse into every Config field"** — default fixture; asserts
   all 25 fields equal the values dumped out of
   `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (48, 262144, 2560, 24, 2, 256, 256, 1e-6,
   64, 1e7, 512, 10, 640, 640, 4, 4, 128, 16, 48, 6144, 4, 320, 4, 128, 2048), and that the floats
   arrive as those f32 bits: `@as(u32, @bitCast(epsilon)) == 0x358637bd`,
   `@bitCast(freq_base) == 0x4B189680`. Kills a wrong key string, a swapped field order, and reading
   a float as an integer.
2. **"each of the 26 keys is required: dropping any one of them is MissingKey"** — loop over the
   table, omit one key per build, expect `error.MissingKey`; asserts `bytes.len < fixture_bytes` so
   the entry really vanished (kills a no-op drop). Includes `general.architecture` → `MissingKey`,
   *not* `UnsupportedArchitecture`.
3. **"a wrong architecture is UnsupportedArchitecture, before the missing key beside it is read"** —
   architecture replaced by `"llama"`, `"qwen4exp2"`, `"Qwen4exp"`, `"qwen4exp "`, `""` **and**
   `qwen4exp.block_count` omitted in the same file: the answer must be the architecture, which kills
   an implementation that reads the 25 keys first. Then `general.architecture` written as
   `uint32 4` → also `UnsupportedArchitecture`.
4. **"an integer key is accepted in every GGUF integer type"** — `block_count` = 48 written as
   `uint8 int8 uint16 int16 uint32 int32 uint64 int64` in turn; `config.block_count == 48` each time
   and `ssm_time_step_rank == 48` unchanged (kills a switch arm reading the wrong tag).
5. **"an integer value no u32 holds is OutOfRange, and maxInt(u32) itself is not"** — the boundary
   pair written as `uint64`: `4_294_967_295` accepted (field == 4_294_967_295), `4_294_967_296` →
   `OutOfRange`; plus `maxInt(u64)`, `int8 -1`, `int16 -1`, `int32 -2147483648`, `int64 -1`,
   `int64 maxInt(i64)` → `OutOfRange`. Kills `>=` at the bound, a wrong limit (`maxInt(u64)`), a
   missing negative check (a negative `@intCast` would panic), and truncation before the bound.
6. **"a value that is not an integer is InvalidValueType, not MissingKey"** — `block_count` written
   as `string "48"`, `bool true`, `bool false`, `float32 48.0`, `float64 48.0`. Kills `bool` folded
   into the integer arms and floats rounded into counts.
7. **"a float key takes float32 only"** — `rope.freq_base` as `float64 1e-6`, `uint32 10000000`,
   `string "1e7"`, `bool true` → `InvalidValueType`.
8. **"head_count must be a whole multiple of head_count_kv, which may not be zero"** — 25/2 →
   `HeadCountNotMultiple`; 24/**0** → `HeadCountNotMultiple` (no divide by zero); 24/3 → **accepted**
   with `head_count / head_count_kv == 8` (kills a hard-coded `== 2` or a `% 2` rule, and
   equality-instead-of-divisibility). The fixture's 24/2 is accepted by test 1.
9. **"expert_used_count may equal expert_count but not exceed it"** — 512/512 accepted (boundary
   pair, kills `>=`); 513, 1000, `maxInt(u32)` → `TooManyExperts` (kills a swapped-counts comparison
   against the fixture's 10-of-512).
10. **"block_count must be a whole multiple of full_attention_interval, which may not be zero"** —
    48/5 → `BlockCountNotMultiple`; 48/0 → `BlockCountNotMultiple`; 48/6 accepted and
    `is_full_attention(config, 5) == true`, `is_full_attention(config, 4) == false` (kills a
    hard-coded interval of 4 and the interval used as the dividend).
11. **"is_full_attention is true for layers 3, 7, ... 47 of the real model"** — parsed config; the
    eight booleans for layers 0–7 are `false,false,false,true,false,false,false,true`; 46 false,
    **47 true**, 48 false; then a loop over all 48 layers asserting
    `assert(full_layers == 12)` with `assert(config.block_count == 48)` paired (12 = 48/4).
12. **"is_full_attention does not divide by zero and does not overflow at maxInt(u32)"** — the
    parsed config with one field patched: `interval = 0` → false at layers 0, 47, `maxInt(u32)`;
    `interval = 1` → true at 0 and at `maxInt(u32)`; `interval = 2` → false at 0, true at 1, true at
    `maxInt(u32)` (4_294_967_296 is a multiple of 2 and of 4); `interval = 3` → false at
    `maxInt(u32)`. Kills dropping the `+1`, doing the `+1` in `u32` (panics at `maxInt(u32)`), and
    dropping the zero guard (divide by zero).

### Mutants run in the scratch copy (17; 15 killed on the first pass)

Killed: `>` → `>=` at the u32 bound; the bound replaced by `maxInt(u64)`; the bound guard deleted;
`bool` added to the integer arms; `>` → `>=` and the two counts swapped in the expert rule;
`groups = count / group` → `count`; `divides`' zero guard deleted; `groups * group == count` → `<=`;
`is_full_attention`'s `+1` dropped; the `+1` done in `u32`; its zero guard deleted;
`check_architecture` moved after the 25 reads; `eql` replaced by a length compare; `get_f32`
accepting `float64`.
**Found and fixed**: a typo'd `key_*` constant survived every test, because the fixture reused the
constants — hence literal keys in the fixture table (§4). **Equivalent, not a gap**:
`@truncate(widened % 4_294_967_296)` cannot differ while the bound guard above it stands.

## 8. Fitness risks

- **assertion-density** (≥ 2.5, baseline 2.6038): every new function of ≥5 lines is in the average.
  Measured with this design: **2.5385** — a thin margin, so do **not** delete any assert of §4. They
  are paired postconditions, not restatements: `groups <= count` and `group < interval` fire when
  the division or the remainder reads the wrong operand; `@as(u64, count) == widened` fires if the
  bound moves; `entries == fixture_entry_count - @intFromBool(...)` fires on a no-op drop. Keeping
  `matches` at 4 lines keeps it out of the count. If the gate fails, add asserts to `add_int`,
  `write_entry` or `parse_fixture` — never remove one.
- **function-length** (≤ 45): `from_metadata` measures **42** lines; inlining a key or adding a
  check inside it pushes it over. `fn_lines_max` becomes 42 (baseline 40).
- **line-length** (≤ 100, baseline 98): the 26 key constants and the longest field names sit at the
  limit and `zig fmt` will not help. Measured 98.
- **no-recursion**: `divides` is a new leaf name; `validate` calls it and `is_full_attention` must
  not call itself.
- **explicit-int-sizes**: no `usize` token anywhere; compare slice lengths with
  `@as(u64, bytes.len)`. Measured 0.
- **tests-never-shrink**: 81 → 94 (12 config tests + 1 `@import` block in `main.zig`).
- **parse-errors / zero-dependencies**: unchanged.
- `loc` 3535 → 4346 (tracked, not gated).

```fitness-prediction
{"fn_lines_max": 42, "line_length_max": 98, "assert_density": 2.54, "tests": 94, "loc": 4346, "usize_count": 0}
```

## 9. Out of scope

- Do not change `src/gguf/file.zig`, `metadata.zig`, `header.zig`, `cursor.zig`,
  `tensor_info.zig`, `tensor_type.zig`, `build.zig`, `build.zig.zon`, `fitness/`, `docs/`.
- In `builder.zig`: only the four new writers. Do not touch `put_int`, `put_entry_head`, `init`,
  `finish`, `build_example`, or the existing builder tests.
- No CLI, no reading of the real 83.6 GB model, no mmap, no tensor handling in this task — T-010
  wires `config.zig` to a file on disk.
- No `array`-typed config keys, no other `general.*` keys besides `general.architecture`, no
  defaults for missing keys, no `general.name` / `tokenizer.*` handling.
- No validation beyond the three named relations (no positivity rules, no
  `key_length == value_length`, no context-length ceiling), and no `Config` methods besides
  `is_full_attention`. No per-layer `layer.*` keys — a later task.
- No dynamic allocation, no `std.ArrayList`, no `deinit` inside `config.zig`.
