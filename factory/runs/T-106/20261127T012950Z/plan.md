PLAN
## T-106: Layer kinds and the PLE scalars in the model configuration

Everything below was built and run in a scratch copy of this repository at `35a6885`
(`$TMPDIR/scratch`), except where a line says **not run**. Appendix A is that change as `git diff`
output, measured `+231 −21`, `src/model/config.zig` 1026 → 1236 lines, `zig build test` exit 0.

## 1. Goal

Read the layer-kind rule and the six PLE scalar keys into `Config`, and answer "which mixer does
layer *il* run?" from the configuration, porting Strata's `qwen4exp.cpp:127-135` for the first and
`qwen4exp.cpp:64-102` for the second. No array key is read, and the GGUF writer is untouched.

## 2. Assumptions

- The PLE group is one `Config` field of a new `pub const Ple` type rather than seven top-level
  fields: `key_reads` pairs one row with one field, and the group is gated by one key, so a group
  field is what the existing walk already models. `ple` is the last field of `Config` and the last
  row of `key_reads`.
- The gate is the *presence* of `qwen4exp.ple.layers`, never its value. The real shard holds an
  `int32` array of one element `(1)` there (measured in this session by parsing shard 1's metadata:
  `$TMPDIR/meta2.py`, entry 35); reading the array belongs to T-107.
- "an interval of 0 is an error naming the key" is read as: `layer_kind` returns an error whose name
  carries `full_attention_interval`. `is_full_attention` keeps answering `false` for interval 0;
  only `layer_kind`, which must name a kind, refuses.
- `qwen4exp.ple.image_token_id` is absent from the real shard (measured: entries 0-41 of the dump
  above hold no such key), so the fixture is the only place the *explicit* id is exercised, and it
  holds an id different from the EOS id so a fallback can never pass for the explicit read.
- The refusal of `qwen4exp.attention.recurrent_layers` runs in `from_metadata` after the
  architecture check and before any key is read, so the answer does not depend on the rest of the
  metadata being valid.
- `src/cli/inspect.zig` does not change: its `config_print_fields` list is what `app inspect`
  prints, so the new fields do not appear there and the `inspect_real_ok` gate's expected output
  stays byte-identical.
- The fixture's PLE rows carry the real shard's values wherever the shard has them (measured above):
  n-gram 3, heads per n-gram 8, conv kernel 4, EOS id 248044, `embedding_length_per_layer_input`
  160, and derived head count `(3 - 1) * 8 = 16`.

## 3. Files

| path | action | measured size |
|---|---|---|
| `src/model/config.zig` | modify: the two new types, the PLE group's read and checks, `layer_kind`, the fixture's PLE rows, one new fixture variation | `git diff --numstat`: `231 21`; `wc -l`: `1026 -> 1236` (Appendix A, already applied in the scratch tree) |
| `src/model/config.zig` | append the 13 tests of §7 to its test region | not measured: roughly 230 lines; §7 owns each test's asserts |

No other file changes: `src/cli/inspect.zig`, `src/gguf/**`, `src/ops/**`, `build.zig`,
`build.zig.zon` and `tests/**` stay as they are.

## 4. Design

Two new `pub` types and five new functions in `src/model/config.zig`. All the code is in Appendix A;
the signatures and the limits are repeated here so the file is writable from §4 alone.

**Constants** (units named last):

```zig
const key_ple_layers: []const u8 = "qwen4exp.ple.layers";           // Appendix A, key names
const key_attention_recurrent_layers: []const u8 = "qwen4exp.attention.recurrent_layers";
const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;            // 8, from src/ops/ple_rows.zig
const ple_head_count_max: u32 = ple_rows.head_count_max;            // 64, from src/ops/ple_rows.zig
const fixture_buffer_bytes: u64 = 2_048;                            // was 1_536; bytes
```

The two limits are **aliases of the op's own constants**, not copies: `src/ops/ple_rows.zig` owns
`ngram_size_max` and `head_count_max`, and `src/model` may import `src/ops`
(`fitness/analyzer/src/layers.zig` allows `gguf < quant < ops < model < cli < main`). New import
line: `const ple_rows = @import("../ops/ple_rows.zig");`.

**Types** (`Appendix A`):

```zig
const Ple_key_read = struct { field: []const u8, key: []const u8, optional: bool = false };
const ple_key_reads = [_]Ple_key_read{ /* six rows, read order */ };
pub const Ple = struct {
    ngram_size: u32 = 0, heads_per_ngram: u32 = 0, conv_kernel: u32 = 0,
    eos_token_id: u32 = 0, image_token_id: u32 = 0,
    embedding_length_per_layer_input: u32 = 0, head_count: u32 = 0,
};
pub const Layer_kind = enum { delta_net, attention };
```

`Config` gains one field, `ple: Ple` (no default), and `key_reads` gains one row,
`.{ .field = "ple", .key = key_ple_layers }` — the only row whose key is not a scalar. The six keys
and their order are Strata's (`src/models/qwen4exp.cpp:85-91`); `image_token_id` is the row marked
`optional`, and it reads the EOS id written one row above it (`:89-90`).

**New error tags** (all operating errors, never panics):

```zig
RecurrentLayersUnsupported, FullAttentionIntervalZero, PleConvKernelZero,
PleEmbeddingLengthZero, PleNgramSizeInvalid, PleHeadCountInvalid,
```

**Functions** (exact signatures, Appendix A has the bodies):

```zig
fn check_recurrent_layers(file: *const gguf.File) Error!void
fn read_ple(file: *const gguf.File, gate_key: []const u8) Error!Ple
fn check_ple_lengths(ple: *const Ple) Error!void
fn check_ple_counts(ngram_size: u32, heads_per_ngram: u32) Error!u32
pub fn layer_kind(config: *const Config, layer: u32) Error!Layer_kind
```

- `check_recurrent_layers` returns `RecurrentLayersUnsupported` when
  `gguf.find_metadata(file, key_attention_recurrent_layers) != null`. It is called from
  `from_metadata` immediately after `check_architecture`, before the field walk. Asserts: the two
  key constants differ, and `key_attention_recurrent_layers` starts with `architecture_name ++ "."`.
- `read_ple(file, gate_key)` returns `std.mem.zeroes(Ple)` when the gate key is absent. Otherwise it
  reads the six rows with `get_u32` (so a non-integer under one is `InvalidValueType`, a value no
  `u32` holds is `OutOfRange`, and a required key that is absent is `MissingKey`), fills
  `image_token_id` with `ple.eos_token_id` when its own key is absent, then calls the two checks.
  `head_count` is never read from the file. Asserts (postcondition): `ple.ngram_size >= 2 and
  ple.ngram_size <= ple_ngram_size_max`, and `ple.head_count <= ple_head_count_max`.
- `check_ple_lengths` guards `conv_kernel == 0` then `embedding_length_per_layer_input == 0`, the
  two `qwen4exp_require_nonzero` calls at `:92-93`, in that order. Asserts: each field `> 0`, paired
  with its own guard.
- `check_ple_counts` guards `ngram_size < 2 or ngram_size > ple_ngram_size_max` **before** forming
  the product, then `heads == 0 or heads > ple_head_count_max` on a `u64` product
  (`@as(u64, ngram_size - 1) * @as(u64, heads_per_ngram)`). Strata derives first (`:95`) and bounds
  after (`:97`, `:100`), where a 0 n-gram wraps the subtraction into a huge count; in Zig the same
  subtraction would stop the process, so the order here is deliberate and the doc comment says so.
  Asserts: `@as(u64, head_count) == heads` (the narrowing lost nothing) and
  `heads % @as(u64, ngram_size - 1) == 0` (the heads split into whole n-grams).
- `layer_kind` returns `FullAttentionIntervalZero` for `config.full_attention_interval == 0`, else
  `if (is_full_attention(config, layer)) .attention else .delta_net`. `layer` is zero-based;
  `is_full_attention` adds the `+ 1` (the reference's `(i + 1) % interval != 0`, `:133`). Assert:
  `config.full_attention_interval != 0`, paired with the guard.

**Fixture changes** (Appendix A, test region): seven `fixture_specs` rows for the PLE keys;
`fixture_buffer_bytes` 1_536 → 2_048; `Fixture` gains `added_key: ?[]const u8` and
`added_value: Value` (one key the table does not hold, written after its rows — that is how the
`recurrent_layers` refusal is fed). The comptime byte map is derived, not retyped:

```zig
assert(fixture_entry_count == key_reads.len + 1 + ple_key_reads.len);
assert(std.mem.eql(u8, key_reads[key_reads.len - 1].field, "ple"));
```

`build_fixture` counts `added_key` into the promised entry count, prices it with the existing
`spec_bytes`, and switches its byte-map assert off; `parse_fixture` does the same with a new
`added` term in `assert(@as(u64, file.entries.len) + dropped == fixture_entry_count + added)`.
The `row i of key_reads...` test now also requires every `ple_key_reads` key in the fixture and
asserts the `ple` row's key is `qwen4exp.ple.layers`; the drop-every-key test skips exactly two rows
by literal key (`qwen4exp.ple.layers`, `qwen4exp.ple.image_token_id`), both named by §7 tests.

## 5. Template

- `src/model/config.zig:check_architecture` — a presence check on one key constant that answers an
  error naming the situation, with paired asserts. `check_recurrent_layers` copies that shape.
- `src/model/config.zig:get_u32` — the widening, the bound before the narrowing, and the two paired
  asserts. `read_ple` reuses it per row; nothing about it changes.
- `src/model/config.zig:validate` + `divides` — operating errors, never asserts, for relations
  between `u32`s. `check_ple_lengths` / `check_ple_counts` follow that split.
- Test shape: `src/model/config.zig:"a wrong architecture is UnsupportedArchitecture, before the
  missing key beside it is read"` (two broken inputs in one file, the earlier guard's error expected)
  and `"two broken relations report the first one: head count before experts"` (the junction input).
  §7's junction cases copy those two.

## 6. Steps

1. Apply Appendix A (`git apply` on the diff fence; the orchestrator may have applied it already).
   Check: `wc -l src/model/config.zig` prints `1236`; `git diff --numstat -- src/model/config.zig`
   prints `231	21	src/model/config.zig`.
2. Check the change is byte-identical to what was measured: `awk 'length > 100 {print FILENAME":"FNR}' src/model/config.zig`
   prints nothing (measured on the scratch file: no line above 100 columns).
3. `zig fmt src/model/config.zig` prints nothing (the file is already `zig fmt` clean in scratch);
   then `zig build test; echo exit=$?` prints `exit=0` (measured at this state: exit 0).
4. Write the 13 tests of §7, in order, at the end of the test region. Each takes its expected value
   from the fixture table or from §4's arithmetic — type no count that §4 already derives.
5. `zig fmt src/model/config.zig && zig build test; echo exit=$?` prints `exit=0`. Check the new
   cases really run: `zig build test --summary all 2>&1 | tail -3` (a passing build prints no test
   counts, only `N/N steps succeeded` — do not predict a count line).
6. Real-model probe, in `$TMPDIR` only (never in the tree): see §7 item 13. Check: it prints
   `attention 3 7 11 15 19 23 27 31 35 39 43 47` and `delta_net 36`.
7. `bash fitness/run.sh . "$TMPDIR/fit"` — every gate passes. **not run** on the finished tree in
   this session; Appendix A's state was checked with `zig build test` only.

## 7. Tests

Fixture values, all seven PLE rows (Appendix A owns the literals): gate `qwen4exp.ple.layers`
`uint32 1`; n-gram `3`; heads per n-gram `8`; conv kernel `4`; EOS id `248_044`; image id
`248_045`; `qwen4exp.embedding_length_per_layer_input` `160`; derived head count `16`. The two rows
the real shard does not have are the gate's value (an `int32` array of one element in the file) and
the image id (absent there).

1. `the PLE scalars are read as a group, every one into its own field` — the untouched fixture:
   `ple.ngram_size == 3`, `heads_per_ngram == 8`, `conv_kernel == 4`, `eos_token_id == 248_044`,
   `image_token_id == 248_045`, `embedding_length_per_layer_input == 160`, `head_count == 16`.
   `head_count` is asserted equal to `(3 - 1) * 8` written as the literal `16`, so a reader that
   read a derived key from the file instead of deriving it fails.
2. `the image token id falls back to the EOS id, and only that one key is optional` —
   `omitted_key = "qwen4exp.ple.image_token_id"` gives `image_token_id == 248_044` and equal to
   `eos_token_id`; then the same file with `omitted_key = "qwen4exp.ple.eos_token_id"` answers
   `error.MissingKey` (built with `build_fixture` + `gguf.parse` + `expectError` on
   `from_metadata`, the house pattern: `parse_fixture` itself returns no such error).
3. `a file with no PLE group leaves every field of it zero, keys and all` —
   `omitted_key = "qwen4exp.ple.layers"` alone, with all six other PLE rows still present:
   `expectEqual(std.mem.zeroes(Ple), config.ple)`, which pins `head_count == 0` as the "no PLE"
   signal, and pins that the six keys are *not* read (they are present here; a gate that read them
   anyway still passes this case, which is why item 4 exists).
4. `the gate key is what opens the block: without it its keys are not read at all` — the junction.
   `omitted_key = "qwen4exp.ple.layers"` **and** `replaced_key = "qwen4exp.ple.ngram_size"` with
   `.{ .bool = true }`: a non-integer under a PLE key is accepted, because the block was never read.
   The same replacement with the gate present is item 5, so the two together pin the gate before
   every read.
5. `a PLE key that is not an integer is InvalidValueType, before the zero checks beside it` —
   `replaced_key = "qwen4exp.ple.ngram_size"` → `.{ .bool = true }` and
   `replaced_key2 = "qwen4exp.ple.conv_kernel"` → `.{ .bool = true }`: `error.InvalidValueType`,
   not `PleConvKernelZero`, so the read precedes `check_ple_lengths`.
6. `the conv kernel and the per-layer width are refused at zero, the conv kernel first` — conv `0`
   with `embedding_length_per_layer_input` `0` → `error.PleConvKernelZero`; conv `0` with the
   fixture's 160 → `error.PleConvKernelZero`; conv `4` with width `0` →
   `error.PleEmbeddingLengthZero`; conv `1` with width `1` → accepted, `ple.conv_kernel == 1` and
   `ple.embedding_length_per_layer_input == 1` (the other side of both bounds).
7. `the n-gram size is refused outside 2..8, and its bound runs before the product` — n-gram `1` →
   `PleNgramSizeInvalid`; n-gram `0` → `PleNgramSizeInvalid` (the subtraction that would trap);
   n-gram `2` → accepted with `head_count == 8`; n-gram `8` → accepted with `head_count == 56`;
   n-gram `9` → `PleNgramSizeInvalid`. Bounds are written as literals `1`, `0`, `2`, `8`, `9`, never
   as `ple_ngram_size_max + 1`.
8. `the head count is derived and bounded, after the n-gram bound` — `heads_per_ngram` `0` →
   `PleHeadCountInvalid` (0 heads); `heads_per_ngram` `1` with n-gram `2` → accepted,
   `head_count == 1`; n-gram `2` with `heads_per_ngram = 64` → accepted, `head_count == 64` (the
   upper bound, at it); n-gram `2` with `heads_per_ngram = 65` → `PleHeadCountInvalid`; n-gram `3`
   with `heads_per_ngram = std.math.maxInt(u32)` → `PleHeadCountInvalid`, which is only reachable
   because the product is `u64` (`2 * 4_294_967_295` would trap in `u32`).
9. `the two PLE bounds refuse each other's neighbour: n-gram before head count` — n-gram `9` **and**
   `heads_per_ngram` `0` in one file → `PleNgramSizeInvalid` (the earlier guard's error); n-gram `0`
   **and** `conv_kernel` `0` in one file → `PleConvKernelZero` (`check_ple_lengths` before
   `check_ple_counts`).
10. `a file that names its recurrent layers is refused, before any key is read` —
    `added_key = "qwen4exp.attention.recurrent_layers"`, `added_value = .{ .uint32 = 3 }` →
    `error.RecurrentLayersUnsupported`. Second case, the junction: the same added key **and**
    `omitted_key = "qwen4exp.block_count"` → still `RecurrentLayersUnsupported`, not `MissingKey`.
    Third case: `added_value = .{ .bool = false }` — the value is never looked at, so the type does
    not change the answer.
11. `layer_kind names the four-layer cycle` — the fixture's config with
    `replaced_key = "qwen4exp.block_count"` → `.{ .uint32 = 4 }` (4 tiles 4): layers `0, 1, 2` are
    `.delta_net`, layer `3` is `.attention`.
12. `layer_kind names the eight-layer cycle and the interval that tiles it twice` — two configs:
    `block_count` replaced by `8` (interval 4) → `.attention` exactly at `3` and `7`, `.delta_net`
    elsewhere; and `full_attention_interval` replaced by `2` (48 tiles 2) → `.attention` at `1, 3,
    5, 7` and `.delta_net` at `0, 2, 4, 6`. Then the error path, patched by hand as the existing
    `is_full_attention` zero-interval test does: `config.full_attention_interval = 0` →
    `expectError(error.FullAttentionIntervalZero, layer_kind(&config, 0))`, paired with
    `expectError(error.FullAttentionIntervalZero, layer_kind(&config, 47))`, so no layer index is
    ever answered for an interval that tiles nothing.
13. `layer_kind over the real model's 48 layers` (the probe of §6 step 6, run in `$TMPDIR`, not in
    the tree): install the product there (`zig build run --prefix "$TMPDIR/zig-out"`), read shard 1
    with `app inspect` to show `block_count 48` and `full_attention_interval 4`, then in a probe
    program under `$TMPDIR` call `model.config.layer_kind` for `0..48` over a `Config` patched from
    the real values and print the attention indices and the DeltaNet count. Expected:
    `3 7 11 15 19 23 27 31 35 39 43 47` (12) and `delta_net 36`. Measured in this session: the real
    shard's metadata holds `block_count = 48` and `full_attention_interval = 4` and no
    `attention.recurrent_layers` key and no `ple.image_token_id` key (`$TMPDIR/meta2.py`, entries
    0-41). **not run**: the Zig probe itself.
14. Already present and edited by Appendix A, do not rewrite them: the `key_reads`/fixture pairing
    test (now also pairs `ple_key_reads`), `every key of the fixture's table is required` (skips the
    gate row and the optional row, both by literal key), and the comptime byte map.

## 8. Fitness risks

| metric | `op` | gate | previous | what this change does |
|---|---|---|---|---|
| `build_ok`, `test_ok`, `fmt_ok` | `== 1` | yes | 1 | Appendix A's state is `zig fmt` clean and `zig build test` exit 0 (measured); the §7 tests must keep it so |
| `fn_lines_max` | `<= 70` | yes | 65 | the longest new function is `read_ple` at 24 body lines; the largest function in the tree is elsewhere at 65 |
| `line_length_max` | `<= 100` | yes | 100 | Appendix A's file holds no line above 100 columns (measured, §6 step 2); §7's lines are typed to stay under it |
| `assert_density` | `>= 2` | yes | 2.027027027027027 | Appendix A adds 14 `assert(` lines and removes 3, net +11 (2 paired per new check, 1 in `layer_kind`, 2 in the comptime block, 1 in `build_fixture`); §7's tests are written with `expect`/`expectEqual`/`expectError`, which this metric does not count |
| `vacuous_asserts` / `no-vacuous-asserts` | `== 0` | yes | 0 | every new assert is paired with the guard above it or is a postcondition on a widened value; none compares a constant with its own value |
| `tests` | `never shrink` | yes | 465 | +13 test declarations in `src/model/config.zig` |
| `inspect_real_ok` | `== 1` | yes | 1 | `src/cli/inspect.zig` is untouched, so `app inspect` output is unchanged (§2) |
| `golden_regen_ok`, `mutation_ok`, `fuzz_ok`, `fuzz_tests` | `== 1` / never shrink | yes | 1 / 1 / 1 / 6 | no golden file, no fuzz target, no generator line changes |
| `usize_count` | `no_increase` | yes | 0 | no `usize` anywhere in the change: every count is `u32`, `u64` or `usize`-free (`comptime` block uses `.len` in comparisons only) |
| `layer_violations` | `== 0` | yes | 0 | `src/model` importing `src/ops` is downward (`fitness/analyzer/src/layers.zig`) |
| history comment patterns | gate | yes | pass | new comments cite Strata files and line numbers and state present-tense facts; no task id, no "was", no "renamed" |
| `citations_bad` | tracked | no | 9 | 9 new `src/models/qwen4exp.cpp:NN` citations, each checked against the file in this session (69-70, 85-91, 89-90, 92-93, 95, 97, 100, 128, 131, 133) |

`fitness/run.sh` on the finished tree: **not run** in this session. Appendix A's state was measured
with `zig build test` (exit 0) and `awk 'length > 100'` (nothing). The baseline over the untouched
tree, measured in this session (`$TMPDIR/base.json`): `loc 24778`, `asserts 547`,
`assert_density 2.027027027027027`, `tests 465`, `fn_lines_max 65`, `line_length_max 100`,
`usize_count 0`, `citations_bad 9`, `vacuous_asserts 0`. `fuzz_edges` is left out of the block
below: it moves between runs on an unchanged tree.

```fitness-prediction
{"loc": 25218, "asserts": 558, "assert_density": 2.03, "tests": 478, "fn_lines_max": 65, "line_length_max": 100, "usize_count": 0, "vacuous_asserts": 0, "citations_bad": 19}
```

## 9. Out of scope

- No array reader of any kind: `qwen4exp.ple.layers` is looked up for presence only, and
  `ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes` are not read, not named in a
  constant, and not mentioned in a comment as read. Those keys and the PLE interleave itself are
  T-107's.
- No change to `src/gguf/**` and no change to the GGUF writer/builder: `gguf_builder` already
  writes every scalar the fixture needs. `gguf.find_metadata` is the only new call into that area.
- No change to `src/cli/inspect.zig`, `config_print_fields`, or `app inspect` output. Do not print
  the PLE fields.
- No change to `src/ops/ple_rows.zig`, `src/ops/**`, `src/quant/**`, `src/model/**` other than
  `config.zig`, `build.zig`, `build.zig.zon`, `tests/**`, `bench/**`, or `docs/**`.
- Do not read `qwen4exp.attention.recurrent_layers` into a list, do not store it, do not support
  it: the task is to refuse it with an error naming it.
- No mutation run over the whole tree; the implementer runs the pass its own prompt names, once, on
  the files it changed. No report file other than the implementer's own round journal.
- Do not touch any golden file under `tests/golden/`, and do not regenerate one.
- `is_full_attention` keeps its zero-interval `false` answer and its existing tests unchanged; the
  new error path belongs to `layer_kind` only.


## Appendix A: `src/model/config.zig`, the change as `git apply` input (434 lines)

Produced by `git diff -- src/model/config.zig` in `$TMPDIR/scratch` at base `35a6885`, after
`zig fmt`. `git diff --numstat` for this diff: `231	21	src/model/config.zig`; the file is 1026
lines at the base and 1236 after; max line length 100; `zig build test` exits 0 with this applied.
The 13 tests of §7 are **not** in this diff: everything in it is product code plus the fixture and
the three existing tests §7 item 14 names. Apply with `git apply`, do not retype it.

```diff
diff --git a/src/model/config.zig b/src/model/config.zig
index e1257e0..0e638f3 100644
--- a/src/model/config.zig
+++ b/src/model/config.zig
@@ -1,6 +1,7 @@
 //! The model's hyperparameters: the `qwen4exp.*` keys named in `docs/ROADMAP.md`, read out of a
-//! parsed `gguf.File` into one `Config`, and the one question every later layer asks of them —
-//! is layer *n* a full-attention layer. Everything above this file gets its shapes from here, so
+//! parsed `gguf.File` into one `Config`, and the questions every later layer asks of them — which
+//! mixer layer *n* runs, a full-attention one or a DeltaNet one, and the scalars of the PLE block
+//! that feeds the embedding of layer 0. Everything above this file gets its shapes from here, so
 //! a wrong number here is a wrong shape everywhere: the reads are strict about types and the
 //! relations between the counts are checked as operating errors, never asserted.
 //!
@@ -23,6 +24,7 @@ const gguf_builder = @import("../gguf/builder.zig"); // test-only: the fixture w
 const gguf_metadata = @import("../gguf/metadata.zig");
 const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the padding rule
 const gguf_header = @import("../gguf/header.zig"); // test-only: the header's own width
+const ple_rows = @import("../ops/ple_rows.zig"); // the op that consumes two of the PLE counts
 
 const Value = gguf_metadata.Value;
 
@@ -37,6 +39,12 @@ pub const Error = error{
     HeadCountNotMultiple, // head_count not tiled by head_count_kv (including head_count_kv == 0)
     TooManyExperts, // expert_used_count > expert_count
     BlockCountNotMultiple, // block_count not tiled by full_attention_interval (including 0)
+    RecurrentLayersUnsupported, // the file lists its recurrent layers one by one
+    FullAttentionIntervalZero, // an interval that tiles no layer at all
+    PleConvKernelZero, // a PLE conv with no window reads no tap
+    PleEmbeddingLengthZero, // a PLE embedding with no width holds nothing
+    PleNgramSizeInvalid, // an n-gram length the PLE op does not implement
+    PleHeadCountInvalid, // a PLE head count outside what its op addresses
 };
 
 /// The only architecture this runtime runs (`docs/ROADMAP.md`). Every key below is this name plus
@@ -46,6 +54,44 @@ pub const architecture_name: []const u8 = "qwen4exp";
 /// The architecture key, the one key `from_metadata` reads that carries no architecture prefix.
 const key_general_architecture: []const u8 = "general.architecture";
 
+/// The key whose presence is the question "does this model have PLE layers at all". The list of
+/// layer indices under it is not read here, only whether the key is in the file, which is the same
+/// question the reference asks before it reads any of the scalars below it: it counts the array
+/// (`src/models/qwen4exp.cpp:69-70`) and reads the block only when the count is above zero.
+const key_ple_layers: []const u8 = "qwen4exp.ple.layers";
+
+/// The key that would name the recurrent layers one by one. The interval is the rule this runtime
+/// uses, and the reference lets this list win wherever both keys are present
+/// (`src/models/qwen4exp.cpp:128`), so a file that carries it is refused rather than half-read.
+const key_attention_recurrent_layers: []const u8 = "qwen4exp.attention.recurrent_layers";
+
+/// The two limits of the PLE op, named by the file that owns them: a `Config` whose PLE counts fall
+/// outside them describes a block this runtime cannot address.
+const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;
+const ple_head_count_max: u32 = ple_rows.head_count_max;
+
+/// One PLE metadata key and the `Ple` field it fills, in read order. The order is what makes the
+/// fallback work: the optional row is the one the reference marks optional because "files written
+/// before this key fall back to the EOS token" (`src/models/qwen4exp.cpp:89-90`), and it reads the
+/// EOS id written one row above it.
+const Ple_key_read = struct {
+    field: []const u8,
+    key: []const u8,
+    optional: bool = false,
+};
+
+const ple_key_reads = [_]Ple_key_read{
+    .{ .field = "ngram_size", .key = "qwen4exp.ple.ngram_size" },
+    .{ .field = "heads_per_ngram", .key = "qwen4exp.ple.heads_per_ngram" },
+    .{ .field = "conv_kernel", .key = "qwen4exp.ple.conv_kernel" },
+    .{ .field = "eos_token_id", .key = "qwen4exp.ple.eos_token_id" },
+    .{ .field = "image_token_id", .key = "qwen4exp.ple.image_token_id", .optional = true },
+    .{
+        .field = "embedding_length_per_layer_input",
+        .key = "qwen4exp.embedding_length_per_layer_input", // the width of a PLE embedding
+    },
+};
+
 /// One metadata key and the `Config` field it fills. The pair is written as a row rather than
 /// inferred: `indexer_head_count` is `qwen4exp.attention.indexer.head_count`, and `hyper_connection
 /// .count` is `hyper_connection_count`, so no rule turns one name into the other. `from_metadata`
@@ -81,12 +127,36 @@ const key_reads = [_]Key_read{
     .{ .field = "indexer_head_count", .key = "qwen4exp.attention.indexer.head_count" },
     .{ .field = "indexer_key_length", .key = "qwen4exp.attention.indexer.key_length" },
     .{ .field = "indexer_top_k", .key = "qwen4exp.attention.indexer.top_k" },
+    // The PLE group's gate: the only row that does not name a `u32` or `f32` field, because the
+    // group is read behind this key's presence and its value is never looked at.
+    .{ .field = "ple", .key = key_ple_layers },
+};
+
+/// The PLE block: the n-gram hash that turns a token window into the embedding PLE injects at
+/// layer 0. A file with no `qwen4exp.ple.layers` key has no PLE at all, and this group is all
+/// zeroes; `head_count` is zero exactly then, because `check_ple_counts` refuses a declared block
+/// with no heads. Every count is bounded by what `src/ops/ple_rows.zig` addresses.
+pub const Ple = struct {
+    ngram_size: u32 = 0,
+    heads_per_ngram: u32 = 0,
+    conv_kernel: u32 = 0,
+    eos_token_id: u32 = 0,
+    image_token_id: u32 = 0,
+    embedding_length_per_layer_input: u32 = 0,
+    /// Derived, never read: `(ngram_size - 1) * heads_per_ngram`, which the reference derives the
+    /// same way (`src/models/qwen4exp.cpp:95`). Zero says the file declared no PLE block.
+    head_count: u32 = 0,
 };
 
+/// Which kind of mixer one layer runs — the two kinds the reference records per layer in
+/// `layer_types` (`src/models/qwen4exp.cpp:127-134`).
+pub const Layer_kind = enum { delta_net, attention };
+
 /// The hyperparameters of `architecture_name`, one field per row of `key_reads`, in field order.
 /// No defaults: a `Config` only ever comes out of `from_metadata`, which requires every key the
-/// table holds and runs `validate` over the three `u32` relations; nothing is derived, so every
-/// later layer reads exactly what the file declared.
+/// table holds and runs `validate` over the three `u32` relations. Nothing is derived except the
+/// PLE group's head count, whose two factors the file does declare, so every later layer reads
+/// what the file said.
 pub const Config = struct {
     block_count: u32,
     context_length: u32,
@@ -113,6 +183,8 @@ pub const Config = struct {
     indexer_head_count: u32,
     indexer_key_length: u32,
     indexer_top_k: u32,
+    /// The PLE block, read as one group; the `ple` row of `key_reads` carries its gate key.
+    ple: Ple,
 };
 
 /// The `Config` this file declares: architecture checked first, then one read per `Config` field
@@ -122,6 +194,7 @@ pub const Config = struct {
 /// is refused before any relation looks at it. Allocates nothing; `file.bytes` outlives the result.
 pub fn from_metadata(file: *const gguf.File) Error!Config {
     try check_architecture(file);
+    try check_recurrent_layers(file); // the interval is the only layer rule this runtime reads
     var config: Config = undefined;
     // Zig 0.17 gives the field names and the field types as two parallel arrays of `@typeInfo`.
     const info = @typeInfo(Config).@"struct";
@@ -133,8 +206,11 @@ pub fn from_metadata(file: *const gguf.File) Error!Config {
         // The field's own type picks the reader: `f32` goes to `get_f32`, every other field the
         // struct holds today is a count and goes to `get_u32`. A field of another type -- a future
         // array key such as a `[4]u32` -- is refused at the assignment below, where the value the
-        // reader hands back no longer fits the field, and that is where a new reader goes.
-        if (field_type == f32) {
+        // reader hands back no longer fits the field, and that is where a new reader goes. The one
+        // field that is neither is the `Ple` group: its row names the key that opens a whole block.
+        if (field_type == Ple) {
+            @field(&config, name) = try read_ple(file, read.key);
+        } else if (field_type == f32) {
             @field(&config, name) = try get_f32(file, read.key);
         } else {
             @field(&config, name) = try get_u32(file, read.key);
@@ -163,6 +239,77 @@ fn check_architecture(file: *const gguf.File) Error!void {
     assert(std.mem.eql(u8, architecture_name, "qwen4exp")); // The constant's value, as a literal.
 }
 
+/// A file that names its recurrent layers one by one is a file this runtime cannot honour: the
+/// interval is the rule here, and the reference lets the list override the interval wherever both
+/// are present (`src/models/qwen4exp.cpp:128`). The check runs after the architecture and
+/// before a single hyperparameter, so the refusal does not depend on the rest of the metadata.
+fn check_recurrent_layers(file: *const gguf.File) Error!void {
+    if (gguf.find_metadata(file, key_attention_recurrent_layers) != null) {
+        return error.RecurrentLayersUnsupported;
+    }
+    // The two presence checks of this file must look for two different keys, and both of them must
+    // name this architecture: change either constant and one of these two fires.
+    assert(!std.mem.eql(u8, key_attention_recurrent_layers, key_ple_layers));
+    assert(std.mem.startsWith(u8, key_attention_recurrent_layers, architecture_name ++ "."));
+}
+
+/// The PLE block, read only when the file declares PLE layers at all: `gate_key` is the key of the
+/// `ple` row of `key_reads`, and its own value is never read. Every key of the block is an integer;
+/// the reference reads the same six (`src/models/qwen4exp.cpp:85-91`) and turns every zero default
+/// into a rejection (`:92-93`), which is what `check_ple_lengths` and `check_ple_counts` do here.
+fn read_ple(file: *const gguf.File, gate_key: []const u8) Error!Ple {
+    var ple: Ple = std.mem.zeroes(Ple);
+    if (gguf.find_metadata(file, gate_key) == null) return ple; // a model with no PLE layers
+    inline for (ple_key_reads) |read| {
+        if (read.optional) {
+            // An absent key means a file written before the key existed; the EOS id read one row
+            // above is what the reference substitutes for it.
+            const image: ?Value = gguf.find_metadata(file, read.key);
+            if (image == null) {
+                @field(&ple, read.field) = ple.eos_token_id; // the row above, as the reference does
+            } else {
+                @field(&ple, read.field) = try get_u32(file, read.key);
+            }
+        } else {
+            @field(&ple, read.field) = try get_u32(file, read.key);
+        }
+    }
+    try check_ple_lengths(&ple);
+    ple.head_count = try check_ple_counts(ple.ngram_size, ple.heads_per_ngram);
+    // Postcondition: the block fits the op the layer will call -- the two limits the checks above
+    // each refused outside of.
+    assert(ple.ngram_size >= 2 and ple.ngram_size <= ple_ngram_size_max);
+    assert(ple.head_count <= ple_head_count_max); // Paired with the check that derived it.
+    return ple;
+}
+
+/// The two PLE lengths that cannot be zero: the conv window and the width of the embedding the
+/// block makes (`src/models/qwen4exp.cpp:92-93`, each a rejection naming its own key). A key the
+/// file leaves out is `MissingKey` from the read above, before either guard here.
+fn check_ple_lengths(ple: *const Ple) Error!void {
+    if (ple.conv_kernel == 0) return error.PleConvKernelZero;
+    if (ple.embedding_length_per_layer_input == 0) return error.PleEmbeddingLengthZero;
+    assert(ple.conv_kernel > 0); // Paired with the guard above.
+    // Paired with the other guard of this function.
+    assert(ple.embedding_length_per_layer_input > 0);
+}
+
+/// The PLE head count the two counts derive, `(ngram_size - 1) * heads_per_ngram`
+/// (`src/models/qwen4exp.cpp:95`), and the two bounds it has to land inside. The n-gram size is
+/// checked **before** the product: the reference derives first (`:95`) and bounds after (`:97`,
+/// `:100`), so there an n-gram of 0 wraps the subtraction into a huge count, where here it would
+/// stop the
+/// process. The product is taken wide, so `heads_per_ngram` cannot overflow it either.
+fn check_ple_counts(ngram_size: u32, heads_per_ngram: u32) Error!u32 {
+    if (ngram_size < 2 or ngram_size > ple_ngram_size_max) return error.PleNgramSizeInvalid;
+    const heads: u64 = @as(u64, ngram_size - 1) * @as(u64, heads_per_ngram);
+    if (heads == 0 or heads > ple_head_count_max) return error.PleHeadCountInvalid;
+    const head_count: u32 = @intCast(heads);
+    assert(@as(u64, head_count) == heads); // Postcondition: the narrowing to `u32` lost nothing.
+    assert(heads % @as(u64, ngram_size - 1) == 0); // Invariant: the heads split into whole n-grams.
+    return head_count;
+}
+
 /// The `u32` under `key`, from any of the eight GGUF integer types. Guards in order: the key must
 /// exist, then its type must be an integer, then the value must fit a `u32` — the bound is
 /// on the widened value, **before** any narrowing, so truncation can never smuggle a too-large
@@ -240,6 +387,18 @@ fn divides(count: u32, group: u32) bool {
     return groups * group == count; // Exact tiling, nothing left over.
 }
 
+/// Which kind of mixer `layer` runs: the same answer `is_full_attention` gives, as a value rather
+/// than a `bool`, and the same recurrence `(layer + 1) % full_attention_interval == 0`
+/// (`src/models/qwen4exp.cpp:128-133`). `layer` is a zero-based index, not a one-based count —
+/// the `+ 1` inside `is_full_attention` is what turns it into one. An interval of 0 is refused here
+/// rather than answered `.delta_net`, because `validate` rules it out of every `Config` this file
+/// hands back and an interval that tiles nothing has no kind to name.
+pub fn layer_kind(config: *const Config, layer: u32) Error!Layer_kind {
+    if (config.full_attention_interval == 0) return error.FullAttentionIntervalZero;
+    assert(config.full_attention_interval != 0); // Paired with the guard: 0 is never answered.
+    return if (is_full_attention(config, layer)) .attention else .delta_net;
+}
+
 /// Is `layer` one of the full-attention layers? Every `full_attention_interval`-th layer, going
 /// from one: layer 3 with interval 4, so the real model's 48 blocks hold 12 of them
 /// (`docs/ROADMAP.md`). The sum is one bit wider than `layer`, because `layer` may be
@@ -256,7 +415,8 @@ pub fn is_full_attention(config: *const Config, layer: u32) bool {
 }
 
 // ---------------------------------------------------------------------------
-// Tests: a GGUF fixture with one entry per key of `key_reads` plus the architecture key, built
+// Tests: a GGUF fixture with one entry per key of `key_reads` and of `ple_key_reads`, plus the
+// architecture key, built
 // by this repository's own writer. Each test declares its own `fixture_buffer_bytes` buffer and
 // keeps it alive as long as it holds the `File`: `gguf.parse` copies no bytes, so every key and
 // string value it hands back is a view into that buffer.
@@ -271,10 +431,11 @@ const Spec = struct {
     value: Value,
 };
 
-/// The fixture's entries, in file order: `general.architecture` and one row per key of
-/// `key_reads`, holding the values dumped out of
+/// The fixture's entries, in file order: `general.architecture`, one row per key of `key_reads`,
+/// and one row per key of `ple_key_reads`, holding the values dumped out of
 /// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` — every one of them `uint32` or
-/// `float32` in the real file, as `docs/ROADMAP.md` records them.
+/// `float32` in the real file, as `docs/ROADMAP.md` records them. The two rows that are not in the
+/// real file are marked below.
 const fixture_specs = [_]Spec{
     .{ .key = "general.architecture", .value = .{ .string = "qwen4exp" } },
     .{ .key = "qwen4exp.block_count", .value = .{ .uint32 = 48 } },
@@ -302,6 +463,19 @@ const fixture_specs = [_]Spec{
     .{ .key = "qwen4exp.attention.indexer.head_count", .value = .{ .uint32 = 4 } },
     .{ .key = "qwen4exp.attention.indexer.key_length", .value = .{ .uint32 = 128 } },
     .{ .key = "qwen4exp.attention.indexer.top_k", .value = .{ .uint32 = 2_048 } },
+    // The gate of the PLE block. The real shard holds a one-element `int32` array there — the
+    // single layer index PLE is injected at, 1 — and this file reads only the key's presence, so
+    // what is written here stands for that presence.
+    .{ .key = "qwen4exp.ple.layers", .value = .{ .uint32 = 1 } },
+    .{ .key = "qwen4exp.ple.ngram_size", .value = .{ .uint32 = 3 } },
+    .{ .key = "qwen4exp.ple.heads_per_ngram", .value = .{ .uint32 = 8 } },
+    .{ .key = "qwen4exp.ple.conv_kernel", .value = .{ .uint32 = 4 } },
+    .{ .key = "qwen4exp.ple.eos_token_id", .value = .{ .uint32 = 248_044 } },
+    // The other row the real shard does not have: it leaves this key out, which is the case the
+    // fallback test below runs. Written here as the end-of-text id plus one, so the value read and
+    // the value the fallback substitutes can never be mistaken for each other.
+    .{ .key = "qwen4exp.ple.image_token_id", .value = .{ .uint32 = 248_045 } },
+    .{ .key = "qwen4exp.embedding_length_per_layer_input", .value = .{ .uint32 = 160 } },
 };
 
 /// How to vary the fixture: drop one entry, or write a different value under one entry. Both name
@@ -312,6 +486,8 @@ const Fixture = struct {
     replacement: Value = .{ .uint32 = 0 },
     replaced_key2: ?[]const u8 = null, // a second key: two broken relations in one file
     replacement2: Value = .{ .uint32 = 0 },
+    added_key: ?[]const u8 = null, // a key the table above does not hold, written after its rows
+    added_value: Value = .{ .uint32 = 0 },
 };
 
 /// The fixture declares no tensors, so it has no data section: `finish` only pads.
@@ -319,7 +495,7 @@ const no_data: []const u8 = &.{};
 
 /// Scratch space for one fixture. Units: bytes. Larger than the file on purpose: `finish` returns
 /// the exact prefix, so the slack never reaches a test.
-const fixture_buffer_bytes: u64 = 1_536;
+const fixture_buffer_bytes: u64 = 2_048;
 
 /// Bytes of the fixture's GGUF header: magic 4, version 4, tensor count 8, entry count 8. Units:
 /// bytes -- the 24 `gguf/header.zig` declares as `header_size_bytes` and its `parse` reads.
@@ -375,8 +551,11 @@ comptime {
     // ... and to the nearest boundary, so the padding is never a whole extra step.
     assert(fixture_bytes - fixture_infos_end < gguf.alignment_default);
     // The fixture holds one entry per key this file reads, plus the architecture key: a row added
-    // to one table and not the other trips here rather than in every test below.
-    assert(fixture_entry_count == key_reads.len + 1);
+    // to one table and not the other trips here rather than in every test below. The `ple` row of
+    // `key_reads` names the gate key of the group, so the group's own keys count once more.
+    assert(fixture_entry_count == key_reads.len + 1 + ple_key_reads.len);
+    // The one row of `key_reads` that does not name a `u32` or `f32` field is the PLE gate.
+    assert(std.mem.eql(u8, key_reads[key_reads.len - 1].field, "ple"));
     for (key_reads) |read| {
         var found: bool = false;
         for (fixture_specs) |spec| {
@@ -441,8 +620,10 @@ fn build_fixture(buffer: []u8, fixture: Fixture) gguf_builder.Error![]const u8 {
         if (matches(spec.key, fixture.omitted_key)) continue;
         entries += 1;
     }
-    // The drop is real exactly when a key was named: this is what a no-op omission would trip.
-    assert(entries == fixture_entry_count - @as(u64, @intFromBool(fixture.omitted_key != null)));
+    // The drop is real exactly when a key was named, and the one key the table does not hold is
+    // real exactly when it is named: this is what a no-op omission or addition would trip.
+    assert(entries == fixture_entry_count - @as(u64, @intFromBool(fixture.omitted_key != null)) +
+        @as(u64, @intFromBool(fixture.added_key != null)));
 
     var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 0, entries);
     for (fixture_specs) |spec| {
@@ -456,12 +637,19 @@ fn build_fixture(buffer: []u8, fixture: Fixture) gguf_builder.Error![]const u8 {
         // sum below: a `spec_bytes` that misprices one tag moves this on that entry.
         assert(builder.position - before == spec_bytes(.{ .key = spec.key, .value = value }));
     }
+    if (fixture.added_key) |key| {
+        // A key the table above does not hold, written after its rows: the file this runtime has to
+        // refuse. Priced by the same function, so an addition moves the header's entry count too.
+        const at: u64 = builder.position;
+        try write_entry(&builder, key, fixture.added_value);
+        assert(builder.position - at == spec_bytes(.{ .key = key, .value = fixture.added_value }));
+    }
     // The promise `init` was given, counted independently above. The computed byte map —
     // `fixture_infos_end` of header and entries — only describes the unmodified fixture: dropping
     // an entry or writing a narrower value under one moves every entry after it.
     assert(builder.metadata_written == entries);
     const plain_file = fixture.omitted_key == null and fixture.replaced_key == null and
-        fixture.replaced_key2 == null; // the third key a test may rewrite, in a file of its own
+        fixture.replaced_key2 == null and fixture.added_key == null; // and the one key it adds
     if (plain_file) {
         assert(builder.position == fixture_infos_end);
     }
@@ -476,17 +664,19 @@ fn build_fixture(buffer: []u8, fixture: Fixture) gguf_builder.Error![]const u8 {
 fn parse_fixture(allocator: std.mem.Allocator, buffer: []u8, fixture: Fixture) !gguf.File {
     const bytes: []const u8 = try build_fixture(buffer, fixture);
     const dropped: u64 = @as(u64, @intFromBool(fixture.omitted_key != null));
+    const added: u64 = @as(u64, @intFromBool(fixture.added_key != null)); // the one entry added
     assert(@as(u64, bytes.len) < fixture_buffer_bytes); // A prefix, never the whole buffer.
     const plain_bytes = fixture.omitted_key == null and fixture.replaced_key == null and
-        fixture.replaced_key2 == null;
+        fixture.replaced_key2 == null and fixture.added_key == null;
     if (plain_bytes) {
         // The unmodified fixture, byte for byte: `fixture_infos_end` of entries, then the padding
         // up to `fixture_bytes`.
         assert(@as(u64, bytes.len) == fixture_bytes);
     }
     const file: gguf.File = try gguf.parse(allocator, bytes);
-    // Every entry the header promised parsed, and exactly `dropped` of them were never written.
-    assert(@as(u64, file.entries.len) + dropped == fixture_entry_count);
+    // Every entry the header promised parsed: `dropped` of them were never written, and `added` of
+    // them are not in the table at all.
+    assert(@as(u64, file.entries.len) + dropped == fixture_entry_count + added);
     return file;
 }
 
@@ -614,9 +804,14 @@ test "row i of `key_reads` names field i of `Config`, and the fixture holds ever
     for (key_reads, info.field_names) |read, name| {
         try std.testing.expectEqualStrings(read.field, name); // the row names this field
         try std.testing.expectEqualStrings("qwen4exp.", read.key[0..9]); // and is this model's key
+        if (std.mem.eql(u8, read.field, "ple")) {
+            // The gate key, and nothing else: the group's six keys belong to `ple_key_reads`.
+            try std.testing.expectEqualStrings("qwen4exp.ple.layers", read.key);
+        }
     }
-    // The fixture holds exactly the keys this file reads, plus the architecture key.
-    try std.testing.expectEqual(key_reads.len + 1, fixture_specs.len); // derived, never typed in
+    // The fixture holds exactly the keys this file reads, plus the architecture key: the gate key
+    // in `key_reads` and the group's own keys in `ple_key_reads`.
+    try std.testing.expectEqual(key_reads.len + 1 + ple_key_reads.len, fixture_specs.len);
     for (key_reads) |read| {
         var found: bool = false;
         for (fixture_specs) |spec| {
@@ -624,12 +819,22 @@ test "row i of `key_reads` names field i of `Config`, and the fixture holds ever
         }
         try std.testing.expect(found); // every key asked for is in the fixture
     }
+    for (ple_key_reads) |read| {
+        var found: bool = false;
+        for (fixture_specs) |spec| {
+            if (std.mem.eql(u8, spec.key, read.key)) found = true;
+        }
+        try std.testing.expect(found); // the group's keys too, or its reader reads a missing key
+    }
     for (fixture_specs) |spec| {
         if (std.mem.eql(u8, spec.key, "general.architecture")) continue;
         var asked: bool = false;
         for (key_reads) |read| {
             if (std.mem.eql(u8, read.key, spec.key)) asked = true;
         }
+        for (ple_key_reads) |read| {
+            if (std.mem.eql(u8, read.key, spec.key)) asked = true;
+        }
         try std.testing.expect(asked); // and no row of the fixture asks for nothing
     }
 }
@@ -653,7 +858,12 @@ test "a row's price is its key, its type id and its value's own width" {
 }
 
 test "every key of the fixture's table is required: dropping any one is MissingKey" {
+    // Two rows of the table are not required: the gate key of the PLE block, whose *presence* is
+    // the question and whose value is never read, and the one key the reference marks optional.
+    // Both answers belong to the tests below, each naming the key it drops.
     for (fixture_specs) |spec| {
+        if (std.mem.eql(u8, spec.key, "qwen4exp.ple.layers")) continue;
+        if (std.mem.eql(u8, spec.key, "qwen4exp.ple.image_token_id")) continue;
         var buffer: [fixture_buffer_bytes]u8 = undefined;
         const bytes: []const u8 = try build_fixture(&buffer, .{ .omitted_key = spec.key });
         try std.testing.expect(@as(u64, bytes.len) < fixture_bytes); // the entry really vanished
```
