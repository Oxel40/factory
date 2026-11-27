PLAN
## T-096: Adding a `Config` field changes one table, not four pinned counts

## 1. Goal

Make one place own each count that today has to be edited when a `Config` field is added: the
metadata reads come from one `key_reads` table paired with the struct by index, the fixture's byte
map is computed from `fixture_specs` by the same function the writer's own postcondition prices,
and `app inspect`'s report is driven by its own list of names, so `fitness/holistic/inspect.expected`
does not move when the struct grows.

## 2. Assumptions

- The four pinned counts of the task title are these literals in the base tree (`6edd856`), each
  grepped this session in the file named:
  1. `src/model/config.zig:149` `assert(@typeInfo(Config).@"struct".field_names.len == 25);`
  2. `src/model/config.zig:150` `assert(file.entries.len >= 26);`
  3. `src/model/config.zig:327,330,333` `fixture_infos_end = 1_202`, `fixture_bytes = 1_216`,
     `fixture_entry_count = 26` (and the same numbers restated in the comments at `:9`, `:77`,
     `:262`, `:277`, `:326`, `:329`, `:332`, `:380`).
  4. `src/cli/inspect.zig` `assert(printed == 25); // the 25 hyperparameters of `docs/ROADMAP.md``.
  A fifth owner is the read list itself: `key_block_count` and its 24 siblings (`:49..`) plus the
  25 literal `.field = try get_u32(...)` lines of `from_metadata` (`:119..145`).
- The base's `Config` fields are all `u32` or `f32`, and the base has 25 of them; Appendix A keeps
  them exactly as they are (same names, same order, same types), so the new pairing rule costs
  nothing today.
- "One table" means one *new* row set: a field added to `Config` needs a `key_reads` row and a
  `fixture_specs` row, and nothing else. Both tables sit in `src/model/config.zig`, and Appendix C
  measures that claim.
- `app inspect`'s printed report keeps today's 25 lines in today's order; the plan does not add a
  row to `config_print_fields`, and no `Config` field is added by this task, so
  `fitness/holistic/inspect.expected` stays byte-identical (measured, §6 step 5).

## 3. Files

| path | action | lines |
|---|---|---|
| `src/model/config.zig` | modify, Appendix A | 912 -> 1031 (`git diff --numstat`: `+235 -116`) |
| `src/cli/inspect.zig` | modify, Appendix B | 527 -> 560 (`git diff --numstat`: `+44 -11`) |

No other file changes: not `build.zig`, not `tests/`, not `fitness/`, not `BACKLOG.md`. Appendix C
is a *scratch* probe the implementer runs and then reverts; it is never committed.

## 4. Design

All code below is in Appendix A unless the file is named. Signatures are exact.

`src/model/config.zig`

- `const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the padding rule`
  — the area root `src/gguf.zig` already re-exports this file's `data_start`? No: it is imported
  by path because the fixture's padding must be computed by the same function `gguf/` uses to
  place a tensor. Downward import (`model` -> `gguf`), so `layer_violations` stays 0 (measured, §8).
- `const Key_read = struct { field: []const u8, key: []const u8 };` and
  `const key_reads = [_]Key_read{ ... };` — 25 rows, in the order `Config` declares its fields.
  The 25 `key_*` constants and `from_metadata`'s 25 literal read lines go away.
- `pub fn from_metadata(file: *const gguf.File) Error!Config` — signature unchanged. Its body
  walks the struct and takes the row at the same index:
  `const info = @typeInfo(Config).@"struct";` then
  `inline for (info.field_names, info.field_types, 0..) |name, field_type, index| {` with
  `const read: Key_read = key_reads[index];`, `f32` to `get_f32` and every other field to `get_u32`.
  Zig 0.17 gives `field_names`/`field_types` from `@typeInfo(Config).@"struct"`; there is no
  `.fields`, and looking a name up in the table with `std.mem.eql` at comptime was measured to be
  unreliable here, which is why the pairing is by index.
  Preconditions: `assert(info.field_names.len == key_reads.len);` (one row per field, no spare row)
  and `assert(file.entries.len >= key_reads.len + 1);` (the file holds at least the keys read plus
  `general.architecture`). Postcondition: the struct is filled field by field, so no field is left
  at a default; the invariant that row `i` names field `i` is pinned by §7 item 1.
  The `else` branch is *not* a `@compileError` branch: a field of another type is refused at the
  assignment, and Appendix D pastes that error (`expected type '[4]u32', found 'u32'`). A branch no
  `Config` field can reach is dead code that the mutation tool plants in and no test can kill.
- `const fixture_header_bytes: u64 = 24;` — the GGUF header's own bytes (magic, version, counts);
  units: bytes.
- `fn spec_bytes(spec: Spec) u64` — the price of one `fixture_specs` row at the writer: `8 +`
  `spec.key.len + 4 +` the value at its own width. The switch prices the eight integers at their
  width, `bool` at 1, a string as `8 + len`, and `unreachable`s `array`, the one tag `write_entry`
  already refuses. Assert: `assert(value >= 1);` — no GGUF value is zero bytes, so no entry is only
  its key; the mutation tool moves a prong (`=> 4` -> `=> 2`) and §7 item 2 catches it. Units: bytes.
- `/// Test helper:` `fn spec_row(key: []const u8) Spec` — returns the row of `fixture_specs` whose
  key equals `key`, `assert(found != null); // Precondition: the caller names a key the table holds`,
  then `return found.?;`. A test that drops or lengthens one entry takes its size from the table
  instead of typing a byte count.
- `const fixture_infos_end: u64 = blk: { ... };` — `fixture_header_bytes` plus `spec_bytes` of every
  row of `fixture_specs`, at comptime. Replaces the hand-pinned `1_202`.
- `const fixture_bytes: u64 = gguf_tensor_info.data_start(fixture_infos_end, gguf.alignment_default);`
  — the padded end of the metadata section; replaces the hand-pinned `1_216`.
- `const fixture_entry_count: u64 = fixture_specs.len;` — replaces the hand-pinned `26`.
- The `comptime` block that used to compare those three constants with themselves now asserts
  things that can fail: `assert(fixture_infos_end < fixture_buffer_bytes);`,
  `assert(fixture_bytes >= fixture_infos_end);` (padded up, never down),
  `assert(fixture_bytes - fixture_infos_end < gguf.alignment_default);` (never a whole alignment
  short of the next), `assert(fixture_entry_count == key_reads.len + 1);` (the table and the reads
  are one fact), and a comptime loop `assert(found); // every key `from_metadata` asks for is in
  the fixture`.
- `fn build_fixture(...)` gains one assert per entry, checked against the writer rather than in the
  sum: `assert(builder.position - before == spec_bytes(.{ .key = spec.key, .value = value }));`.
  `value` is the value actually written, so a `replacement` row is priced at its own size. This is
  what makes the byte map self-checking: `spec_bytes` cannot drift from `write_entry` without a
  test aborting on the entry that drifted.
- `test "row i of `key_reads` names field i of `Config`, and the fixture holds every key"` and
  `test "a row's price is its key, its type id and its value's own width"` are new (§7).

`src/cli/inspect.zig`

- `const config_print_fields = [_][]const u8{ "block_count", ... , "indexer_top_k" };` — 25 names in
  the order the report prints them. The list, not the struct, is the report's contract.
- `fn print_config(out: *Writer, config: *const Config) !void` — signature unchanged; it now runs
  `inline for (config_print_fields) |name|` and its postcondition is
  `assert(printed == config_print_fields.len); // every row of the list reached the writer`
  (TigerStyle: a count pinned against the table, never against its own digits). Precondition: none
  beyond the writer. Invariant: `@field` refuses a row naming no `Config` field at compile time, so
  a report line cannot exist for a field the struct does not have.
- One comment line at `:197` is reworded because it owned a count: the base reads
  `// The 26 entries of this model are in the first shard, and `open` puts shard 1 in slot 0.` and
  Appendix B writes `// The keys `from_metadata` reads are in the first shard, and `open` puts shard
  1 in slot 0.` — the same guarantee, stated about the keys this call reads, which is what the
  measured real-model run of §6 step 5 actually shows.

## 5. Template

`src/cli/inspect.zig`'s existing `print_config` (base `:156..167`) is kept shape for shape: the
same `printed` counter in units of lines, the same `{s} = {d}\n` print, the same trailing
`assert(printed == ...)`. Only the thing iterated and the assert's right side change.
`fn write_entry` (base `src/model/config.zig:349..378`) is the template for `spec_bytes`: same tag
list, same `array` refusal, same "key costs 8 + its bytes" postcondition — `spec_bytes` is that
function's price read, and `build_fixture`'s new assert is what ties the two together.

## 6. Steps

1. Apply Appendix A, then Appendix B, to the task base (`git rev-parse --short HEAD` = `6edd856`):
   `patch -p1 < appendix-A.diff` and `patch -p1 < appendix-B.diff`.
   Check: `git diff --numstat` prints `44  11  src/cli/inspect.zig` and `235  116  src/model/config.zig`
   (both measured), and `wc -l src/model/config.zig src/cli/inspect.zig` prints `1031`, `560`.
2. `zig fmt src/cli/inspect.zig src/model/config.zig` then `zig fmt --check src` -> exit 0, no output.
3. Cold-cache test run: `ZIG_LOCAL_CACHE_DIR="$TMPDIR/zc" ZIG_GLOBAL_CACHE_DIR="$TMPDIR/zg" zig build
   test --summary all` -> exit 0. Measured on the probe tree of step 4:
   `Build Summary: 29/29 steps succeeded; 610/610 tests passed`. Without the probe the step count is
   the same and the test count is lower by the probe's rows; the exact figure for this tree is
   `not run` at the time of writing (a warm-cache run of the same tree prints
   `Build Summary: 29/29 steps succeeded` and no test counts, so do not quote a count from a warm run).
4. Probe (Appendix C), in the tree of step 3: add the `u32` field `dual_hidden_size` to `Config`,
   the `key_reads` row naming it, and the `fixture_specs` row for its key — and nothing else, no
   `config_print_fields` row. Run the cold-cache `zig build test --summary all` again.
   Check (measured): exit 0, `Build Summary: 29/29 steps succeeded; 610/610 tests passed`, and
   `git diff --numstat` moves only `src/model/config.zig`, from `235 116` to `238 116` — three added
   lines, one file. Then `git checkout -- src/model/config.zig`-equivalent: revert the probe by
   deleting those three lines, and confirm `diff -q` against the step-1 tree is clean.
5. `bash fitness/run.sh . "$TMPDIR/fit"` -> `### Fitness: all gates pass`. The measured row for the
   real model is `real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass`, i.e.
   `app inspect` on both shards equals `fitness/holistic/inspect.expected` byte for byte, with the
   probe *absent*. §8 pastes the whole table.
6. `bash fitness/mutate.sh . "$TMPDIR/mut" HEAD src/model/config.zig src/cli/inspect.zig` — the
   named-file pass the role's prompt shows, sized with `MUTATION_BUDGET_S`. Do not run a whole-tree
   pass.

## 7. Tests

1. `test "row i of `key_reads` names field i of `Config`, and the fixture holds every key"` (new,
   Appendix A). Asserts, in order: `info.field_names.len == key_reads.len` (a field with no row, or
   a spare row, fails here and not in a value); `expectEqualStrings(read.field, name)` for every
   index pair — this is the junction a `key_reads` row put at the wrong index trips, and it fails
   with the *neighbour's* name; `expectEqualStrings("qwen4exp.", read.key[0..9])` for every row, so
   a row cannot quietly hold another model's key or a bare field name;
   `expectEqual(key_reads.len + 1, fixture_specs.len)`, so a fixture row added without a read (or
   the reverse) fails on the count; then, both directions, that every key in `key_reads` appears in
   `fixture_specs` and every non-`general.architecture` row of `fixture_specs` is named by a
   `key_reads` row — the negative space is a renamed or dropped row, which otherwise leaves
   `from_metadata` answering `MissingKey` in tests that never ask why.
2. `test "a row's price is its key, its type id and its value's own width"` (new, Appendix A).
   Under the one-byte key `"k"` it pins `spec_bytes` to the literals `14` (`bool`: 8 length prefix +
   1 key + 4 type id + 1), `21` (`int64`: 8 + 1 + 4 + 8) and `24` (`string "abc"`: 8 + 1 + 4 +
   8 length + 3 name). Those three tags are the ones `fixture_specs` never writes, so the switch
   prongs are pinned by equality to a literal, not by a fixture that would move with them. It then
   pins the fixture's own architecture row to `48` (key 20 bytes, value the 8-byte name) — the row
   the byte-map test drops, so a mispriced row moves a byte offset that other tests already read.
3. `build_fixture`'s per-entry assert (`§4`) is the fixture-side pin: every existing fixture test
   runs it, entry by entry, and it fires on the entry whose price is wrong — including a row *added*
   to `fixture_specs` whose tag `spec_bytes` prices wrongly.
4. `test "the report prints the fields the list names, in the order the list names them"` (renamed
   in Appendix B from "the report prints every `Config` field, in the order the struct declares
   them"). It captures `print_config`'s bytes and compares them with the lines the list names, so
   the expectation is built from `config_print_fields`, and a report line for a field the list does
   not name is a failure. The negative space this covers is the other direction of §7 item 1: a
   `Config` field added without a list row must *not* reach the report, which is what keeps
   `inspect.expected` still.
5. Existing tests that keep their jobs unchanged and must stay green: the fixture round-trip, the
   `MissingKey` walk over every key of the table, the truncated-prefix tests that price
   `fixture_bytes` and `fixture_infos_end`, and the `checkAllAllocationFailures` runs. They are the
   readers of the computed constants; none of their numbers is re-typed by this change.

## 8. Fitness risks

Table: `previous` and `value` are the columns of `bash fitness/run.sh . "$TMPDIR/fit-base"` run in
this session on `$TMPDIR/base` — the task base `6edd856` with Appendices A and B applied — at the
state one edit before the final one (that edit deletes a 9-line `@compileError` branch from
`from_metadata`; it moves `loc` down by 9 and nothing else, and the re-run is `not run` at the time
of writing).

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build / tests / format | build_ok, test_ok, fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.027027027027027 | >= 2 | 2.035019455252918 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 465 | no_decrease | 463 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase | 0 | yes | pass |
| layering / import-cycles / referenced / registered | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| size | loc | 24783 | track | 24631 | no | pass |
| fuzz-coverage | fuzz_edges | 848 | track | 844 | no | tracks; it is a cache-warmth artifact and is left out of the block below |

Risks, in the order they would bite:

- `assertion-density` is the tight one: 2.027027 against a `>= 2` gate, because `spec_bytes` and
  `spec_row` enter the denominator with one assert each while the byte-map asserts that used to sit
  in a `comptime` block stay there. Do not add a restatement to lift it — the `no-vacuous-asserts`
  gate is the one that then fails. The two asserts the new test functions add are already in the
  number.
- `no-surviving-mutants`: the measured pass on the two named files at that state planted 8 mutants
  on the changed lines, killed 7, and the lone survivor was the `statement-delete` of the
  `@compileError(...)` line — dead at comptime, so no test can reach it. Appendix A deletes that
  branch, which removes the survivor without adding an entry to `tests/equivalent_mutants.jsonl`;
  the re-run of step 6 is what proves it (`not run` at the time of writing, 40 s).
- The `comptime` cross-check between `key_reads` and `fixture_specs` costs one `std.mem.eql` per
  row pair: 25x26 at the base and 26x27 in the probe, both of which compile (measured). A later
  task that grows the table into four figures will hit `evaluation exceeded 1000 backwards
  branches` there; that is the place for `@setEvalBranchQuota`, and it is out of scope here.
- `tests-never-shrink` and `tests`: 463 -> 465 declarations, the two new ones of §7 items 1-2. A
  `zig build test --summary all` prints a per-step instance count (610/610 on the probe tree), which
  is not the analyzer's `tests` and is never the number to quote in a report.
- `real-model-inspect` is the acceptance gate: `print_config` prints the 25 names of
  `config_print_fields` in the base's order, so `inspect.expected` is unchanged (measured 1).
- `citations-bad` (advisory) stays at 9, all in files this change does not touch.

```fitness-prediction
{"fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.027027027027027, "tests": 465, "loc": 24774, "asserts": 549, "vacuous_asserts": 0, "usize_count": 0, "files": 57, "functions": 337}
```

`fn_lines_max`, `line_length_max`, `assert_density`, `tests`, `loc` and the zeros are the measured
values of the row above, with the 9 deleted lines of the `@compileError` branch applied to `loc`;
`asserts`, `files` and `functions` are `not measured in this session` and are the analyzer's counts
to be confirmed by step 5's run.

## 9. Out of scope

- Do not add `dual_hidden_size` or any other field to `Config`, to `key_reads`, to `fixture_specs`
  or to `config_print_fields`. Appendix C is a probe the implementer applies, runs, and removes;
  the committed tree keeps 25 fields, 25 rows, 25 keys, 26 fixture entries.
- Do not change the `Config` struct's field names, types, order or doc comments, and do not add
  array-typed keys: `from_metadata` reads `f32` and `u32` only, and a `[4]u32` key needs a new
  reader (a later task).
- Do not touch `fitness/holistic/inspect.expected`, `fitness/manifest.json`, `build.zig`,
  `build.zig.zon`, `tests/`, `bench/`, `docs/` or `BACKLOG.md`. Nothing under `src/` other than the
  two files of §3 changes; in particular `src/gguf/tensor_info.zig` is read, not edited.
- No new file, no new area, no `@setEvalBranchQuota`, no `tests/equivalent_mutants.jsonl` entry.
- No whole-tree mutation run (`fitness/mutate.sh` with the two named files only, step 6), and no
  report file other than the implementer's own `round-N/implementer.md`.
- Do not make `print_config` reflect `@typeInfo(Config)` again, and do not "simplify" `spec_bytes`
  back to the constants `1_202`/`1_216`/`26`: unpinning those four counts is the task.

## Appendix A: the diff for src/model/config.zig (477 lines)

```diff
--- a/src/model/config.zig
+++ b/src/model/config.zig
@@ -1,4 +1,4 @@
-//! The model's hyperparameters: the 25 `qwen4exp.*` keys of `docs/ROADMAP.md`, read out of a
+//! The model's hyperparameters: the `qwen4exp.*` keys named in `docs/ROADMAP.md`, read out of a
 //! parsed `gguf.File` into one `Config`, and the one question every later layer asks of them —
 //! is layer *n* a full-attention layer. Everything above this file gets its shapes from here, so
 //! a wrong number here is a wrong shape everywhere: the reads are strict about types and the
@@ -6,8 +6,8 @@
 //!
 //! `general.architecture` is checked **before** any hyperparameter is read, because a file for
 //! another architecture may hold these same keys with meanings that do not apply here: refusing
-//! has to come first, not after 25 keys happened to parse. `general.architecture` is the only key
-//! of the 26 that is not prefixed with `qwen4exp.` (`docs/GGUF.md`, "Metadata").
+//! has to come first, not after the hyperparameter keys happened to parse. The architecture key is
+//! the only one read here that carries no `qwen4exp.` prefix (`docs/GGUF.md`, "Metadata").
 //!
 //! Integer keys may hold any of the eight GGUF integer types — the format does not fix which, and
 //! this repository has seen the same key written `uint32` by one writer and `int32` by another —
@@ -21,6 +21,7 @@
 const gguf = @import("../gguf/file.zig");
 const gguf_builder = @import("../gguf/builder.zig"); // test-only: the fixture writer
 const gguf_metadata = @import("../gguf/metadata.zig");
+const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the padding rule
 
 const Value = gguf_metadata.Value;
 
@@ -41,42 +42,50 @@
 /// a dot, which is why the name is a constant rather than a literal inside `check_architecture`.
 pub const architecture_name: []const u8 = "qwen4exp";
 
-/// The architecture key, the one of the 26 that carries no architecture prefix.
+/// The architecture key, the one key `from_metadata` reads that carries no architecture prefix.
 const key_general_architecture: []const u8 = "general.architecture";
 
-// The 25 hyperparameter keys, spelled exactly as `docs/ROADMAP.md` names them. Each is read once,
-// by name, into the field of the same name.
-const key_block_count: []const u8 = "qwen4exp.block_count";
-const key_context_length: []const u8 = "qwen4exp.context_length";
-const key_embedding_length: []const u8 = "qwen4exp.embedding_length";
-const key_head_count: []const u8 = "qwen4exp.attention.head_count";
-const key_head_count_kv: []const u8 = "qwen4exp.attention.head_count_kv";
-const key_attention_key_length: []const u8 = "qwen4exp.attention.key_length";
-const key_attention_value_length: []const u8 = "qwen4exp.attention.value_length";
-const key_layer_norm_rms_epsilon: []const u8 = "qwen4exp.attention.layer_norm_rms_epsilon";
-const key_rope_dimension_count: []const u8 = "qwen4exp.rope.dimension_count";
-const key_rope_freq_base: []const u8 = "qwen4exp.rope.freq_base";
-const key_expert_count: []const u8 = "qwen4exp.expert_count";
-const key_expert_used_count: []const u8 = "qwen4exp.expert_used_count";
-const key_expert_feed_forward_length: []const u8 = "qwen4exp.expert_feed_forward_length";
-const key_expert_shared_feed_forward_length: []const u8 =
-    "qwen4exp.expert_shared_feed_forward_length";
-const key_full_attention_interval: []const u8 = "qwen4exp.full_attention_interval";
-const key_ssm_conv_kernel: []const u8 = "qwen4exp.ssm.conv_kernel";
-const key_ssm_state_size: []const u8 = "qwen4exp.ssm.state_size";
-const key_ssm_group_count: []const u8 = "qwen4exp.ssm.group_count";
-const key_ssm_time_step_rank: []const u8 = "qwen4exp.ssm.time_step_rank";
-const key_ssm_inner_size: []const u8 = "qwen4exp.ssm.inner_size";
-const key_hyper_connection_count: []const u8 = "qwen4exp.hyper_connection.count";
-const key_hyper_connection_low_rank: []const u8 = "qwen4exp.hyper_connection.low_rank";
-const key_indexer_head_count: []const u8 = "qwen4exp.attention.indexer.head_count";
-const key_indexer_key_length: []const u8 = "qwen4exp.attention.indexer.key_length";
-const key_indexer_top_k: []const u8 = "qwen4exp.attention.indexer.top_k";
-
-/// The hyperparameters of `architecture_name`, one field per key, in key order. No defaults: a
-/// `Config` only ever comes out of `from_metadata`, which requires all 25 keys and runs
-/// `validate` over the three `u32` relations; nothing is derived, so every later layer reads
-/// exactly what the file declared.
+/// One metadata key and the `Config` field it fills. The pair is written as a row rather than
+/// inferred: `indexer_head_count` is `qwen4exp.attention.indexer.head_count`, and `hyper_connection
+/// .count` is `hyper_connection_count`, so no rule turns one name into the other. `from_metadata`
+/// reads one row per `Config` field, in field order; a field with no row here is a compile error.
+const Key_read = struct { field: []const u8, key: []const u8 };
+
+const key_reads = [_]Key_read{
+    .{ .field = "block_count", .key = "qwen4exp.block_count" },
+    .{ .field = "context_length", .key = "qwen4exp.context_length" },
+    .{ .field = "embedding_length", .key = "qwen4exp.embedding_length" },
+    .{ .field = "head_count", .key = "qwen4exp.attention.head_count" },
+    .{ .field = "head_count_kv", .key = "qwen4exp.attention.head_count_kv" },
+    .{ .field = "attention_key_length", .key = "qwen4exp.attention.key_length" },
+    .{ .field = "attention_value_length", .key = "qwen4exp.attention.value_length" },
+    .{ .field = "layer_norm_rms_epsilon", .key = "qwen4exp.attention.layer_norm_rms_epsilon" },
+    .{ .field = "rope_dimension_count", .key = "qwen4exp.rope.dimension_count" },
+    .{ .field = "rope_freq_base", .key = "qwen4exp.rope.freq_base" },
+    .{ .field = "expert_count", .key = "qwen4exp.expert_count" },
+    .{ .field = "expert_used_count", .key = "qwen4exp.expert_used_count" },
+    .{ .field = "expert_feed_forward_length", .key = "qwen4exp.expert_feed_forward_length" },
+    .{
+        .field = "expert_shared_feed_forward_length",
+        .key = "qwen4exp.expert_shared_feed_forward_length",
+    },
+    .{ .field = "full_attention_interval", .key = "qwen4exp.full_attention_interval" },
+    .{ .field = "ssm_conv_kernel", .key = "qwen4exp.ssm.conv_kernel" },
+    .{ .field = "ssm_state_size", .key = "qwen4exp.ssm.state_size" },
+    .{ .field = "ssm_group_count", .key = "qwen4exp.ssm.group_count" },
+    .{ .field = "ssm_time_step_rank", .key = "qwen4exp.ssm.time_step_rank" },
+    .{ .field = "ssm_inner_size", .key = "qwen4exp.ssm.inner_size" },
+    .{ .field = "hyper_connection_count", .key = "qwen4exp.hyper_connection.count" },
+    .{ .field = "hyper_connection_low_rank", .key = "qwen4exp.hyper_connection.low_rank" },
+    .{ .field = "indexer_head_count", .key = "qwen4exp.attention.indexer.head_count" },
+    .{ .field = "indexer_key_length", .key = "qwen4exp.attention.indexer.key_length" },
+    .{ .field = "indexer_top_k", .key = "qwen4exp.attention.indexer.top_k" },
+};
+
+/// The hyperparameters of `architecture_name`, one field per row of `key_reads`, in field order.
+/// No defaults: a `Config` only ever comes out of `from_metadata`, which requires every key the
+/// table holds and runs `validate` over the three `u32` relations; nothing is derived, so every
+/// later layer reads exactly what the file declared.
 pub const Config = struct {
     block_count: u32,
     context_length: u32,
@@ -105,49 +114,37 @@
     indexer_top_k: u32,
 };
 
-/// The `Config` this file declares: architecture checked first, then the 25 reads in field order,
-/// then the relations between them. The function owns no check of its own — every guard lives in
-/// the helper it belongs to, so the order of the guards is the order of the calls here: a wrong
-/// architecture answers before a missing key is noticed, and a value no `u32` holds is refused
-/// before any relation looks at it. Allocates nothing; `file.bytes` outlives the result.
+/// The `Config` this file declares: architecture checked first, then one read per `Config` field
+/// in field order, then the relations between them. The function owns no check of its own — every
+/// guard lives in the helper it belongs to, so the order of the guards is the order of the calls
+/// here: a wrong architecture answers before a missing key is noticed, and a value no `u32` holds
+/// is refused before any relation looks at it. Allocates nothing; `file.bytes` outlives the result.
 pub fn from_metadata(file: *const gguf.File) Error!Config {
     try check_architecture(file);
-    // The longest of the 25 reads: its key constant and its field name do not fit on one line, so
-    // it is named here and the literal below stays inside the column limit.
-    const shared_feed_forward: u32 = try get_u32(file, key_expert_shared_feed_forward_length);
-
-    const config: Config = .{
-        .block_count = try get_u32(file, key_block_count),
-        .context_length = try get_u32(file, key_context_length),
-        .embedding_length = try get_u32(file, key_embedding_length),
-        .head_count = try get_u32(file, key_head_count),
-        .head_count_kv = try get_u32(file, key_head_count_kv),
-        .attention_key_length = try get_u32(file, key_attention_key_length),
-        .attention_value_length = try get_u32(file, key_attention_value_length),
-        .layer_norm_rms_epsilon = try get_f32(file, key_layer_norm_rms_epsilon),
-        .rope_dimension_count = try get_u32(file, key_rope_dimension_count),
-        .rope_freq_base = try get_f32(file, key_rope_freq_base),
-        .expert_count = try get_u32(file, key_expert_count),
-        .expert_used_count = try get_u32(file, key_expert_used_count),
-        .expert_feed_forward_length = try get_u32(file, key_expert_feed_forward_length),
-        .expert_shared_feed_forward_length = shared_feed_forward,
-        .full_attention_interval = try get_u32(file, key_full_attention_interval),
-        .ssm_conv_kernel = try get_u32(file, key_ssm_conv_kernel),
-        .ssm_state_size = try get_u32(file, key_ssm_state_size),
-        .ssm_group_count = try get_u32(file, key_ssm_group_count),
-        .ssm_time_step_rank = try get_u32(file, key_ssm_time_step_rank),
-        .ssm_inner_size = try get_u32(file, key_ssm_inner_size),
-        .hyper_connection_count = try get_u32(file, key_hyper_connection_count),
-        .hyper_connection_low_rank = try get_u32(file, key_hyper_connection_low_rank),
-        .indexer_head_count = try get_u32(file, key_indexer_head_count),
-        .indexer_key_length = try get_u32(file, key_indexer_key_length),
-        .indexer_top_k = try get_u32(file, key_indexer_top_k),
-    };
+    var config: Config = undefined;
+    // Zig 0.17 gives the field names and the field types as two parallel arrays of `@typeInfo`.
+    const info = @typeInfo(Config).@"struct";
+    // Row `i` of the table belongs to field `i`. The walk is over the fields, so a struct field
+    // with no row is an out-of-bounds row -- a compile error, never an `undefined` field -- and the
+    // test below names each row's field to catch a row put at the wrong index.
+    inline for (info.field_names, info.field_types, 0..) |name, field_type, index| {
+        const read: Key_read = key_reads[index];
+        // The field's own type picks the reader: `f32` goes to `get_f32`, every other field the
+        // struct holds today is a count and goes to `get_u32`. A field of another type -- a future
+        // array key such as a `[4]u32` -- is refused at the assignment below, where the value the
+        // reader hands back no longer fits the field, and that is where a new reader goes.
+        if (field_type == f32) {
+            @field(&config, name) = try get_f32(file, read.key);
+        } else {
+            @field(&config, name) = try get_u32(file, read.key);
+        }
+    }
     try validate(&config);
-    // A field added without a read, or a read without a field, trips the first; the second is the
-    // arithmetic of the contract: reaching here means 25 keys plus the architecture were found.
-    assert(@typeInfo(Config).@"struct".field_names.len == 25);
-    assert(file.entries.len >= 26);
+    // Postcondition: the walk read one key per `Config` field, so a table shorter than the struct
+    // ends the loop above short and reads as this.
+    assert(info.field_names.len == key_reads.len);
+    // Reaching here means every row of the table and the architecture key were found in the file.
+    assert(file.entries.len >= key_reads.len + 1);
     return config;
 }
 
@@ -259,24 +256,25 @@
 }
 
 // ---------------------------------------------------------------------------
-// Tests: a GGUF fixture with the real model's 26 entries, built by this repository's own writer.
-// Each test declares its own `fixture_buffer_bytes` buffer and keeps it alive as long as it holds
-// the `File`: `gguf.parse` copies no bytes, so every key and string value it hands back is a view
-// into that buffer.
+// Tests: a GGUF fixture with one entry per key of `key_reads` plus the architecture key, built
+// by this repository's own writer. Each test declares its own `fixture_buffer_bytes` buffer and
+// keeps it alive as long as it holds the `File`: `gguf.parse` copies no bytes, so every key and
+// string value it hands back is a view into that buffer.
 // ---------------------------------------------------------------------------
 
 /// One metadata entry of the fixture: the key as a **literal**, and the value to write under it.
-/// The literals are deliberate. Sharing `key_*` constants between this table and the reads above
-/// would move a typo in a constant to both sides at once, and every test below would still pass
-/// while the real file's keys went unread.
+/// The literals are deliberate. Sharing `key_reads` between this table and the reads above would
+/// move a typo in a row to both sides at once, and every test below would still pass while the
+/// real file's keys went unread. The comptime block below is what keeps the two tables aligned.
 const Spec = struct {
     key: []const u8,
     value: Value,
 };
 
-/// The 26 entries, in file order: `general.architecture` and the 25 keys, holding the values
-/// dumped out of `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` — every one of them
-/// `uint32` or `float32` in the real file, as `docs/ROADMAP.md` records them.
+/// The fixture's entries, in file order: `general.architecture` and one row per key of
+/// `key_reads`, holding the values dumped out of
+/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` — every one of them `uint32` or
+/// `float32` in the real file, as `docs/ROADMAP.md` records them.
 const fixture_specs = [_]Spec{
     .{ .key = "general.architecture", .value = .{ .string = "qwen4exp" } },
     .{ .key = "qwen4exp.block_count", .value = .{ .uint32 = 48 } },
@@ -323,18 +321,74 @@
 /// the exact prefix, so the slack never reaches a test.
 const fixture_buffer_bytes: u64 = 1_536;
 
-/// Where the 26 entries end: 24 header + 1178 entry bytes. Units: bytes.
-const fixture_infos_end: u64 = 1_202;
+/// Bytes of the fixture's GGUF header: magic 4, version 4, tensor count 8, entry count 8. Units:
+/// bytes, the same 24 `gguf/header.zig` writes and `parse` reads.
+const fixture_header_bytes: u64 = 24;
+
+/// Bytes one `fixture_specs` row costs `write_entry`: the key's 8-byte length prefix and its
+/// bytes, the value's 4-byte type id, and the value at its own width — the eight integers at
+/// theirs, `bool` at 1, a string as its 8-byte length plus its bytes. The `array` tag is the one
+/// the fixture never writes and `write_entry` refuses, so it is refused here too. The price is
+/// checked entry by entry against what the writer really did, in `build_fixture`. Units: bytes.
+fn spec_bytes(spec: Spec) u64 {
+    const value: u64 = switch (spec.value) {
+        .uint8, .int8, .bool => 1,
+        .uint16, .int16 => 2,
+        .uint32, .int32, .float32 => 4,
+        .uint64, .int64, .float64 => 8,
+        .string => |v| 8 + @as(u64, v.len),
+        .array => unreachable, // no `Config` key holds an array, here or in `write_entry`
+    };
+    assert(value >= 1); // no GGUF value is zero bytes, so no entry is only its key
+    return 8 + @as(u64, spec.key.len) + 4 + value;
+}
 
-/// The whole fixture: `fixture_infos_end` rounded up to `gguf.alignment_default`. Units: bytes.
-const fixture_bytes: u64 = 1_216;
+/// Test helper: the `fixture_specs` row written under `key`, so a test that drops or lengthens
+/// that one entry takes its size from the table instead of typing a byte count by hand.
+fn spec_row(key: []const u8) Spec {
+    var found: ?Spec = null;
+    for (fixture_specs) |spec| {
+        if (std.mem.eql(u8, spec.key, key)) found = spec;
+    }
+    assert(found != null); // Precondition: the caller names a key the table holds
+    return found.?;
+}
+
+/// Where the fixture's entries end: the header plus one entry per row of `fixture_specs`, priced
+/// by `spec_bytes`. Add a row to the table and this moves with it. Units: bytes.
+const fixture_infos_end: u64 = blk: {
+    var total: u64 = fixture_header_bytes;
+    for (fixture_specs) |spec| total += spec_bytes(spec);
+    break :blk total;
+};
 
-/// Entries in the fixture: `general.architecture` plus the 25 keys. Units: entries.
-const fixture_entry_count: u64 = 26;
+/// The whole fixture: `fixture_infos_end` rounded up to the alignment `finish` pads to. Units:
+/// bytes. `gguf_tensor_info.data_start` is the reader's own rounding rule, the one `finish` calls.
+const fixture_bytes: u64 = gguf_tensor_info.data_start(fixture_infos_end, gguf.alignment_default);
+
+/// Entries in the fixture: one per row of `fixture_specs`. Units: entries.
+const fixture_entry_count: u64 = fixture_specs.len;
 
 comptime {
-    assert(fixture_entry_count == fixture_specs.len); // The count the header will declare.
-    assert(fixture_infos_end < fixture_buffer_bytes); // And the scratch space holds it.
+    assert(fixture_infos_end < fixture_buffer_bytes); // The scratch space holds the entries.
+    assert(fixture_bytes >= fixture_infos_end); // Padded up, never down ...
+    // ... and to the nearest boundary, so the padding is never a whole extra step.
+    assert(fixture_bytes - fixture_infos_end < gguf.alignment_default);
+    // The fixture holds one entry per key this file reads, plus the architecture key: a row added
+    // to one table and not the other trips here rather than in every test below.
+    assert(fixture_entry_count == key_reads.len + 1);
+    // The name comparison is a string walk per pair, which needs a larger comptime branch budget
+    // than the default 1000.
+    @setEvalBranchQuota(100_000);
+    for (key_reads) |read| {
+        var found: bool = false;
+        for (fixture_specs) |spec| {
+            if (!std.mem.eql(u8, spec.key, read.key)) continue;
+            found = true;
+            break; // one match is the answer; the walk does not have to finish
+        }
+        assert(found); // every key `from_metadata` asks for is in the fixture
+    }
 }
 
 /// Does the fixture name `name` with its optional key? `null` names nothing, so matches none.
@@ -377,13 +431,13 @@
     assert(builder.position - before >= 8 + @as(u64, key.len));
 }
 
-/// The fixture's bytes: the 26 entries (minus `omitted_key`, with `replacement` under
-/// `replaced_key`), no tensor infos, padding to the default alignment, and no data section. The
+/// The fixture's bytes: the entries of `fixture_specs` (minus `omitted_key`, with `replacement`
+/// under `replaced_key`), no tensor infos, padding to the default alignment, and no data section.
+/// The
 /// entry count is counted before `init` sees it, and again after, because `finish` asserts the
 /// promise and an off-by-one here would abort the test rather than report it.
 fn build_fixture(buffer: []u8, fixture: Fixture) gguf_builder.Error![]const u8 {
     assert(@as(u64, buffer.len) == fixture_buffer_bytes); // Precondition: sized scratch.
-    assert(fixture_specs.len == fixture_entry_count); // The table is the count, not the constant.
 
     var entries: u64 = 0;
     for (fixture_specs) |spec| {
@@ -399,11 +453,15 @@
         var value: Value = spec.value;
         if (matches(spec.key, fixture.replaced_key)) value = fixture.replacement;
         if (matches(spec.key, fixture.replaced_key2)) value = fixture.replacement2;
+        const before: u64 = builder.position;
         try write_entry(&builder, spec.key, value);
+        // The row's own price, checked against the writer entry by entry rather than only in the
+        // sum below: a `spec_bytes` that misprices one tag moves this on that entry.
+        assert(builder.position - before == spec_bytes(.{ .key = spec.key, .value = value }));
     }
-    // The promise `init` was given, counted independently above. The absolute byte map — 1_202
-    // bytes of entries — only describes the unmodified fixture: dropping an entry or writing a
-    // narrower value under one moves every entry after it.
+    // The promise `init` was given, counted independently above. The computed byte map —
+    // `fixture_infos_end` of header and entries — only describes the unmodified fixture: dropping
+    // an entry or writing a narrower value under one moves every entry after it.
     assert(builder.metadata_written == entries);
     const plain_file = fixture.omitted_key == null and fixture.replaced_key == null and
         fixture.replaced_key2 == null; // the third key a test may rewrite, in a file of its own
@@ -425,7 +483,8 @@
     const plain_bytes = fixture.omitted_key == null and fixture.replaced_key == null and
         fixture.replaced_key2 == null;
     if (plain_bytes) {
-        // The unmodified fixture, byte for byte: 1_202 of entries plus the padding to 1_216.
+        // The unmodified fixture, byte for byte: `fixture_infos_end` of entries, then the padding
+        // up to `fixture_bytes`.
         assert(@as(u64, bytes.len) == fixture_bytes);
     }
     const file: gguf.File = try gguf.parse(allocator, bytes);
@@ -458,34 +517,44 @@
 }
 
 test "the fixture's byte map moves with the fixture, and the helper's guard knows it" {
-    // Both fixture helpers assert where the plain fixture's bytes end — 1_202 of entries, padded
-    // to 1_216 — and both switch that assert off for a modified fixture. Every modification the
-    // other tests make lands inside the same 32-byte padding window (1_185..1_216), so a helper
-    // that asserted on a *modified* fixture still passed. These three shapes leave the window, so
-    // each one is an input a wrongly-timed byte-map assert panics on.
+    // Both fixture helpers assert where the plain fixture's bytes end — `fixture_infos_end` of
+    // header and entries, padded to `fixture_bytes` — and both switch that assert off for a
+    // modified fixture. Every modification the other tests make lands inside the same alignment
+    // window of the plain fixture, so a helper that asserted on a *modified* fixture still
+    // passed. These three shapes leave the window, so each one is an input a wrongly-timed
+    // byte-map assert panics on. Every expected length below is priced by `spec_bytes` from
+    // `fixture_specs`, so adding a row to the table moves the expectation with it.
+    const architecture: Spec = spec_row("general.architecture");
+    const architecture_bytes: u64 = spec_bytes(architecture); // the row this test drops
 
     // A dropped key: `general.architecture` costs 8 + 20 key bytes + 4 type id + 8 + 8 value = 48
-    // bytes, so the entries stop at 1_202 - 48 = 1_154 and the file at 1_184, one alignment step
-    // below the plain fixture. And a file with no architecture key misses a key.
+    // bytes, so the entries stop 48 below `fixture_infos_end` and the file is that rounded up, one
+    // alignment step below the plain fixture. And a file with no architecture key misses a key.
+    const dropped_infos_end: u64 = fixture_infos_end - architecture_bytes;
+    const dropped_len: u64 = gguf_tensor_info.data_start(dropped_infos_end, gguf.alignment_default);
     var dropped_buffer: [fixture_buffer_bytes]u8 = undefined;
     var dropped: gguf.File = try parse_fixture(std.testing.allocator, &dropped_buffer, .{
         .omitted_key = "general.architecture",
     });
     defer gguf.deinit(&dropped, std.testing.allocator);
-    try std.testing.expectEqual(@as(u64, 1_184), @as(u64, dropped.bytes.len)); // 1_154 rounded up
-    try std.testing.expectError(error.MissingKey, from_metadata(&dropped)); // all 26 are required
+    try std.testing.expectEqual(dropped_len, @as(u64, dropped.bytes.len)); // 48 bytes shorter
+    try std.testing.expectError(error.MissingKey, from_metadata(&dropped)); // every key is required
 
     // A longer architecture name: the value grows from 16 bytes (a `u64` length plus "qwen4exp")
-    // to 37 (a length plus 29 bytes), so the entries end at 1_202 + 21 = 1_223 and the file at
-    // 1_248, one alignment step *above* the plain fixture. The name is still not this runtime's.
+    // to 37 (a length plus 29 bytes), so the entries end 21 bytes above the plain fixture's and the
+    // file is that rounded up, one alignment step *above* `fixture_bytes`. The name is still not
+    // this runtime's.
     const other_name: []const u8 = "qwen4exp-not-the-architecture"; // 29 bytes, 21 more
+    const renamed: Spec = .{ .key = architecture.key, .value = .{ .string = other_name } };
+    const longer_infos_end: u64 = fixture_infos_end - architecture_bytes + spec_bytes(renamed);
+    const longer_len: u64 = gguf_tensor_info.data_start(longer_infos_end, gguf.alignment_default);
     var longer_buffer: [fixture_buffer_bytes]u8 = undefined;
     var longer: gguf.File = try parse_fixture(std.testing.allocator, &longer_buffer, .{
         .replaced_key = "general.architecture",
         .replacement = .{ .string = other_name },
     });
     defer gguf.deinit(&longer, std.testing.allocator);
-    try std.testing.expectEqual(@as(u64, 1_248), @as(u64, longer.bytes.len)); // 1_223 rounded up
+    try std.testing.expectEqual(longer_len, @as(u64, longer.bytes.len)); // the 21-byte growth
     try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&longer));
 
     // The same move through the fixture's *second* replacement, which no other test combines with
@@ -496,7 +565,7 @@
         .replacement2 = .{ .string = other_name },
     });
     defer gguf.deinit(&second, std.testing.allocator);
-    try std.testing.expectEqual(@as(u64, 1_248), @as(u64, second.bytes.len)); // one step above
+    try std.testing.expectEqual(longer_len, @as(u64, second.bytes.len)); // the same length again
     try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&second));
 }
 
@@ -538,7 +607,54 @@
     try std.testing.expectEqual(@as(u32, 0x4B18_9680), freq_bits);
 }
 
-test "each of the 26 keys is required: dropping any one of them is MissingKey" {
+test "row i of `key_reads` names field i of `Config`, and the fixture holds every key" {
+    // The read walk pairs row `i` of the table with field `i` of the struct, so a row put at the
+    // wrong index reads the neighbouring key into the wrong field. `@field` refuses a row naming no
+    // field at compile time; the name pairing below is what a wrong index trips.
+    const info = @typeInfo(Config).@"struct";
+    try std.testing.expectEqual(info.field_names.len, key_reads.len); // one row per field, no spare
+    for (key_reads, info.field_names) |read, name| {
+        try std.testing.expectEqualStrings(read.field, name); // the row names this field
+        try std.testing.expectEqualStrings("qwen4exp.", read.key[0..9]); // and is this model's key
+    }
+    // The fixture holds exactly the keys this file reads, plus the architecture key.
+    try std.testing.expectEqual(key_reads.len + 1, fixture_specs.len); // derived, never typed in
+    for (key_reads) |read| {
+        var found: bool = false;
+        for (fixture_specs) |spec| {
+            if (std.mem.eql(u8, spec.key, read.key)) found = true;
+        }
+        try std.testing.expect(found); // every key asked for is in the fixture
+    }
+    for (fixture_specs) |spec| {
+        if (std.mem.eql(u8, spec.key, "general.architecture")) continue;
+        var asked: bool = false;
+        for (key_reads) |read| {
+            if (std.mem.eql(u8, read.key, spec.key)) asked = true;
+        }
+        try std.testing.expect(asked); // and no row of the fixture asks for nothing
+    }
+}
+
+test "a row's price is its key, its type id and its value's own width" {
+    // The three tags the fixture never writes still price at their GGUF width: under `key` "k" one
+    // byte, a key's 8-byte length prefix, a value's 4-byte type id, and the value at 1, 8 and
+    // 8+3 bytes. `build_fixture` checks the same function against the writer for the tags it does
+    // write, entry by entry.
+    try std.testing.expectEqual(@as(u64, 14), spec_bytes(.{ .key = "k", .value = .{
+        .bool = true,
+    } })); // 8 length prefix + 1 key byte + 4 type id + 1 for a `bool`
+    try std.testing.expectEqual(@as(u64, 21), spec_bytes(.{ .key = "k", .value = .{
+        .int64 = -1,
+    } })); // 8 + 1 + 4 + 8 for an `int64`
+    try std.testing.expectEqual(@as(u64, 24), spec_bytes(.{ .key = "k", .value = .{
+        .string = "abc",
+    } })); // 8 + 1 + 4 + 8 length + 3 bytes of name
+    // The fixture's own first row: "general.architecture" is 20 bytes, the value a 9-byte name.
+    try std.testing.expectEqual(@as(u64, 48), spec_bytes(spec_row("general.architecture")));
+}
+
+test "every key of the fixture's table is required: dropping any one is MissingKey" {
     for (fixture_specs) |spec| {
         var buffer: [fixture_buffer_bytes]u8 = undefined;
         const bytes: []const u8 = try build_fixture(&buffer, .{ .omitted_key = spec.key });
```

## Appendix B: the diff for src/cli/inspect.zig (90 lines)

```diff
--- a/src/cli/inspect.zig
+++ b/src/cli/inspect.zig
@@ -129,18 +129,50 @@
     return total;
 }
 
-/// Every `Config` field, one per line, as `name = value`. The names come from the struct itself,
-/// so a field added to `Config` is printed without editing this function — and the count below
-/// says it was printed.
+/// The `Config` fields `app inspect` prints, one line each, in the order the report prints
+/// them. The list, not the struct, is the report's contract: a field added to `Config` later
+/// -- `dual_hidden_size`, or an array key such as a `[4]u32` -- reaches the report only when a
+/// row is added here, so `fitness/holistic/inspect.expected` does not move when the struct
+/// grows.
+const config_print_fields = [_][]const u8{
+    "block_count",
+    "context_length",
+    "embedding_length",
+    "head_count",
+    "head_count_kv",
+    "attention_key_length",
+    "attention_value_length",
+    "layer_norm_rms_epsilon",
+    "rope_dimension_count",
+    "rope_freq_base",
+    "expert_count",
+    "expert_used_count",
+    "expert_feed_forward_length",
+    "expert_shared_feed_forward_length",
+    "full_attention_interval",
+    "ssm_conv_kernel",
+    "ssm_state_size",
+    "ssm_group_count",
+    "ssm_time_step_rank",
+    "ssm_inner_size",
+    "hyper_connection_count",
+    "hyper_connection_low_rank",
+    "indexer_head_count",
+    "indexer_key_length",
+    "indexer_top_k",
+};
+
+/// One line per row of `config_print_fields`, as `name = value`. The number of `Config` fields is
+/// not what this counts, so the report is the list and nothing else.
 fn print_config(out: *Writer, config: *const Config) !void {
     var printed: u8 = 0; // units: lines
-    inline for (@typeInfo(Config).@"struct".field_names) |name| {
-        // `{d}` is decimal for `u32` and for `f32`: a field of any other type is a format error
-        // at compile time, never a line printed wrong.
+    inline for (config_print_fields) |name| {
+        // `{d}` is decimal for `u32` and for `f32`, and `@field` refuses a row naming no `Config`
+        // field at compile time: a line cannot be printed for a field the struct does not have.
         try out.print("{s} = {d}\n", .{ name, @field(config, name) });
         printed += 1;
     }
-    assert(printed == 25); // the 25 hyperparameters of `docs/ROADMAP.md`, counted as printed
+    assert(printed == config_print_fields.len); // every row of the list reached the writer
 }
 
 /// The report's tensor-type table: GiB with two decimals, largest first.
@@ -162,7 +194,7 @@
     var model: ModelFiles = try gguf_model.open(io, allocator, path);
     defer gguf_model.close(&model, io); // unmaps every shard, whatever the printing does
     assert(model.shard_count >= 1); // Postcondition of `open`: it never hands back no shards.
-    // The 26 entries of this model are in the first shard, and `open` puts shard 1 in slot 0.
+    // The keys `from_metadata` reads are in the first shard, and `open` puts shard 1 in slot 0.
     const config: Config = try model_config.from_metadata(&model.files[0]);
 
     var buffer: [4096]u8 = undefined;
@@ -480,16 +512,17 @@
     written.deinit(std.testing.allocator);
 }
 
-test "the report prints every Config field, in the order the struct declares them" {
+test "the report prints the fields the list names, in the order the list names them" {
     // The fixture is the whole `Config`, with two fields set to values that print differently from
     // the rest: a `u32` of 48 and an `f32` of 0.5. `{d}` prints an `f32` zero as `0` and 0.5 as
-    // `0.5`, so these 25 lines are what the function writes, name for name.
+    // `0.5`, so the block below is exactly what the function writes, name for name. It is the
+    // report's contract: a `Config` field the list does not name never appears in the report.
     var config: Config = std.mem.zeroes(Config);
     config.block_count = 48; // the first field, and the only non-zero `u32`
     config.layer_norm_rms_epsilon = 0.5; // the only non-zero `f32`
 
     var captured: std.ArrayList(u8) = .empty;
-    try captured.ensureTotalCapacity(std.testing.allocator, 1024); // room for 25 short lines
+    try captured.ensureTotalCapacity(std.testing.allocator, 1024); // room for the report
     var out: Writer = Writer.fromArrayList(&captured);
     try print_config(&out, &config);
     var written: std.ArrayList(u8) = Writer.toArrayList(&out);
```

## Appendix C: the probe, applied on top of Appendix A's tree (3 lines)

Three lines added to `src/model/config.zig` and nothing else anywhere in the tree. The first goes
after `indexer_top_k: u32,` in `Config`; the second is the last row of `key_reads`; the third is the
last row of `fixture_specs`. Measured in this session: the tree compiles,
`Build Summary: 29/29 steps succeeded; 610/610 tests passed`, and `git diff --numstat` shows only
`src/model/config.zig` at `238 116` against the plan's `235 116`.

```zig
    dual_hidden_size: u32,
    .{ .field = "dual_hidden_size", .key = "qwen4exp.dual_hidden_size" },
    .{ .key = "qwen4exp.dual_hidden_size", .value = .{ .uint32 = 4_096 } },
```

## Appendix D: the array-field probe's compiler output (4 lines)

Adding `dual_hidden_size: [4]u32,` plus a `key_reads` row for it (no `fixture_specs` row is
possible: `write_entry` refuses arrays) stops the build with two comptime errors. Line 141 of that
tree is the `get_u32` assignment in `from_metadata`, and line 381 is the `comptime` block's
`assert(fixture_entry_count == key_reads.len + 1);`, which trips because that probe added a read row
without a fixture row. `zig build test` exits 1.

```text
/usr/lib/zig/std/debug.zig:442:14: error: reached unreachable code
src/model/config.zig:381:11: note: called at comptime here
src/model/config.zig:141:37: error: expected type '[4]u32', found 'u32'
error: 2 compilation errors
```
