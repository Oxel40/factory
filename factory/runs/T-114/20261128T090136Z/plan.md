PLAN
## T-114: Comments in `src/model/`: fewer, and cite functions, not lines

## 1. Goal

Bring the six files of `src/model/` to the style `docs/TIGER_STYLE.md` states: every `path:N`
citation replaced by the reference file and function in one doc comment, comments that narrate the
code deleted, the rest shortened. Comment-only lines fall from 979 to at most 489 across the six
files, their 33 `path.ext:N` citations fall to 0, and no line of code changes.

## 2. Assumptions

- The reference checkout is `/home/erik/Documents/gits/Strata` at `c77572806`, and the files the
  citations name live under its `third_party/strata-llama/` (`src/models/qwen4exp.cpp`,
  `src/llama-hparams.h`, `src/llama-hparams.cpp`, `src/llama-model-loader.cpp`). A cited path
  matches a file whose path ends with it (`fitness/citations.sh`), so the swept comments keep the
  same path text without the line numbers.
- "Comment-only lines" is the task's grep, `grep -c '^[[:space:]]*//'`, per file and summed. The
  `comment_ratio` gate counts trailing comments too; both are reported.
- `src/model.zig` is listed and holds 5 comment lines and no citation; it is shortened in place
  rather than halved, because its five lines are the area-root's one header and the sum is what
  the acceptance measures.
- The whole file of each listed file is pasted in an appendix (six appendices, 4 496 base lines),
  so the orchestrator writes them and the implementer verifies rather than retypes.

## 3. Files

Six files, all already in the tree, all listed by the task. Each appendix holds the swept file as
a whole, compiled and `zig fmt`-checked in the scratch copy, so the orchestrator writes it and the
implementer only verifies. `comments` is `grep -c '^[[:space:]]*//'` of the fenced file; the six
comment totals sum to the after count the acceptance reads.

| path | what changes | base comments | after comments | appendix |
| --- | --- | --- | --- | --- |
| `src/model/config.zig` | PLE/hyperparameter reader: 25 citations become function names in the doc comments that already port them; per-line narration of `load_arch_hparams` deleted | 230 | 106 | Appendix A |
| `src/model/config_test.zig` | the reader's tests: one `src/gguf/fuzz.zig:N` citation becomes a name; fixture and guard narration deleted | 268 | 129 | Appendix B |
| `src/model/testing.zig` | the fixture: 2 citations become `load_arch_hparams`; per-entry narration of the byte map deleted | 172 | 81 | Appendix C |
| `src/model/weights.zig` | the binder: 2 citations become `load_arch_tensors` and `build_hc_mix`; shape-check narration deleted | 137 | 66 | Appendix D |
| `src/model/weights_test.zig` | the binder's tests: one `src/ops/ple_rows.zig:N` citation becomes `head_count_max`; fixture narration deleted | 167 | 82 | Appendix E |
| `src/model.zig` | the area root's `//!` header shortened | 5 | 3 | Appendix F |

No other file changes. `src/gguf/model_files.zig:1175` cites `src/gguf/testing.zig:34`, a file this
task does not touch, so it stays.

## 4. Design

No declaration, signature, constant, literal or assert changes: the acceptance is that
`sed -E 's#[[:space:]]*//.*##' <file> | grep .` is identical at the base and after for all six
files, so every edit is a comment line. Nothing is added to §4's "types and signatures" because the
sweep invents no function; the fitness of the result is measured by §7's greps.

**Citation map.** Every `path.ext:N[-M]` in the six files names a file under
`/home/erik/Documents/gits/Strata/third_party/strata-llama/`. `grep -n` of each cited line in that
checkout gives the function that holds it; the name is written once, in the doc comment of the
function that ports it, and every other citation of the same function is deleted with the sentence
that carried it. Each row below is pasted from `awk`/`grep -n` on that checkout in this session.

| cited line(s) | what is there | name to write |
| --- | --- | --- |
| `src/llama-hparams.h:164` | `std::array<int, 4> rope_sections;` | `rope_sections` in `llama-hparams.h` |
| `src/models/qwen4exp.cpp:31,69-70,71,73-77,78-83,79-81,85-91,92-93,95,97,100,104-106,108,115-124,118,119,127-134,128` | the whole hyperparameter and PLE read | `llama_model_qwen4exp::load_arch_hparams` |
| `src/models/qwen4exp.cpp:175` | `ple_rows = std::max(ple_rows, offset + size)` | `llama_model_qwen4exp::load_arch_tensors` |
| `src/models/qwen4exp.cpp:275` | `const int64_t hc_dim = hc * n_embd;` | `llama_model_qwen4exp::graph::build_hc_mix` |
| `src/llama-hparams.cpp:277-283` | `bool llama_hparams::is_ple(uint32_t il) const` | `llama_hparams::is_ple` |
| `src/llama-model-loader.cpp:375-381` | the array element-type and length checks | `llama_model_loader::get_arr` |
| `src/gguf/fuzz.zig:1512`, `src/ops/ple_rows.zig:27` | the project's own two | the declaration by name, `parse_array` and `head_count_max` |

Names are written in backticks only when the identifier stands alone (`` `load_arch_hparams` ``),
because `fitness/symbols.sh` checks every backticked name with an underscore against this project
and Strata's checkout; a name written with `::` is not checked, so each one above was grepped in
the checkout by hand.

**What a comment must earn its place with.** Kept comments are of exactly three kinds:

1. the file's `//!` header: what the file is for, and the port's source file and function once;
2. a doc comment on each public declaration: what it is for, its units, the bound it carries;
3. a `//` line where the code cannot say why: an order that is not the reference's order, a wider
   arithmetic type and the trap it avoids, a zero that means "absent", a guard the error type
   already names not at all.

Deleted: a comment that restates the line it sits on (`// the narrowing lost no bit` under
`assert(@as(u64, count) == widened)`), a second or third comment on one guard, a comment that walks
the reference line by line, `// Paired with the guard above` on an assert whose pairing the two
guards three lines up already show, and every `path:N` citation. A kept comment keeps the base's
sentence: shortening deletes whole clauses, never the hedge that makes the clause true (the
`of any case`, `while the operands are finite`, `can be assembled by hand` kind of qualifier),
because the hedge is the claim.

**No comment states a number this session did not measure.** Every number that survives names its
owner: a constant in the fence (`ple_ngram_size_max`, `rope_section_count`, `head_count_max`), a
fixture value written in the same fence, or a `docs/ROADMAP.md` / `docs/GGUF.md` section. A comment
never cites a line of a file the sweep rewrites.

**Invariants the sweep must not break** (each is §7's check): code identical with comments stripped;
no `pub fn ` or `pub const ` in any comment (`history_refs`); no `T-NNN` in a comment; no comment
line over 100 columns; the two `test {` blocks of `src/model.zig`'s imports unchanged; assert count
unchanged (684 in the tree, 406 functions).

## 5. Template

`src/ops/ple_rows.zig` (whole file, swept by T-113 and approved): its `//!` header is the model for
kind 1 — one paragraph, then `Ported from src/models/qwen4exp.cpp,
`llm_graph_input_ple::set_input`, which works the row indices out on the host "because ggml has no
int64 and no xor"`. Its `Parameters` struct fields and `token_rows` head are the model for kinds 2
and 3: one line per field naming the metadata key, and one why-comment for the guard order. The
implementer copies its density, about one comment line per six code lines.

## 6. Steps

1. `git rev-parse --short HEAD` at the task base is `03291d5`; every "before" command below names
   it, because after the orchestrator applies the appendices `HEAD` is the changed tree.
2. The orchestrator writes Appendices A-F. `git status --short` then lists exactly the six files.
3. Per file, check no code changed:
   `diff <(git show 03291d5:src/model/config.zig | sed -E 's#[[:space:]]*//.*##' | grep .) \`
   `<(<src/model/config.zig sed -E 's#[[:space:]]*//.*##' | grep .)` prints nothing. Same for the
   other five. Any output is a code change: revert that file, do not fix the comment.
4. Per file: `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' <file>` prints `0`.
5. Per file: `grep -c '^[[:space:]]*//' <file>` is at most the §3 after count; the six sum to at
   most 489 (the base sums to 979).
6. Per file: `awk 'length > 100 {print FILENAME":"FNR}' <file>` prints nothing, and
   `zig fmt --check src/model/ src/model.zig` is silent.
7. `timeout 700 zig build test` with `ZIG_LOCAL_CACHE_DIR="$TMPDIR/zc-debug"` exits 0.
8. `fitness/citations.sh . /home/erik/Documents/gits/Strata` prints no line for these six files and
   its stderr counts `bad 0`; `fitness/symbols.sh` likewise keeps `bad 2` (the two bad names are
   outside these files).
9. One mutation pass, as the prompt shows it, over the six files against `03291d5`:
   `FITNESS_MUTATION_BASE=03291d5 timeout 880 fitness/run.sh . "$TMPDIR/round"`. A comment-only
   diff plants few or no mutants; if `mutants_planted` is 0, say so in the report, and never edit
   code to make the denominator move.
10. Report: the per-file before/after comment counts from step 5, the citation greps from step 4,
    the six comment-strip diffs from step 3, and any Deviation.

## 7. Tests

No Zig test is added, changed or deleted: the diff is comments, so `tests` stays 538,
`fuzz_tests` stays 6, and every existing test still runs and passes (step 6 of §6). The checks the
implementer runs are the acceptance, one per claim, all commands pasted in §6:

1. **no code changed** (step 3, six times): the comment-strip of each file equals its `03291d5`
   text. It catches the sweep's one real risk, an edit that reaches a line of code, and it catches
   it for every file, not only the ones the implementer looked at.
2. **no line citations** (step 4, six times): `0` for each file, against 25/1/2/2/1/0 at the base.
   Negative space: the two citations pointing at this project's own files
   (`src/gguf/fuzz.zig:1512`, `src/ops/ple_rows.zig:27`) are inside the pattern, so they must go.
3. **comment volume falls by half** (step 5): the six after counts sum to at most 489 of the base's
   979. Per-file caps are the §3 table's, taken from `grep -c '^[[:space:]]*//'` of each fence.
4. **formatting and length** (step 6): nothing over 100 columns, `zig fmt` clean.
5. **the tree still builds and every test passes** (step 7): exit code 0, and the run prints
   `N/N steps succeeded`.
6. **citations and symbols** (step 8): `citations_bad` 0, `symbols_bad` 2, so every name the swept
   comments write exists.
7. **gates** (step 9's run): `history_refs` 0, `vacuous_asserts` 0, `assert_density` at the base's
   value, `comment_ratio` and `line_citations` down, every other row unchanged.

## 8. Fitness risks

| id (op, gate) | base measurement | risk and how the plan avoids it |
| --- | --- | --- |
| `comment-ratio` (`<= 0.36`, gate) | 0.354 | the whole point: it falls. |
| `line-citations-never-grow` (`no_increase`, gate) | 155 | falls by the 33 citations of these files; no new `path:N` text is written. |
| `no-history-comments` (`<= 0`, gate) | 0 | a rewritten comment must not quote a declaration (`pub fn `, `pub const `), say "this task", or name a `T-NNN`. |
| `symbols-never-grow` (`no_increase`, gate) | 2 | every name written in backticks is grepped in the checkout first; §4's map is that grep. |
| `citations-never-grow` (`<= 0`, gate) | 0 | removing citations cannot add one; the six files hold none after. |
| `tests-never-shrink`, `fuzz-tests-never-shrink` (gate) | 538, 6 | no test body is touched. |
| `assertion-density` (`>= 2`, gate) | 2.0924 | asserts are code: unchanged. |
| `function-length` (`<= 70`, gate) | 66 | deleting comment lines inside a body can only shorten a function. |
| `line-length` (`<= 100`, gate) | 100 | kept and rewritten comments are wrapped to 100 columns in the fence; §6 step 6 re-checks. |
| `format` (gate) | ok | the fences are `zig fmt` output. |
| `build`, `tests` (gates) | ok | step 7. |
| `mutation-runs`, `no-surviving-mutants` (gates) | vacuous for a comment diff | a comments-only diff plants little or nothing; the run must still finish. Never edit code to plant. Appending to `tests/equivalent_mutants.jsonl` is allowed. |
| `size` (`track`) | 28351 | falls by the deleted comment lines. |

```fitness-prediction
{"comment_ratio": 0.343, "line_citations": 122, "citations_bad": 0, "symbols_bad": 2, "history_refs": 0, "loc": 27883, "assert_density": 2.0924, "tests": 538, "fn_lines_max": 62, "line_length_max": 100, "usize_count": 0, "vacuous_asserts": 0}
```

## 9. Out of scope

- No change to any line of code in the six files: no renamed declaration, no added or deleted
  `assert`, no reindented statement, no `zig fmt` reflow of code, no moved declaration. If a
  comment-strip diff is non-empty, that file is wrong.
- No file outside the six. In particular `src/gguf/model_files.zig:1175` (cites
  `src/gguf/testing.zig:34`) is left alone: `src/gguf/testing.zig` is not in this list, so that
  citation stays valid and is the next sweep's to fix.
- No other area's comments: `src/ops/`, `src/gguf/`, `src/quant/`, `src/cli/`, `src/main.zig`,
  `tests/`, `bench/`, `fitness/`, `docs/`, `BACKLOG.md`, `factory/` are not for this task.
- No new tests and no deleted tests; the test files change in their comments only.
- No whole-tree mutation pass beyond the one §6 step 9 names.
- No new comment that states a number, a count, an order or a reach claim the fence does not show;
  when in doubt, delete the comment.

## Appendix A: `src/model/config.zig` (whole file, 525 lines)

```zig
//! The model's hyperparameters: the `qwen4exp.*` keys named in `docs/ROADMAP.md`, read out of a
//! parsed `gguf.File` into one `Config`, and the questions every later layer asks of them -- which
//! mixer layer *n* runs, and the scalars of the PLE block that turns a token window into the hashed
//! n-gram embedding PLE injects. The reads are strict about types and the relations between the
//! counts are operating errors, never assertions: a wrong number here is a wrong shape everywhere.
//! Ported from src/models/qwen4exp.cpp, `llama_model_qwen4exp::load_arch_hparams`, and its array
//! reads from src/llama-model-loader.cpp, `llama_model_loader::get_arr`.

const std = @import("std");
const assert = std.debug.assert;

const gguf = @import("../gguf/file.zig");
const gguf_metadata = @import("../gguf/metadata.zig");
const ple_rows = @import("../ops/ple_rows.zig"); // the op that consumes two of the PLE counts

const Value = gguf_metadata.Value;

/// Every way `from_metadata` can fail. Input problems are errors, never assertions: a GGUF file is
/// attacker-controlled data, and a `Config` is a plain struct a caller can assemble by hand.
pub const Error = error{
    MissingKey, // the key is not in the file
    UnsupportedArchitecture, // general.architecture holds another name, or not a name
    InvalidValueType, // the key is there but holds the wrong kind of value
    OutOfRange, // a number, but not one this field can hold
    HeadCountNotMultiple, // head_count not tiled by head_count_kv (including head_count_kv == 0)
    TooManyExperts, // expert_used_count > expert_count
    BlockCountNotMultiple, // block_count not tiled by full_attention_interval (including 0)
    RecurrentLayersUnsupported, // the file lists its recurrent layers one by one
    FullAttentionIntervalZero, // an interval that tiles no layer at all
    PleConvKernelZero, // a PLE conv with no window reads no tap
    PleEmbeddingLengthZero, // a PLE embedding with no width holds nothing
    PleNgramSizeInvalid, // an n-gram length the PLE op does not implement
    PleHeadCountInvalid, // a PLE head count outside what its op addresses
    PleHeadCountMismatch, // head_count is not (ngram_size - 1) * heads_per_ngram
    InvalidArrayElementType, // the array under an array key holds elements of another type
    InvalidArrayLength, // the array's element count is not the count this key must hold
    PleLayerOutOfRange, // a PLE layer index negative, or at or past `block_count`
    PleHeadRangeInvalid, // a head's offset and size do not fit the row index the gather addresses
};

/// The only architecture this runtime runs (`docs/ROADMAP.md`). Every key below is this name plus a
/// dot, which is why it is a constant rather than a literal inside `check_architecture`.
pub const architecture_name: []const u8 = "qwen4exp";

const key_general_architecture: []const u8 = "general.architecture";

/// The key whose presence is the question "does this model have PLE layers at all"; `read_ple`
/// reads the one layer index it holds.
pub const key_ple_layers: []const u8 = "qwen4exp.ple.layers";

/// The three PLE arrays: the rolling-hash multipliers, and the per-head offset and size of each
/// head's hashed-embedding table.
pub const key_ple_layer_multipliers: []const u8 = "qwen4exp.ple.layer_multipliers";
pub const key_ple_head_offsets: []const u8 = "qwen4exp.ple.head_offsets";
pub const key_ple_head_vocab_sizes: []const u8 = "qwen4exp.ple.head_vocab_sizes";

/// The key that would name the recurrent layers one by one. The interval is the rule here, and the
/// reference lets this list win wherever both keys are present.
const key_attention_recurrent_layers: []const u8 = "qwen4exp.attention.recurrent_layers";

/// The two limits of the PLE op, named by the file that owns them.
pub const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;
pub const ple_head_count_max: u32 = ple_rows.head_count_max;

/// How many sections `qwen4exp.rope.dimension_sections` holds: the reference reads it into
/// `rope_sections` in `llama-hparams.h`, a `std::array<int, 4>`, and requires that length. Units:
/// sections.
pub const rope_section_count: u32 = 4;

/// How many layer indices `qwen4exp.ple.layers` may hold. The reference loops the array but refuses
/// a second PLE layer, so this runtime reads one. Units: layers.
pub const ple_layer_count: u32 = 1;

/// The largest row index the PLE gather can address: the reference narrows the file's `uint64`
/// offset and size to a `uint32` row index, so a pair has to stay inside a signed 32-bit range.
pub const ple_head_range_max: u64 = std.math.maxInt(i32);

/// The element type an array key must declare for a field of Zig type `T`: `int32` for the
/// index arrays, `uint64` for the value arrays.
fn array_element_type(comptime T: type) gguf_metadata.ValueType {
    return switch (T) {
        i32 => .int32,
        u64 => .uint64,
        else => @compileError("config reads int32 and uint64 arrays, not " ++ @typeName(T)),
    };
}

/// One PLE metadata key and the `Ple` field it fills, in read order. The order is what makes the
/// fallback work: the optional row's comment says why it is optional, and the fallback
/// substitutes the EOS id this very table reads one row above it.
const Ple_key_read = struct {
    field: []const u8,
    key: []const u8,
    optional: bool = false,
};

pub const ple_key_reads = [_]Ple_key_read{
    .{ .field = "ngram_size", .key = "qwen4exp.ple.ngram_size" },
    .{ .field = "heads_per_ngram", .key = "qwen4exp.ple.heads_per_ngram" },
    .{ .field = "conv_kernel", .key = "qwen4exp.ple.conv_kernel" },
    .{ .field = "eos_token_id", .key = "qwen4exp.ple.eos_token_id" },
    .{ .field = "image_token_id", .key = "qwen4exp.ple.image_token_id", .optional = true },
    .{
        .field = "embedding_length_per_layer_input",
        .key = "qwen4exp.embedding_length_per_layer_input", // the width of a PLE embedding
    },
};

/// One metadata key and the `Config` field it fills. The pair is written as a row rather than
/// inferred: `indexer_head_count` is `qwen4exp.attention.indexer.head_count`, and
/// `hyper_connection.count` is `hyper_connection_count`, so no rule turns one name into the other.
const Key_read = struct { field: []const u8, key: []const u8 };

pub const key_reads = [_]Key_read{
    .{ .field = "block_count", .key = "qwen4exp.block_count" },
    .{ .field = "context_length", .key = "qwen4exp.context_length" },
    .{ .field = "embedding_length", .key = "qwen4exp.embedding_length" },
    .{ .field = "head_count", .key = "qwen4exp.attention.head_count" },
    .{ .field = "head_count_kv", .key = "qwen4exp.attention.head_count_kv" },
    .{ .field = "attention_key_length", .key = "qwen4exp.attention.key_length" },
    .{ .field = "attention_value_length", .key = "qwen4exp.attention.value_length" },
    .{ .field = "layer_norm_rms_epsilon", .key = "qwen4exp.attention.layer_norm_rms_epsilon" },
    .{ .field = "rope_dimension_count", .key = "qwen4exp.rope.dimension_count" },
    .{ .field = "rope_dimension_sections", .key = "qwen4exp.rope.dimension_sections" },
    .{ .field = "rope_freq_base", .key = "qwen4exp.rope.freq_base" },
    .{ .field = "expert_count", .key = "qwen4exp.expert_count" },
    .{ .field = "expert_used_count", .key = "qwen4exp.expert_used_count" },
    .{ .field = "expert_feed_forward_length", .key = "qwen4exp.expert_feed_forward_length" },
    .{
        .field = "expert_shared_feed_forward_length",
        .key = "qwen4exp.expert_shared_feed_forward_length",
    },
    .{ .field = "full_attention_interval", .key = "qwen4exp.full_attention_interval" },
    .{ .field = "ssm_conv_kernel", .key = "qwen4exp.ssm.conv_kernel" },
    .{ .field = "ssm_state_size", .key = "qwen4exp.ssm.state_size" },
    .{ .field = "ssm_group_count", .key = "qwen4exp.ssm.group_count" },
    .{ .field = "ssm_time_step_rank", .key = "qwen4exp.ssm.time_step_rank" },
    .{ .field = "ssm_inner_size", .key = "qwen4exp.ssm.inner_size" },
    .{ .field = "hyper_connection_count", .key = "qwen4exp.hyper_connection.count" },
    .{ .field = "hyper_connection_low_rank", .key = "qwen4exp.hyper_connection.low_rank" },
    .{ .field = "indexer_head_count", .key = "qwen4exp.attention.indexer.head_count" },
    .{ .field = "indexer_key_length", .key = "qwen4exp.attention.indexer.key_length" },
    .{ .field = "indexer_top_k", .key = "qwen4exp.attention.indexer.top_k" },
    .{ .field = "ple", .key = key_ple_layers },
};

/// The PLE block: the n-gram hash that turns a token window into the hashed embedding PLE injects.
/// The reference injects it at the layers the `qwen4exp.ple.layers` array names, and refuses a list
/// of more than one; a file with no such key has no PLE at all, and this group is all zeroes.
/// `head_count` is zero exactly then, because `check_ple_counts` refuses a declared block with no
/// heads. Every count is bounded by what `src/ops/ple_rows.zig` addresses.
pub const Ple = struct {
    ngram_size: u32 = 0,
    heads_per_ngram: u32 = 0,
    conv_kernel: u32 = 0,
    eos_token_id: u32 = 0,
    image_token_id: u32 = 0,
    embedding_length_per_layer_input: u32 = 0,
    /// Derived, never read: `(ngram_size - 1) * heads_per_ngram`. Zero says no PLE block.
    /// `read_ple` always stores that product; `validate` refuses a hand-built group whose
    /// count differs from it.
    head_count: u32 = 0,
    /// The one layer index the `qwen4exp.ple.layers` array holds, 0 when the file declares no PLE
    /// block. `read_ple` refuses a second entry and an index outside `0 .. n_layer_all - 1`.
    layers: u32 = 0,
    /// One entry per n-gram position: the multiplier of the rolling hash. Slots past `ngram_size`
    layer_multipliers: [ple_ngram_size_max]u64 = @splat(0),
    /// Per head: the first row of that head's hashed-embedding table, and how many rows it holds,
    /// both `uint64` in the file. `check_ple_head_ranges` refuses a pair that does not fit the
    /// `int32` row index the gather computes, so a later op can narrow them without re-checking.
    /// Slots past `head_count` are zero.
    head_offsets: [ple_head_count_max]u64 = @splat(0),
    head_vocab_sizes: [ple_head_count_max]u64 = @splat(0),
};

comptime {
    // The two per-head fields are sized to the same bound, because the walk in
    // `check_ple_head_ranges` reads them at one and the same index.
    const no_ple: Ple = std.mem.zeroes(Ple);
    assert(no_ple.head_offsets.len == no_ple.head_vocab_sizes.len);
    assert(no_ple.head_offsets.len == ple_head_count_max); // the cap `validate` bounds by
}

/// Which kind of mixer one layer runs -- the two kinds the reference sets per layer in its
/// `is_recr_impl` bitset.
pub const Layer_kind = enum { delta_net, attention };

/// The hyperparameters of `architecture_name`, one field per row of `key_reads`, in field order.
/// No defaults: a `Config` of a real model only ever comes out of `from_metadata`, which requires
/// every key the table holds and runs `validate` over the relations and ranges below. A `Config`
/// assembled by hand is the same plain struct, so its holder owes that same `validate` call
/// to every consumer that indexes an array by one of these counts.
pub const Config = struct {
    block_count: u32,
    context_length: u32,
    embedding_length: u32,
    head_count: u32,
    head_count_kv: u32,
    attention_key_length: u32,
    attention_value_length: u32,
    layer_norm_rms_epsilon: f32,
    rope_dimension_count: u32,
    /// RoPE: the four dimension sections, the real shard's `int32` array `[11, 11, 10, 0]`. Their
    /// sum, 32, is half the `rope_dimension_count` of 64 this file reads; the runtime that applies
    rope_dimension_sections: [rope_section_count]i32,
    rope_freq_base: f32,
    expert_count: u32,
    expert_used_count: u32,
    expert_feed_forward_length: u32,
    expert_shared_feed_forward_length: u32,
    full_attention_interval: u32,
    ssm_conv_kernel: u32,
    ssm_state_size: u32,
    ssm_group_count: u32,
    ssm_time_step_rank: u32,
    ssm_inner_size: u32,
    hyper_connection_count: u32,
    hyper_connection_low_rank: u32,
    indexer_head_count: u32,
    indexer_key_length: u32,
    indexer_top_k: u32,
    /// The PLE block, read as one group; the `ple` row of `key_reads` carries its gate key.
    ple: Ple,
};

/// The `Config` this file declares: architecture checked first, then one read per `Config` field in
/// field order, then the relations between them. Every guard lives in the helper it belongs to, so
/// the order of the guards is the order of the calls here: a wrong architecture answers before a
/// missing key is noticed. Allocates nothing; `file.bytes` outlives the result.
pub fn from_metadata(file: *const gguf.File) Error!Config {
    try check_architecture(file);
    try check_recurrent_layers(file); // the interval is the only layer rule this runtime reads
    var config: Config = undefined;
    const Rope_sections = [rope_section_count]i32; // the one array field of `Config` itself
    const info = @typeInfo(Config).@"struct";
    // Row `i` of the table belongs to field `i`, so a struct field with no row is an out-of-bounds
    inline for (info.field_names, info.field_types, 0..) |name, field_type, index| {
        const read: Key_read = key_reads[index];
        // The field's own type picks the reader, and a field of another type is refused at the
        // assignment below, where the value the reader hands back no longer fits the field.
        if (field_type == Ple) {
            comptime {
                // `read_ple` bounds the PLE layer index by `block_count`, and this walk is the read
                assert(std.meta.fieldIndex(Config, "block_count").? < index);
            }
            @field(&config, name) = try read_ple(file, read.key, config.block_count);
        } else if (field_type == Rope_sections) {
            var sections: Rope_sections = undefined;
            try get_int_array(file, read.key, i32, &sections, rope_section_count);
            @field(&config, name) = sections;
        } else if (field_type == f32) {
            @field(&config, name) = try get_f32(file, read.key);
        } else {
            @field(&config, name) = try get_u32(file, read.key);
        }
    }
    try validate(&config); // the one place a `Config`'s counts are bounded
    assert(info.field_names.len == key_reads.len);
    assert(file.entries.len >= key_reads.len + 1);
    return config;
}

/// `general.architecture` must name `architecture_name`, and must be a string to be a name. A wrong
/// or non-string architecture is `UnsupportedArchitecture` rather than `MissingKey`: the key *is*
/// there, the file is just not for this runtime.
fn check_architecture(file: *const gguf.File) Error!void {
    const value: Value = gguf.find_metadata(file, key_general_architecture) orelse
        return error.MissingKey;
    const name: []const u8 = switch (value) {
        .string => |v| v,
        else => return error.UnsupportedArchitecture, // a number under this key is not a name
    };
    if (!std.mem.eql(u8, name, architecture_name)) return error.UnsupportedArchitecture;
    assert(name.len == architecture_name.len); // Paired: only an exact match gets this far.
    assert(std.mem.eql(u8, architecture_name, "qwen4exp")); // The constant's value, as a literal.
}

/// A file that names its recurrent layers one by one is a file this runtime cannot honour: the
/// interval is the rule here, and the reference lets the list override the interval wherever both
/// are present.
fn check_recurrent_layers(file: *const gguf.File) Error!void {
    if (gguf.find_metadata(file, key_attention_recurrent_layers) != null) {
        return error.RecurrentLayersUnsupported;
    }
    // The two presence checks of this file must look for two different keys, and both of them must
    assert(!std.mem.eql(u8, key_attention_recurrent_layers, key_ple_layers));
    assert(std.mem.startsWith(u8, key_attention_recurrent_layers, architecture_name ++ "."));
}

/// The PLE block, read only when the file declares PLE layers at all: `gate_key` is the key of the
/// `ple` row of `key_reads`, and its own value is never read. Every zero default of the reference's
/// read is a rejection here.
fn read_ple(file: *const gguf.File, gate_key: []const u8, block_count: u32) Error!Ple {
    var ple: Ple = std.mem.zeroes(Ple);
    if (gguf.find_metadata(file, gate_key) == null) return ple; // a model with no PLE layers
    inline for (ple_key_reads) |read| {
        if (read.optional) {
            // An absent key means a file written before the key existed; the EOS id read
            const image: ?Value = gguf.find_metadata(file, read.key);
            if (image == null) {
                @field(&ple, read.field) = ple.eos_token_id; // the row above, as the reference does
            } else {
                @field(&ple, read.field) = try get_u32(file, read.key);
            }
        } else {
            @field(&ple, read.field) = try get_u32(file, read.key);
        }
    }
    try check_ple_lengths(&ple);
    ple.head_count = try check_ple_counts(ple.ngram_size, ple.heads_per_ngram);
    assert(ple.ngram_size >= 2 and ple.ngram_size <= ple_ngram_size_max);
    assert(ple.head_count <= ple_head_count_max); // Paired with the check that derived it.

    // The gate key is read again here, as the array it is: the check above only asked whether
    // it exists. The two per-head ranges are not checked here: `validate` takes the `Config`.
    var layers: [ple_layer_count]i32 = undefined; // the element type the real file carries
    try get_int_array(file, gate_key, i32, &layers, ple_layer_count);
    if (layers[0] < 0 or @as(i64, layers[0]) >= @as(i64, block_count)) {
        return error.PleLayerOutOfRange;
    }
    ple.layers = @intCast(layers[0]); // both halves of the guard above ran first
    assert(ple.layers < block_count); // Postcondition: the bound, in the field's own width.

    const mult = &ple.layer_multipliers;
    try get_int_array(file, key_ple_layer_multipliers, u64, mult, ple.ngram_size);
    try get_int_array(file, key_ple_head_offsets, u64, &ple.head_offsets, ple.head_count);
    try get_int_array(file, key_ple_head_vocab_sizes, u64, &ple.head_vocab_sizes, ple.head_count);
    return ple;
}

/// The bound the PLE gather needs per head: a head with no rows, an offset past the row index, a
/// size past it, or a pair whose sum passes it, names a table this runtime cannot address.
/// Each half is bounded before the sum is taken because `+` on a `u64` traps on overflow: a
/// past the bound answers this error rather than a panic. The bound is `ple_head_range_max` rather
/// than `maxInt(u32)`: the row index is signed.
fn check_ple_head_ranges(ple: *const Ple) Error!void {
    // Precondition: the count the walk runs to is bounded by the number the fields' own length is
    assert(ple.head_count <= ple.head_offsets.len);
    for (0..ple.head_count) |index| {
        const offset: u64 = ple.head_offsets[index];
        const size: u64 = ple.head_vocab_sizes[index];
        if (size == 0 or offset > ple_head_range_max or size > ple_head_range_max or
            offset + size > ple_head_range_max)
        {
            return error.PleHeadRangeInvalid; // Before any op addresses a row it cannot reach.
        }
    }
}

/// The `count` elements of type `T` under `key`, in file order, into the caller's slots. Guards in
/// order: the key must exist, then it must hold an array, then the array's element type, then the
/// element count must be exactly `count`. Nothing is decoded before all four hold. A scalar
/// under an array key is `InvalidValueType`, the answer the scalar readers give an array.
/// `count` on are zeroed, so a caller that walks the whole field stops where the file stops.
pub fn get_int_array(
    file: *const gguf.File,
    key: []const u8,
    comptime T: type,
    out: []T,
    count: u64,
) Error!void {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    if (value != .array) return error.InvalidValueType; // a scalar or a string under an array key
    const array: gguf_metadata.Array = value.array;
    if (array.element_type != array_element_type(T)) return error.InvalidArrayElementType;
    if (array.count != count) return error.InvalidArrayLength; // neither more nor fewer elements
    // Precondition: the field holds every element the count may carry. The bound comes from
    assert(count <= out.len);
    // Precondition, from `parse_array`: a fixed-width array's payload is element width times its
    assert(array.bytes.len == @as(u64, count) * @as(u64, @sizeOf(T)));
    for (out[0..count], 0..) |*slot, index| {
        const at: u64 = index * @as(u64, @sizeOf(T));
        slot.* = std.mem.readInt(T, array.bytes[at..][0..@sizeOf(T)], .little);
    }
    @memset(out[count..], 0); // the slots the file does not fill, so a whole-field walk stops
}

/// Does PLE inject at `layer`? Exactly the layer the `qwen4exp.ple.layers` array names, and no
/// other. The reference aborts the process for an index at or past `n_layer_all`; here such
/// an index answers false, and a file whose layer index is out of range never gets here:
/// `read_ple` refuses it with `PleLayerOutOfRange`. A `Config` can be assembled by hand as well as
/// by `from_metadata`, so nothing here asserts -- the shape of `is_full_attention`.
pub fn injects_ple(config: *const Config, layer: u32) bool {
    if (config.ple.head_count == 0) return false; // no PLE block: the marker `Ple`'s doc names
    return layer == config.ple.layers;
}

/// The two PLE lengths that cannot be zero: the conv window and the width of the embedding the
/// block makes, each a rejection naming its own key. A key the file leaves out is `MissingKey`
fn check_ple_lengths(ple: *const Ple) Error!void {
    if (ple.conv_kernel == 0) return error.PleConvKernelZero;
    if (ple.embedding_length_per_layer_input == 0) return error.PleEmbeddingLengthZero;
    assert(ple.conv_kernel > 0); // Paired with the guard above.
    assert(ple.embedding_length_per_layer_input > 0);
}

/// The PLE head count the two counts derive, `(ngram_size - 1) * heads_per_ngram`, and the two
/// bounds it has to land inside. The n-gram size is checked **before** the product: the reference
/// derives first and bounds after, so there an n-gram of 0 wraps the subtraction into a huge count,
/// where here the same subtraction would stop the process.
fn check_ple_counts(ngram_size: u32, heads_per_ngram: u32) Error!u32 {
    if (ngram_size < 2 or ngram_size > ple_ngram_size_max) return error.PleNgramSizeInvalid;
    const heads: u64 = @as(u64, ngram_size - 1) * @as(u64, heads_per_ngram);
    if (heads == 0 or heads > ple_head_count_max) return error.PleHeadCountInvalid;
    const head_count: u32 = @intCast(heads);
    assert(@as(u64, head_count) == heads); // Postcondition: the narrowing to `u32` lost nothing.
    assert(heads % @as(u64, ngram_size - 1) == 0); // Invariant: the heads split into whole n-grams.
    return head_count;
}

/// The `u32` under `key`, from any of the eight GGUF integer types. Guards in order: the key must
/// exist, then its type must be an integer, then the value must fit a `u32` -- the bound is on the
/// widened value, **before** any narrowing, so truncation can never smuggle a too-large number past
fn get_u32(file: *const gguf.File, key: []const u8) Error!u32 {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    const widened: u64 = switch (value) {
        .uint8 => |v| v,
        .uint16 => |v| v,
        .uint32 => |v| v,
        .uint64 => |v| v,
        .int8 => |v| try widen_signed(i8, v),
        .int16 => |v| try widen_signed(i16, v),
        .int32 => |v| try widen_signed(i32, v),
        .int64 => |v| try widen_signed(i64, v),
        else => return error.InvalidValueType, // bool, string, array, float32, float64: no count
    };
    if (widened > std.math.maxInt(u32)) return error.OutOfRange; // Before any narrowing.
    const count: u32 = @truncate(widened);
    assert(@as(u64, count) == widened); // The narrowing lost no bit.
    assert(widened <= 4_294_967_295); // The bound as a literal, not as the guard above.
    return count;
}

/// A signed GGUF integer as a `u64`. Zig 0.17's `@truncate` refuses a signed operand and `@intCast`
/// of a negative is undefined rather than an error, so the sign is checked as an operating error.
fn widen_signed(comptime T: type, value: T) Error!u64 {
    comptime {
        assert(@typeInfo(T) == .int); // Only the four signed GGUF types reach this.
        assert(@typeInfo(T).int.signedness == .signed); // Paired: unsigned never widens here.
    }
    if (value < 0) return error.OutOfRange; // Before the cast: a negative one is UB.
    const widened: u64 = @intCast(value);
    assert(widened <= std.math.maxInt(i64)); // Postcondition: non-negative, sign-extended.
    return widened;
}

/// The `float32` under `key`, strictly: an integer or a `float64` under a float key is refused
/// rather than converted. Both hyperparameters of this kind are positive and finite in the
fn get_f32(file: *const gguf.File, key: []const u8) Error!f32 {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    const number: f32 = switch (value) {
        .float32 => |v| v,
        else => return error.InvalidValueType, // only float32 is a hyperparameter here
    };
    if (!(number > 0.0) or !std.math.isFinite(number)) return error.OutOfRange;
    assert(number > 0.0); // Postcondition, paired with the guard above.
    assert(std.math.isFinite(number)); // Paired: the other half of the same guard.
    return number;
}

/// Every relation and range a `Config` must satisfy, in the one place they are checked. All
/// operating errors, never assertions: a `Config` from a corrupt file is bad input, and a caller
/// that assembles one by hand can put any number in it, so a consumer that indexes an array by a
/// config count, or multiplies counts into a dimension, relies on this having run. Guards in order:
/// the three `u32` relations first, because a `Config` that declares no PLE block returns at its
/// zero head count and still has to satisfy them.
pub fn validate(config: *const Config) Error!void {
    if (!divides(config.head_count, config.head_count_kv)) return error.HeadCountNotMultiple;
    if (config.expert_used_count > config.expert_count) return error.TooManyExperts;
    if (!divides(config.block_count, config.full_attention_interval)) {
        return error.BlockCountNotMultiple;
    }
    const ple: *const Ple = &config.ple;
    if (ple.head_count == 0) return; // no PLE block: the marker every consumer reads
    try check_ple_lengths(ple);
    if (ple.ngram_size < 2 or ple.ngram_size > ple_ngram_size_max) {
        return error.PleNgramSizeInvalid;
    }
    if (ple.head_count > ple.head_offsets.len) return error.PleHeadCountInvalid;
    // The count is the one the two factors the file declares derive, so this guard is a hand-built
    // `Config`'s. The product is taken in `u64` because `*` on a `u32` traps, and the subtraction
    const derived: u64 = @as(u64, ple.ngram_size - 1) * @as(u64, ple.heads_per_ngram);
    if (derived != @as(u64, ple.head_count)) return error.PleHeadCountMismatch;
    if (ple.layers >= config.block_count) return error.PleLayerOutOfRange; // a layer of this model
    try check_ple_head_ranges(ple);
    assert(ple.head_count <= ple.head_offsets.len);
    assert(ple.layers < config.block_count); // Paired with the guard, in the field's own width.
    assert(ple.ngram_size <= ple.layer_multipliers.len); // the other array these counts price
    assert(ple.head_count == derived); // Paired with the guard that compared the product.
}

/// Does `group` tile `count` exactly? The zero guard comes first **because it divides next**: a
/// `head_count_kv` or `full_attention_interval` of zero is corrupt input, and dividing by it would
/// stop the process instead of reporting it. Multiplication replaces `%` so the remainder question
fn divides(count: u32, group: u32) bool {
    if (group == 0) return false; // Before the division below.
    const groups: u32 = count / group;
    assert(groups <= count); // Groups of at least one never outnumber the total.
    assert(groups * group <= count); // The groups fit inside the count, so no overflow either.
    return groups * group == count; // Exact tiling, nothing left over.
}

/// Which kind of mixer `layer` runs: the same answer `is_full_attention` gives, as a value rather
/// than a `bool`. `layer` is a zero-based index, not a one-based count -- the `+ 1` inside
/// `is_full_attention` is what turns it into one. An interval of 0 is refused here rather than
/// answered `.delta_net`, because `validate` rules it out of every `Config` this file hands back.
pub fn layer_kind(config: *const Config, layer: u32) Error!Layer_kind {
    if (config.full_attention_interval == 0) return error.FullAttentionIntervalZero;
    assert(config.full_attention_interval != 0); // Paired with the guard: 0 is never answered.
    return if (is_full_attention(config, layer)) .attention else .delta_net;
}

/// Is `layer` one of the full-attention layers? Every `full_attention_interval`-th layer, going
/// from one: layer 3 with interval 4, so the real model's 48 blocks hold 12 of them
/// (`docs/ROADMAP.md`). The sum is one bit wider than `layer`, because `layer` may be `maxInt(u32)`
/// and a `u32` `+ 1` there would panic; the interval is zero-checked because a `Config` can be
pub fn is_full_attention(config: *const Config, layer: u32) bool {
    const interval: u64 = config.full_attention_interval;
    if (interval == 0) return false; // No interval divides; refuse rather than trap.
    const ordinal: u64 = @as(u64, layer) + 1; // 1-based: layer 0 is the first layer.
    assert(ordinal > @as(u64, layer)); // Cannot wrap: one bit wider than `layer`.
    const group: u64 = ordinal % interval;
    assert(group < interval); // A real remainder, for a non-zero interval.
    return group == 0;
}
```

## Appendix B: `src/model/config_test.zig` (whole file, 1465 lines)

```zig
//! The tests of `config.zig`: every one builds a metadata-only GGUF with the fixture of
//! `testing.zig`, parses it with `gguf/file.zig`, and asks `config.zig` the question under test,
//! so what reaches `from_metadata` is a file this repository's own writer wrote and its own reader
//! read back. Each test declares its own `fixture_buffer_bytes` buffer and keeps it alive as long
const std = @import("std");

const gguf = @import("../gguf/file.zig");
const gguf_metadata = @import("../gguf/metadata.zig"); // test-only: the values these tests write
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the padding rule

const config_module = @import("config.zig"); // the reader every test below calls
const model_testing = @import("testing.zig"); // the fixture every test below builds on

const Value = gguf_metadata.Value;
const Config = config_module.Config;
const Error = config_module.Error;
const Ple = config_module.Ple;
const Layer_kind = config_module.Layer_kind;
const from_metadata = config_module.from_metadata;
const injects_ple = config_module.injects_ple;
const layer_kind = config_module.layer_kind;
const is_full_attention = config_module.is_full_attention;
const get_int_array = config_module.get_int_array;
const validate = config_module.validate; // the function every test in the block below calls
const ple_head_count_max = config_module.ple_head_count_max;
const key_ple_layers = config_module.key_ple_layers;
const key_ple_layer_multipliers = config_module.key_ple_layer_multipliers;
const key_ple_head_offsets = config_module.key_ple_head_offsets;
const key_ple_head_vocab_sizes = config_module.key_ple_head_vocab_sizes;
const key_reads = config_module.key_reads;
const ple_key_reads = config_module.ple_key_reads;
const ple_head_range_max = config_module.ple_head_range_max;
const ple_ngram_size_max = config_module.ple_ngram_size_max;
const Spec = model_testing.Spec;
const Fixture = model_testing.Fixture;
const build_fixture = model_testing.build_fixture;
const parse_fixture = model_testing.parse_fixture;
const write_array_entry = model_testing.write_array_entry;
const fixture_buffer_bytes = model_testing.fixture_buffer_bytes;
const fixture_specs = model_testing.fixture_specs;
const array_specs = model_testing.array_specs;
const arrays_named_by_reads = model_testing.arrays_named_by_reads;
const fixture_bytes = model_testing.fixture_bytes;
const fixture_infos_end = model_testing.fixture_infos_end;
const spec_bytes = model_testing.spec_bytes;
const spec_row = model_testing.spec_row;
const table_u32 = model_testing.table_u32;
const has_fixture_key = model_testing.has_fixture_key;

test "the parsed fixture's keys and values view the caller's own buffer" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);

    // `gguf.parse` copies no bytes, so every key and string value must sit inside the buffer the
    // test owns. A pointer outside this span means a fixture helper wrote its bytes into a frame
    // of its own — memory that is dead by the time `from_metadata` reads the key back, which is
    // how a missing-key test could pass for the wrong reason.
    const low: u64 = @intFromPtr(&buffer);
    const high: u64 = low + fixture_buffer_bytes; // the caller's span, from its own address
    for (file.entries) |entry| {
        const key_start: u64 = @intFromPtr(entry.key.ptr);
        try std.testing.expect(key_start >= low); // the key starts inside the buffer ...
        try std.testing.expect(key_start + @as(u64, entry.key.len) <= high); // ... and ends there
    }
    const architecture: Value = gguf.find_metadata(&file, "general.architecture").?;
    const name_start: u64 = @intFromPtr(architecture.string.ptr);
    try std.testing.expect(name_start >= low); // the value the architecture name points at too
    try std.testing.expect(name_start + @as(u64, architecture.string.len) <= high);
    try std.testing.expectEqualStrings("qwen4exp", architecture.string);
}

test "the fixture's byte map moves with the fixture, and the helper's guard knows it" {
    const architecture: Spec = spec_row("general.architecture");
    const architecture_bytes: u64 = spec_bytes(architecture); // the row this test drops

    const dropped_infos_end: u64 = fixture_infos_end - architecture_bytes;
    const dropped_len: u64 = gguf_tensor_info.data_start(dropped_infos_end, gguf.alignment_default);
    var dropped_buffer: [fixture_buffer_bytes]u8 = undefined;
    var dropped: gguf.File = try parse_fixture(std.testing.allocator, &dropped_buffer, .{
        .omitted_key = "general.architecture",
    });
    defer gguf.deinit(&dropped, std.testing.allocator);
    try std.testing.expectEqual(dropped_len, @as(u64, dropped.bytes.len)); // 48 bytes shorter
    try std.testing.expectError(error.MissingKey, from_metadata(&dropped)); // every key is required

    const other_name: []const u8 = "qwen4exp-not-the-architecture-and-longer"; // 40 bytes, 32 more
    const renamed: Spec = .{ .key = architecture.key, .value = .{ .string = other_name } };
    const longer_infos_end: u64 = fixture_infos_end - architecture_bytes + spec_bytes(renamed);
    const longer_len: u64 = gguf_tensor_info.data_start(longer_infos_end, gguf.alignment_default);
    var longer_buffer: [fixture_buffer_bytes]u8 = undefined;
    var longer: gguf.File = try parse_fixture(std.testing.allocator, &longer_buffer, .{
        .replaced_key = "general.architecture",
        .replacement = .{ .string = other_name },
    });
    defer gguf.deinit(&longer, std.testing.allocator);
    try std.testing.expectEqual(longer_len, @as(u64, longer.bytes.len)); // the 32-byte growth
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&longer));

    var second_buffer: [fixture_buffer_bytes]u8 = undefined;
    var second: gguf.File = try parse_fixture(std.testing.allocator, &second_buffer, .{
        .replaced_key2 = "general.architecture",
        .replacement2 = .{ .string = other_name },
    });
    defer gguf.deinit(&second, std.testing.allocator);
    try std.testing.expectEqual(longer_len, @as(u64, second.bytes.len)); // the same length again
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&second));

    const head_count_of_fixture: u64 = (table_u32("qwen4exp.ple.ngram_size") - 1) *
        table_u32("qwen4exp.ple.heads_per_ngram"); // the derived head count, (3 - 1) * 8
    const halved_infos_end: u64 = fixture_infos_end - head_count_of_fixture * 4; // 8 bytes to 4
    const halved_len: u64 = gguf_tensor_info.data_start(halved_infos_end, gguf.alignment_default);
    var halved_buffer: [fixture_buffer_bytes]u8 = undefined;
    var halved: gguf.File = try parse_fixture(std.testing.allocator, &halved_buffer, .{
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .wrong_element_type = {} },
    });
    defer gguf.deinit(&halved, std.testing.allocator);
    try std.testing.expectEqual(halved_len, @as(u64, halved.bytes.len)); // half a row shorter
    try std.testing.expectError(error.InvalidArrayElementType, from_metadata(&halved));
}

test "the real model's hyperparameters parse into every Config field" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    const config: Config = try from_metadata(&file);

    try std.testing.expectEqual(@as(u32, 48), config.block_count);
    try std.testing.expectEqual(@as(u32, 262_144), config.context_length);
    try std.testing.expectEqual(@as(u32, 2_560), config.embedding_length);
    try std.testing.expectEqual(@as(u32, 24), config.head_count);
    try std.testing.expectEqual(@as(u32, 2), config.head_count_kv);
    try std.testing.expectEqual(@as(u32, 256), config.attention_key_length);
    try std.testing.expectEqual(@as(u32, 256), config.attention_value_length);
    try std.testing.expectEqual(@as(u32, 64), config.rope_dimension_count);
    try std.testing.expectEqual(@as(i32, 11), config.rope_dimension_sections[0]);
    try std.testing.expectEqual(@as(i32, 11), config.rope_dimension_sections[1]);
    try std.testing.expectEqual(@as(i32, 10), config.rope_dimension_sections[2]);
    try std.testing.expectEqual(@as(i32, 0), config.rope_dimension_sections[3]);
    try std.testing.expectEqual(@as(u32, 512), config.expert_count);
    try std.testing.expectEqual(@as(u32, 10), config.expert_used_count);
    try std.testing.expectEqual(@as(u32, 640), config.expert_feed_forward_length);
    try std.testing.expectEqual(@as(u32, 640), config.expert_shared_feed_forward_length);
    try std.testing.expectEqual(@as(u32, 4), config.full_attention_interval);
    try std.testing.expectEqual(@as(u32, 4), config.ssm_conv_kernel);
    try std.testing.expectEqual(@as(u32, 128), config.ssm_state_size);
    try std.testing.expectEqual(@as(u32, 16), config.ssm_group_count);
    try std.testing.expectEqual(@as(u32, 48), config.ssm_time_step_rank);
    try std.testing.expectEqual(@as(u32, 6_144), config.ssm_inner_size);
    try std.testing.expectEqual(@as(u32, 4), config.hyper_connection_count);
    try std.testing.expectEqual(@as(u32, 320), config.hyper_connection_low_rank);
    try std.testing.expectEqual(@as(u32, 4), config.indexer_head_count);
    try std.testing.expectEqual(@as(u32, 128), config.indexer_key_length);
    try std.testing.expectEqual(@as(u32, 2_048), config.indexer_top_k);

    // The two float keys as the exact f32 bit patterns the real file holds, not as approximate
    // decimals: 1e-6 is 9.999999974752427e-07 in f32, and 1e7 is 0x4B189680.
    const epsilon_bits: u32 = @bitCast(config.layer_norm_rms_epsilon);
    const freq_bits: u32 = @bitCast(config.rope_freq_base);
    try std.testing.expectEqual(@as(u32, 0x3586_37bd), epsilon_bits);
    try std.testing.expectEqual(@as(u32, 0x4B18_9680), freq_bits);
}

test "row i of `key_reads` names field i of `Config`, and the fixture holds every key" {
    const info = @typeInfo(Config).@"struct";
    try std.testing.expectEqual(info.field_names.len, key_reads.len); // one row per field, no spare
    for (key_reads, info.field_names) |read, name| {
        try std.testing.expectEqualStrings(read.field, name); // the row names this field
        try std.testing.expectEqualStrings("qwen4exp.", read.key[0..9]); // and is this model's key
        if (std.mem.eql(u8, read.field, "ple")) {
            // The gate key, and nothing else: the group's six keys belong to `ple_key_reads`.
            try std.testing.expectEqualStrings("qwen4exp.ple.layers", read.key);
        }
    }
    try std.testing.expectEqual(
        @as(u64, key_reads.len) + 1 + @as(u64, ple_key_reads.len) - arrays_named_by_reads,
        @as(u64, fixture_specs.len),
    ); // the array rows a read table does not name are not in the scalar table

    for (key_reads) |read| {
        // every key asked for is in one of the two fixture tables
        try std.testing.expect(has_fixture_key(read.key));
    }
    for (ple_key_reads) |read| {
        // the group's keys too, or its reader reads a key nobody wrote
        try std.testing.expect(has_fixture_key(read.key));
    }
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, "general.architecture")) continue;
        var asked: bool = false;
        for (key_reads) |read| {
            if (std.mem.eql(u8, read.key, spec.key)) asked = true;
        }
        for (ple_key_reads) |read| {
            if (std.mem.eql(u8, read.key, spec.key)) asked = true;
        }
        try std.testing.expect(asked); // and no row of the fixture asks for nothing
    }
}

test "a row's price is its key, its type id and its value's own width" {
    try std.testing.expectEqual(@as(u64, 14), spec_bytes(.{ .key = "k", .value = .{
        .bool = true,
    } })); // 8 length prefix + 1 key byte + 4 type id + 1 for a `bool`
    try std.testing.expectEqual(@as(u64, 21), spec_bytes(.{ .key = "k", .value = .{
        .int64 = -1,
    } })); // 8 + 1 + 4 + 8 for an `int64`
    try std.testing.expectEqual(@as(u64, 24), spec_bytes(.{ .key = "k", .value = .{
        .string = "abc",
    } })); // 8 + 1 + 4 + 8 length + 3 bytes of name
    try std.testing.expectEqual(@as(u64, 48), spec_bytes(spec_row("general.architecture")));
}

test "every key of the fixture's table is required: dropping any one is MissingKey" {
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, "qwen4exp.ple.layers")) continue;
        if (std.mem.eql(u8, spec.key, "qwen4exp.ple.image_token_id")) continue;
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        const bytes: []const u8 = try build_fixture(&buffer, .{ .omitted_key = spec.key });
        try std.testing.expect(@as(u64, bytes.len) < fixture_bytes); // the entry really vanished
        var file: gguf.File = try gguf.parse(std.testing.allocator, bytes);
        defer gguf.deinit(&file, std.testing.allocator);
        // Including `general.architecture`: a file with no architecture key misses a key, which
        // is a different answer from a file naming another architecture.
        try std.testing.expectError(error.MissingKey, from_metadata(&file));
    }
}

test "a wrong architecture is UnsupportedArchitecture, before the missing key beside it is read" {
    for ([_][]const u8{ "llama", "qwen4exp2", "Qwen4exp", "qwen4exp ", "" }) |name| {
        // `block_count` is dropped in the same file: an implementation that read every
        // hyperparameter key first would answer `MissingKey`, leaving the guard order untested.
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .omitted_key = "qwen4exp.block_count",
            .replaced_key = "general.architecture",
            .replacement = .{ .string = name },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&file));
    }

    var typed_buffer: [fixture_buffer_bytes]u8 = undefined;
    var typed: gguf.File = try parse_fixture(std.testing.allocator, &typed_buffer, .{
        .replaced_key = "general.architecture",
        .replacement = .{ .uint32 = 4 }, // the key is there; it is not a name
    });
    defer gguf.deinit(&typed, std.testing.allocator);
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&typed));
}

test "an integer key is accepted in every GGUF integer type" {
    const forty_eight = [_]Value{
        .{ .uint8 = 48 },
        .{ .int8 = 48 },
        .{ .uint16 = 48 },
        .{ .int16 = 48 },
        .{ .uint32 = 48 },
        .{ .int32 = 48 },
        .{ .uint64 = 48 },
        .{ .int64 = 48 },
    };
    for (forty_eight) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.block_count",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(@as(u32, 48), config.block_count);
        // The key this test did not touch holds the same 48: an arm that read the wrong tag would
        // have shifted every other read by the width it got wrong.
        try std.testing.expectEqual(@as(u32, 48), config.ssm_time_step_rank);
    }

    const widest = [_]struct { value: Value, want: u32 }{
        .{ .value = .{ .uint8 = 255 }, .want = 255 },
        .{ .value = .{ .uint16 = 65_535 }, .want = 65_535 },
        .{ .value = .{ .uint32 = 4_294_967_295 }, .want = 4_294_967_295 },
    };
    for (widest) |entry| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = entry.value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(entry.want, config.context_length);
    }
}

test "an integer key accepts zero in every signed GGUF type" {
    const zeros = [_]Value{
        .{ .int8 = 0 },
        .{ .int16 = 0 },
        .{ .int32 = 0 },
        .{ .int64 = 0 },
    };
    for (zeros) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(@as(u32, 0), config.context_length);
        // The key this test did not touch still holds the fixture's own 48: an arm that read the
        // wrong signed tag would have moved the reads around it.
        try std.testing.expectEqual(@as(u32, 48), config.block_count);
    }

    // One below zero, same four types: the guard stays pinned, so the four cases above are a
    // boundary and not a missing check.
    const below_zero = [_]Value{
        .{ .int8 = -1 },
        .{ .int16 = -1 },
        .{ .int32 = -1 },
        .{ .int64 = -1 },
    };
    for (below_zero) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }
}

test "an integer value no u32 holds is OutOfRange, and maxInt(u32) itself is not" {
    // `context_length` carries the boundary: it enters no relation, so an accepted value here is
    // accepted by `from_metadata`, not merely by `get_u32`.
    const too_big = [_]Value{
        .{ .uint64 = 4_294_967_296 }, // maxInt(u32) + 1
        .{ .uint64 = std.math.maxInt(u64) },
        .{ .int8 = -1 },
        .{ .int16 = -1 },
        .{ .int32 = -2_147_483_648 },
        .{ .int64 = -1 },
        .{ .int64 = std.math.maxInt(i64) },
    };
    for (too_big) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }

    var last_buffer: [fixture_buffer_bytes]u8 = undefined;
    var last: gguf.File = try parse_fixture(std.testing.allocator, &last_buffer, .{
        .replaced_key = "qwen4exp.context_length",
        .replacement = .{ .uint64 = std.math.maxInt(u32) }, // the largest accepted value
    });
    defer gguf.deinit(&last, std.testing.allocator);
    const config: Config = try from_metadata(&last);
    try std.testing.expectEqual(@as(u32, 4_294_967_295), config.context_length);
}

test "a value that is not an integer is InvalidValueType, not MissingKey" {
    const not_counts = [_]Value{
        .{ .string = "48" },
        .{ .bool = true },
        .{ .bool = false },
        .{ .float32 = 48.0 },
        .{ .float64 = 48.0 },
    };
    for (not_counts) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.block_count",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.InvalidValueType, from_metadata(&file));
    }
}

test "a float key takes a float32 only, and a positive finite one" {
    const not_floats = [_]Value{
        .{ .float64 = 1e-6 }, // the right number, the wrong width
        .{ .uint32 = 10_000_000 }, // the right value as a count
        .{ .string = "1e7" },
        .{ .bool = true },
    };
    for (not_floats) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.rope.freq_base",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.InvalidValueType, from_metadata(&file));
    }

    const unusable = [_]Value{
        .{ .float32 = 0.0 },
        .{ .float32 = -1e-6 },
        .{ .float32 = std.math.inf(f32) },
        .{ .float32 = -std.math.inf(f32) },
        .{ .float32 = @bitCast(@as(u32, 0x7fc0_0001)) }, // a quiet NaN, from its bits
    };
    for (unusable) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.attention.layer_norm_rms_epsilon",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }

    var tiny_buffer: [fixture_buffer_bytes]u8 = undefined;
    var tiny: gguf.File = try parse_fixture(std.testing.allocator, &tiny_buffer, .{
        .replaced_key = "qwen4exp.attention.layer_norm_rms_epsilon",
        .replacement = .{ .float32 = 1e-38 }, // the smallest usable value still reads
    });
    defer gguf.deinit(&tiny, std.testing.allocator);
    const small: Config = try from_metadata(&tiny);
    try std.testing.expect(small.layer_norm_rms_epsilon > 0.0);
    try std.testing.expect(small.layer_norm_rms_epsilon < 1e-6);
}

test "head_count must be a whole multiple of head_count_kv, which may not be zero" {
    var odd_buffer: [fixture_buffer_bytes]u8 = undefined;
    var odd: gguf.File = try parse_fixture(std.testing.allocator, &odd_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count",
        .replacement = .{ .uint32 = 25 }, // 25 of 2: one head left over
    });
    defer gguf.deinit(&odd, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&odd));

    var none_buffer: [fixture_buffer_bytes]u8 = undefined;
    var none: gguf.File = try parse_fixture(std.testing.allocator, &none_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 0 }, // refused as a relation, not as a division by zero
    });
    defer gguf.deinit(&none, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&none));

    var other_buffer: [fixture_buffer_bytes]u8 = undefined;
    var other: gguf.File = try parse_fixture(std.testing.allocator, &other_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 3 }, // 24 of 3: the rule is divisibility, not this model's 2
    });
    defer gguf.deinit(&other, std.testing.allocator);
    const config: Config = try from_metadata(&other);
    try std.testing.expectEqual(@as(u32, 8), config.head_count / config.head_count_kv);
}

test "expert_used_count may equal expert_count but not exceed it" {
    var equal_buffer: [fixture_buffer_bytes]u8 = undefined;
    var equal: gguf.File = try parse_fixture(std.testing.allocator, &equal_buffer, .{
        .replaced_key = "qwen4exp.expert_used_count",
        .replacement = .{ .uint32 = 512 }, // the boundary: equal is allowed
    });
    defer gguf.deinit(&equal, std.testing.allocator);
    const config: Config = try from_metadata(&equal);
    try std.testing.expectEqual(config.expert_count, config.expert_used_count);

    const over = [_]u32{ 513, 1_000, std.math.maxInt(u32) };
    for (over) |used| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.expert_used_count",
            .replacement = .{ .uint32 = used },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.TooManyExperts, from_metadata(&file));
    }
}

test "block_count must be a whole multiple of full_attention_interval, which may not be zero" {
    const intervals = [_]u32{ 5, 0 };
    for (intervals) |interval| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.full_attention_interval",
            .replacement = .{ .uint32 = interval },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.BlockCountNotMultiple, from_metadata(&file));
    }

    var six_buffer: [fixture_buffer_bytes]u8 = undefined;
    var six: gguf.File = try parse_fixture(std.testing.allocator, &six_buffer, .{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 6 }, // 48 of 6, and not this model's 4
    });
    defer gguf.deinit(&six, std.testing.allocator);
    const config: Config = try from_metadata(&six);
    try std.testing.expect(is_full_attention(&config, 5)); // layers 5 and 11, not 3 and 7
    try std.testing.expect(!is_full_attention(&config, 4));
}

test "two broken relations report the first one: head count before experts" {
    var plain_buffer: [fixture_buffer_bytes]u8 = undefined;
    var plain: gguf.File = try parse_fixture(std.testing.allocator, &plain_buffer, .{});
    defer gguf.deinit(&plain, std.testing.allocator);
    const model: Config = try from_metadata(&plain);
    try std.testing.expectEqual(@as(u32, 24), model.head_count);
    try std.testing.expectEqual(@as(u32, 10), model.expert_used_count);
    try std.testing.expectEqual(@as(u32, 512), model.expert_count);

    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 5 }, // 24 heads, and 5 does not tile 24
        .replaced_key2 = "qwen4exp.expert_count",
        .replacement2 = .{ .uint32 = 1 }, // below the fixture's 10 experts used
    });
    defer gguf.deinit(&file, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&file));
}

test "is_full_attention is true for layers 3, 7, ... 47 of the real model" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    const config: Config = try from_metadata(&file);

    const first_eight = [_]bool{ false, false, false, true, false, false, false, true };
    for (first_eight, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, is_full_attention(&config, layer));
    }
    try std.testing.expect(!is_full_attention(&config, 46));
    try std.testing.expect(is_full_attention(&config, 47)); // the model's last layer
    try std.testing.expect(!is_full_attention(&config, 48)); // and one past it

    var full_layers: u32 = 0;
    for (0..config.block_count) |layer_index| {
        const layer: u32 = @intCast(layer_index);
        if (is_full_attention(&config, layer)) full_layers += 1;
    }
    try std.testing.expectEqual(@as(u32, 48), config.block_count); // the loop's own bound
    try std.testing.expectEqual(@as(u32, 12), full_layers); // 48 / 4, the roadmap's 12 layers
}

test "is_full_attention does not divide by zero and does not overflow at maxInt(u32)" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    var config: Config = try from_metadata(&file);

    config.full_attention_interval = 0;
    try std.testing.expect(!is_full_attention(&config, 0));
    try std.testing.expect(!is_full_attention(&config, 47));
    try std.testing.expect(!is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 1; // every layer
    try std.testing.expect(is_full_attention(&config, 0));
    try std.testing.expect(is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 2; // 4_294_967_296 is a multiple of 2
    try std.testing.expect(!is_full_attention(&config, 0));
    try std.testing.expect(is_full_attention(&config, 1));
    try std.testing.expect(is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 3; // and 4_294_967_296 is not a multiple of 3
    try std.testing.expect(!is_full_attention(&config, std.math.maxInt(u32)));
}

fn config_of(fixture: Fixture) !Config {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, fixture);
    defer gguf.deinit(&file, std.testing.allocator);
    return from_metadata(&file);
}

fn expect_config_error(fixture: Fixture, expected: Error) !void {
    try std.testing.expectError(expected, config_of(fixture));
}

test "the PLE scalars are read as a group, every one into its own field" {
    const config: Config = try config_of(.{});

    try std.testing.expectEqual(@as(u32, 3), config.ple.ngram_size);
    try std.testing.expectEqual(@as(u32, 8), config.ple.heads_per_ngram);
    try std.testing.expectEqual(@as(u32, 4), config.ple.conv_kernel);
    try std.testing.expectEqual(@as(u32, 248_044), config.ple.eos_token_id);
    // The fixture writes an id different from the EOS id, so the fallback of the test below can
    // never pass in place of this read.
    try std.testing.expectEqual(@as(u32, 248_045), config.ple.image_token_id);
    try std.testing.expectEqual(@as(u32, 160), config.ple.embedding_length_per_layer_input);
    // Derived from the two counts above, never read: `(3 - 1) * 8`. A reader that took a seventh
    // key out of the file has no 16 to answer with.
    try std.testing.expectEqual(@as(u32, 16), config.ple.head_count);
}

test "the image token id falls back to the EOS id, and only that one key is optional" {
    const without_image: Config = try config_of(.{
        .omitted_key = "qwen4exp.ple.image_token_id",
    });
    try std.testing.expectEqual(@as(u32, 248_044), without_image.ple.image_token_id);
    try std.testing.expectEqual(without_image.ple.eos_token_id, without_image.ple.image_token_id);

    // The other id of the pair is required: a fallback needs a value to fall back to, and the row
    // above has no `optional` set, so an absent EOS id is a missing key, not a zero.
    try expect_config_error(.{ .omitted_key = "qwen4exp.ple.eos_token_id" }, error.MissingKey);
}

test "a file with no PLE group leaves every field of it zero, keys and all" {
    // Only the gate key is gone: the block's six other keys are still in this file, so a reader
    // that went straight to them would answer 3, 8, 4, 248044, 248045, 160 -- and a head count
    // derived from the first two of those. `head_count == 0` is the "no PLE" signal.
    const config: Config = try config_of(.{ .omitted_key = "qwen4exp.ple.layers" });
    try std.testing.expectEqual(std.mem.zeroes(Ple), config.ple);
}

test "the gate key is what opens the block: without it its keys are not read at all" {
    // A non-integer under a PLE key is accepted once the gate is gone, because nothing behind the
    // gate is read. The same replacement with the gate present is the test below, so the pair pins
    // the gate before every read of the block.
    const config: Config = try config_of(.{
        .omitted_key = "qwen4exp.ple.layers",
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .bool = true },
    });
    try std.testing.expectEqual(std.mem.zeroes(Ple), config.ple);
}

test "a PLE key that is not an integer is InvalidValueType, before the zero checks beside it" {
    // Two PLE keys hold a `bool` in one file. The n-gram read answers `InvalidValueType` first; a
    // reader that asked the two zero questions before reading would answer `PleConvKernelZero`
    // here, because the conv kernel it never read is still zero.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .bool = true },
        .replaced_key2 = "qwen4exp.ple.conv_kernel",
        .replacement2 = .{ .bool = true },
    }, error.InvalidValueType);
}

test "the conv kernel and the per-layer width are refused at zero, the conv kernel first" {
    // Both zero in one file: the conv guard is the first of the two, so it is the answer.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 0 },
        .replaced_key2 = "qwen4exp.embedding_length_per_layer_input",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleConvKernelZero);

    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 0 },
    }, error.PleConvKernelZero); // the width still holds the fixture's own 160

    try expect_config_error(.{
        .replaced_key = "qwen4exp.embedding_length_per_layer_input",
        .replacement = .{ .uint32 = 0 },
    }, error.PleEmbeddingLengthZero); // the conv kernel still holds the fixture's own 4

    // The other side of both bounds: one tap and one column are a window and an embedding.
    const one: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 1 },
        .replaced_key2 = "qwen4exp.embedding_length_per_layer_input",
        .replacement2 = .{ .uint32 = 1 },
    });
    try std.testing.expectEqual(@as(u32, 1), one.ple.conv_kernel);
    try std.testing.expectEqual(@as(u32, 1), one.ple.embedding_length_per_layer_input);
}

test "the n-gram size is refused outside 2..8, and its bound runs before the product" {
    // The three refusals are written as literals, so moving a bound in `check_ple_counts` moves no
    // input along with it. `0` is the n-gram whose subtraction would trap unguarded.
    for ([_]u32{ 0, 1, 9 }) |ngram| {
        try expect_config_error(.{
            .replaced_key = "qwen4exp.ple.ngram_size",
            .replacement = .{ .uint32 = ngram },
        }, error.PleNgramSizeInvalid);
    }

    const two: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 }, // the lower bound, at it
    });
    try std.testing.expectEqual(@as(u32, 8), two.ple.head_count); // (2 - 1) * the fixture's 8

    const wide: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 8 }, // the upper bound, at it
    });
    try std.testing.expectEqual(@as(u32, 8), wide.ple.ngram_size);
    try std.testing.expectEqual(@as(u32, 56), wide.ple.head_count); // (8 - 1) * the fixture's 8
}

test "the head count is derived and bounded, after the n-gram bound" {
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = 0 },
    }, error.PleHeadCountInvalid); // (3 - 1) * 0 heads

    const one: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 1 },
    });
    try std.testing.expectEqual(@as(u32, 1), one.ple.head_count); // (2 - 1) * 1, the smallest

    const full: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 }, // the upper bound, at it
    });
    try std.testing.expectEqual(@as(u32, 64), full.ple.head_count); // (2 - 1) * 64

    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 65 }, // one past the bound
    }, error.PleHeadCountInvalid);

    // Reachable only because the product is `u64`: `2 * 4_294_967_295` in `u32` would trap.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = std.math.maxInt(u32) },
    }, error.PleHeadCountInvalid); // (3 - 1) * 4_294_967_295
}

test "the two PLE bounds refuse each other's neighbour: n-gram before head count" {
    // Both PLE counts broken in one file. The n-gram question comes first, so a file with n-gram 9
    // and no heads answers `PleNgramSizeInvalid`; the heads-only refusal above cannot tell that
    // order from the other way round.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 9 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleNgramSizeInvalid);

    // An n-gram the count check refuses and a conv kernel the length check refuses, in one file:
    // `check_ple_lengths` runs before `check_ple_counts`, so the conv kernel is the answer.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 0 },
        .replaced_key2 = "qwen4exp.ple.conv_kernel",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleConvKernelZero);
}

test "a file that names its recurrent layers is refused, before any key is read" {
    // A key the fixture's table does not hold, added after its rows.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .uint32 = 3 },
    }, error.RecurrentLayersUnsupported);

    // The junction: `block_count` is missing in the same file. The check runs before the field
    // walk, so the refusal is the answer and not the missing key's `MissingKey`.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .uint32 = 3 },
        .omitted_key = "qwen4exp.block_count",
    }, error.RecurrentLayersUnsupported);

    // The value under the key is never looked at, so its type changes nothing.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .bool = false },
    }, error.RecurrentLayersUnsupported);
}

test "layer_kind names the four-layer cycle" {
    const four: Config = try config_of(.{
        .replaced_key = "qwen4exp.block_count",
        .replacement = .{ .uint32 = 4 }, // 4 tiles the fixture's interval 4
    });
    try std.testing.expectEqual(@as(u32, 4), four.block_count); // the cycle this array describes

    const kinds = [_]Layer_kind{
        .delta_net, .delta_net, .delta_net, .attention,
    };
    for (kinds, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&four, layer));
    }
}

test "layer_kind names the eight-layer cycle and the interval that tiles it twice" {
    const eight: Config = try config_of(.{
        .replaced_key = "qwen4exp.block_count",
        .replacement = .{ .uint32 = 8 }, // 8 tiles the fixture's interval 4: attention at 3 and 7
    });
    try std.testing.expectEqual(@as(u32, 8), eight.block_count); // the cycle this array describes
    const cycle = [_]Layer_kind{
        .delta_net, .delta_net, .delta_net, .attention,
        .delta_net, .delta_net, .delta_net, .attention,
    };
    for (cycle, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&eight, layer));
    }

    const twice: Config = try config_of(.{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 2 }, // the fixture's 48 tiles 2: every other layer
    });
    try std.testing.expectEqual(@as(u32, 48), twice.block_count);
    const alternating = [_]Layer_kind{
        .delta_net, .attention, .delta_net, .attention,
        .delta_net, .attention, .delta_net, .attention,
    };
    for (alternating, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&twice, layer));
    }

    // Patched by hand, as the zero-interval test of `is_full_attention` does: `validate` keeps a
    // zero interval out of every `Config` this file reads, and `layer_kind` has to answer the
    // hand-made one at every layer index, not only at the first.
    var zero: Config = try config_of(.{});
    zero.full_attention_interval = 0;
    try std.testing.expectError(error.FullAttentionIntervalZero, layer_kind(&zero, 0));
    try std.testing.expectError(error.FullAttentionIntervalZero, layer_kind(&zero, 47));
}
test "an array of the wrong element type is InvalidArrayElementType, whatever its length" {
    // The two array guards and which one answers: this file holds the wrong *kind* of element at a
    // count that is also wrong, 17 offsets where `head_count` prices 16, and the type guard sits
    // in front of the length guard. The count-only cases below, each with the type the key holds,
    // are what keep the pair from being one guard.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_type_at_count = 17 },
    }, error.InvalidArrayElementType);
    // The same shape on the other key type: five sections where the field holds four, and each
    // element is a `uint64` where the key holds `int32`.
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_type_at_count = 5 },
    }, error.InvalidArrayElementType);
}

test "a row of the wrong element type holds elements this fixture never writes" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .wrong_element_type,
    });
    defer gguf.deinit(&file, std.testing.allocator);
    const value: Value = gguf.find_metadata(&file, key_ple_head_offsets) orelse
        return error.TestUnexpectedError; // the row is in the file; only its element type differs
    const array: gguf_metadata.Array = switch (value) {
        .array => |v| v,
        else => return error.TestUnexpectedError, // an array row, written by `write_array_entry`
    };
    try std.testing.expectEqual(gguf_metadata.ValueType.int32, array.element_type);
    try std.testing.expectEqual(@as(u64, 16), array.count); // the count this fixture prices
    // 16 elements at the 4 bytes that the `int32` element type prices.
    try std.testing.expectEqual(@as(u64, 16 * 4), @as(u64, array.bytes.len));
    for (0..16) |index| {
        const element: i32 = std.mem.readInt(i32, array.bytes[index * 4 ..][0..4], .little);
        try std.testing.expectEqual(@as(i32, 2_147_483_647), element); // the unwritten marker
    }
}

test "an array's element count is the one its key prices, and both sides refuse" {
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_count = 3 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_count = 5 },
    }, error.InvalidArrayLength);

    // The reference's two refusals of `ple.layers`: "more than one element" and "zero elements".
    // The empty one is refused here and not by the gate above, because the key's *presence* already
    // opened the block: the entry exists, its array holds nothing, and the absence branch of the
    // gate check never runs.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_count = 2 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_count = 0 },
    }, error.InvalidArrayLength);

    // One element either side of the three multipliers, and of the sixteen per-head values. The
    // two per-head keys share one count, so breaking only one of them pins the read of the other:
    // a reader that asked for 16 offsets and 15 sizes would answer `InvalidArrayLength` for the
    // second key here rather than the first.
    try expect_config_error(.{
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 2 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 4 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_count = 15 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_count = 17 },
    }, error.InvalidArrayLength);

    // One element short of a field's bound, and the bound itself: 64 offsets are `head_count_max`,
    // which the fixture only writes when its two counts derive 64 heads. The counts below reach it,
    // so this is a length at the bound and not a count outside it.
    const wide: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 }, // (2 - 1) * 64 heads, the bound
    });
    try std.testing.expectEqual(@as(u32, 64), wide.ple.head_count);
    try std.testing.expectEqual(@as(u64, 20_000_171), wide.ple.head_vocab_sizes[15]);
    try std.testing.expectEqual(@as(u64, 20_000_171), wide.ple.head_vocab_sizes[63]);
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 },
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_count = 63 }, // one short of the count this file prices
    }, error.InvalidArrayLength);
}

test "every array key the reader asks for is required: dropping it is MissingKey" {
    try expect_config_error(.{
        .omitted_key = "qwen4exp.rope.dimension_sections",
    }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_layer_multipliers }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_head_offsets }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_head_vocab_sizes }, error.MissingKey);
}

test "an array key holding a scalar is InvalidValueType, not MissingKey" {
    try expect_config_error(.{
        .omitted_key = key_ple_head_offsets,
        .added_key = key_ple_head_offsets,
        .added_value = .{ .uint32 = 16 }, // the count the key prices, as a scalar instead
    }, error.InvalidValueType);
    try expect_config_error(.{
        .omitted_key = "qwen4exp.rope.dimension_sections",
        .added_key = "qwen4exp.rope.dimension_sections",
        .added_value = .{ .bool = true },
    }, error.InvalidValueType);
    // The other junction of the same chain: a *string* is an array of one element to the reference,
    // and this reader refuses every non-array alike.
    try expect_config_error(.{
        .omitted_key = key_ple_head_vocab_sizes,
        .added_key = key_ple_head_vocab_sizes,
        .added_value = .{ .string = "offsets" },
    }, error.InvalidValueType);
}

test "the PLE counts are bounded before the arrays they price are read" {
    // `ngram_size` 9 is one past `ple_ngram_size_max`, and the fixture prices each array's length
    // from the count it writes, so this file carries nine multipliers where the field holds eight
    // slots. A reader that filled the field before bounding the count would write past it; bounding
    // first answers `PleNgramSizeInvalid` and never reaches the array.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 9 },
    }, error.PleNgramSizeInvalid);

    // `heads_per_ngram` 0 derives `head_count` 0, so the fixture writes the two per-head arrays
    // empty: the derived count is refused before their lengths are asked for, which is what keeps
    // an empty per-head array from being the `InvalidArrayLength` answer instead.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = 0 },
    }, error.PleHeadCountInvalid);

    // And the array length is not what bounds the counts: the same nine-element multiplier row
    // under a legal `ngram_size` is the length answer, because the count guard sits in front.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 3 },
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 9 },
    }, error.InvalidArrayLength);
}

test "a PLE layer index names a layer of this model, on both sides of block_count" {
    // The fixture's `block_count` is 48, so 47 is the last index the file can name.
    const last: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
    });
    try std.testing.expectEqual(@as(u32, 47), last.ple.layers); // the accepted side, read back

    // The other accepted end: 0 is a layer of this model too, so a guard that refused it alongside
    // the negatives would answer `PleLayerOutOfRange` on this file. The block at layer 0 is a
    // DeltaNet block, and the array puts the PLE block there.
    const first: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 0 } },
    });
    try std.testing.expectEqual(@as(u32, 0), first.ple.layers); // the layer index, read back
    try std.testing.expect(injects_ple(&first, 0)); // and the block sits at the layer it names
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 48 } },
    }, error.PleLayerOutOfRange);

    // The half an `int32` key alone never shows: the file's element is signed, and `-1` reads as
    // 4_294_967_295 in the `u32` field -- past every model's layer count, and a value the
    // reference's own `static_assert` never had to catch.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = -1 } },
    }, error.PleLayerOutOfRange);

    // Both range guards in one file, and which answers: the layer index is out of range *and* head
    // 15's size is zero. The layer guard runs first, because it prices the layer the block belongs
    // to before any head is looked at.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 48 } },
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleLayerOutOfRange);
    // The same file with the layer index back inside answers the head guard.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleHeadRangeInvalid);
}

test "a head's offset and row count fit the row index the gather addresses" {
    // The reference's guard, over every element. The fixture's own sizes are ~2e7, so a pair can
    // pass each half alone and fail the sum: offset 2_147_483_646 fits `int32`, and adding the
    // fixture's size for head 7, 20_000_077, gives 2_167_483_723 -- past `maxInt(i32)`.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 7, .value = 2_147_483_646 } },
    }, error.PleHeadRangeInvalid);

    // The offset past the row index on its own, before any sum is taken.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 3, .value = 2_147_483_648 } },
    }, error.PleHeadRangeInvalid);

    // The pair exactly at the bound is accepted: the fixture's size for head 5 is 20_000_063, so
    // offset 2_127_483_584 puts the sum at 2_147_483_647, `maxInt(i32)`. `>` instead of `>=` in the
    // guard would refuse this file, and every other answer here stays green.
    const at_bound: Config = try config_of(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 5, .value = 2_127_483_584 } },
    });
    try std.testing.expectEqual(@as(u64, 2_127_483_584), at_bound.ple.head_offsets[5]);

    // A head with no rows: its offset is the fixture's own 180_000_455, so the offset and the sum
    // both fit and only the zero half of the guard refuses. Dropping that conjunct survives every
    // other case in this file.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 9, .value = 0 } },
    }, error.PleHeadRangeInvalid);

    // The size half at the bound, accepted: the fixture's offset for head 0 is 0, so a size of
    // exactly `maxInt(i32)` sums to the bound. Widening that half to `>=` refuses this file, and
    // the test below, where the same half answers before the sum would trap, is what keeps it from
    // being a guard that only ever refuses.
    const size_at_bound: Config = try config_of(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 2_147_483_647 } },
    });
    try std.testing.expectEqual(@as(u64, 2_147_483_647), size_at_bound.ple.head_vocab_sizes[0]);

    // The last head is the one the guard has to reach, not only the first: this is the sixteenth of
    // sixteen, so a walk that stopped one short of `head_count` would let it through.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleHeadRangeInvalid);

    // The last head, accepted: the fixture's offset for head 15 is 300_001_275, and a size of
    // 1_800_000_000 puts the sum at 2_100_001_275, inside the bound. The element is the sixteenth,
    // so an accepted file shows the guard walked to it and the value came back in the field.
    const extra: Config = try config_of(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 15, .value = 1_800_000_000 } },
    });
    try std.testing.expectEqual(@as(u64, 1_800_000_000), extra.ple.head_vocab_sizes[15]);
    const short_of_range: Config = try config_of(.{});
    try std.testing.expectEqual(@as(u64, 0), short_of_range.ple.head_vocab_sizes[16]);
}

test "injects_ple names exactly the layer the `ple.layers` array holds" {
    const config: Config = try config_of(.{});
    try std.testing.expect(injects_ple(&config, 1)); // the real shard's layer: PLE injects
    try std.testing.expect(!injects_ple(&config, 0)); // below it
    try std.testing.expect(!injects_ple(&config, 2)); // above it, a DeltaNet layer
    try std.testing.expect(!injects_ple(&config, 47)); // the last layer of the fixture's model

    // The layer the file names, read from the array and asked back: a reader that hard-coded 1, or
    // left the field at its zero, answers differently at 47 and at 1.
    const high: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
    });
    try std.testing.expect(injects_ple(&high, 47));
    try std.testing.expect(!injects_ple(&high, 1));

    // No PLE block at all: the gate key is gone, so every field of `Ple` is zero and no layer
    // injects -- including layer 0, which is the index the zeroed field names.
    const none: Config = try config_of(.{ .omitted_key = key_ple_layers });
    try std.testing.expect(!injects_ple(&none, 0));
    try std.testing.expect(!injects_ple(&none, 1));
}

test "a PLE head size past the row index is refused before that sum is taken" {
    var huge: Config = try hand_config();
    huge.ple.head_offsets[0] = ple_head_range_max; // `maxInt(i32)`, the bound itself
    huge.ple.head_vocab_sizes[0] = std.math.maxInt(u64); // past any bound the sum could hold
    try expect_refuses(huge, error.PleHeadRangeInvalid);

    try std.testing.expectEqual(@as(u32, 6), huge.ple.head_count);
}

test "an array read zeroes the caller's slots past the elements the file holds" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    var slots: [ple_ngram_size_max]u64 = @splat(std.math.maxInt(u64));
    try get_int_array(&file, key_ple_layer_multipliers, u64, &slots, 3);
    try std.testing.expectEqual(@as(u64, 23_703_573_157_769), slots[0]);
    try std.testing.expectEqual(@as(u64, 20_109_073_645_365), slots[1]);
    try std.testing.expectEqual(@as(u64, 8_052_911_324_071), slots[2]);
    for (slots[3..]) |slot| try std.testing.expectEqual(@as(u64, 0), slot); // the five others
}

fn hand_config() Error!Config {
    var config: Config = std.mem.zeroes(Config);
    config.block_count = 6;
    config.context_length = 32;
    config.embedding_length = 8;
    config.head_count = 4;
    config.head_count_kv = 2;
    config.attention_key_length = 4;
    config.attention_value_length = 6;
    config.layer_norm_rms_epsilon = 0.00001;
    config.rope_dimension_count = 4;
    config.rope_freq_base = 10000.0;
    config.expert_count = 5;
    config.expert_used_count = 2;
    config.expert_feed_forward_length = 5;
    config.expert_shared_feed_forward_length = 5;
    config.full_attention_interval = 3;
    config.ssm_conv_kernel = 2;
    config.ssm_state_size = 2;
    config.ssm_group_count = 2;
    config.ssm_time_step_rank = 3;
    config.ssm_inner_size = 6;
    config.hyper_connection_count = 4;
    config.hyper_connection_low_rank = 2;
    config.indexer_head_count = 2;
    config.indexer_key_length = 2;
    config.indexer_top_k = 4;
    config.ple.ngram_size = 3;
    config.ple.heads_per_ngram = 3; // (3 - 1) * 3 = the 6 heads the block declares
    config.ple.conv_kernel = 2;
    config.ple.embedding_length_per_layer_input = 16;
    config.ple.head_count = 6;
    config.ple.layers = 5; // the last of the 6 blocks, one below `block_count`
    config.ple.layer_multipliers = @splat(1);
    config.ple.head_offsets = @splat(7); // every head starts at row 7 ...
    config.ple.head_vocab_sizes = @splat(4); // ... and holds 4 rows, so its pair ends at row 11
    try validate(&config); // Precondition: the baseline passes every guard broken below
    return config;
}

fn expect_refuses(config: Config, expected: Error) !void {
    try std.testing.expectError(expected, validate(&config));
}

test "a hand-assembled Config passes validate, and the refusal helper reports another error" {
    const base: Config = try hand_config();
    try validate(&base); // the baseline a file could have written
    try std.testing.expectEqual(@as(u32, 6), base.ple.head_count); // the count the gate reads
    try std.testing.expect(injects_ple(&base, 5)); // ... at the last of the 6 blocks
    try std.testing.expect(!injects_ple(&base, 4)); // and at no other

    // Every refusal test below routes through `expect_refuses`, so the helper is pinned once, the
    // way `compare_u64` and `compare_bytes` pin themselves in src/gguf/fuzz.zig: a config that
    // answers nothing comes back as a failed expectation, not as a pass.
    var past: Config = base;
    past.ple.head_count = 65;
    const accepted: Error!void = validate(&base);
    const missed: anyerror!void = std.testing.expectError(error.TooManyExperts, accepted);
    try std.testing.expectError(error.TestExpectedError, missed);
    try expect_refuses(past, error.PleHeadCountInvalid);
}

test "a hand-assembled Config with no PLE block passes validate with the whole group zero" {
    var none: Config = try hand_config();
    none.ple.ngram_size = 0;
    none.ple.heads_per_ngram = 0;
    none.ple.conv_kernel = 0;
    none.ple.embedding_length_per_layer_input = 0;
    none.ple.head_count = 0;
    none.ple.layers = 0;
    none.ple.layer_multipliers = @splat(0);
    none.ple.head_offsets = @splat(0);
    none.ple.head_vocab_sizes = @splat(0);
    try validate(&none);
    try std.testing.expect(!injects_ple(&none, 0)); // the zero layer index injects nothing either

    var absent: Config = try hand_config();
    absent.ple.head_count = 0;
    absent.ple.ngram_size = 0;
    absent.ple.layers = 9; // past the 6 blocks
    absent.ple.head_offsets = @splat(std.math.maxInt(u64));
    absent.ple.head_vocab_sizes = @splat(0);
    try validate(&absent);
}

test "the PLE head count is bounded by the length of the two arrays it indexes" {
    // The array's own length, at it: `ple_head_count_max` is what `head_offsets` and
    // `head_vocab_sizes` are declared with, so 64 heads is the most the walk can read.
    var full: Config = try hand_config();
    full.ple.heads_per_ngram = 32; // (3 - 1) * 32 = the 64 heads declared
    full.ple.head_count = ple_head_count_max;
    try validate(&full);

    // One head past those two arrays, and 100 heads, the count a caller of `bind_model` can hand
    // over today: the walk would read past the end of both arrays, so the count is refused before
    // the walk starts, not by it.
    for ([_]u32{ 65, 100 }) |heads| {
        var past: Config = full;
        past.ple.head_count = heads;
        try expect_refuses(past, error.PleHeadCountInvalid);
    }

    var wide: Config = full;
    wide.ple.heads_per_ngram = 33;
    wide.ple.head_count = 66;
    try expect_refuses(wide, error.PleHeadCountInvalid);
}

test "a PLE head count its two factors do not derive is refused, and one they do is not" {
    // One head fewer and one head more than the 6 that the baseline's (3 - 1) * 3 derives. A count
    // bounded only by the two arrays' length lets both through.
    for ([_]u32{ 5, 7 }) |heads| {
        var off: Config = try hand_config();
        off.ple.head_count = heads;
        try expect_refuses(off, error.PleHeadCountMismatch);
    }

    const Shape = struct { ngram: u32, per_ngram: u32, heads: u32 };
    for ([_]Shape{
        .{ .ngram = 3, .per_ngram = 3, .heads = 6 },
        .{ .ngram = 2, .per_ngram = 6, .heads = 6 },
        .{ .ngram = 4, .per_ngram = 2, .heads = 6 },
        .{ .ngram = 3, .per_ngram = 4, .heads = 8 },
    }) |shape| {
        var derived: Config = try hand_config();
        derived.ple.ngram_size = shape.ngram;
        derived.ple.heads_per_ngram = shape.per_ngram;
        derived.ple.head_count = shape.heads;
        try validate(&derived);
    }

    var no_heads: Config = try hand_config();
    no_heads.ple.heads_per_ngram = 0;
    try expect_refuses(no_heads, error.PleHeadCountMismatch);

    // The widest `heads_per_ngram` a file can name: (3 - 1) * 4_294_967_295 is 8_589_934_590 heads,
    // a product a `u32` would wrap. Taken wide, it is compared, and cannot land on 6 by accident.
    var huge: Config = try hand_config();
    huge.ple.heads_per_ngram = std.math.maxInt(u32);
    try expect_refuses(huge, error.PleHeadCountMismatch);
}

test "a PLE head pair is bounded before its sum, at the bound and past it" {
    // The pair that ends exactly at the row index the gather addresses: `ple_head_range_max` minus
    // one, plus one row. A guard of `>=` on that sum refuses this config, which is not one row too
    // large.
    var at: Config = try hand_config();
    at.ple.head_offsets[0] = ple_head_range_max - 1;
    at.ple.head_vocab_sizes[0] = 1;
    try validate(&at);

    // One row past it, and each half past it on its own: the offset and the size are separate
    // conjuncts, so a guard that lost one of them is caught by the other config.
    var past_offset: Config = at;
    past_offset.ple.head_offsets[0] = ple_head_range_max;
    try expect_refuses(past_offset, error.PleHeadRangeInvalid);

    var past_size: Config = at;
    past_size.ple.head_vocab_sizes[0] = std.math.maxInt(u64);
    try expect_refuses(past_size, error.PleHeadRangeInvalid);

    // The pair whose sum wraps a `u64`: each half is bounded before the addition, so the answer is
    // an error rather than the `panic: integer overflow` an unguarded `offset + size` gives.
    var wrapped: Config = at;
    wrapped.ple.head_offsets[0] = std.math.maxInt(u64);
    try expect_refuses(wrapped, error.PleHeadRangeInvalid);

    // A head of no rows, refused by that conjunct alone: its offset, and its sum with a zero size,
    // both sit inside the bound. This is the pair that leaves `ple_rows_min` with no row at all.
    var empty: Config = try hand_config();
    empty.ple.head_vocab_sizes[0] = 0;
    try expect_refuses(empty, error.PleHeadRangeInvalid);
}

test "the PLE layer index is bounded by block_count, at it and past it" {
    const last: Config = try hand_config(); // layer 5 of 6 blocks, accepted by the baseline
    try validate(&last);

    var at_count: Config = last;
    at_count.ple.layers = 6; // `block_count` itself: the array of blocks has no slot 6
    try expect_refuses(at_count, error.PleLayerOutOfRange);

    var past: Config = last;
    past.ple.layers = 9;
    try expect_refuses(past, error.PleLayerOutOfRange);
}

test "the PLE n-gram size is refused outside the range the op implements, at both bounds" {
    for ([_]u32{ 0, 1, 9 }) |ngram| {
        var outside: Config = try hand_config();
        outside.ple.ngram_size = ngram;
        try expect_refuses(outside, error.PleNgramSizeInvalid);
    }
    const Shape = struct { ngram: u32, per_ngram: u32, heads: u32 };
    for ([_]Shape{
        .{ .ngram = 2, .per_ngram = 6, .heads = 6 },
        .{ .ngram = 8, .per_ngram = 3, .heads = 21 },
    }) |shape| { // both bounds of `ngram_size`, at them
        var inside: Config = try hand_config();
        inside.ple.ngram_size = shape.ngram;
        inside.ple.heads_per_ngram = shape.per_ngram;
        inside.ple.head_count = shape.heads;
        try validate(&inside);
    }
}

test "a PLE block with no conv taps or no per-layer width is refused, the taps first" {
    var no_taps: Config = try hand_config();
    no_taps.ple.conv_kernel = 0;
    try expect_refuses(no_taps, error.PleConvKernelZero);

    var no_width: Config = try hand_config();
    no_width.ple.embedding_length_per_layer_input = 0;
    try expect_refuses(no_width, error.PleEmbeddingLengthZero);

    // Both zero in one config: the conv guard is the first of the two, so it is the answer.
    var neither: Config = try hand_config();
    neither.ple.conv_kernel = 0;
    neither.ple.embedding_length_per_layer_input = 0;
    try expect_refuses(neither, error.PleConvKernelZero);

    // The other side of both bounds: one tap and one column are a window and an embedding.
    var thin: Config = try hand_config();
    thin.ple.conv_kernel = 1;
    thin.ple.embedding_length_per_layer_input = 1;
    try validate(&thin);
}

test "attention heads the KV heads do not tile are refused at each end and at a divisor of 0" {
    var uneven: Config = try hand_config();
    uneven.head_count = 5; // 2 KV heads tile no whole number of them
    try expect_refuses(uneven, error.HeadCountNotMultiple);

    var wider_kv: Config = try hand_config();
    wider_kv.head_count_kv = 3; // 3 KV heads tile no whole number of the 4 heads
    try expect_refuses(wider_kv, error.HeadCountNotMultiple);

    var no_kv: Config = try hand_config();
    no_kv.head_count_kv = 0; // a divisor of 0 tiles nothing, and divides nothing
    try expect_refuses(no_kv, error.HeadCountNotMultiple);

    var exact: Config = try hand_config();
    exact.head_count = 6;
    exact.head_count_kv = 3;
    try validate(&exact);
}

test "more experts used than the model holds is refused, the equal count is not" {
    var too_many: Config = try hand_config();
    too_many.expert_used_count = 6; // one past the model's 5
    try expect_refuses(too_many, error.TooManyExperts);

    var all: Config = try hand_config();
    all.expert_used_count = 5; // the count itself: using every expert is the model's business
    try validate(&all);
}

test "block_count not tiled by the full-attention interval is refused, an interval of 0 too" {
    var uneven: Config = try hand_config();
    uneven.block_count = 7; // the interval of 3 tiles no whole number of blocks
    try expect_refuses(uneven, error.BlockCountNotMultiple);

    var no_interval: Config = try hand_config();
    no_interval.full_attention_interval = 0;
    try expect_refuses(no_interval, error.BlockCountNotMultiple);

    var one_interval: Config = try hand_config();
    one_interval.full_attention_interval = 6; // one interval covering all 6 blocks
    try validate(&one_interval);
}

test "the three relations run before the PLE group, whichever of them breaks" {
    var heads_and_ple: Config = try hand_config();
    heads_and_ple.head_count = 5;
    heads_and_ple.ple.head_count = 100;
    heads_and_ple.ple.conv_kernel = 0;
    try expect_refuses(heads_and_ple, error.HeadCountNotMultiple);

    var experts_and_ple: Config = try hand_config();
    experts_and_ple.expert_used_count = 6;
    experts_and_ple.ple.ngram_size = 9;
    try expect_refuses(experts_and_ple, error.TooManyExperts);

    var tiling_and_ple: Config = try hand_config();
    tiling_and_ple.block_count = 7;
    tiling_and_ple.ple.layers = 9;
    try expect_refuses(tiling_and_ple, error.BlockCountNotMultiple);
}

test "the PLE guards refuse each other's neighbour, in the order validate runs them" {
    // Six junctions, one per pair of adjacent guards. Each config trips two guards and expects
    // the earlier one's error, which is the only input that tells the two orders apart.
    var lengths_and_ngram: Config = try hand_config();
    lengths_and_ngram.ple.conv_kernel = 0;
    lengths_and_ngram.ple.ngram_size = 9;
    try expect_refuses(lengths_and_ngram, error.PleConvKernelZero);

    var ngram_and_heads: Config = try hand_config();
    ngram_and_heads.ple.ngram_size = 9;
    ngram_and_heads.ple.head_count = 100;
    try expect_refuses(ngram_and_heads, error.PleNgramSizeInvalid);

    var arrays_and_derived: Config = try hand_config();
    arrays_and_derived.ple.head_count = 65; // past both arrays, and no (3 - 1) * 3 either
    try expect_refuses(arrays_and_derived, error.PleHeadCountInvalid);

    var derived_and_layer: Config = try hand_config();
    derived_and_layer.ple.heads_per_ngram = 30; // (3 - 1) * 30 = 60, not the 64 named here
    derived_and_layer.ple.head_count = ple_head_count_max; // at the arrays' length, so they pass
    derived_and_layer.ple.layers = 6; // `block_count`: refused by the layer guard, if it ran
    try expect_refuses(derived_and_layer, error.PleHeadCountMismatch);

    var heads_and_layer: Config = try hand_config();
    heads_and_layer.ple.head_count = 100;
    heads_and_layer.ple.layers = 6; // `block_count`: refused by the layer guard, if it ran
    try expect_refuses(heads_and_layer, error.PleHeadCountInvalid);

    var layer_and_ranges: Config = try hand_config();
    layer_and_ranges.ple.layers = 6;
    layer_and_ranges.ple.head_vocab_sizes[0] = 0; // refused by the range walk, if it ran
    try expect_refuses(layer_and_ranges, error.PleLayerOutOfRange);
}
```

## Appendix C: `src/model/testing.zig` (whole file, 542 lines)

```zig
//! The GGUF fixture every test of `config.zig` builds its `Config` on: one whole metadata-only
//! shard written by this repository's own writer `gguf/builder.zig`, with one entry per key of
//! `key_reads` and of `ple_key_reads`, plus the architecture key, the byte map that prices that
//! shard entry by entry, and the helpers that write it, vary it one key at a time, and read it
//! back. Each test declares its own `fixture_buffer_bytes` buffer and keeps it alive as long as
//! it holds the `File`: `gguf.parse` copies no bytes, so every key and string value it hands back
//! is a view into that buffer.
const std = @import("std");
const assert = std.debug.assert;

const gguf = @import("../gguf/file.zig");
const gguf_builder = @import("../gguf/builder.zig"); // test-only: the fixture writer
const gguf_metadata = @import("../gguf/metadata.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the padding rule
const gguf_header = @import("../gguf/header.zig"); // test-only: the header's own width

const config = @import("config.zig"); // the two read tables this fixture is built from

const Value = gguf_metadata.Value;
const Config = config.Config;
const key_reads = config.key_reads;
const ple_key_reads = config.ple_key_reads;
const ple_head_count_max = config.ple_head_count_max;
const rope_section_count = config.rope_section_count;
const ple_layer_count = config.ple_layer_count;

/// One metadata entry of the fixture: the key as a **literal**, and the value to write under it.
/// The literals are deliberate: sharing `key_reads` between this table and the reads above would
/// move a typo in a row to both sides at once, and every test below would still pass while the
/// real file's keys went unread.
pub const Spec = struct {
    key: []const u8,
    value: Value,
};

/// The fixture's entries, in file order: `general.architecture`, one row per key of `key_reads`,
/// and one row per key of `ple_key_reads`, holding the values dumped out of
/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, as `docs/ROADMAP.md` records them.
pub const fixture_specs = [_]Spec{
    .{ .key = "general.architecture", .value = .{ .string = "qwen4exp" } },
    .{ .key = "qwen4exp.block_count", .value = .{ .uint32 = 48 } },
    .{ .key = "qwen4exp.context_length", .value = .{ .uint32 = 262_144 } },
    .{ .key = "qwen4exp.embedding_length", .value = .{ .uint32 = 2_560 } },
    .{ .key = "qwen4exp.attention.head_count", .value = .{ .uint32 = 24 } },
    .{ .key = "qwen4exp.attention.head_count_kv", .value = .{ .uint32 = 2 } },
    .{ .key = "qwen4exp.attention.key_length", .value = .{ .uint32 = 256 } },
    .{ .key = "qwen4exp.attention.value_length", .value = .{ .uint32 = 256 } },
    .{ .key = "qwen4exp.attention.layer_norm_rms_epsilon", .value = .{ .float32 = 1e-6 } },
    .{ .key = "qwen4exp.rope.dimension_count", .value = .{ .uint32 = 64 } },
    .{ .key = "qwen4exp.rope.freq_base", .value = .{ .float32 = 1e7 } },
    .{ .key = "qwen4exp.expert_count", .value = .{ .uint32 = 512 } },
    .{ .key = "qwen4exp.expert_used_count", .value = .{ .uint32 = 10 } },
    .{ .key = "qwen4exp.expert_feed_forward_length", .value = .{ .uint32 = 640 } },
    .{ .key = "qwen4exp.expert_shared_feed_forward_length", .value = .{ .uint32 = 640 } },
    .{ .key = "qwen4exp.full_attention_interval", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.ssm.conv_kernel", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.ssm.state_size", .value = .{ .uint32 = 128 } },
    .{ .key = "qwen4exp.ssm.group_count", .value = .{ .uint32 = 16 } },
    .{ .key = "qwen4exp.ssm.time_step_rank", .value = .{ .uint32 = 48 } },
    .{ .key = "qwen4exp.ssm.inner_size", .value = .{ .uint32 = 6_144 } },
    .{ .key = "qwen4exp.hyper_connection.count", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.hyper_connection.low_rank", .value = .{ .uint32 = 320 } },
    .{ .key = "qwen4exp.attention.indexer.head_count", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.attention.indexer.key_length", .value = .{ .uint32 = 128 } },
    .{ .key = "qwen4exp.attention.indexer.top_k", .value = .{ .uint32 = 2_048 } },
    .{ .key = "qwen4exp.ple.ngram_size", .value = .{ .uint32 = 3 } },
    .{ .key = "qwen4exp.ple.heads_per_ngram", .value = .{ .uint32 = 8 } },
    .{ .key = "qwen4exp.ple.conv_kernel", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.ple.eos_token_id", .value = .{ .uint32 = 248_044 } },
    // What is written is the end-of-text id plus one, so the id read from this key and the id the
    // fallback substitutes can never be mistaken for each other.
    .{ .key = "qwen4exp.ple.image_token_id", .value = .{ .uint32 = 248_045 } },
    .{ .key = "qwen4exp.embedding_length_per_layer_input", .value = .{ .uint32 = 160 } },
};

/// One array row of the fixture: the key, and the file's own elements typed. They live in their
/// own table because `Value`'s array payload is raw bytes, while the element type of the row is
/// exactly what `get_int_array` guards.
const Array_spec = struct { key: []const u8, elements: Array_elements };
const Array_elements = union(enum) {
    int32_array: []const i32,
    uint64_array: []const u64,
};

/// The five array rows, in the order the reader asks for them. Every value is the value shard 1
/// of `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` holds there, read back with the
/// product's own parser.
pub const array_specs = [_]Array_spec{
    .{
        .key = "qwen4exp.rope.dimension_sections",
        .elements = .{ .int32_array = &.{ 11, 11, 10, 0 } },
    },
    .{ .key = "qwen4exp.ple.layers", .elements = .{ .int32_array = &.{1} } },
    .{
        .key = "qwen4exp.ple.layer_multipliers",
        .elements = .{ .uint64_array = &.{
            23_703_573_157_769,
            20_109_073_645_365,
            8_052_911_324_071,
        } },
    },
    .{
        .key = "qwen4exp.ple.head_offsets",
        .elements = .{ .uint64_array = &.{
            0,
            20_000_003,
            40_000_026,
            60_000_059,
            80_000_106,
            100_000_165,
            120_000_228,
            140_000_297,
            160_000_374,
            180_000_455,
            200_000_548,
            220_000_655,
            240_000_802,
            260_000_955,
            280_001_114,
            300_001_275,
        } },
    },
    .{
        .key = "qwen4exp.ple.head_vocab_sizes",
        .elements = .{ .uint64_array = &.{
            20_000_003,
            20_000_023,
            20_000_033,
            20_000_047,
            20_000_059,
            20_000_063,
            20_000_069,
            20_000_077,
            20_000_081,
            20_000_093,
            20_000_107,
            20_000_147,
            20_000_153,
            20_000_159,
            20_000_161,
            20_000_171,
        } },
    },
};

pub const Fixture = struct {
    omitted_key: ?[]const u8 = null,
    replaced_key: ?[]const u8 = null,
    replacement: Value = .{ .uint32 = 0 },
    replaced_key2: ?[]const u8 = null, // a second key: two broken relations in one file
    replacement2: Value = .{ .uint32 = 0 },
    added_key: ?[]const u8 = null, // a key the table above does not hold, written after its rows
    added_value: Value = .{ .uint32 = 0 },
    // One row of `array_specs` written differently from the file: `broken_array_key` names the
    // row and `broken_array` says how -- the type its elements are, their count, or the value of
    // one element this runtime has to address.
    broken_array_key: ?[]const u8 = null,
    broken_array: Broken_array = .{ .element_count = 0 },
    broken_array_key2: ?[]const u8 = null,
    broken_array2: Broken_array = .{ .element_count = 0 },
};

/// How `broken_array_key`'s row differs from the file's. `element_at`'s value is `i64` so a test
/// can write a negative layer index as easily as a row index past the bound; the row's own type
/// bounds it.
const Broken_array = union(enum) {
    wrong_element_type, // the count the key prices, at the other array type's width
    element_type_at_count: u64, // that other type, at exactly this many elements
    element_count: u64, // exactly this many elements, whatever the file's counts imply
    element_at: Element_at, // the file's own elements, one of them rewritten
};

const Element_at = struct { index: u64, value: i64 };

/// The fixture declares no tensors, so it has no data section: `finish` only pads.
const no_data: []const u8 = &.{};

/// Scratch space for one fixture. Units: bytes. Larger than the file on purpose: `finish` returns
/// the exact prefix, so the slack never reaches a test.
pub const fixture_buffer_bytes: u64 = 3_072;

/// Bytes of the fixture's GGUF header. Units: bytes -- the 24 `gguf/header.zig` declares as
/// `header_size_bytes` and its `parse` reads.
const fixture_header_bytes: u64 = gguf_header.header_size_bytes;

/// Test helper: bytes one `fixture_specs` row costs `write_entry`: the key's 8-byte length prefix
/// and its bytes, the value's 4-byte type id, and the value at its own width. The `array` tag is
/// the one the fixture never writes and `write_entry` refuses, so it is refused here too. The
pub fn spec_bytes(spec: Spec) u64 {
    const value: u64 = switch (spec.value) {
        .uint8, .int8, .bool => 1,
        .uint16, .int16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64 => 8,
        .string => |v| 8 + @as(u64, v.len),
        .array => unreachable, // no `Config` key holds an array, here or in `write_entry`
    };
    assert(value >= 1); // no GGUF value is zero bytes, so no entry is only its key
    return 8 + @as(u64, spec.key.len) + 4 + value;
}

/// Test helper: the `fixture_specs` row written under `key`, so a test that drops or lengthens
pub fn spec_row(key: []const u8) Spec {
    var found: ?Spec = null;
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) found = spec;
    }
    assert(found != null); // Precondition: the caller names a key the table holds
    return found.?;
}

/// Test helper: bytes one `array_specs` row costs `write_entry`: the row's key as `spec_bytes`
/// prices it, plus the array's own head -- the element type's 4-byte id and the 8-byte element
fn array_spec_bytes(spec: Array_spec) u64 {
    const elements: u64 = switch (spec.elements) {
        .int32_array => |values| 4 * @as(u64, values.len),
        .uint64_array => |values| 8 * @as(u64, values.len),
    };
    // A row with no elements still costs its key and the two heads.
    return 8 + @as(u64, spec.key.len) + 4 + gguf_metadata.array_header_size_bytes + elements;
}

/// Test helper: how many elements the fixture writes under `key`. The two index arrays are as
/// long as the field they fill, whatever the file says; the three PLE value arrays are as long as
/// the counts this fixture writes, because that is what a real file does: the reference prices
/// `layer_multipliers` at `ple_ngram_size` and the two per-head arrays at the head count it
/// derives, in `llama_model_qwen4exp::load_arch_hparams`. A test that moves a PLE count therefore
fn array_element_count(key: []const u8, ngram_written: u64, head_count_written: u64) u64 {
    if (std.mem.eql(u8, key, "qwen4exp.rope.dimension_sections")) return rope_section_count;
    if (std.mem.eql(u8, key, "qwen4exp.ple.layers")) return ple_layer_count;
    if (std.mem.eql(u8, key, "qwen4exp.ple.layer_multipliers")) return ngram_written;
    return head_count_written; // the two per-head arrays, one element per derived head
}

/// The longest array row the fixture ever writes: a file whose PLE head count passes the bound is
/// refused before its arrays are read. Units: elements.
const array_elements_max: u64 = ple_head_count_max;

comptime {
    assert(rope_section_count <= array_elements_max);
    assert(ple_layer_count <= array_elements_max);
}

/// Test helper: the value an element of a row of the wrong element type carries. Such a row's
/// elements come from the scratch of the other width, which this row never wrote, so they are set
const fixture_unwritten_i32: i32 = std.math.maxInt(i32);
const fixture_unwritten_u64: u64 = std.math.maxInt(u64);

/// Test helper: the elements of `spec` as this fixture writes them -- the row's own values, its
/// one repeated to reach `count` or its tail dropped to stop there, and `broken` rewriting the
fn array_elements_for(
    spec: Array_spec,
    count: u64,
    broken: ?Broken_array,
    int32_scratch: []i32,
    uint64_scratch: []u64,
) Array_elements {
    assert(count <= array_elements_max); // Precondition: a row the table bounds, or a test's count
    for (array_specs) |row| {
        switch (row.elements) {
            .int32_array => |values| for (values) |value| assert(value != fixture_unwritten_i32),
            .uint64_array => |values| for (values) |value| assert(value != fixture_unwritten_u64),
        }
    }
    const at: ?Element_at = if (broken != null and broken.? == .element_at)
        broken.?.element_at
    else
        null;
    if (broken != null and
        (broken.? == .wrong_element_type or broken.? == .element_type_at_count))
    {
        switch (spec.elements) {
            .int32_array => {
                @memset(uint64_scratch, fixture_unwritten_u64);
                return .{ .uint64_array = uint64_scratch[0..count] };
            },
            .uint64_array => {
                @memset(int32_scratch, fixture_unwritten_i32);
                return .{ .int32_array = int32_scratch[0..count] };
            },
        }
    }
    return switch (spec.elements) {
        .int32_array => |values| blk: {
            assert(values.len >= 1); // Precondition: a row of the table has something to repeat
            for (0..count) |index| {
                int32_scratch[index] = values[@min(index, values.len - 1)];
            }
            if (at) |element| {
                assert(element.index < count); // Precondition: the test names an element it holds
                assert(element.value >= std.math.minInt(i32)); // both halves, or `@intCast` traps
                assert(element.value <= std.math.maxInt(i32));
                int32_scratch[element.index] = @intCast(element.value);
            }
            break :blk .{ .int32_array = int32_scratch[0..count] };
        },
        .uint64_array => |values| blk: {
            assert(values.len >= 1); // Precondition: a row of the table has something to repeat
            for (0..count) |index| {
                uint64_scratch[index] = values[@min(index, values.len - 1)];
            }
            if (at) |element| {
                assert(element.index < count); // Precondition: the test names an element it holds
                assert(element.value >= 0); // Precondition: a `uint64` row from a signed value
                uint64_scratch[element.index] = @intCast(element.value);
            }
            break :blk .{ .uint64_array = uint64_scratch[0..count] };
        },
    };
}

/// Test helper: the `uint32` the table itself holds under `key`, before any replacement. The two
pub fn table_u32(key: []const u8) u32 {
    for (fixture_specs) |spec| {
        if (!std.mem.eql(u8, spec.key, key)) continue;
        assert(spec.value == .uint32); // Precondition: the row named is a `uint32` one
        return spec.value.uint32;
    }
    unreachable; // Precondition: the caller names a key the table holds
}

/// Where the fixture's entries end: the header plus one entry per row of `fixture_specs` and of
pub const fixture_infos_end: u64 = blk: {
    var total: u64 = fixture_header_bytes;
    for (fixture_specs) |spec| total += spec_bytes(spec);
    for (array_specs) |spec| total += array_spec_bytes(spec);
    break :blk total;
};

/// The whole fixture: `fixture_infos_end` rounded up to the alignment `finish` pads to. Units:
pub const fixture_bytes: u64 =
    gguf_tensor_info.data_start(fixture_infos_end, gguf.alignment_default);

const fixture_entry_count: u64 = fixture_specs.len + array_specs.len;

comptime {
    assert(fixture_infos_end < fixture_buffer_bytes); // The scratch space holds the entries.
    assert(fixture_bytes >= fixture_infos_end); // Padded up, never down ...
    assert(fixture_bytes - fixture_infos_end < gguf.alignment_default);
    // The fixture holds one entry per key this file reads, plus the architecture key: a row
    // added to one table and not the other trips here rather than in every test below.
    assert(@as(u64, fixture_specs.len) == @as(u64, key_reads.len) + 1 +
        @as(u64, ple_key_reads.len) - arrays_named_by_reads);
    assert(std.mem.eql(u8, key_reads[key_reads.len - 1].field, "ple"));
    @setEvalBranchQuota(10_000);
    for (key_reads) |read| {
        assert(has_fixture_key(read.key)); // every key `from_metadata` asks for is in the fixture
    }
    for (ple_key_reads) |read| {
        assert(has_fixture_key(read.key)); // and the same for the PLE group's keys
    }
    assert(arrays_named_by_reads == 2); // which rows those are, not merely how many
}

/// Array rows whose key one of the two read tables names: the RoPE sections row, and the PLE gate
/// key. The rest are read inside `read_ple`, so they have no `Key_read` row of their own. Units:
pub const arrays_named_by_reads: u64 = blk: {
    var count: u64 = 0;
    for (array_specs) |spec| {
        if (names_key(spec.key)) count += 1;
    }
    break :blk count;
};

/// Test helper: does one of the two fixture tables hold `key`?
pub fn has_fixture_key(key: []const u8) bool {
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) return true;
    }
    for (array_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) return true;
    }
    return false;
}

/// Test helper: does one of the two read tables ask for `key`?
fn names_key(key: []const u8) bool {
    for (key_reads) |read| {
        if (std.mem.eql(u8, read.key, key)) return true;
    }
    for (ple_key_reads) |read| {
        if (std.mem.eql(u8, read.key, key)) return true;
    }
    return false;
}

/// Test helper: does the fixture name `name` with its optional key? `null` names nothing, so
fn matches(name: []const u8, wanted: ?[]const u8) bool {
    const key: []const u8 = wanted orelse return false;
    return std.mem.eql(u8, name, key);
}

/// Test helper: one fixture entry, whichever of the 13 `Value` tags it carries -- which is what
fn write_entry(
    builder: *gguf_builder.Builder,
    key: []const u8,
    value: Value,
) gguf_builder.Error!void {
    const before: u64 = builder.position;
    comptime {
        assert(@typeInfo(Value).@"union".field_names.len == 13);
    }
    switch (value) {
        .uint8 => |v| try builder.add_int(key, u8, v),
        .int8 => |v| try builder.add_int(key, i8, v),
        .uint16 => |v| try builder.add_int(key, u16, v),
        .int16 => |v| try builder.add_int(key, i16, v),
        .uint32 => |v| try builder.add_int(key, u32, v),
        .int32 => |v| try builder.add_int(key, i32, v),
        .uint64 => |v| try builder.add_int(key, u64, v),
        .int64 => |v| try builder.add_int(key, i64, v),
        .float32 => |v| try builder.add_f32(key, v),
        .float64 => |v| try builder.add_f64(key, v),
        .bool => |v| try builder.add_bool(key, v),
        .string => |v| try builder.add_string(key, v),
        .array => unreachable, // an array entry comes from `array_specs`, with its elements typed
    }
    assert(builder.position > before); // Something landed.
    assert(builder.position - before >= 8 + @as(u64, key.len));
}

/// Test helper: one row of `array_specs`, written with its elements' own width and type id. The
pub fn write_array_entry(
    builder: *gguf_builder.Builder,
    key: []const u8,
    elements: Array_elements,
) gguf_builder.Error!void {
    const before: u64 = builder.position;
    switch (elements) {
        .int32_array => |values| try builder.add_int_array(key, i32, values),
        .uint64_array => |values| try builder.add_int_array(key, u64, values),
    }
    assert(builder.position - before == array_spec_bytes(.{ .key = key, .elements = elements }));
}

/// Test helper: the fixture's bytes -- the entries of `fixture_specs` and `array_specs` (minus
/// `omitted_key`, with `replacement` under `replaced_key`, `replacement2` under `replaced_key2`,
/// and one `array_specs` row broken in place), no tensor infos, padding to the default alignment,
pub fn build_fixture(buffer: []u8, fixture: Fixture) gguf_builder.Error![]const u8 {
    assert(@as(u64, buffer.len) == fixture_buffer_bytes); // Precondition: sized scratch.

    var entries: u64 = 0;
    for (fixture_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        entries += 1;
    }
    for (array_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        entries += 1;
    }
    entries += @as(u64, @intFromBool(fixture.added_key != null));
    assert(entries == fixture_entry_count - @as(u64, @intFromBool(fixture.omitted_key != null)) +
        @as(u64, @intFromBool(fixture.added_key != null)));

    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 0, entries);
    var ngram_written: u64 = table_u32("qwen4exp.ple.ngram_size");
    var heads_written: u64 = table_u32("qwen4exp.ple.heads_per_ngram");
    for (fixture_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        var value: Value = spec.value;
        if (matches(spec.key, fixture.replaced_key)) value = fixture.replacement;
        if (matches(spec.key, fixture.replaced_key2)) value = fixture.replacement2;
        if (value == .uint32 and std.mem.eql(u8, spec.key, "qwen4exp.ple.ngram_size")) {
            ngram_written = value.uint32;
        }
        if (value == .uint32 and std.mem.eql(u8, spec.key, "qwen4exp.ple.heads_per_ngram")) {
            heads_written = value.uint32;
        }
        const before: u64 = builder.position;
        try write_entry(&builder, spec.key, value);
        assert(builder.position - before == spec_bytes(.{ .key = spec.key, .value = value }));
    }
    try write_array_entries(&builder, fixture, ngram_written, heads_written);
    if (fixture.added_key) |key| {
        const at: u64 = builder.position;
        try write_entry(&builder, key, fixture.added_value);
        assert(builder.position - at == spec_bytes(.{ .key = key, .value = fixture.added_value }));
    }
    assert(builder.metadata_written == entries);
    const plain_file = fixture.omitted_key == null and fixture.replaced_key == null and
        fixture.replaced_key2 == null and fixture.broken_array_key == null and
        fixture.broken_array_key2 == null and fixture.added_key == null; // and the key it adds
    if (plain_file) {
        assert(builder.position == fixture_infos_end);
    }
    return builder.finish(gguf.alignment_default, no_data);
}

/// Test helper: the `array_specs` rows, written after the scalar entries.
fn write_array_entries(
    builder: *gguf_builder.Builder,
    fixture: Fixture,
    ngram_written: u64,
    heads_written: u64,
) gguf_builder.Error!void {
    var head_count_written: u64 = 0;
    if (ngram_written != 0) {
        head_count_written = @min((ngram_written - 1) * heads_written, array_elements_max);
    }
    var int32_scratch: [array_elements_max]i32 = undefined;
    var uint64_scratch: [array_elements_max]u64 = undefined;
    for (array_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        var count: u64 = array_element_count(spec.key, ngram_written, head_count_written);
        var broken: ?Broken_array = null;
        assert(fixture.broken_array_key == null or fixture.broken_array_key2 == null or
            !std.mem.eql(u8, fixture.broken_array_key.?, fixture.broken_array_key2.?));
        if (matches(spec.key, fixture.broken_array_key2)) {
            broken = fixture.broken_array2;
        }
        if (matches(spec.key, fixture.broken_array_key)) {
            broken = fixture.broken_array;
            if (fixture.broken_array == .element_count) {
                count = fixture.broken_array.element_count;
            }
            if (fixture.broken_array == .element_type_at_count) {
                count = fixture.broken_array.element_type_at_count;
            }
        }
        const elements: Array_elements =
            array_elements_for(spec, count, broken, &int32_scratch, &uint64_scratch);
        try write_array_entry(builder, spec.key, elements);
    }
}

/// Test helper: the fixture, built and parsed by `gguf.zig` itself, so `from_metadata` gets a
/// real `File` and not a hand-made one. The caller owns the buffer and deinits the file:
pub fn parse_fixture(allocator: std.mem.Allocator, buffer: []u8, fixture: Fixture) !gguf.File {
    const bytes: []const u8 = try build_fixture(buffer, fixture);
    const dropped: u64 = @as(u64, @intFromBool(fixture.omitted_key != null));
    const added: u64 = @as(u64, @intFromBool(fixture.added_key != null)); // the one entry added
    assert(@as(u64, bytes.len) < fixture_buffer_bytes); // A prefix, never the whole buffer.
    const plain_bytes = fixture.omitted_key == null and fixture.replaced_key == null and
        fixture.replaced_key2 == null and fixture.broken_array_key == null and
        fixture.broken_array_key2 == null and fixture.added_key == null;
    if (plain_bytes) {
        assert(@as(u64, bytes.len) == fixture_bytes);
    }
    const file: gguf.File = try gguf.parse(allocator, bytes);
    assert(@as(u64, file.entries.len) + dropped == fixture_entry_count + added);
    return file;
}
```

## Appendix D: `src/model/weights.zig` (whole file, 676 lines)

```zig
//! Bind a layer's weights by name. A model block is found by name, never by index: every
//! `blk.<n>.*` and model-level name is looked up in the parsed tensor table, and its four stored
//! dimensions compared with the shape `model/config.zig` prices. No tensor byte is read on the way.
//! A shape mismatch is an error, never a fallback, and `Binder.trace` names the tensor that failed
//! and the layer it was looked for at. Ported from src/models/qwen4exp.cpp,
//! `llama_model_qwen4exp::load_arch_tensors`.

const std = @import("std");
const assert = std.debug.assert;

const model_config = @import("config.zig");
// test-only: the writer the fixtures build with
const gguf_model_files = @import("../gguf/model_files.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // the width of a stored dimension

const Config = model_config.Config;
const ModelFiles = gguf_model_files.ModelFiles;
const Tensor = gguf_model_files.Tensor;

/// One tensor's stored shape, the four slots a GGUF tensor info holds; an unused slot stays 1.
pub const Dims = [gguf_tensor_info.dimension_count_max]u64;

const name_bytes_max: u64 = 64;

/// Every per-block name sits behind this prefix; a model-level name does not.
const layer_prefix: []const u8 = "blk.";

/// The `layer` a model-level tensor's refusal carries: no block owns it.
pub const layer_none: u32 = std.math.maxInt(u32);

comptime {
    // Sized for the longest name `name_of` can build, and small enough to sit inside one Binder.
    assert(name_bytes_max > layer_prefix.len + 10 + 1 + "ffn_gate_inp_shexp.weight".len);
    assert(name_bytes_max > "per_layer_token_embd.weight".len); // the longest model-level name
    assert(name_bytes_max <= 4096); // a buffer inside one Binder, not a heap allocation
}

/// Why a binding stopped: a name the checkpoint does not write, a shape that is not the config's,
/// a shape the config prices outside what a tensor can hold, and a PLE layer that is also a
/// full-attention layer. `derived` runs `model/config.zig`'s `validate` first, so that file's
/// refusals name the count that failed, not a binder's own.
pub const Error = error{
    MissingTensor,
    WrongShape,
    ShapeOutOfRange,
    PleLayerIsAttention,
} || model_config.Error;

/// What the last lookup refused, filled by `refuse` and read by the caller that reports the error.
pub const Trace = struct {
    name: [name_bytes_max]u8 = undefined,
    name_length: u64 = 0,
    layer: u32 = layer_none,
    expected: Dims = @splat(0),
    found: Dims = @splat(0),

    /// The refused name, as far as the buffer holds it.
    pub fn name_of(self: *const Trace) []const u8 {
        return self.name[0..self.name_length];
    }
};

/// The four hyper-connection tensors of one mix. The stored shapes are the checkpoint's: `norm`
/// holds `hc * embedding_length` values in one column, not the width `build_hc_mix` gives it.
pub const Hc_mix = struct {
    norm: Tensor,
    down: Tensor,
    up: Tensor,
    inject: Tensor,
};

/// A recurrent block's mixer: the DeltaNet tensors written under `attn_*` and `ssm_*`.
pub const Delta_net = struct {
    qkv: Tensor,
    gate: Tensor,
    conv: Tensor,
    dt_bias: Tensor,
    alpha: Tensor,
    beta: Tensor,
    a: Tensor,
    norm: Tensor,
    out: Tensor,
};

/// A full-attention block's mixer: the attention projections and the four-factor indexer's.
pub const Attention = struct {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    index_q: Tensor,
    index_k: Tensor,
    index_q_norm: Tensor,
    index_k_norm: Tensor,
};

/// The MoE FFN: the router, the shared expert's three, and the stacked experts' three.
pub const Ffn = struct {
    router: Tensor,
    gate_bias: Tensor,
    gate_exps: Tensor,
    up_exps: Tensor,
    down_exps: Tensor,
    gate_shexp: Tensor,
    up_shexp: Tensor,
    down_shexp: Tensor,
};

/// The PLE injection of one layer: its two projections, three norms and short causal convolution.
pub const Ple_mix = struct {
    key: Tensor,
    value: Tensor,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    conv: Tensor,
};

/// Which mixer a layer runs, the same two kinds `model/config.zig`'s `layer_kind` names.
pub const Mixer = union(model_config.Layer_kind) {
    delta_net: Delta_net,
    attention: Attention,
};

/// One model block: the two hyper-connection mixes, the mixer, the FFN, and the PLE injection.
pub const Layer = struct {
    index: u32,
    kind: model_config.Layer_kind,
    hc_attn: Hc_mix,
    hc_ffn: Hc_mix,
    mixer: Mixer,
    ffn: Ffn,
    ple: ?Ple_mix,
};

/// The tensors that are not inside a block. `output` is `token_embd` when the checkpoint leaves
/// `output.weight` out, and `output_tied` says that happened; the two are then the same view.
/// `per_layer_token_embd` is null exactly when `config.ple.head_count` is 0.
pub const Model = struct {
    token_embd: Tensor,
    output: Tensor,
    hc_head_norm: Tensor,
    hc_head_down: Tensor,
    hc_head_up: Tensor,
    per_layer_token_embd: ?Tensor,
    output_tied: bool,
};

/// Dimensions the names are priced from, computed from `Config` once per bind.
pub const Derived = struct {
    n_embd: u64,
    hc: u64,
    hc_dim: u64,
    hc_lr: u64,
    key_len: u64,
    value_len: u64,
    attn_q_columns: u64,
    attn_kv_columns: u64,
    attn_v_columns: u64,
    attn_out_rows: u64,
    index_key_len: u64,
    indexer_heads: u64,
    index_q_columns: u64,
    conv_columns: u64,
    value_dim: u64,
    state_size: u64,
    time_step_rank: u64,
    conv_kernel: u64,
    expert_count: u64,
    ff_expert: u64,
    ff_shared: u64,
    /// The first dimension of `per_layer_token_embd.weight`: the row width the config's
    /// `embedding_length_per_layer_input` prices. The `blk.N.ple_*` tensors are `hc_dim` wide
    ple_dim: u64,
    ple_conv_kernel: u64,
    ple_rows_min: u64,
};

/// How many `Tensor` fields `S` declares; each bind function asserts its lookups against it.
pub fn tensor_field_count(comptime S: type) u64 {
    const info = @typeInfo(S).@"struct";
    var count: u64 = 0;
    inline for (info.field_types) |field_type| {
        if (field_type == Tensor) count += 1;
    }
    return count;
}

/// A view of one model's tensors, found by name. `bind_model` once, `bind_layer` per layer.
pub const Binder = struct {
    files: *const ModelFiles,
    config: *const Config,
    trace: Trace = .{},
    name_buffer: [name_bytes_max]u8 = undefined,
    tensors_bound: u64 = 0,

    pub fn init(files: *const ModelFiles, config: *const Config) Binder {
        return .{ .files = files, .config = config };
    }

    /// The refused `name`, its `layer`, and the two shapes, in `trace`; then `reason`.
    fn refuse(
        self: *Binder,
        name: []const u8,
        layer: u32,
        reason: Error,
        expected: Dims,
        found: Dims,
    ) Error {
        assert(@as(u64, name.len) <= name_bytes_max); // the trace copies the whole name
        self.trace.name_length = @intCast(name.len);
        self.trace.layer = layer;
        self.trace.expected = expected;
        self.trace.found = found;
        @memcpy(self.trace.name[0..name.len], name);
        assert(std.mem.eql(u8, self.trace.name_of(), name)); // the refused name is stored
        return reason;
    }

    /// The name of `suffix` under `layer` -- `blk.<layer>.<suffix>`, or `suffix` alone at
    /// `layer_none`. The answer's name views the shard's bytes, never this reused buffer.
    fn name_of(self: *Binder, layer: u32, comptime suffix: []const u8) []const u8 {
        if (layer == layer_none) return suffix; // a model-level name is the suffix itself
        const built: []const u8 = std.fmt.bufPrint(
            &self.name_buffer,
            "{s}{d}.{s}",
            .{ layer_prefix, layer, suffix },
        ) catch unreachable; // the `comptime` block above prices the longest name this can build
        assert(std.mem.startsWith(u8, built, layer_prefix)); // the prefix opens every block's name
        assert(built.len > suffix.len); // and it is real bytes, not a forgotten argument
        return built;
    }

    /// One lookup. `rows_slot` is the slot whose value the file chooses rather than the config --
    /// the row count of an embedding -- and must be at least `expected[rows_slot]`; `null` prices
    /// every slot.
    fn lookup(
        self: *Binder,
        layer: u32,
        comptime suffix: []const u8,
        expected: Dims,
        rows_slot: ?u64,
    ) Error!Tensor {
        const name: []const u8 = self.name_of(layer, suffix);
        const found: Tensor = gguf_model_files.find_tensor(self.files, name) orelse
            return self.refuse(name, layer, error.MissingTensor, expected, @splat(0));
        assert(std.mem.eql(u8, found.info.name, name)); // the answer is the name that was asked for
        const actual: Dims = found.info.dimensions;
        for (0..expected.len) |slot| {
            const index: u64 = @intCast(slot);
            if (rows_slot != null and rows_slot.? == index) {
                if (actual[index] < expected[index]) {
                    return self.refuse(name, layer, error.WrongShape, expected, actual);
                }
                continue;
            }
            if (actual[index] != expected[index]) {
                return self.refuse(name, layer, error.WrongShape, expected, actual);
            }
        }
        self.tensors_bound += 1;
        return found;
    }

    /// A tensor whose every stored dimension the config prices.
    fn require(self: *Binder, layer: u32, comptime leaf: []const u8, dims: Dims) Error!Tensor {
        return self.lookup(layer, leaf, dims, null);
    }

    /// A tensor whose second stored dimension is the file's own row count: at least `expected[1]`.
    fn require_rows(self: *Binder, layer: u32, comptime leaf: []const u8, dims: Dims) Error!Tensor {
        return self.lookup(layer, leaf, dims, 1);
    }

    /// The dimensions the names are priced from. `model/config.zig`'s `validate` runs before the
    /// first price below, and then this refuses a count that is a valid config number but no valid
    /// dimension (`ShapeOutOfRange`).
    pub fn derived(self: *const Binder) Error!Derived {
        try model_config.validate(self.config);
        var out: Derived = .{
            .n_embd = 0,
            .hc = 0,
            .hc_dim = 0,
            .hc_lr = 0,
            .key_len = 0,
            .value_len = 0,
            .attn_q_columns = 0,
            .attn_kv_columns = 0,
            .attn_v_columns = 0,
            .attn_out_rows = 0,
            .index_key_len = 0,
            .indexer_heads = 0,
            .index_q_columns = 0,
            .conv_columns = 0,
            .value_dim = 0,
            .state_size = 0,
            .time_step_rank = 0,
            .conv_kernel = 0,
            .expert_count = 0,
            .ff_expert = 0,
            .ff_shared = 0,
            .ple_dim = 0,
            .ple_conv_kernel = 0,
            .ple_rows_min = 0,
        };
        try self.price_stream(&out);
        try self.price_attention(&out);
        try self.price_delta_net(&out);
        try self.price_experts(&out);
        try self.price_ple(&out);
        return out;
    }

    /// The residual stream's width, the mix's count and low rank, and their product `hc_dim`.
    fn price_stream(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        out.n_embd = try dimension_range(@intCast(config.embedding_length));
        out.hc = try dimension_range(@intCast(config.hyper_connection_count));
        out.hc_lr = try dimension_range(@intCast(config.hyper_connection_low_rank));
        out.hc_dim = try product(out.hc, out.n_embd);
    }

    /// The full-attention mixer's shapes: head lengths, their projections, and the indexer's.
    fn price_attention(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        out.key_len = try dimension_range(@intCast(config.attention_key_length));
        out.value_len = try dimension_range(@intCast(config.attention_value_length));
        const heads: u64 = try dimension_range(@intCast(config.head_count));
        const heads_kv: u64 = try dimension_range(@intCast(config.head_count_kv));
        out.attn_out_rows = try product(heads, out.key_len);
        out.attn_q_columns = try product(out.attn_out_rows, 2); // `attn_q` holds `q` and `gate`
        out.attn_kv_columns = try product(heads_kv, out.key_len);
        out.attn_v_columns = try product(heads_kv, out.value_len);
        out.index_key_len = try dimension_range(@intCast(config.indexer_key_length));
        const index_heads: u64 = try dimension_range(@intCast(config.indexer_head_count));
        out.indexer_heads = index_heads;
        out.index_q_columns = try product(index_heads, out.index_key_len);
    }

    /// The recurrent mixer's shapes: DeltaNet state width and rank, conv window, conv channels.
    fn price_delta_net(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        out.state_size = try dimension_range(@intCast(config.ssm_state_size));
        out.time_step_rank = try dimension_range(@intCast(config.ssm_time_step_rank));
        out.conv_kernel = try dimension_range(@intCast(config.ssm_conv_kernel));
        const groups: u64 = try dimension_range(@intCast(config.ssm_group_count));
        const key_dim: u64 = try product(out.state_size, groups);
        out.value_dim = try product(out.state_size, out.time_step_rank);
        out.conv_columns = try dimension_range(try product(2, key_dim) + out.value_dim);
    }

    /// The MoE FFN's shapes: the router's expert count and the two stacked-expert widths.
    fn price_experts(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        out.expert_count = try dimension_range(@intCast(config.expert_count));
        out.ff_expert = try dimension_range(@intCast(config.expert_feed_forward_length));
        out.ff_shared = try dimension_range(@intCast(config.expert_shared_feed_forward_length));
    }

    /// The PLE shapes: the per-layer table's width and conv taps, and its least row count.
    fn price_ple(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        // A config that declares no PLE block leaves the group at zero and prices neither count.
        if (config.ple.head_count != 0) {
            out.ple_dim = try dimension_range(config.ple.embedding_length_per_layer_input);
            out.ple_conv_kernel = try dimension_range(config.ple.conv_kernel);
        }
        out.ple_rows_min = ple_rows_min(config);
        assert(out.ple_rows_min >= 1 or config.ple.head_count == 0); // the head walk found its rows
    }

    /// The model-level tensors. `token_embd` is bound first: its own row count prices `output`.
    pub fn bind_model(self: *Binder) Error!Model {
        const before: u64 = self.tensors_bound;
        const d: Derived = try self.derived();
        const token_embd: Tensor = try self.require_rows(
            layer_none,
            "token_embd.weight",
            .{ d.n_embd, 1, 1, 1 },
        );
        const vocab: Dims = token_embd.info.dimensions;
        const found: Error!Tensor = self.require(layer_none, "output.weight", vocab);
        const output: Tensor = found catch |err| switch (err) {
            error.MissingTensor => token_embd, // the tied case: the embedding doubles as the output
            else => |e| return e,
        };
        const ple_table: ?Tensor = try self.bind_ple_table(&d);
        const model: Model = .{
            .token_embd = token_embd,
            .output = output,
            .hc_head_norm = try self.require(
                layer_none,
                "output_hc_norm.weight",
                .{ d.hc_dim, 1, 1, 1 },
            ),
            .hc_head_down = try self.require(
                layer_none,
                "output_hc_down.weight",
                .{ d.hc_dim, d.hc_lr, 1, 1 },
            ),
            .hc_head_up = try self.require(
                layer_none,
                "output_hc_up.weight",
                .{ d.hc_lr, d.hc_dim, 1, 1 },
            ),
            .per_layer_token_embd = ple_table,
            .output_tied = gguf_model_files.find_tensor(self.files, "output.weight") == null,
        };
        const optional: u64 = @intFromBool(self.config.ple.head_count != 0);
        // a tied `output` reuses `token_embd`'s view, so one fewer name was bound
        const tied: u64 = @intFromBool(model.output_tied);
        const bound: u64 = tensor_field_count(Model) + optional - tied;
        assert(self.tensors_bound - before == bound); // Postcondition: every lookup is counted
        assert(model.output_tied == std.mem.eql(u8, model.output.info.name, "token_embd.weight"));
        assert(model.hc_head_down.info.dimensions[0] == model.hc_head_up.info.dimensions[1]);
        return model;
    }

    /// `per_layer_token_embd.weight`, priced at the least row count a block's PLE heads ask for.
    fn bind_ple_table(self: *Binder, d: *const Derived) Error!?Tensor {
        if (self.config.ple.head_count == 0) return null; // the config says whether one exists
        return try self.require_rows(
            layer_none,
            "per_layer_token_embd.weight",
            .{ d.ple_dim, d.ple_rows_min, 1, 1 },
        );
    }

    /// The tensors of block `layer`, its kind taken from the config's interval. Refuses
    /// `PleLayerIsAttention` when the config injects PLE at a full-attention layer.
    pub fn bind_layer(self: *Binder, layer: u32) Error!Layer {
        const before: u64 = self.tensors_bound;
        const d: Derived = try self.derived();
        // a zero interval makes `is_full_attention` answer `false`; `from_metadata` refused that.
        const full: bool = model_config.is_full_attention(self.config, layer);
        if (self.config.ple.head_count != 0 and model_config.injects_ple(self.config, layer) and
            full) return error.PleLayerIsAttention;
        const ple_present: bool = self.config.ple.head_count != 0 and
            model_config.injects_ple(self.config, layer);
        const layer_struct: Layer = .{
            .index = layer,
            .kind = if (full) .attention else .delta_net,
            .hc_attn = try self.bind_hc(layer, &d, "attn"),
            .hc_ffn = try self.bind_hc(layer, &d, "ffn"),
            .mixer = if (full)
                .{ .attention = try self.bind_attention(layer, &d) }
            else
                .{ .delta_net = try self.bind_delta_net(layer, &d) },
            .ffn = try self.bind_ffn(layer, &d),
            .ple = if (ple_present) try self.bind_ple_mix(layer, &d) else null,
        };
        var bound: u64 = 2 * tensor_field_count(Hc_mix) + tensor_field_count(Ffn);
        bound += if (full) tensor_field_count(Attention) else tensor_field_count(Delta_net);
        bound += if (ple_present) tensor_field_count(Ple_mix) else 0;
        assert(self.tensors_bound - before == bound); // Postcondition: every field above was bound
        assert(layer_struct.index == layer); // and the struct says which block it is
        assert(layer_struct.hc_attn.inject.info.dimensions[1] ==
            layer_struct.hc_ffn.inject.info.dimensions[1]); // the two mixes hold the same streams
        return layer_struct;
    }

    fn bind_hc(
        self: *Binder,
        layer: u32,
        d: *const Derived,
        comptime tag: []const u8,
    ) Error!Hc_mix {
        const before: u64 = self.tensors_bound;
        const mix: Hc_mix = .{
            .norm = try self.require(
                layer,
                "hc_" ++ tag ++ "_norm.weight",
                .{ d.hc_dim, 1, 1, 1 },
            ),
            .down = try self.require(
                layer,
                "hc_" ++ tag ++ "_down.weight",
                .{ d.hc_dim, d.hc_lr, 1, 1 },
            ),
            .up = try self.require(
                layer,
                "hc_" ++ tag ++ "_up.weight",
                .{ d.hc_lr, d.hc_dim, 1, 1 },
            ),
            .inject = try self.require(
                layer,
                "hc_" ++ tag ++ "_inject.weight",
                .{ d.hc_dim, d.hc, 1, 1 },
            ),
        };
        assert(self.tensors_bound - before == tensor_field_count(Hc_mix)); // four tensors per mix
        assert(mix.inject.info.dimensions[1] == d.hc); // `inject` maps to one column per stream
        assert(mix.down.info.dimensions[1] == mix.up.info.dimensions[0]); // the low-rank face
        return mix;
    }

    fn bind_delta_net(self: *Binder, layer: u32, d: *const Derived) Error!Delta_net {
        const before: u64 = self.tensors_bound;
        const mixer: Delta_net = .{
            .qkv = try self.require(layer, "attn_qkv.weight", .{ d.n_embd, d.conv_columns, 1, 1 }),
            .gate = try self.require(layer, "attn_gate.weight", .{ d.n_embd, d.value_dim, 1, 1 }),
            .conv = try self.require(
                layer,
                "ssm_conv1d.weight",
                .{ d.conv_kernel, d.conv_columns, 1, 1 },
            ),
            .dt_bias = try self.require(layer, "ssm_dt.bias", .{ d.time_step_rank, 1, 1, 1 }),
            .alpha = try self.require(
                layer,
                "ssm_alpha.weight",
                .{ d.n_embd, d.time_step_rank, 1, 1 },
            ),
            .beta = try self.require(
                layer,
                "ssm_beta.weight",
                .{ d.n_embd, d.time_step_rank, 1, 1 },
            ),
            .a = try self.require(layer, "ssm_a", .{ d.time_step_rank, 1, 1, 1 }),
            .norm = try self.require(layer, "ssm_norm.weight", .{ d.state_size, 1, 1, 1 }),
            .out = try self.require(layer, "ssm_out.weight", .{ d.value_dim, d.n_embd, 1, 1 }),
        };
        assert(self.tensors_bound - before == tensor_field_count(Delta_net)); // nine tensors
        assert(mixer.out.info.dimensions[1] == d.n_embd); // `out` writes back into the stream
        assert(mixer.qkv.info.dimensions[1] == mixer.conv.info.dimensions[1]);
        return mixer;
    }

    fn bind_attention(self: *Binder, layer: u32, d: *const Derived) Error!Attention {
        const before: u64 = self.tensors_bound;
        const mixer: Attention = .{
            .q = try self.require(layer, "attn_q.weight", .{ d.n_embd, d.attn_q_columns, 1, 1 }),
            .k = try self.require(layer, "attn_k.weight", .{ d.n_embd, d.attn_kv_columns, 1, 1 }),
            .v = try self.require(layer, "attn_v.weight", .{ d.n_embd, d.attn_v_columns, 1, 1 }),
            .out = try self.require(
                layer,
                "attn_output.weight",
                .{ d.attn_out_rows, d.n_embd, 1, 1 },
            ),
            .q_norm = try self.require(layer, "attn_q_norm.weight", .{ d.key_len, 1, 1, 1 }),
            .k_norm = try self.require(layer, "attn_k_norm.weight", .{ d.key_len, 1, 1, 1 }),
            .index_q = try self.require(
                layer,
                "indexer.q_proj.weight",
                .{ d.n_embd, d.index_q_columns, 1, 1 },
            ),
            .index_k = try self.require(
                layer,
                "indexer.k_proj.weight",
                .{ d.n_embd, d.index_key_len, 1, 1 },
            ),
            .index_q_norm = try self.require(
                layer,
                "indexer.q_norm.weight",
                .{ d.index_key_len, 1, 1, 1 },
            ),
            .index_k_norm = try self.require(
                layer,
                "indexer.k_norm.weight",
                .{ d.index_key_len, 1, 1, 1 },
            ),
        };
        assert(self.tensors_bound - before == tensor_field_count(Attention)); // ten tensors
        assert(mixer.q.info.dimensions[1] == mixer.out.info.dimensions[0] * 2); // `out` transposed
        assert(mixer.index_q.info.dimensions[1] == mixer.index_k.info.dimensions[1] *
            d.indexer_heads);
        return mixer;
    }

    fn bind_ffn(self: *Binder, layer: u32, d: *const Derived) Error!Ffn {
        const before: u64 = self.tensors_bound;
        const ffn: Ffn = .{
            .router = try self.require(
                layer,
                "ffn_gate_inp.weight",
                .{ d.n_embd, d.expert_count, 1, 1 },
            ),
            .gate_bias = try self.require(
                layer,
                "ffn_gate_inp_shexp.weight",
                .{ d.n_embd, 1, 1, 1 },
            ),
            .gate_exps = try self.require(
                layer,
                "ffn_gate_exps.weight",
                .{ d.n_embd, d.ff_expert, d.expert_count, 1 },
            ),
            .up_exps = try self.require(
                layer,
                "ffn_up_exps.weight",
                .{ d.n_embd, d.ff_expert, d.expert_count, 1 },
            ),
            .down_exps = try self.require(
                layer,
                "ffn_down_exps.weight",
                .{ d.ff_expert, d.n_embd, d.expert_count, 1 },
            ),
            .gate_shexp = try self.require(
                layer,
                "ffn_gate_shexp.weight",
                .{ d.n_embd, d.ff_shared, 1, 1 },
            ),
            .up_shexp = try self.require(
                layer,
                "ffn_up_shexp.weight",
                .{ d.n_embd, d.ff_shared, 1, 1 },
            ),
            .down_shexp = try self.require(
                layer,
                "ffn_down_shexp.weight",
                .{ d.ff_shared, d.n_embd, 1, 1 },
            ),
        };
        assert(self.tensors_bound - before == tensor_field_count(Ffn)); // eight tensors, no more
        assert(ffn.down_exps.info.dimensions[0] == d.ff_expert); // the stacked cube is transposed
        assert(ffn.gate_exps.info.dimensions[0] == ffn.down_exps.info.dimensions[1]);
        return ffn;
    }

    fn bind_ple_mix(self: *Binder, layer: u32, d: *const Derived) Error!Ple_mix {
        const before: u64 = self.tensors_bound;
        const mix: Ple_mix = .{
            .key = try self.require(layer, "ple_key.weight", .{ d.n_embd, d.hc_dim, 1, 1 }),
            .value = try self.require(layer, "ple_value.weight", .{ d.n_embd, d.n_embd, 1, 1 }),
            .norm_key = try self.require(layer, "ple_norm_key.weight", .{ d.hc_dim, 1, 1, 1 }),
            .norm_query = try self.require(layer, "ple_norm_query.weight", .{ d.hc_dim, 1, 1, 1 }),
            .norm_conv = try self.require(layer, "ple_norm_conv.weight", .{ d.hc_dim, 1, 1, 1 }),
            .conv = try self.require(
                layer,
                "ple_conv1d.weight",
                .{ d.ple_conv_kernel, d.hc_dim, 1, 1 },
            ),
        };
        assert(self.tensors_bound - before == tensor_field_count(Ple_mix)); // six tensors, no more
        assert(mix.value.info.dimensions[1] == mix.value.info.dimensions[0]);
        assert(mix.norm_key.info.dimensions[0] == mix.key.info.dimensions[1]);
        return mix;
    }
};

/// A stored dimension must hold at least one element and no more than the element count
/// `gguf/tensor_info.zig` prices a tensor's bytes with. Units: elements.
fn dimension_range(value: u64) Error!u64 {
    if (value < 1 or value > gguf_tensor_info.element_count_max) return error.ShapeOutOfRange;
    return value;
}

/// The product of two config counts, refused when it leaves that range. Units: elements.
fn product(a: u64, b: u64) Error!u64 {
    const wide: u128 = @as(u128, a) * @as(u128, b);
    if (wide > gguf_tensor_info.element_count_max) return error.ShapeOutOfRange;
    return @intCast(wide);
}

/// The least number of rows `per_layer_token_embd.weight` can hold: the highest
/// `head_offsets[h] + head_vocab_sizes[h]` over the heads the config declares, the same maximum the
/// reference takes in `load_arch_tensors`. Units: rows. It prices no error of its own: the caller
/// has run `model/config.zig`'s `validate`, which bounds the walked arrays' length and the pair's
/// sum by `model_config.ple_head_range_max` -- the `comptime` block below makes that bound
/// sufficient for the addition.
fn ple_rows_min(config: *const Config) u64 {
    var least: u64 = 0;
    var head: u64 = 0;
    while (head < config.ple.head_count) : (head += 1) {
        const sum: u64 = config.ple.head_offsets[head] + config.ple.head_vocab_sizes[head];
        if (sum > least) least = sum;
    }
    return least;
}

comptime {
    // `validate` bounds each head, so the two halves and their sum fit a stored dimension.
    assert(2 * model_config.ple_head_range_max < std.math.maxInt(u64));
    assert(model_config.ple_head_range_max < gguf_tensor_info.element_count_max);
}
```

## Appendix E: `src/model/weights_test.zig` (whole file, 781 lines)

```zig
//! The tests of `weights.zig`: each builds a small model as the bytes `gguf/builder.zig` writes,
//! parses them back with `gguf/file.zig`, and asks the binder the question under test, so the
//! tensor table every shape is priced against is one this repository's own writer wrote.

const std = @import("std");
const assert = std.debug.assert;

const model_config = @import("config.zig");
// test-only: the writer the fixtures build with
const gguf_builder = @import("../gguf/builder.zig");
const gguf_file = @import("../gguf/file.zig"); // test-only: the fixtures parse a whole file
const gguf_model_files = @import("../gguf/model_files.zig"); // the tensors the fixtures name
const gguf_tensor_info = @import("../gguf/tensor_info.zig");
const weights_module = @import("weights.zig");

const Attention = weights_module.Attention;
const Binder = weights_module.Binder;
const Config = model_config.Config;
const Delta_net = weights_module.Delta_net;
const Derived = weights_module.Derived;
const Dims = weights_module.Dims;
const Error = weights_module.Error;
const Ffn = weights_module.Ffn;
const Hc_mix = weights_module.Hc_mix;
const Layer = weights_module.Layer;
const Model = weights_module.Model;
const ModelFiles = gguf_model_files.ModelFiles;
const Ple_mix = weights_module.Ple_mix;
const Trace = weights_module.Trace;
const layer_none = weights_module.layer_none;
const tensor_field_count = weights_module.tensor_field_count;

/// Test helper: one row of a fixture's tensor table: the name a shard stores, and the four
/// dimensions it stores. Every fixture tensor is `f32`, four bytes an element.
const Fix_row = struct {
    name: []const u8,
    dims: Dims,
};

/// Test helper: the `f32` byte count of one row's four dimensions. Units: bytes.
fn fix_row_bytes(dims: Dims) u64 {
    var elements: u64 = 1;
    for (dims) |dimension| elements *= dimension;
    return elements * 4;
}

const fix_alignment: u64 = 32;

fn fix_align_up(bytes: u64) u64 {
    return (bytes + fix_alignment - 1) / fix_alignment * fix_alignment;
}

/// Test helper: the four hyper-connection tensors of one mix, in `Hc_mix`'s field order. The leaf
/// opens with the underscore that joins it to the prefix: `blk.0.hc_attn` plus `_norm.weight`.
const fix_hc = [_]Fix_row{
    .{ .name = "_norm.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "_down.weight", .dims = .{ 16, 4, 1, 1 } },
    .{ .name = "_up.weight", .dims = .{ 4, 16, 1, 1 } },
    .{ .name = "_inject.weight", .dims = .{ 16, 2, 1, 1 } },
};

const fix_ffn = [_]Fix_row{
    .{ .name = "ffn_gate_inp.weight", .dims = .{ 8, 3, 1, 1 } },
    .{ .name = "ffn_gate_inp_shexp.weight", .dims = .{ 8, 1, 1, 1 } },
    .{ .name = "ffn_gate_exps.weight", .dims = .{ 8, 5, 3, 1 } },
    .{ .name = "ffn_up_exps.weight", .dims = .{ 8, 5, 3, 1 } },
    .{ .name = "ffn_down_exps.weight", .dims = .{ 5, 8, 3, 1 } },
    .{ .name = "ffn_gate_shexp.weight", .dims = .{ 8, 5, 1, 1 } },
    .{ .name = "ffn_up_shexp.weight", .dims = .{ 8, 5, 1, 1 } },
    .{ .name = "ffn_down_shexp.weight", .dims = .{ 5, 8, 1, 1 } },
};

const fix_delta = [_]Fix_row{
    .{ .name = "attn_qkv.weight", .dims = .{ 8, 14, 1, 1 } },
    .{ .name = "attn_gate.weight", .dims = .{ 8, 6, 1, 1 } },
    .{ .name = "ssm_conv1d.weight", .dims = .{ 2, 14, 1, 1 } },
    .{ .name = "ssm_dt.bias", .dims = .{ 3, 1, 1, 1 } },
    .{ .name = "ssm_alpha.weight", .dims = .{ 8, 3, 1, 1 } },
    .{ .name = "ssm_beta.weight", .dims = .{ 8, 3, 1, 1 } },
    .{ .name = "ssm_a", .dims = .{ 3, 1, 1, 1 } },
    .{ .name = "ssm_norm.weight", .dims = .{ 2, 1, 1, 1 } },
    .{ .name = "ssm_out.weight", .dims = .{ 6, 8, 1, 1 } },
};

/// Test helper: the ten attention and indexer tensors of a full-attention block, in `Attention`'s
/// field order. `attn_v` is 6 columns to `attn_k`'s 4, which is what tells those names apart.
const fix_attn = [_]Fix_row{
    .{ .name = "attn_q.weight", .dims = .{ 8, 24, 1, 1 } },
    .{ .name = "attn_k.weight", .dims = .{ 8, 4, 1, 1 } },
    .{ .name = "attn_v.weight", .dims = .{ 8, 6, 1, 1 } },
    .{ .name = "attn_output.weight", .dims = .{ 12, 8, 1, 1 } },
    .{ .name = "attn_q_norm.weight", .dims = .{ 4, 1, 1, 1 } },
    .{ .name = "attn_k_norm.weight", .dims = .{ 4, 1, 1, 1 } },
    .{ .name = "indexer.q_proj.weight", .dims = .{ 8, 4, 1, 1 } },
    .{ .name = "indexer.k_proj.weight", .dims = .{ 8, 2, 1, 1 } },
    .{ .name = "indexer.q_norm.weight", .dims = .{ 2, 1, 1, 1 } },
    .{ .name = "indexer.k_norm.weight", .dims = .{ 2, 1, 1, 1 } },
};

const fix_ple = [_]Fix_row{
    .{ .name = "ple_key.weight", .dims = .{ 8, 16, 1, 1 } },
    .{ .name = "ple_value.weight", .dims = .{ 8, 8, 1, 1 } },
    .{ .name = "ple_norm_key.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "ple_norm_query.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "ple_norm_conv.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "ple_conv1d.weight", .dims = .{ 2, 16, 1, 1 } },
};

/// Test helper: the tensors outside a block; `token_embd` and `output.weight` hold the same 12.
const fix_model = [_]Fix_row{
    .{ .name = "token_embd.weight", .dims = .{ 8, 12, 1, 1 } },
    .{ .name = "output.weight", .dims = .{ 8, 12, 1, 1 } },
    .{ .name = "output_hc_norm.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "output_hc_down.weight", .dims = .{ 16, 4, 1, 1 } },
    .{ .name = "output_hc_up.weight", .dims = .{ 4, 16, 1, 1 } },
    .{ .name = "per_layer_token_embd.weight", .dims = .{ 4, 9, 1, 1 } },
};

fn fix_under(comptime prefix: []const u8, comptime rows: []const Fix_row) [rows.len]Fix_row {
    var out: [rows.len]Fix_row = undefined;
    for (rows, 0..) |row, index| out[index] = .{ .name = prefix ++ row.name, .dims = row.dims };
    return out;
}

const fix_rows = fix_model ++
    fix_under("blk.0.hc_attn", &fix_hc) ++
    fix_under("blk.0.hc_ffn", &fix_hc) ++
    fix_under("blk.0.", &fix_delta) ++
    fix_under("blk.0.", &fix_ple) ++
    fix_under("blk.0.", &fix_ffn) ++
    fix_under("blk.1.hc_attn", &fix_hc) ++
    fix_under("blk.1.hc_ffn", &fix_hc) ++
    fix_under("blk.1.", &fix_attn) ++
    fix_under("blk.1.", &fix_ffn);

const fix_tensor_count: u64 =
    6 + 2 * (4 * 2 + fix_ffn.len) + fix_delta.len + fix_ple.len + fix_attn.len;

const fix_eval_branch_quota = 100_000;

/// Test helper: the fixture with one name left out of its tensor table; `count` rows survive.
const Fix_subset = struct {
    rows: [fix_rows.len]Fix_row = @splat(.{ .name = "", .dims = @splat(0) }),
    count: u64 = 0,
};

fn fix_without(comptime drop: []const u8) Fix_subset {
    @setEvalBranchQuota(fix_eval_branch_quota);
    var out: Fix_subset = .{};
    for (fix_rows) |row| {
        if (std.mem.eql(u8, row.name, drop)) continue;
        out.rows[out.count] = row;
        out.count += 1;
    }
    return out;
}

const fix_all: Fix_subset = fix_without("");

/// Test helper: the names the no-PLE fixture loses: the per-layer table, and the six rows of the
/// block's PLE mix. Seven names, all of them in `fix_rows` once.
const fix_no_ple_names = [_][]const u8{
    "per_layer_token_embd.weight",
    "blk.0.ple_key.weight",
    "blk.0.ple_value.weight",
    "blk.0.ple_norm_key.weight",
    "blk.0.ple_norm_query.weight",
    "blk.0.ple_norm_conv.weight",
    "blk.0.ple_conv1d.weight",
};

fn fix_drop(comptime drops: []const []const u8) Fix_subset {
    @setEvalBranchQuota(fix_eval_branch_quota);
    var out: Fix_subset = .{};
    for (fix_rows) |row| {
        var listed: bool = false;
        for (drops) |name| listed = listed or std.mem.eql(u8, row.name, name);
        if (!listed) {
            out.rows[out.count] = row;
            out.count += 1;
        }
    }
    // Postcondition: each name listed took exactly one row out of the table.
    assert(out.count + drops.len == fix_rows.len);
    return out;
}

/// Test helper: the fixture with one row's stored dimensions replaced — the name stays, so the
/// lookup succeeds and only the shape guard can answer.
fn fix_patched(comptime name: []const u8, comptime dims: Dims) Fix_subset {
    @setEvalBranchQuota(fix_eval_branch_quota);
    var out: Fix_subset = .{};
    for (fix_rows) |row| {
        out.rows[out.count] = if (std.mem.eql(u8, row.name, name))
            .{ .name = row.name, .dims = dims }
        else
            row;
        out.count += 1;
    }
    return out;
}

/// Test helper: the room a fixture file needs. Units: bytes.
const fix_buffer_bytes: u64 = 24 + 8192 + fix_data_bytes;
const fix_data_bytes: u64 = 16_384;

/// Test helper: one fixture model as the bytes `gguf/file.zig`'s `parse` takes. `rows` is the
/// tensor table; the offsets walk the data section in table order, each one a multiple of
/// `fix_alignment`.
fn fix_file(
    buffer: *[fix_buffer_bytes]u8,
    data: *[fix_data_bytes]u8,
    comptime rows: []const Fix_row,
) gguf_builder.Error![]const u8 {
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, rows.len, 0);
    var cursor: u64 = 0;
    for (rows) |row| {
        try builder.add_tensor(row.name, &row.dims, .f32, cursor);
        // the next tensor starts on an aligned byte
        cursor += fix_align_up(fix_row_bytes(row.dims));
    }
    assert(cursor <= fix_data_bytes); // Precondition: the data section holds the whole table
    // Precondition: the fixture's own arithmetic, checked before any of it is trusted below.
    assert(fix_row_bytes(.{ 8, 12, 1, 1 }) == 384); // the embedding table, 96 `f32`
    assert(fix_align_up(1) == fix_alignment); // one byte is a whole alignment unit
    assert(fix_align_up(33) == 64); // and 33 bytes are two units
    assert(fix_align_up(fix_row_bytes(.{ 2, 14, 1, 1 })) == 128); // the conv cube is padded up
    return builder.finish(fix_alignment, data);
}

fn fix_config() Config {
    var config: Config = std.mem.zeroes(Config);
    config.block_count = 2;
    config.context_length = 32;
    config.embedding_length = 8;
    config.head_count = 3;
    config.head_count_kv = 1;
    config.attention_key_length = 4;
    config.attention_value_length = 6;
    config.layer_norm_rms_epsilon = 0.00001;
    config.rope_dimension_count = 4;
    config.rope_freq_base = 10000.0;
    config.expert_count = 3;
    config.expert_used_count = 2;
    config.expert_feed_forward_length = 5;
    config.expert_shared_feed_forward_length = 5;
    config.full_attention_interval = 2;
    config.ssm_conv_kernel = 2;
    config.ssm_state_size = 2;
    config.ssm_group_count = 2;
    config.ssm_time_step_rank = 3;
    config.ssm_inner_size = 6;
    config.hyper_connection_count = 2;
    config.hyper_connection_low_rank = 4;
    config.indexer_head_count = 2;
    config.indexer_key_length = 2;
    config.indexer_top_k = 4;
    config.ple.ngram_size = 2;
    config.ple.heads_per_ngram = 2;
    config.ple.conv_kernel = 2;
    config.ple.embedding_length_per_layer_input = 4;
    config.ple.head_count = 2;
    config.ple.layers = 0; // block 0 is the PLE block, and block 1 is not
    config.ple.layer_multipliers = @splat(1);
    config.ple.head_offsets = @splat(0);
    config.ple.head_vocab_sizes = @splat(0);
    config.ple.head_offsets[1] = 5; // head 1 starts at row 5 ...
    config.ple.head_vocab_sizes[0] = 5; // ... and head 0 holds rows 0 .. 5
    config.ple.head_vocab_sizes[1] = 4; // so the table reaches row 9 at least
    assert(config.head_count * config.attention_key_length == 12); // `attn_output` is [12, 8]
    assert(config.ssm_group_count * config.ssm_state_size == 4); // `key` is 4 wide, not 8
    assert(config.ssm_group_count * config.ssm_state_size * 2 + config.ssm_state_size *
        config.ssm_time_step_rank == 14); // `qkv` is [8, 14]
    assert(config.hyper_connection_count * config.embedding_length == 16); // `down` is [16, 4]
    assert(config.indexer_key_length != config.attention_key_length); // the `q_proj` widths differ
    assert(config.head_count_kv * config.attention_value_length == 6); // `attn_v` is [8, 6]
    assert(config.attention_value_length != config.attention_key_length); // `k` and `v` differ
    assert(config.indexer_head_count * config.indexer_key_length == 4); // `q_proj` is [8, 4]
    assert(config.ple.head_offsets[1] + config.ple.head_vocab_sizes[1] == 9); // the table's 9 rows
    assert(config.expert_count != config.expert_used_count); // 3 stored against 2 used
    assert(config.expert_feed_forward_length != config.embedding_length); // 5 wide against 8
    return config;
}

/// Test helper: a `ModelFiles` of one parsed shard. The parsed file views `buffer`, which the
/// caller owns for as long as the binding lives; no bytes of `data` are ever read by a bind.
fn fix_files(files: *ModelFiles, file: *gguf_file.File) void {
    files.files[0] = file.*;
    files.shard_count = 1;
}

/// Test helper: the rows of `subset` written to a fixture file and parsed back into `files`.
/// `buffer` and `data` belong to the caller and hold the bytes every view points at.
fn fix_parse(
    buffer: *[fix_buffer_bytes]u8,
    data: *[fix_data_bytes]u8,
    file: *gguf_file.File,
    files: *ModelFiles,
    comptime subset: Fix_subset,
) !void {
    const bytes: []const u8 = try fix_file(buffer, data, subset.rows[0..subset.count]);
    file.* = try gguf_file.parse(std.testing.allocator, bytes);
    assert(file.*.tensors.len == subset.count);
    assert(std.mem.eql(u8, file.*.tensors[0].name, subset.rows[0].name));
    fix_files(files, file);
}

/// Test helper: what one fixture answered, and the trace it left behind. The parsed shard is
/// released before this returns: only the refusal and the trace's own copy of the name outlive it.
const Fix_answer = struct {
    reason: ?Error, // null when the bind succeeded
    trace: Trace,
};

/// Test helper: `bind_model` over the fixture whose table is `subset`.
fn fix_bind_model(comptime subset: Fix_subset, config: *const Config) !Fix_answer {
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, subset);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, config);
    const answer: Error!Model = binder.bind_model();
    const reason: ?Error = if (answer) |_| null else |err| err;
    assert(binder.trace.layer == layer_none);
    return .{ .reason = reason, .trace = binder.trace };
}

/// Test helper: `bind_layer` of block `layer` over the fixture whose table is `subset`.
fn fix_bind_layer(
    comptime subset: Fix_subset,
    config: *const Config,
    layer: u32,
) !Fix_answer {
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, subset);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, config);
    const answer: Error!Layer = binder.bind_layer(layer);
    const reason: ?Error = if (answer) |_| null else |err| err;
    // Postcondition: a refusal that named a tensor named one of the block this helper asked for;
    // the config-level refusals fill nothing and leave the trace at `layer_none`.
    assert(binder.trace.layer == layer or binder.trace.layer == layer_none);
    return .{ .reason = reason, .trace = binder.trace };
}

comptime {
    assert(fix_rows.len == fix_tensor_count); // the table is the count the tests assert
    assert(fix_under("blk.7.", &fix_hc).len == 4); // the prefix adds bytes, never a row
    assert(fix_row_bytes(.{ 8, 5, 3, 1 }) == 480); // the cube is 120 elements of four bytes, `f32`
    assert(fix_without("output.weight").count == fix_rows.len - 1); // one name out, one row gone
    assert(fix_all.count == fix_rows.len); // and the helper that drops nothing really drops nothing
    assert(fix_drop(&fix_no_ple_names).count == fix_rows.len - 7);
    // Each table holds one row per `Tensor` field of the struct it names, in field order, which is
    // how the two whole-block tests pair a name with the field that must hold it.
    assert(fix_hc.len == tensor_field_count(Hc_mix));
    assert(fix_delta.len == tensor_field_count(Delta_net));
    assert(fix_attn.len == tensor_field_count(Attention));
    assert(fix_ffn.len == tensor_field_count(Ffn));
    assert(fix_ple.len == tensor_field_count(Ple_mix));
}

test "the model's own tensors bind, and the views are priced rather than read" {
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding below reads a byte of this
    var files_array: ModelFiles = .{};
    const config: Config = fix_config();
    const bytes: []const u8 = try fix_file(&buffer, &data, fix_rows[0..]);
    var file: gguf_file.File = try gguf_file.parse(std.testing.allocator, bytes);
    defer gguf_file.deinit(&file, std.testing.allocator);
    fix_files(&files_array, &file);
    var binder: Binder = Binder.init(&files_array, &config);

    const model: Model = try binder.bind_model();
    try std.testing.expectEqualStrings("token_embd.weight", model.token_embd.info.name);
    try std.testing.expectEqualStrings("output.weight", model.output.info.name);
    try std.testing.expectEqual(Dims{ 8, 12, 1, 1 }, model.token_embd.info.dimensions);
    try std.testing.expectEqualStrings("output_hc_down.weight", model.hc_head_down.info.name);
    try std.testing.expectEqualStrings("output_hc_up.weight", model.hc_head_up.info.name);
    try std.testing.expect(!model.output_tied); // this checkpoint holds its own output
    try std.testing.expect(model.per_layer_token_embd != null);
    try std.testing.expectEqualStrings(
        "per_layer_token_embd.weight",
        model.per_layer_token_embd.?.info.name,
    );
    // five fields plus the PLE table
    try std.testing.expectEqual(@as(u64, 6), binder.tensors_bound);

    try std.testing.expectEqual(@as(u64, 384), model.token_embd.data.len);
    try std.testing.expectEqual(@as(u64, 144), model.per_layer_token_embd.?.data.len);
}

test "a name the file does not hold is refused, and the trace names it" {
    var config: Config = fix_config();
    const hc_norm: Fix_answer = try fix_bind_model(fix_without("output_hc_norm.weight"), &config);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), hc_norm.reason);
    try std.testing.expectEqualStrings("output_hc_norm.weight", hc_norm.trace.name_of());
    try std.testing.expectEqual(layer_none, hc_norm.trace.layer); // no block owns a model name
    try std.testing.expectEqual(Dims{ 16, 1, 1, 1 }, hc_norm.trace.expected);
    try std.testing.expectEqual(Dims{ 0, 0, 0, 0 }, hc_norm.trace.found);

    const hc_up: Fix_answer = try fix_bind_layer(fix_without("blk.0.hc_ffn_up.weight"), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), hc_up.reason);
    try std.testing.expectEqualStrings("blk.0.hc_ffn_up.weight", hc_up.trace.name_of());
    try std.testing.expectEqual(@as(u32, 0), hc_up.trace.layer);

    // `ssm_a` is the one name of the table that carries no `.weight` suffix.
    const ssm_a: Fix_answer = try fix_bind_layer(fix_without("blk.0.ssm_a"), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), ssm_a.reason);
    try std.testing.expectEqualStrings("blk.0.ssm_a", ssm_a.trace.name_of());
    try std.testing.expectEqual(@as(u32, 0), ssm_a.trace.layer);

    const index_norm: Fix_answer =
        try fix_bind_layer(fix_without("blk.1.indexer.k_norm.weight"), &config, 1);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), index_norm.reason);
    try std.testing.expectEqualStrings("blk.1.indexer.k_norm.weight", index_norm.trace.name_of());
    try std.testing.expectEqual(@as(u32, 1), index_norm.trace.layer); // block 1 was asked for

    const down_exps: Fix_answer =
        try fix_bind_layer(fix_without("blk.0.ffn_down_exps.weight"), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), down_exps.reason);
    try std.testing.expectEqualStrings("blk.0.ffn_down_exps.weight", down_exps.trace.name_of());
    try std.testing.expectEqual(@as(u32, 0), down_exps.trace.layer);

    const ple_norm: Fix_answer =
        try fix_bind_layer(fix_without("blk.0.ple_norm_conv.weight"), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), ple_norm.reason);
    try std.testing.expectEqualStrings("blk.0.ple_norm_conv.weight", ple_norm.trace.name_of());
    try std.testing.expectEqual(@as(u32, 0), ple_norm.trace.layer);
}

test "a stored shape that disagrees with the config's price is refused" {
    var config: Config = fix_config();
    // One case per family, each on a different dimension slot, so a comparison widened to the
    // neighbouring slots cannot pass: slots 0, 1, 0, 1, 2 and 1 of the six shapes below.
    const emb: Fix_answer =
        try fix_bind_model(fix_patched("token_embd.weight", .{ 7, 12, 1, 1 }), &config);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), emb.reason);
    try std.testing.expectEqual(Dims{ 8, 1, 1, 1 }, emb.trace.expected);
    try std.testing.expectEqual(Dims{ 7, 12, 1, 1 }, emb.trace.found);

    const inject: Fix_answer = try fix_bind_layer(
        fix_patched("blk.0.hc_attn_inject.weight", .{ 16, 3, 1, 1 }),
        &config,
        0,
    );
    try std.testing.expectEqual(@as(?Error, error.WrongShape), inject.reason);
    try std.testing.expectEqual(Dims{ 16, 2, 1, 1 }, inject.trace.expected);
    try std.testing.expectEqual(Dims{ 16, 3, 1, 1 }, inject.trace.found);

    const conv: Fix_answer =
        try fix_bind_layer(fix_patched("blk.0.ssm_conv1d.weight", .{ 3, 14, 1, 1 }), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), conv.reason);
    try std.testing.expectEqual(Dims{ 2, 14, 1, 1 }, conv.trace.expected);
    try std.testing.expectEqual(Dims{ 3, 14, 1, 1 }, conv.trace.found);

    const q: Fix_answer =
        try fix_bind_layer(fix_patched("blk.1.attn_q.weight", .{ 8, 12, 1, 1 }), &config, 1);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), q.reason);
    try std.testing.expectEqual(Dims{ 8, 24, 1, 1 }, q.trace.expected);
    try std.testing.expectEqual(Dims{ 8, 12, 1, 1 }, q.trace.found);

    const gate_exps: Fix_answer =
        try fix_bind_layer(fix_patched("blk.0.ffn_gate_exps.weight", .{ 8, 5, 4, 1 }), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), gate_exps.reason);
    try std.testing.expectEqual(Dims{ 8, 5, 3, 1 }, gate_exps.trace.expected);
    try std.testing.expectEqual(Dims{ 8, 5, 4, 1 }, gate_exps.trace.found);

    const ple_key: Fix_answer =
        try fix_bind_layer(fix_patched("blk.0.ple_key.weight", .{ 8, 4, 1, 1 }), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), ple_key.reason);
    try std.testing.expectEqual(Dims{ 8, 16, 1, 1 }, ple_key.trace.expected);
    try std.testing.expectEqual(Dims{ 8, 4, 1, 1 }, ple_key.trace.found);
}

test "a tied output binds token_embd twice and says so" {
    var config: Config = fix_config();
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_without("output.weight"));
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);

    const model: Model = try binder.bind_model();
    try std.testing.expect(model.output_tied); // the negative space of the first test's `false`
    try std.testing.expectEqualStrings("token_embd.weight", model.output.info.name);
    try std.testing.expectEqual(model.token_embd.data.ptr, model.output.data.ptr);
    try std.testing.expectEqual(Dims{ 8, 12, 1, 1 }, model.output.info.dimensions);
    try std.testing.expectEqual(@as(u64, 5), binder.tensors_bound);
    try std.testing.expectEqualStrings("output.weight", binder.trace.name_of());
    try std.testing.expectEqual(layer_none, binder.trace.layer);
}

test "a config with no PLE heads binds no per-layer table" {
    var config: Config = fix_config();
    // A file with no `qwen4exp.ple.layers` key leaves the whole group at the zeros `read_ple`
    // returns before it reads a single PLE key, and `validate` reads that zero head count as the
    // marker for a model with no PLE block: `Ple`'s doc names it and `injects_ple` reads it.
    config.ple = std.mem.zeroes(model_config.Ple);
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_drop(&fix_no_ple_names));
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);

    const model: Model = try binder.bind_model();
    try std.testing.expect(model.per_layer_token_embd == null); // no table to price
    try std.testing.expectEqual(@as(u64, 5), binder.tensors_bound); // five lookups, no table

    const layer: Layer = try binder.bind_layer(0); // the other entry point, same config
    try std.testing.expectEqual(@as(u32, 0), layer.index);
    try std.testing.expectEqual(model_config.Layer_kind.delta_net, layer.kind);
    try std.testing.expect(layer.ple == null); // and this block injects nothing

    const other: Layer = try binder.bind_layer(1);
    try std.testing.expectEqual(@as(u32, 1), other.index);
    try std.testing.expectEqual(model_config.Layer_kind.attention, other.kind);
    try std.testing.expect(other.ple == null);
    // Every name of the whole full-attention block, paired with the struct field that must hold
    // it. Priced at the same four dimensions are `attn_q_norm.weight`/`attn_k_norm.weight`,
    // `indexer.q_norm.weight`/`indexer.k_norm.weight`, `attn_k.weight`/`indexer.q_proj.weight` and
    // `ffn_gate_exps.weight`/`ffn_up_exps.weight`, so no shape comparison tells a pair apart.
    inline for (@typeInfo(Hc_mix).@"struct".field_names, fix_hc) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.1.hc_attn" ++ row.name,
            @field(other.hc_attn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Hc_mix).@"struct".field_names, fix_hc) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.1.hc_ffn" ++ row.name,
            @field(other.hc_ffn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Attention).@"struct".field_names, fix_attn) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.1." ++ row.name,
            @field(other.mixer.attention, field_name).info.name,
        );
    }
    inline for (@typeInfo(Ffn).@"struct".field_names, fix_ffn) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.1." ++ row.name,
            @field(other.ffn, field_name).info.name,
        );
    }
}

test "PLE injected at a full-attention layer is refused before any name is looked up" {
    var config: Config = fix_config();
    config.ple.layers = 1; // the interval of 2 makes block 1 the full-attention block
    const refused: Fix_answer = try fix_bind_layer(fix_all, &config, 1);
    try std.testing.expectEqual(@as(?Error, error.PleLayerIsAttention), refused.reason);
    try std.testing.expectEqualStrings("", refused.trace.name_of());
    try std.testing.expectEqual(layer_none, refused.trace.layer);

    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_all);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);
    const model: Model = try binder.bind_model();
    try std.testing.expect(model.per_layer_token_embd != null);
    const layer: Layer = try binder.bind_layer(0);
    try std.testing.expectEqual(@as(u32, 0), layer.index);
    try std.testing.expectEqual(model_config.Layer_kind.delta_net, layer.kind);
    try std.testing.expect(layer.ple == null);
}

test "the PLE mix of the injected block binds whole" {
    var config: Config = fix_config(); // two PLE heads, injected at block 0, which is recurrent
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_all);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);

    const layer: Layer = try binder.bind_layer(0);
    try std.testing.expect(layer.ple != null); // the config injects at this block
    const ple: Ple_mix = layer.ple.?;
    try std.testing.expectEqual(Dims{ 2, 16, 1, 1 }, ple.conv.info.dimensions);
    try std.testing.expectEqualStrings("blk.0.ple_conv1d.weight", ple.conv.info.name);
    try std.testing.expectEqual(Dims{ 8, 16, 1, 1 }, ple.key.info.dimensions);
    try std.testing.expectEqual(Dims{ 8, 8, 1, 1 }, ple.value.info.dimensions);
    try std.testing.expectEqual(Dims{ 16, 1, 1, 1 }, ple.norm_conv.info.dimensions);
    try std.testing.expectEqual(@as(u64, 31), binder.tensors_bound);
    // The 31 names behind that count, each paired with the field that must hold it. Priced at the
    // same four dimensions are `ssm_dt.bias`/`ssm_a`, `ssm_alpha.weight`/`ssm_beta.weight`,
    // `ffn_gate_shexp.weight`/`ffn_up_shexp.weight`, and all three `ple_norm_*`.
    inline for (@typeInfo(Hc_mix).@"struct".field_names, fix_hc) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0.hc_attn" ++ row.name,
            @field(layer.hc_attn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Hc_mix).@"struct".field_names, fix_hc) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0.hc_ffn" ++ row.name,
            @field(layer.hc_ffn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Delta_net).@"struct".field_names, fix_delta) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0." ++ row.name,
            @field(layer.mixer.delta_net, field_name).info.name,
        );
    }
    inline for (@typeInfo(Ffn).@"struct".field_names, fix_ffn) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0." ++ row.name,
            @field(layer.ffn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Ple_mix).@"struct".field_names, fix_ple) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0." ++ row.name,
            @field(layer.ple.?, field_name).info.name,
        );
    }
}

test "a config that prices a dimension of no elements is refused" {
    var zero_rows: Config = fix_config();
    zero_rows.embedding_length = 0; // the factor every `hc_dim` product takes
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors
    var binder: Binder = Binder.init(&no_shards, &zero_rows);
    try std.testing.expectError(error.ShapeOutOfRange, binder.derived());

    var zero_window: Config = fix_config();
    zero_window.attention_key_length = 0; // the length `attn_output`'s rows multiply out from
    var other: Binder = Binder.init(&no_shards, &zero_window);
    try std.testing.expectError(error.ShapeOutOfRange, other.derived());
}

test "a config that prices a dimension no tensor can hold is refused" {
    var config: Config = fix_config();
    config.ssm_state_size = std.math.maxInt(u32);
    config.ssm_time_step_rank = std.math.maxInt(u32);
    // Each count is still a stored one — `element_count_max` is 35_184_372_088_832, past a `u32` —
    // while the `value_dim` they price, 18_446_744_065_119_617_025 elements, is not.
    try std.testing.expect(config.ssm_state_size < gguf_tensor_info.element_count_max);
    try std.testing.expect(config.ssm_time_step_rank < gguf_tensor_info.element_count_max);

    const refused: Fix_answer = try fix_bind_layer(fix_all, &config, 0);
    try std.testing.expectEqual(@as(?Error, error.ShapeOutOfRange), refused.reason);
    try std.testing.expectEqualStrings("", refused.trace.name_of()); // no tensor was named
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors
    var binder: Binder = Binder.init(&no_shards, &config);
    try std.testing.expectError(error.ShapeOutOfRange, binder.derived());

    // A product sitting exactly on `element_count_max` is priced, not refused: 2^23 streams of
    // 2^22 rows is 2^45, which is what a stored dimension may hold.
    var at_bound: Config = fix_config();
    at_bound.hyper_connection_count = 8_388_608; // 2^23
    at_bound.embedding_length = 4_194_304; // 2^22
    var bound_binder: Binder = Binder.init(&no_shards, &at_bound);
    const wide: Derived = try bound_binder.derived();
    try std.testing.expectEqual(@as(u64, gguf_tensor_info.element_count_max), wide.hc_dim);
    var past_bound: Config = at_bound;
    past_bound.embedding_length = 4_194_305;
    var past_binder: Binder = Binder.init(&no_shards, &past_bound);
    try std.testing.expectError(error.ShapeOutOfRange, past_binder.derived());

    // The same pair around a sum instead of a product: at 2^22 states, 4_194_303 groups and a rank
    // of 2, `2 * key_dim + value_dim` is 2^45 exactly, which is what one stored dimension holds.
    var conv_at: Config = fix_config();
    conv_at.ssm_state_size = 4_194_304;
    conv_at.ssm_group_count = 4_194_303;
    conv_at.ssm_time_step_rank = 2;
    var conv_binder: Binder = Binder.init(&no_shards, &conv_at);
    const conv_wide: Derived = try conv_binder.derived();
    try std.testing.expectEqual(8_388_608, conv_wide.value_dim); // the addend the sum ends with
    try std.testing.expectEqual(gguf_tensor_info.element_count_max, conv_wide.conv_columns);
    // One state more, and the same groups and rank price the sum 8_388_608 elements past that
    // bound: every stored count and product before it stays inside the range, so this is the sum.
    var conv_past: Config = conv_at;
    conv_past.ssm_state_size = 4_194_305;
    var conv_past_binder: Binder = Binder.init(&no_shards, &conv_past);
    try std.testing.expectError(error.ShapeOutOfRange, conv_past_binder.derived());
}

test "a PLE block of no taps or no width is refused before it is priced at zero" {
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors

    var no_taps: Config = fix_config();
    no_taps.ple.conv_kernel = 0;
    var taps_binder: Binder = Binder.init(&no_shards, &no_taps);
    try std.testing.expectError(error.PleConvKernelZero, taps_binder.derived());

    var no_width: Config = fix_config();
    no_width.ple.embedding_length_per_layer_input = 0;
    var width_binder: Binder = Binder.init(&no_shards, &no_width);
    try std.testing.expectError(error.PleEmbeddingLengthZero, width_binder.derived());

    // Both counts now go through `dimension_range` with every other count, so the widest `u32` a
    // config can hold is priced as itself -- inside what a stored dimension can hold -- and a tap
    // count of 7 is 7 taps, not a number the price changed.
    var wide: Config = fix_config();
    wide.ple.embedding_length_per_layer_input = std.math.maxInt(u32);
    wide.ple.conv_kernel = 7;
    var wide_binder: Binder = Binder.init(&no_shards, &wide);
    const priced: Derived = try wide_binder.derived();
    try std.testing.expectEqual(@as(u64, std.math.maxInt(u32)), priced.ple_dim);
    try std.testing.expectEqual(@as(u64, 7), priced.ple_conv_kernel);
}

test "a PLE head table the config refuses is never priced" {
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors

    // `model/config.zig` stores the two arrays the sums come from at `ple_head_count_max` slots,
    // which `head_count_max` in `src/ops/ple_rows.zig` prices at 64, so 64 heads is the most the
    // walk can read. Its highest pair is the head starting at row 630 and holding 7, which reaches
    // row 637. The two factors derive that count: n-grams of 2 over 64 heads per n-gram.
    var full_heads: Config = fix_config();
    full_heads.ple.heads_per_ngram = 64;
    full_heads.ple.head_count = 64;
    for (0..64) |head| {
        full_heads.ple.head_offsets[head] = head * 10;
        full_heads.ple.head_vocab_sizes[head] = 7;
    }
    var full_binder: Binder = Binder.init(&no_shards, &full_heads);
    const priced: Derived = try full_binder.derived();
    try std.testing.expectEqual(@as(u64, 637), priced.ple_rows_min);

    // One head past those two arrays, and `validate` answers this one rather than
    // `ShapeOutOfRange`: the count that indexes an array is the config's business, not the price's.
    var past_arrays: Config = full_heads;
    past_arrays.ple.head_count = 65;
    var past_binder: Binder = Binder.init(&no_shards, &past_arrays);
    try std.testing.expectError(error.PleHeadCountInvalid, past_binder.derived());

    const refused: Fix_answer = try fix_bind_layer(fix_all, &past_arrays, 0);
    try std.testing.expectEqual(@as(?Error, error.PleHeadCountInvalid), refused.reason);
    try std.testing.expectEqualStrings("", refused.trace.name_of()); // no lookup happened

    // A `head_count` its two factors do not derive: 3 is what (2 - 1) * 3 gives and the config
    // names 2, so the count that indexes the two arrays matches no model.
    var no_shape: Config = fix_config();
    no_shape.ple.heads_per_ngram = 3;
    var shape_binder: Binder = Binder.init(&no_shards, &no_shape);
    try std.testing.expectError(error.PleHeadCountMismatch, shape_binder.derived());
    const refused_shape: Fix_answer = try fix_bind_layer(fix_all, &no_shape, 0);
    try std.testing.expectEqual(@as(?Error, error.PleHeadCountMismatch), refused_shape.reason);

    // A pair whose sum would overflow the `u64` it is added in: each half is bounded first.
    var wrapped: Config = fix_config();
    wrapped.ple.heads_per_ngram = 1; // (2 - 1) * 1 = the one head the walk reads
    wrapped.ple.head_count = 1;
    wrapped.ple.head_offsets[0] = std.math.maxInt(u64);
    wrapped.ple.head_vocab_sizes[0] = 1;
    var wrapped_binder: Binder = Binder.init(&no_shards, &wrapped);
    try std.testing.expectError(error.PleHeadRangeInvalid, wrapped_binder.derived());

    // The same pair one row short of the row index the gather addresses, summing to exactly that
    // bound: a guard of `>=` there would refuse a config whose table is not one row too large.
    var at_rows: Config = fix_config();
    at_rows.ple.heads_per_ngram = 1; // (2 - 1) * 1 = the one head the walk reads
    at_rows.ple.head_count = 1;
    at_rows.ple.head_offsets[0] = model_config.ple_head_range_max - 1;
    at_rows.ple.head_vocab_sizes[0] = 1;
    var rows_binder: Binder = Binder.init(&no_shards, &at_rows);
    const rows: Derived = try rows_binder.derived();
    try std.testing.expectEqual(model_config.ple_head_range_max, rows.ple_rows_min);

    var past_rows: Config = at_rows;
    past_rows.ple.head_offsets[0] = model_config.ple_head_range_max;
    var past_rows_binder: Binder = Binder.init(&no_shards, &past_rows);
    try std.testing.expectError(error.PleHeadRangeInvalid, past_rows_binder.derived());
}
```

## Appendix F: `src/model.zig` (whole file, 11 lines)

```zig
//! The area root of `src/model/`: `src/main.zig`'s test block names this file, and this file
//! names every file of the area, so a file added under `src/model/` is referenced here rather
//! than in `src/main.zig`. Nothing is re-exported; the area's files are imported by path.

test {
    _ = @import("model/config.zig");
    _ = @import("model/config_test.zig");
    _ = @import("model/testing.zig");
    _ = @import("model/weights.zig");
    _ = @import("model/weights_test.zig");
}
```
