PLAN
## T-109: One `Config.validate` that every consumer of a `Config` can rely on

## 1. Goal

Make `pub fn validate(config: *const Config) Error!void` in `src/model/config.zig` the one place
where every relation and range of a `Config` is checked, and make `src/model/weights.zig`'s binder
run it before `derived()` prices a single dimension, so the guards the binder repeated for itself
are deleted instead of extended.

## 2. Assumptions

- "every check `from_metadata`'s helpers make on values after they are read" is the four the task
  names: the PLE head count against the two array lengths, the per-head ranges, the n-gram size,
  and the PLE layer index against `block_count`. `read_ple`'s own guards on the numbers it reads or
  derives (`check_ple_lengths`, `check_ple_counts`, the `layers[0]` range, and each `get_int_array`
  length) stay where they are: each one bounds the length of the array read on the line after it,
  so none of them can move to `validate`. `validate` repeats those bounds, and its doc comment says
  so, because `from_metadata` calls it last.
- A `Config` with `ple.head_count == 0` declares no PLE block, so `validate` returns after the three
  relations without looking at the rest of the group: `read_ple` zeroes the whole `Ple` for a file
  with no `qwen4exp.ple.layers` key, and `injects_ple` already reads that zero as the marker. A
  hand-assembled `Config` that leaves the group zero is the same model.
- `weights.Error` grows to `error{...} || model_config.Error`, because `derived` can now return the
  config's refusals. Nothing in the tree switches exhaustively over the old four (`zig build`
  passes; the `cli` layer prints errors by name).
- `ple_rows_min` loses its error set: it adds in `u64` and prices without a guard of its own, and a
  `comptime` block in `weights.zig` shows that `model_config.ple_head_range_max` is small enough for
  both halves and their sum to fit a `u64` and to sit inside a stored dimension's range. Those two
  asserts are the anchor for that claim; without them the addition is unguarded by accident.
- T-090's three nits are fixed as follows, and the report must say so: `ple_dim` and
  `ple_conv_kernel` are priced through `dimension_range`; and the `ple_rows_min` nit (a head of no
  rows, which reached `assert(out.ple_rows_min >= 1 or config.ple.head_count == 0)`) is refused by
  `validate` through `check_ple_head_ranges`, whose first conjunct is `size == 0`, rather than by a
  new guard inside `ple_rows_min` -- the task orders the binder to drop every guard `validate` now
  covers, and the assert in `derived` stays as the postcondition of a validated config.
- `citations_bad` stays at 9: the only citation this change writes is
  `src/models/qwen4exp.cpp:175`, which is `ple_rows = std::max(ple_rows, (int64_t)
  hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);` (measured: line 175 of
  `third_party/strata-llama/src/models/qwen4exp.cpp` and of `third_party/llama.cpp/src/models/
  qwen4exp.cpp`), and it replaces the wrong `:116-119` that T-097's second nit named.

## 3. Files

Three files change, all in `src/model/`. Nothing is created, nothing is deleted, and no other path
in the repository changes. The whole new text of each file is in the appendix named in the last
column; the implementer pastes it, it does not retype a diff.

| path | change | lines (base -> after) | `git diff --numstat a62479b` | appendix |
|---|---|---|---|---|
| `src/model/config.zig` | modified: `validate` becomes `pub` and gains the PLE guards | 582 -> 609 | `36 9` | Appendix A |
| `src/model/config_test.zig` | modified: 13 tests over a `Config` built by hand | 1229 -> 1520 | `291 0` | Appendix B |
| `src/model/weights.zig` | modified: `derived` calls `validate`; 3 guards and `ple_rows_min`'s error set deleted | 1477 -> 1533 | `89 33` | Appendix C |

Both count columns are output, from the scratch tree that holds all three appendices:
`git show a62479b:src/model/config.zig | wc -l` and `wc -l` on the new file; and
`git diff --numstat a62479b -- src/model`.

## 4. Design

### 4.1 `src/model/config.zig`

```zig
pub fn validate(config: *const Config) Error!void
```

`pub`, same name, same parameter, same error set (`Error`, the file's own). Guards in this order,
and the order is part of the contract because §7 pins each junction between two adjacent ones:

1. `if (!divides(config.head_count, config.head_count_kv)) return error.HeadCountNotMultiple;`
2. `if (config.expert_used_count > config.expert_count) return error.TooManyExperts;`
3. `if (!divides(config.block_count, config.full_attention_interval)) return error.BlockCountNotMultiple;`
4. `const ple: *const Ple = &config.ple; if (ple.head_count == 0) return;` -- the no-PLE marker,
   after the three relations, because a file with no PLE block still has to satisfy them.
5. `try check_ple_lengths(ple);` -- `PleConvKernelZero` then `PleEmbeddingLengthZero`.
6. `if (ple.ngram_size < 2 or ple.ngram_size > ple_ngram_size_max) return error.PleNgramSizeInvalid;`
   -- the range the PLE op implements, and the length `layer_multipliers` holds slots for.
7. `if (ple.head_count > ple.head_offsets.len) return error.PleHeadCountInvalid;` -- before any walk
   of the two per-head arrays; this is the measured `index 64, len 64` panic.
8. `if (ple.layers >= config.block_count) return error.PleLayerOutOfRange;`
9. `try check_ple_head_ranges(ple);` -- each half against `ple_head_range_max` before the sum.

Then three postcondition asserts, each paired with the guard above it:
`assert(ple.head_count <= ple.head_offsets.len);`, `assert(ple.layers < config.block_count);`,
`assert(ple.ngram_size <= ple.layer_multipliers.len);`.

Constants it reads, all already owned elsewhere and not re-declared here: `ple_ngram_size_max: u32`
(9 is past it, 8 is the bound), `ple_head_range_max: u64` (`maxInt(i32)`, the row index the gather
addresses), `ple.head_offsets.len` and `ple.head_vocab_sizes.len` (both `[ple_head_count_max]u64`,
64), `ple.layer_multipliers.len` (`[ple_ngram_size_max]u64`). No new constant and no new error name:
`PleHeadCountInvalid`, `PleHeadRangeInvalid`, `PleNgramSizeInvalid`, `PleLayerOutOfRange`,
`PleConvKernelZero` and `PleEmbeddingLengthZero` are all in `Error` already.

Other changes in the file: `read_ple` deletes its `try check_ple_head_ranges(&ple);` line (and
gains a comment saying where those two ranges are checked now); `from_metadata`'s
`try validate(&config);` gains the comment `// the one place a Config's counts are bounded`; the
`Config` doc comment and `check_ple_head_ranges`' doc comment are re-flowed to say that `validate`
runs the ranges over a hand-assembled `Config` too. `check_ple_head_ranges`'s precondition assert
stays, and its doc comment names what the caller owes it: `validate` step 7 bounds `head_count` by
the two fields' length, which is what that assert is paired with.

### 4.2 `src/model/weights.zig`

- `pub const Error = error{ MissingTensor, WrongShape, ShapeOutOfRange, PleLayerIsAttention } || model_config.Error;`
  with the doc comment extended to say why a config's names arrive here.
- `pub fn derived(self: *const Binder) Error!Derived` -- signature unchanged -- starts with
  `try model_config.validate(config);` before the `Derived` literal is filled, so no count is priced
  and no name is looked up for a config that fails. Its doc comment says the config's checks run
  first and that the binder's own `ShapeOutOfRange` is now only for a count that is a valid config
  number but no valid dimension.
- The three guards `derived` repeated are deleted:
  `if (config.ple.head_count > config.ple.head_offsets.len) return error.ShapeOutOfRange;` is gone
  (validate answers `PleHeadCountInvalid`), and the two bare casts become priced:
  `out.ple_dim = try dimension_range(@intCast(config.ple.embedding_length_per_layer_input));` and
  `out.ple_conv_kernel = try dimension_range(@intCast(config.ple.conv_kernel));`. Both casts are
  `u32` -> `u64`, so they cannot lose a bit; `dimension_range` is what refuses a count no stored
  dimension can hold. `assert(out.ple_rows_min >= 1 or config.ple.head_count == 0);` stays.
- `fn ple_rows_min(config: *const Config) u64` -- no error set. The walk adds
  `config.ple.head_offsets[head] + config.ple.head_vocab_sizes[head]` in `u64` directly; no
  `u128`, no `ShapeOutOfRange`. Its doc comment cites `src/models/qwen4exp.cpp:175` for the maximum
  over that sum.
- A new `comptime` block directly after it, the anchor for the safety of that addition:
  `assert(2 * model_config.ple_head_range_max < std.math.maxInt(u64));` and
  `assert(model_config.ple_head_range_max < gguf_tensor_info.element_count_max);`.
  Both are container-scope constant facts, so they go in `comptime { ... }` and cannot be inert:
  the first is what makes the sum in `ple_rows_min` unable to trap, the second is what makes that
  sum a priceable dimension.

### 4.3 Invariants

- A `Config` returned by `from_metadata` has passed `validate`; a `Config` built by hand has passed
  it only if its holder called `validate`, and every consumer that indexes or multiplies config
  counts calls it first. `Binder.derived` is the consumer this task fixes.
- `validate` never asserts on a value a caller could hand over: every refusal it can produce is an
  operating error. Its three asserts judge only what its own guards just bounded.

## 5. Template

- `src/model/config.zig:validate` -- the existing body (the three relations, `divides` first with
  its zero guard) is copied unchanged as steps 1-3; the new guards copy the guard-and-paired-assert
  shape of `src/model/config.zig:check_ple_lengths` and `read_ple`'s
  `assert(ple.layers < block_count); // Postcondition: the bound, in the field's own width.`
- `src/model/weights.zig:derived` -- `dimension_range` call shape, copied for the two PLE counts
  from the `out.conv_columns` line two above.
- `src/gguf/fuzz.zig:1512` -- `try std.testing.expectError(error.TestExpectedEqual, compare_u64(&pinned, 1, 2));`
  is the house shape for pinning a comparison helper; §7 item 1 copies it for `expect_refuses`.

## 6. Steps

Each check is the command and the line it printed in the scratch tree that holds all three
appendices; the base for every "before" count is `a62479b`.

1. Paste Appendix A over `src/model/config.zig`.
   Check: `wc -l src/model/config.zig` -> `609`;
   `git diff --numstat a62479b -- src/model/config.zig` -> `36	9	src/model/config.zig`.
2. Make sure `validate` is reachable: `grep -n "pub fn validate" src/model/config.zig` -> line 548.
   No `_ = &validate;` anchor is needed -- Appendix C's `derived` calls it.
3. Paste Appendix B over `src/model/config_test.zig`.
   Check: `wc -l src/model/config_test.zig` -> `1520`;
   `grep -c '^test ' src/model/config_test.zig` -> `42`.
4. Paste Appendix C over `src/model/weights.zig`.
   Check: `wc -l src/model/weights.zig` -> `1533`;
   `grep -c "return error.ShapeOutOfRange" src/model/weights.zig` -> `2` (in `dimension_range` and
   `product`; the copy in `derived` and the one in `ple_rows_min` are gone).
5. `zig fmt src/model && zig ast-check src/model/config.zig && zig ast-check src/model/config_test.zig && zig ast-check src/model/weights.zig` -- all silent.
   Check: `awk 'length > 100 {print FILENAME":"FNR}' src/model/*.zig` -> no output.
6. `zig build test` -> exit 0 (a passing step prints no test counts).
   Check: `bash fitness/run.sh . out` reports `tests` `537` and `all gates pass`.
7. `zig build fuzz` -> exit 0. `zig build run --prefix "$TMPDIR/zig-out" -- inspect` -> the
   two-shard listing `fitness/holistic/inspect.expected` holds.
8. Run the mutation pass your prompt shows, once, over the three changed files. Report any survivor
   you find; do not run a pass over all of `src/`.

## 7. Tests

Appendix B and Appendix C hold every fixture and every literal; the list says what each test pins.
13 new tests in `src/model/config_test.zig`, in the new section that opens with the marker comment
`// --------------------------------------------------------------- a Config built without a file`,
plus two helpers (`hand_config`, `expect_refuses`, both marked `/// Test helper:`).

1. `a hand-assembled Config passes validate, and the refusal helper reports another error` -- the
   baseline passes; `injects_ple` answers at the fixture's own layer and not below it; and
   `expect_refuses`, which every refusal below routes through, is pinned once by the
   `error.TestExpectedError` form of §5's third bullet.
2. `a hand-assembled Config with no PLE block passes validate with the whole group zero` -- a second
   config carries `layers` past `block_count`, an n-gram of 0 and offsets at `maxInt(u64)` with
   `head_count` 0, and is accepted: the marker is read before the group. Negative space: a gate
   flipped to `!= 0` makes both configs answer `PleNgramSizeInvalid`.
3. `the PLE head count is bounded by the length of the two arrays it indexes` -- `ple_head_count_max`
   heads accepted, then the literals 65 and 100 refused with `PleHeadCountInvalid` (100 is the
   measured input; a guard moved below the walk turns it into an index panic).
4. `a PLE head pair is bounded before its sum, at the bound and past it` --
   `ple_head_range_max - 1` plus 1 accepted; the offset at `ple_head_range_max` refused; the size at
   `maxInt(u64)` refused (a dropped size conjunct is caught here); the offset at `maxInt(u64)`
   refused (the wrapping sum, no panic); and a size of 0 refused on its own, the head that would
   leave `ple_rows_min` with no rows.
5. `the PLE layer index is bounded by block_count, at it and past it` -- 5 of 6 accepted, `layers =
   6` refused, `layers = 9` refused.
6. `the PLE n-gram size is refused outside the range the op implements, at both bounds` -- literals
   0, 1, 9 refused; literals 2 and 8 accepted. No fixture is written as `ple_ngram_size_max + 1`.
7. `a PLE block with no conv taps or no per-layer width is refused, the taps first` -- each zero
   alone refused with its own name, both zero refused with `PleConvKernelZero` (the junction), and
   1 tap / 1 column accepted.
8. `attention heads the KV heads do not tile are refused at each end and at a divisor of 0` --
   5 heads over 2 refused, 4 heads over 3 refused (the other side), `head_count_kv` 0 refused, 6
   over 3 accepted.
9. `more experts used than the model holds is refused, the equal count is not` -- 6 of 5 refused, 5
   of 5 accepted at the bound.
10. `block_count not tiled by the full-attention interval is refused, an interval of 0 too` -- 7
    blocks by an interval of 3 refused, interval 0 refused, interval 6 accepted.
11. `the three relations run before the PLE group, whichever of them breaks` -- three configs, each
    breaking one relation and two PLE guards; the answers are `HeadCountNotMultiple`,
    `TooManyExperts`, `BlockCountNotMultiple`.
12. `the PLE guards refuse each other's neighbour, in the order validate runs them` -- the four
    junctions of §4.1's steps 5-9, each config tripping two adjacent guards and expecting the
    earlier error: `PleConvKernelZero`, `PleNgramSizeInvalid`, `PleHeadCountInvalid`,
    `PleLayerOutOfRange`.
13. `a PLE block of no taps or no width is refused before it is priced at zero` (weights.zig) --
    `derived()` answers `PleConvKernelZero` and `PleEmbeddingLengthZero`, the two counts of T-090's
    first nit; and `ple_dim` priced for `maxInt(u32)` and `ple_conv_kernel` priced for 7 show the
    same two counts going through `dimension_range`.
14. `a PLE head table the config refuses is never priced` (weights.zig, renamed from "a PLE head
    table that cannot is priced" -- see Appendix C) -- 64 heads still prices `ple_rows_min == 637`;
    65 heads answers `PleHeadCountInvalid` from `derived()` and the same error from
    `fix_bind_layer`, whose trace names no tensor (`expectEqualStrings("", refused.trace.name_of())`),
    which is the acceptance's "never reached in the binder"; a pair at `maxInt(u64)` answers
    `PleHeadRangeInvalid`; the pair summing to exactly `model_config.ple_head_range_max` is priced
    at that number, and one row past it answers `PleHeadRangeInvalid`.

## 8. Fitness risks

| fitness function | metric | op | gate | how this change touches it |
|---|---|---|---|---|
| tests | test_ok | `== 1` | yes | 13 new tests, all passing in the scratch tree |
| tests-never-shrink | tests | `no_decrease` | yes | 524 -> 537; the one renamed test keeps its `test` declaration |
| function-length | fn_lines_max | `<= 70` | yes | `validate` grows to 22 lines; the tree's max stays 66 (measured) |
| line-length | line_length_max | `<= 100` | yes | measured 100; `zig fmt` wraps nothing, so each line is typed under 100 |
| assertion-density | assert_density | `>= 2` | yes | 679 -> 683 asserts (measured); the three new postconditions plus two `comptime` asserts, less one deleted in `ple_rows_min` |
| no-vacuous-asserts | vacuous_asserts | `<= 0` | yes | measured 0 on the tree that holds all three appendices; no postcondition restates a guard on a value the write cannot reach |
| no-history-comments | history_refs | `<= 0` | yes | measured 0; no comment names a task id, the plan, or "this task" |
| citations-never-grow | citations_bad | `no_increase` | yes | measured 9 before and after; `qwen4exp.cpp:175` is a non-blank line in both copies of the reference |
| explicit-int-sizes | usize_count | `no_increase` | yes | measured 0 before and after: no `usize` is introduced |
| layering | layer_violations | `<= 0` | yes | `weights.zig` already imports `model/config.zig`; nothing new crosses areas |
| registered-files / referenced-files | unregistered_files, unreferenced_files | `<= 0` | yes | no file added or removed |
| fuzz / fuzz-tests-never-shrink | fuzz_ok, fuzz_tests | `== 1`, `no_decrease` | yes | 6 unchanged, `fuzz` exits 0; `fuzz_edges` moves 822 -> 840 (advisory) |
| real-model-inspect | inspect_real_ok | `== 1` | yes | the real file's config passes `validate` -- measured: `app inspect` on both shards unchanged |
| golden-regen | golden_regen_ok | `== 1` | yes | no golden input changes |
| mutation gates | mutants_survived, mutation_ok | `<= 0`, `== 1` | yes | the round's pass, not run in this plan; the junction and both-sides-of-the-bound inputs in §7 are the answer to `guard-swap`, `boundary` and `limit` mutants on the nine guards |

```fitness-prediction
{"files": 64, "functions": 400, "tests": 537, "loc": 28905, "fn_lines_max": 66, "line_length_max": 100, "asserts": 683, "assert_density": 2.1298701298701297, "usize_count": 0, "history_refs": 0, "vacuous_asserts": 0, "fuzz_tests": 6, "citations_bad": 9, "allocation_sites": 3}
```

## 9. Out of scope

- Only `src/model/config.zig`, `src/model/config_test.zig` and `src/model/weights.zig` change. No
  file is created or deleted, and `tests/`, `src/gguf/`, `src/ops/`, `src/cli/`, `build.zig` and
  `fitness/` are untouched.
- Do not move `check_ple_lengths`, `check_ple_counts`, `read_ple`'s `layers[0]` guard, or any
  `get_int_array` length check into `validate`: each bounds the length of the array read on the line
  after it, and the task keeps the file-shape checks where they are.
- Do not add a PLE range guard to `weights.zig`'s `derived` or `ple_rows_min`, and do not give
  `ple_rows_min` an error set back. `validate` owns those bounds.
- Do not add new error names to either `Error` set, and do not add new `pub const` limits to either
  file: `ple_head_count_max`, `ple_ngram_size_max` and `ple_head_range_max` already own every bound.
- Do not touch `check_ple_head_ranges`' body, the `Ple` struct, `key_reads`, `ple_key_reads`, or
  `testing.zig`'s fixture.
- No whole-tree mutation pass (`fitness/mutate.sh` over all of `src/`); the pass your prompt names
  over the three changed files is the one to run.
- No README, backlog, or `factory/` file is edited; T-090's nits are dropped by the human once the
  report says which two §4.2 deleted the guards for.

## Appendix A: `src/model/config.zig` (whole file, 609 lines)

The file as the scratch tree holds it, with every change of §4.1 applied. Paste it over the whole file.

```zig
//! The model's hyperparameters: the `qwen4exp.*` keys named in `docs/ROADMAP.md`, read out of a
//! parsed `gguf.File` into one `Config`, and the questions every later layer asks of them — which
//! mixer layer *n* runs, a full-attention one or a DeltaNet one, and the scalars of the PLE block
//! that turns a token window into the hashed n-gram embedding PLE injects. Everything above this
//! file gets its shapes from here, so
//! a wrong number here is a wrong shape everywhere: the reads are strict about types and the
//! relations between the counts are checked as operating errors, never asserted.
//!
//! `general.architecture` is checked **before** any hyperparameter is read, because a file for
//! another architecture may hold these same keys with meanings that do not apply here: refusing
//! has to come first, not after the hyperparameter keys happened to parse. The architecture key is
//! the only one read here that carries no `qwen4exp.` prefix (`docs/GGUF.md`, "Metadata").
//!
//! Integer keys may hold any of the eight GGUF integer types — the format does not fix which, and
//! this repository has seen the same key written `uint32` by one writer and `int32` by another —
//! so `get_u32` widens every one to `u64` and range-checks it before narrowing. Float keys are
//! strict `float32`, which is what the real file holds; rounding a `float64` down into a count
//! would invent a hyperparameter the file never declared.

const std = @import("std");
const assert = std.debug.assert;

const gguf = @import("../gguf/file.zig");
const gguf_metadata = @import("../gguf/metadata.zig");
const ple_rows = @import("../ops/ple_rows.zig"); // the op that consumes two of the PLE counts

const Value = gguf_metadata.Value;

/// Every way `from_metadata` can fail. Input problems are errors, never assertions: a GGUF file
/// is attacker-controlled data, and a `Config` is a plain struct a caller can assemble by hand.
/// One name per reason, so a caller can tell a missing key from a wrong kind of value.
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
    InvalidArrayElementType, // the array under an array key holds elements of another type
    InvalidArrayLength, // the array's element count is not the count this key must hold
    PleLayerOutOfRange, // a PLE layer index negative, or at or past `block_count`
    PleHeadRangeInvalid, // a head's offset and size do not fit the row index the gather addresses
};

/// The only architecture this runtime runs (`docs/ROADMAP.md`). Every key below is this name plus
/// a dot, which is why the name is a constant rather than a literal inside `check_architecture`.
pub const architecture_name: []const u8 = "qwen4exp";

/// The architecture key, the one key `from_metadata` reads that carries no architecture prefix.
const key_general_architecture: []const u8 = "general.architecture";

/// The key whose presence is the question "does this model have PLE layers at all".
/// `from_metadata` asks only whether the key is in the file, and `read_ple` reads the one layer
/// index it holds. The reference asks the same question before it reads any of the scalars below:
/// it counts the array (`src/models/qwen4exp.cpp:69-70`) and enters the block only when the count
/// is above zero.
pub const key_ple_layers: []const u8 = "qwen4exp.ple.layers";

/// The three PLE arrays the reference reads after the scalars: the rolling-hash multipliers, and
/// the per-head offset and size of each head's hashed-embedding table. The reference reads them
/// with its array reader, which compares the element count against the length it asked for
/// (`src/llama-model-loader.cpp:375-381`); the length of each comes from a count read above it.
pub const key_ple_layer_multipliers: []const u8 = "qwen4exp.ple.layer_multipliers";
pub const key_ple_head_offsets: []const u8 = "qwen4exp.ple.head_offsets";
pub const key_ple_head_vocab_sizes: []const u8 = "qwen4exp.ple.head_vocab_sizes";

/// The key that would name the recurrent layers one by one. The interval is the rule this runtime
/// uses, and the reference lets this list win wherever both keys are present
/// (`src/models/qwen4exp.cpp:128`), so a file that carries it is refused rather than half-read.
const key_attention_recurrent_layers: []const u8 = "qwen4exp.attention.recurrent_layers";

/// The two limits of the PLE op, named by the file that owns them: a `Config` whose PLE counts fall
/// outside them describes a block this runtime cannot address.
pub const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;
pub const ple_head_count_max: u32 = ple_rows.head_count_max;

/// How many sections `qwen4exp.rope.dimension_sections` holds. The reference reads it into a
/// `std::array<int, 4>` and requires exactly that length
/// (`src/llama-hparams.h:164`, `src/models/qwen4exp.cpp:31`). Units: sections.
pub const rope_section_count: u32 = 4;

/// How many layer indices `qwen4exp.ple.layers` may hold. The reference loops the array but refuses
/// a second PLE layer (`src/models/qwen4exp.cpp:73-77`), so this runtime reads one. Units: layers.
pub const ple_layer_count: u32 = 1;

/// The largest row index the PLE gather can address. The reference narrows the file's `uint64`
/// offset and size to a `uint32` row index and rejects a pair that does not fit
/// (`src/models/qwen4exp.cpp:115-124`), so a pair has to stay inside a signed 32-bit range.
/// Units: vocabulary rows.
pub const ple_head_range_max: u64 = std.math.maxInt(i32);

/// The element type an array key must declare for a field of Zig type `T`: `int32` for the two
/// index arrays, `uint64` for the three value arrays. Any other element type is
/// `InvalidArrayElementType`, never a conversion.
fn array_element_type(comptime T: type) gguf_metadata.ValueType {
    return switch (T) {
        i32 => .int32,
        u64 => .uint64,
        else => @compileError("config reads int32 and uint64 arrays, not " ++ @typeName(T)),
    };
}

/// One PLE metadata key and the `Ple` field it fills, in read order. The order is what makes the
/// fallback work: the optional row is the one the reference marks optional because "files written
/// before this key fall back to the EOS token" (`src/models/qwen4exp.cpp:89-90`), and the fallback
/// below substitutes the EOS id this very table reads one row above it.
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
/// inferred: `indexer_head_count` is `qwen4exp.attention.indexer.head_count`, and `hyper_connection
/// .count` is `hyper_connection_count`, so no rule turns one name into the other. `from_metadata`
/// reads one row per `Config` field, in field order; a field with no row here is a compile error.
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
    // The PLE group's gate: the only row that does not name a `u32` or `f32` field, because the
    // group is read behind this key's presence and its value is never looked at.
    .{ .field = "ple", .key = key_ple_layers },
};

/// The PLE block: the n-gram hash that turns a token window into the hashed embedding PLE injects.
/// The reference injects it at the layers the `qwen4exp.ple.layers` array names, and refuses a list
/// of more than one (`src/models/qwen4exp.cpp:73-77`); this file reads only that array's presence,
/// so the group is read for any file that carries the key. A file with no such key has no PLE at
/// all, and this group is all zeroes; `head_count` is zero exactly then, because
/// `check_ple_counts` refuses a declared block with no heads. Every count is bounded by what
/// `src/ops/ple_rows.zig` addresses. Every field defaults to zero: that is what a `Ple` assembled
/// field by field carries, and the same starting point `read_ple` gives the struct before it reads
/// any key.
pub const Ple = struct {
    ngram_size: u32 = 0,
    heads_per_ngram: u32 = 0,
    conv_kernel: u32 = 0,
    eos_token_id: u32 = 0,
    image_token_id: u32 = 0,
    embedding_length_per_layer_input: u32 = 0,
    /// Derived, never read: `(ngram_size - 1) * heads_per_ngram`, which the reference derives the
    /// same way (`src/models/qwen4exp.cpp:95`). Zero says the file declared no PLE block.
    head_count: u32 = 0,
    /// The one layer index the `qwen4exp.ple.layers` array holds, 0 when the file declares no PLE
    /// block. The reference loops that array but refuses a second entry
    /// (`src/models/qwen4exp.cpp:73-77`), and rejects an index outside `0 .. n_layer_all - 1`
    /// (`:79-81`); `read_ple` does both, so this field is always a layer of this model.
    layers: u32 = 0,
    /// One entry per n-gram position: the multiplier of the rolling hash
    /// (`src/models/qwen4exp.cpp:104,108`). Slots past `ngram_size` are zero.
    layer_multipliers: [ple_ngram_size_max]u64 = @splat(0),
    /// Per head: the first row of that head's hashed-embedding table, and how many rows it holds
    /// (`src/models/qwen4exp.cpp:105-106`). The file holds both as `uint64`;
    /// `check_ple_head_ranges` refuses a pair that does not fit the `int32` row index the gather
    /// computes (`:115-124`), so a later op can narrow them without re-checking. Slots past
    /// `head_count` are zero.
    head_offsets: [ple_head_count_max]u64 = @splat(0),
    head_vocab_sizes: [ple_head_count_max]u64 = @splat(0),
};

comptime {
    // The two per-head fields hold one entry per head, alike in length, because both are sized to
    // the same bound: the walk in `check_ple_head_ranges` reads them at one and the same index.
    // The length is a fact of the field types, so the compiler checks it and no input can.
    const no_ple: Ple = std.mem.zeroes(Ple);
    assert(no_ple.head_offsets.len == no_ple.head_vocab_sizes.len);
}

/// Which kind of mixer one layer runs — the two kinds the reference sets per layer in its
/// `is_recr_impl` bitset (`src/models/qwen4exp.cpp:127-134`).
pub const Layer_kind = enum { delta_net, attention };

/// The hyperparameters of `architecture_name`, one field per row of `key_reads`, in field order.
/// No defaults: a `Config` only ever comes out of `from_metadata`, which requires every key the
/// table holds and runs `validate` over the relations and ranges below. Nothing is derived except
/// the PLE group's head count, whose two factors the file does declare, so every later layer reads
/// what the file said.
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
    /// RoPE: the four dimension sections, the real shard's `int32` array `[11, 11, 10, 0]`
    /// (`src/models/qwen4exp.cpp:31`). Their sum, 32, is half the `rope_dimension_count` of 64 this
    /// file reads; the runtime that applies them is a later task, and nothing here checks that sum.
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

/// The `Config` this file declares: architecture checked first, then one read per `Config` field
/// in field order, then the relations between them. The function owns no check of its own — every
/// guard lives in the helper it belongs to, so the order of the guards is the order of the calls
/// here: a wrong architecture answers before a missing key is noticed, and a value no `u32` holds
/// is refused before any relation looks at it. Allocates nothing; `file.bytes` outlives the result.
pub fn from_metadata(file: *const gguf.File) Error!Config {
    try check_architecture(file);
    try check_recurrent_layers(file); // the interval is the only layer rule this runtime reads
    var config: Config = undefined;
    const Rope_sections = [rope_section_count]i32; // the one array field of `Config` itself
    // Zig 0.17 gives the field names and the field types as two parallel arrays of `@typeInfo`.
    const info = @typeInfo(Config).@"struct";
    // Row `i` of the table belongs to field `i`. The walk is over the fields, so a struct field
    // with no row is an out-of-bounds row -- a compile error, never an `undefined` field -- and the
    // test below names each row's field to catch a row put at the wrong index.
    inline for (info.field_names, info.field_types, 0..) |name, field_type, index| {
        const read: Key_read = key_reads[index];
        // The field's own type picks the reader: `f32` goes to `get_f32`, every other field the
        // struct holds today is a count and goes to `get_u32`. A field of another type -- a future
        // array key such as a `[4]u32` -- is refused at the assignment below, where the value the
        // reader hands back no longer fits the field, and that is where a new reader goes. The one
        // field that is neither is the `Ple` group: its row names the key that opens a whole block.
        if (field_type == Ple) {
            comptime {
                // `read_ple` bounds the PLE layer index by `block_count`, and this walk is the read
                // order, so the row that fills `block_count` has to come before the `ple` row.
                assert(std.meta.fieldIndex(Config, "block_count").? < index);
            }
            @field(&config, name) = try read_ple(file, read.key, config.block_count);
        } else if (field_type == Rope_sections) {
            // The one array key outside the PLE block. Its length is the field's own, so a file
            // with three or five sections is refused rather than half-read.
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
    // Postcondition: the walk read one key for every row of the table, in field order.
    assert(info.field_names.len == key_reads.len);
    // Reaching here means every row of the table and the architecture key were found in the file.
    assert(file.entries.len >= key_reads.len + 1);
    return config;
}

/// `general.architecture` must name `architecture_name`, and must be a string to be a name.
/// A wrong or non-string architecture is `UnsupportedArchitecture` rather than `MissingKey`: the
/// key *is* there, the file is just not for this runtime.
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
/// are present (`src/models/qwen4exp.cpp:128`). The check runs after the architecture and
/// before a single hyperparameter, so the refusal does not depend on the rest of the metadata.
fn check_recurrent_layers(file: *const gguf.File) Error!void {
    if (gguf.find_metadata(file, key_attention_recurrent_layers) != null) {
        return error.RecurrentLayersUnsupported;
    }
    // The two presence checks of this file must look for two different keys, and both of them must
    // name this architecture: change either constant and one of these two fires.
    assert(!std.mem.eql(u8, key_attention_recurrent_layers, key_ple_layers));
    assert(std.mem.startsWith(u8, key_attention_recurrent_layers, architecture_name ++ "."));
}

/// The PLE block, read only when the file declares PLE layers at all: `gate_key` is the key of the
/// `ple` row of `key_reads`, and its own value is never read. Every key of the block is an integer;
/// the reference reads the same six (`src/models/qwen4exp.cpp:85-91`) and turns every zero default
/// into a rejection (`:92-93`), which is what `check_ple_lengths` and `check_ple_counts` do here.
fn read_ple(file: *const gguf.File, gate_key: []const u8, block_count: u32) Error!Ple {
    var ple: Ple = std.mem.zeroes(Ple);
    if (gguf.find_metadata(file, gate_key) == null) return ple; // a model with no PLE layers
    inline for (ple_key_reads) |read| {
        if (read.optional) {
            // An absent key means a file written before the key existed; the EOS id read one row
            // above is what the reference substitutes for it.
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
    // Postcondition: the block fits the op the layer will call -- the two limits the checks above
    // each refused outside of.
    assert(ple.ngram_size >= 2 and ple.ngram_size <= ple_ngram_size_max);
    assert(ple.head_count <= ple_head_count_max); // Paired with the check that derived it.

    // The four arrays, in the order the reference reads them
    // (`src/models/qwen4exp.cpp:71,104-106`), each with the length its own count prices. The gate
    // key is read again here, as the array it is: the check above only asked whether it exists.
    // The two per-head ranges are not checked here: `validate` reads the whole `Config`, which is
    // where every consumer of one can rely on them, and it reaches a hand-assembled `Config` too.
    var layers: [ple_layer_count]i32 = undefined; // the element type the real file carries
    try get_int_array(file, gate_key, i32, &layers, ple_layer_count);
    if (layers[0] < 0 or @as(i64, layers[0]) >= @as(i64, block_count)) {
        return error.PleLayerOutOfRange; // the reference's own bound (`qwen4exp.cpp:79-81`)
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
/// size past it, or a pair whose sum passes it, names a table this runtime cannot address
/// (`src/models/qwen4exp.cpp:115-124`, where the reference narrows both `uint64` to a `uint32` row
/// index and rejects what does not fit, its size test at `:118` running before the sum at `:119`).
/// Each half is bounded on its own before the sum is taken because `+` on a `u64` traps on
/// overflow: a size past the bound answers this error rather than a panic. The bound is
/// `ple_head_range_max` rather than `maxInt(u32)`: the row index is signed. `validate` runs this
/// over the whole `Config`, so a `Config` assembled by hand is bounded the same way as one read
/// out of a file; the caller has bounded `head_count` by the two fields' own length, which is what
/// the assert below is paired with.
pub fn check_ple_head_ranges(ple: *const Ple) Error!void {
    // Precondition: the count the walk runs to is bounded by the number the fields' own length is
    // sized to, one number named in two places -- `src/ops/ple_rows.zig` and `Ple` above.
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

/// The `count` elements of type `T` under `key`, in file order, into the caller's slots. Guards
/// in order: the key must exist, then it must hold an array, then the array's element type must be
/// the one this key holds, then the element count must be exactly `count` -- the reference
/// compares the length and refuses a mismatch rather than filling the first slots
/// (`src/llama-model-loader.cpp:375-381`). Nothing is decoded before all four hold. A scalar under
/// an array key is `InvalidValueType`, the answer the scalar readers give an array. The slots from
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
    // `src/ops/ple_rows.zig` and the field's length from `Ple` above, two owners of one number.
    assert(count <= out.len);
    // Precondition, from `parse_array`: a fixed-width array's payload is element width times its
    // count, so every element slice below sits inside the file. The count guard above is what makes
    // the payload's own length the length this call reads.
    assert(array.bytes.len == @as(u64, count) * @as(u64, @sizeOf(T)));
    for (out[0..count], 0..) |*slot, index| {
        const at: u64 = index * @as(u64, @sizeOf(T));
        slot.* = std.mem.readInt(T, array.bytes[at..][0..@sizeOf(T)], .little);
    }
    @memset(out[count..], 0); // the slots the file does not fill, so a whole-field walk stops
}

/// Does PLE inject at `layer`? Exactly the layer the `qwen4exp.ple.layers` array names, and no
/// other: the reference sets its `is_ple_impl` bit for the layers of that array
/// (`src/models/qwen4exp.cpp:78-83`) and `is_ple` answers from that bitset
/// (`src/llama-hparams.cpp:277-283`), where an index at or past `n_layer_all` aborts the process.
/// Here such an index answers false, and a file whose layer index is out of range never reaches
/// this function: `read_ple` refuses it with `PleLayerOutOfRange`. A `Config` can be assembled by
/// hand as well as by `from_metadata`, so nothing here asserts -- the shape of
/// `is_full_attention`.
pub fn injects_ple(config: *const Config, layer: u32) bool {
    if (config.ple.head_count == 0) return false; // no PLE block: the marker `Ple`'s doc names
    return layer == config.ple.layers;
}

/// The two PLE lengths that cannot be zero: the conv window and the width of the embedding the
/// block makes (`src/models/qwen4exp.cpp:92-93`, each a rejection naming its own key). A key the
/// file leaves out is `MissingKey` from the read above, before either guard here.
fn check_ple_lengths(ple: *const Ple) Error!void {
    if (ple.conv_kernel == 0) return error.PleConvKernelZero;
    if (ple.embedding_length_per_layer_input == 0) return error.PleEmbeddingLengthZero;
    assert(ple.conv_kernel > 0); // Paired with the guard above.
    // Paired with the other guard of this function.
    assert(ple.embedding_length_per_layer_input > 0);
}

/// The PLE head count the two counts derive, `(ngram_size - 1) * heads_per_ngram`
/// (`src/models/qwen4exp.cpp:95`), and the two bounds it has to land inside. The n-gram size is
/// checked **before** the product: the reference derives first (`:95`) and bounds after (`:97`,
/// `:100`), so there an n-gram of 0 wraps the subtraction into a huge count, where here the same
/// subtraction would stop the process. The product is taken wide, so `heads_per_ngram` cannot
/// overflow it either.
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
/// exist, then its type must be an integer, then the value must fit a `u32` — the bound is
/// on the widened value, **before** any narrowing, so truncation can never smuggle a too-large
/// number past it. A negative signed value is `OutOfRange` at `widen_signed`, before the bound.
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

/// A signed GGUF integer as a `u64`. Zig 0.17's `@truncate` refuses a signed operand and
/// `@intCast` of a negative is undefined rather than an error, so the sign is checked as an
/// operating error first: a negative count is corrupt input, not a programmer error.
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
/// models this runtime loads, so a zero, negative, NaN or infinite one is `OutOfRange`.
/// The test `!(number > 0.0)` catches NaN on the same line as zero and the negatives.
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
/// config count, or multiplies counts into a dimension, relies on this having run. Guards in
/// order: the three `u32` tiling relations first, because their two divisors are what every later
/// count is grouped by; then the PLE group, whose zero head count is the marker `injects_ple`
/// reads for a model with no PLE block at all -- `read_ple` zeroes the whole group in that case,
/// so a block with no heads has no range of its own left to bound. `from_metadata` calls this
/// last, over the `Config` it read; the bounds `read_ple` sets on its own numbers are the same
/// ones earlier, because the counts there price the length of the array read after them.
pub fn validate(config: *const Config) Error!void {
    if (!divides(config.head_count, config.head_count_kv)) return error.HeadCountNotMultiple;
    if (config.expert_used_count > config.expert_count) return error.TooManyExperts;
    if (!divides(config.block_count, config.full_attention_interval)) {
        return error.BlockCountNotMultiple;
    }
    const ple: *const Ple = &config.ple;
    if (ple.head_count == 0) return; // no PLE block: the marker every consumer reads
    try check_ple_lengths(ple);
    // The n-gram length the PLE op implements, and the length `layer_multipliers` holds slots for.
    if (ple.ngram_size < 2 or ple.ngram_size > ple_ngram_size_max) {
        return error.PleNgramSizeInvalid;
    }
    // The head count indexes the two per-head arrays, so it is bounded by their own length before
    // any walk of them runs.
    if (ple.head_count > ple.head_offsets.len) return error.PleHeadCountInvalid;
    if (ple.layers >= config.block_count) return error.PleLayerOutOfRange; // a layer of this model
    try check_ple_head_ranges(ple);
    // Postcondition: the two arrays a consumer indexes by `head_count` hold the slots it names.
    assert(ple.head_count <= ple.head_offsets.len);
    assert(ple.layers < config.block_count); // Paired with the guard, in the field's own width.
    assert(ple.ngram_size <= ple.layer_multipliers.len); // the other array these counts price
}

/// Does `group` tile `count` exactly? The zero guard comes first **because it divides next**:
/// a `head_count_kv` or `full_attention_interval` of zero is corrupt input, and dividing by it
/// would stop the process instead of reporting it. Multiplication replaces `%` so the remainder
/// question is asked in the direction the model uses: `count` split into `groups` of `group`.
fn divides(count: u32, group: u32) bool {
    if (group == 0) return false; // Before the division below.
    const groups: u32 = count / group;
    assert(groups <= count); // Groups of at least one never outnumber the total.
    assert(groups * group <= count); // The groups fit inside the count, so no overflow either.
    return groups * group == count; // Exact tiling, nothing left over.
}

/// Which kind of mixer `layer` runs: the same answer `is_full_attention` gives, as a value rather
/// than a `bool`, and the same recurrence `(layer + 1) % full_attention_interval == 0`
/// (`src/models/qwen4exp.cpp:128-133`). `layer` is a zero-based index, not a one-based count —
/// the `+ 1` inside `is_full_attention` is what turns it into one. An interval of 0 is refused here
/// rather than answered `.delta_net`, because `validate` rules it out of every `Config` this file
/// hands back and an interval that tiles nothing has no kind to name.
pub fn layer_kind(config: *const Config, layer: u32) Error!Layer_kind {
    if (config.full_attention_interval == 0) return error.FullAttentionIntervalZero;
    assert(config.full_attention_interval != 0); // Paired with the guard: 0 is never answered.
    return if (is_full_attention(config, layer)) .attention else .delta_net;
}

/// Is `layer` one of the full-attention layers? Every `full_attention_interval`-th layer, going
/// from one: layer 3 with interval 4, so the real model's 48 blocks hold 12 of them
/// (`docs/ROADMAP.md`). The sum is one bit wider than `layer`, because `layer` may be
/// `maxInt(u32)` and a `u32` `+ 1` there would panic; the interval is zero-checked because a
/// `Config` can be assembled by hand, not only by `from_metadata`.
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

## Appendix B: `src/model/config_test.zig` (whole file, 1520 lines)

The file as the scratch tree holds it: the two `/// Test helper:` functions and the 13 tests of §7 items 1-12, appended after the file's last test, plus the two new aliases at the top of the import block. Paste it over the whole file.

```zig
//! The tests of `config.zig`: every one builds a metadata-only GGUF with the fixture of
//! `testing.zig`, parses it with `gguf/file.zig`, and asks `config.zig` the question under test,
//! so what reaches `from_metadata` is a file this repository's own writer wrote and its own reader
//! read back. Each test declares its own `fixture_buffer_bytes` buffer and keeps it alive as long
//! as it holds the `File`: `gguf.parse` copies no bytes, so every key and string value it hands
//! back is a view into that buffer.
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
const check_ple_head_ranges = config_module.check_ple_head_ranges;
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
    // Both fixture helpers assert where the plain fixture's bytes end — `fixture_infos_end` of
    // header and entries, padded to `fixture_bytes` — and both switch that assert off for a
    // modified fixture. Each of the four shapes below moves the entries by a whole alignment step
    // or more, so the padded file length moves with them and a helper that left its byte-map assert
    // switched on for one of these panics. Every expected length below is priced from
    // `fixture_specs` and `array_specs`, so adding a row to either table moves it too.
    const architecture: Spec = spec_row("general.architecture");
    const architecture_bytes: u64 = spec_bytes(architecture); // the row this test drops

    // A dropped key: `general.architecture` costs 8 + 20 key bytes + 4 type id + 8 + 8 value = 48
    // bytes, so the entries stop 48 below `fixture_infos_end` and the file is that rounded up, two
    // alignment steps below the plain fixture. And a file with no architecture key misses a key.
    const dropped_infos_end: u64 = fixture_infos_end - architecture_bytes;
    const dropped_len: u64 = gguf_tensor_info.data_start(dropped_infos_end, gguf.alignment_default);
    var dropped_buffer: [fixture_buffer_bytes]u8 = undefined;
    var dropped: gguf.File = try parse_fixture(std.testing.allocator, &dropped_buffer, .{
        .omitted_key = "general.architecture",
    });
    defer gguf.deinit(&dropped, std.testing.allocator);
    try std.testing.expectEqual(dropped_len, @as(u64, dropped.bytes.len)); // 48 bytes shorter
    try std.testing.expectError(error.MissingKey, from_metadata(&dropped)); // every key is required

    // A longer architecture name: the value grows from 16 bytes (a `u64` length plus "qwen4exp")
    // to 48 (a length plus 40 bytes), so the entries end 32 bytes above the plain fixture's and the
    // file is that rounded up, one alignment step *above* `fixture_bytes`. The name is still not
    // this runtime's.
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

    // The same move through the fixture's *second* replacement, which no other test combines with
    // a length change: both helpers must keep their byte-map assert switched off for it too.
    var second_buffer: [fixture_buffer_bytes]u8 = undefined;
    var second: gguf.File = try parse_fixture(std.testing.allocator, &second_buffer, .{
        .replaced_key2 = "general.architecture",
        .replacement2 = .{ .string = other_name },
    });
    defer gguf.deinit(&second, std.testing.allocator);
    try std.testing.expectEqual(longer_len, @as(u64, second.bytes.len)); // the same length again
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&second));

    // A broken array row in the fixture's *second* break slot, on its own. The derived head count
    // prices this row, so writing its 16 sizes as `int32` rather than `uint64` takes away half a
    // row: the entries stop 64 bytes below `fixture_infos_end` and the file is that rounded up,
    // two alignment steps below `fixture_bytes`. The row now carries the wrong element type.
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
    // The read walk pairs row `i` of the table with field `i` of the struct, so a row put at the
    // wrong index reads the neighbouring key into the wrong field. Nothing at compile time joins
    // `Key_read.field` to the struct -- the walk reads `read.key`, never `read.field` -- so these
    // name comparisons are what a misnamed or misplaced row trips.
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
    // The fixture holds exactly the keys this file reads, plus the architecture key: the gate key
    // in `key_reads` and the group's own keys in `ple_key_reads`.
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
    // Three prices pinned by a literal and not by the table: a `bool`, an `int64` and a 3-byte
    // string, each under the one-byte key "k" -- 8 bytes of key length, the key's own byte, a
    // value's 4-byte type id, and the value at 1, 8 and 8+3 bytes. `build_fixture` checks the same
    // function against the writer for every row the fixture writes, entry by entry.
    try std.testing.expectEqual(@as(u64, 14), spec_bytes(.{ .key = "k", .value = .{
        .bool = true,
    } })); // 8 length prefix + 1 key byte + 4 type id + 1 for a `bool`
    try std.testing.expectEqual(@as(u64, 21), spec_bytes(.{ .key = "k", .value = .{
        .int64 = -1,
    } })); // 8 + 1 + 4 + 8 for an `int64`
    try std.testing.expectEqual(@as(u64, 24), spec_bytes(.{ .key = "k", .value = .{
        .string = "abc",
    } })); // 8 + 1 + 4 + 8 length + 3 bytes of name
    // The fixture's own first row: "general.architecture" is 20 bytes, the value an 8-byte name.
    try std.testing.expectEqual(@as(u64, 48), spec_bytes(spec_row("general.architecture")));
}

test "every key of the fixture's table is required: dropping any one is MissingKey" {
    // Two rows of the table are not required: the gate key of the PLE block, whose *presence* is
    // the question and whose value is never read, and the one key the reference marks optional.
    // Both answers belong to the tests below, each naming the key it drops.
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

    // The widest value each unsigned type holds, read back under `context_length`. Width alone is
    // not enough to pin the writer: an unsigned type written under a signed type id comes back
    // negative and is refused, so these three have to come back as the numbers they are.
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
    // Zero is the value `widen_signed`'s `value < 0` guard lets through: the smallest value that
    // is not negative, in each of the four signed GGUF types. `context_length` carries it because
    // it enters no relation in `validate`, so an accepted zero here is accepted by the whole of
    // `from_metadata`, not by one guard on its own. A guard weakened to `value <= 0` refuses
    // every one of the four zeros below, which is what these four pin.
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

    // The value has to be usable as well as a `float32`: a file declaring an epsilon of zero or
    // an infinite freq_base is corrupt, and `get_f32` refuses it. NaN is here because the
    // comparison that catches zero and the negatives has to catch it too.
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
    // The fixture's own numbers, from the untouched file: 24 attention heads, and 10 of its 512
    // experts used. They are what the two replacements below break, one per guard of `validate`.
    var plain_buffer: [fixture_buffer_bytes]u8 = undefined;
    var plain: gguf.File = try parse_fixture(std.testing.allocator, &plain_buffer, .{});
    defer gguf.deinit(&plain, std.testing.allocator);
    const model: Config = try from_metadata(&plain);
    try std.testing.expectEqual(@as(u32, 24), model.head_count);
    try std.testing.expectEqual(@as(u32, 10), model.expert_used_count);
    try std.testing.expectEqual(@as(u32, 512), model.expert_count);

    // Both relations broken in the same file: 24 heads are not tiled by 5 KV heads (24 / 5 leaves
    // 4 over), and 10 experts are used out of 1. The head guard comes first in `validate`, so it
    // is the error that reaches the caller; a `validate` that asked the expert question first
    // answers `TooManyExperts` here, and no single-relation test can tell.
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
    // Patched by hand rather than read from a file: `validate` refuses a zero interval, and a
    // `Config` is a plain struct that a caller can assemble without going through it.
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

/// Test helper: the `Config` the fixture answers when varied by `fixture`. The buffer ends inside:
/// every field of `Config` is a number, so nothing in the answer views the fixture's bytes.
fn config_of(fixture: Fixture) !Config {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, fixture);
    defer gguf.deinit(&file, std.testing.allocator);
    return from_metadata(&file);
}

/// Test helper: the error the varied fixture answers. A fixture that builds a `Config` instead of
/// answering fails here, so an expected error is an answer and not a crash on the way to it.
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
    // Every reader refuses a row of the wrong element type before it decodes one of its elements,
    // so no error test sees these bytes. They are the file's own, read back from the parsed entry:
    // the `qwen4exp.ple.head_offsets` row is a `uint64` one of 16 elements, and this file writes it
    // as 16 `int32`, every one the marker -- not the offsets of the row it breaks, and not what the
    // same scratch held for the `int32` rows written before it, the four sections and the one
    // layer index.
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
    // Every count below is a literal the test states, never the count the file's own scalars imply
    // plus or minus one: moving a bound would move such an input with it, so only a stated count
    // tells the two answers apart. The counts this fixture's scalars price are four sections, one
    // layer, `ngram_size` 3 multipliers, and the derived `head_count` 16 per-head values.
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
    // Four of the five array keys. The fifth, `qwen4exp.ple.layers`, is the gate of the whole PLE
    // block: dropping it closes the block instead of missing a key, and the PLE tests above pin
    // that answer for every field of it. The table walk of the missing-scalar test never sees these
    // four rows, because array rows live in `array_specs`, not `fixture_specs`.
    try expect_config_error(.{
        .omitted_key = "qwen4exp.rope.dimension_sections",
    }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_layer_multipliers }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_head_offsets }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_head_vocab_sizes }, error.MissingKey);
}

test "an array key holding a scalar is InvalidValueType, not MissingKey" {
    // The key is in the file and its entry is a scalar: the array row is dropped and the value
    // written back under the same key, so one entry of a scalar type sits where `get_int_array`
    // asks for `.array`. A reader that treated "not an array" as "absent" answers `MissingKey`
    // here, and a caller cannot tell a wrong type from a missing key.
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
    // The fixture cannot express this pair: `Element_at.value` is `i64`, so the largest size a
    // broken row can carry is `maxInt(i64)`, and the bound plus that still fits a `u64` -- that sum
    // would not trap. The call goes to the guard directly, the way the test below goes to the array
    // reader. The offset is at the bound and the size is `maxInt(u64)`, the pair whose sum would
    // trap: without the size half of the guard, `offset + size` is a `u64` overflow and the answer
    // is `panic: integer overflow`, not the `PleHeadRangeInvalid` the test asks for.
    var ple: Ple = .{};
    // A `Ple` assembled field by field starts where `read_ple` starts: every field at zero, the
    // three array fields included, which is the answer a file with no PLE block gives back.
    try std.testing.expectEqual(std.mem.zeroes(Ple), ple);
    ple.head_count = 1;
    ple.head_offsets[0] = ple_head_range_max; // `maxInt(i32)`, the bound itself
    ple.head_vocab_sizes[0] = std.math.maxInt(u64); // past any bound the sum could hold
    try std.testing.expectError(error.PleHeadRangeInvalid, check_ple_head_ranges(&ple));
}

test "an array read zeroes the caller's slots past the elements the file holds" {
    // `read_ple` zeroes the whole `Ple` struct before it asks for any array, so no fixture shows
    // what this reader does with the slots past an array's count. This call hands it a field full
    // of a value the fixture's rows never hold, and asks for the fixture's three multiplier rows
    // out of the eight slots the field has.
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

// --------------------------------------------------------------- a Config built without a file

/// Test helper: a `Config` assembled field by field, with no GGUF behind it — the shape `Config`'s
/// own doc allows a caller to build, and the only way a count outside what `validate` bounds can
/// reach a consumer that indexes an array by it or prices a dimension from it. The answer is
/// `Error!Config` so that the `try validate` at the end of this helper is the precondition that the
/// baseline passes every check its tests below break one at a time. Every count differs from every
/// other count a nearby guard reads, so a guard pointed at the wrong field answers another error: 6
/// blocks tiled by an interval of 3, 4 attention heads over 2 KV heads, 5 experts of which 2 are
/// used, and a PLE block of 6 heads over n-grams of 4, injected at layer 5, the last block.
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
    config.ple.ngram_size = 4;
    config.ple.heads_per_ngram = 3; // the count `read_ple` would derive 6 heads from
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

/// Test helper: `validate`'s answer for a hand-assembled config, expected to be `expected`. The one
/// pin of this helper is the refusal test that opens the block below.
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
    // way `src/gguf/fuzz.zig:1512` pins its comparison helpers: a config that answers nothing must
    // come back as a failed expectation, not as a pass. The same helper on a config refused with
    // the name it was handed is the accepted side.
    var past: Config = base;
    past.ple.head_count = 65;
    const accepted: Error!void = validate(&base);
    const missed: anyerror!void = std.testing.expectError(error.TooManyExperts, accepted);
    try std.testing.expectError(error.TestExpectedError, missed);
    try expect_refuses(past, error.PleHeadCountInvalid);
}

test "a hand-assembled Config with no PLE block passes validate with the whole group zero" {
    // `read_ple` zeroes the whole `Ple` for a file with no `qwen4exp.ple.layers` key, so a caller
    // that assembles the same model writes the same zeros: no range of them is left to bound.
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

    // The zero head count is read first, so the rest of the group is not looked at: this config
    // carries a layer index past its own block count, an n-gram of no positions and offsets past
    // any row index, and is still accepted, because it declares no PLE block.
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
    // Literals, so moving `ple_ngram_size_max` moves no input along with it. `0` is the n-gram
    // whose count the op's own subtraction would trap on.
    for ([_]u32{ 0, 1, 9 }) |ngram| {
        var outside: Config = try hand_config();
        outside.ple.ngram_size = ngram;
        try expect_refuses(outside, error.PleNgramSizeInvalid);
    }
    for ([_]u32{ 2, 8 }) |ngram| { // both bounds, at them
        var inside: Config = try hand_config();
        inside.ple.ngram_size = ngram;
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
    wider_kv.head_count_kv = 3; // the other side of the relation: more KV heads than heads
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
    // Each config breaks a relation and two PLE guards at once, so an answer from the PLE group
    // shows the relations moved below it.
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
    // Four junctions, one per pair of adjacent guards. Each config trips two guards and expects
    // the earlier one's error, which is the only input that tells the two orders apart.
    var lengths_and_ngram: Config = try hand_config();
    lengths_and_ngram.ple.conv_kernel = 0;
    lengths_and_ngram.ple.ngram_size = 9;
    try expect_refuses(lengths_and_ngram, error.PleConvKernelZero);

    var ngram_and_heads: Config = try hand_config();
    ngram_and_heads.ple.ngram_size = 9;
    ngram_and_heads.ple.head_count = 100;
    try expect_refuses(ngram_and_heads, error.PleNgramSizeInvalid);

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

## Appendix C: `src/model/weights.zig` (whole file, 1533 lines)

The file as the scratch tree holds it, with every change of §4.2 and §7 items 13-14 applied. Paste it over the whole file.

```zig
//! Bind a layer's weights by name.
//!
//! A model block is found by name, never by index: a `qwen4exp` checkpoint writes 16
//! hyper-connection and FFN tensors for every block, 9 more DeltaNet tensors for a recurrent
//! block, 10 more attention and indexer tensors for a full-attention block, and 6 PLE tensors for
//! the block the PLE config injects at. This file turns those names and `model/config.zig` into a
//! struct of `gguf/model_files.zig` tensor views: every name is looked up, and its four stored
//! dimensions are compared with the shape the config prices. No tensor byte is read on the way —
//! the views handed back are the shard's own bytes, bounded by `gguf/file.zig`'s `check_data`.
//!
//! A shape mismatch is an error, never a fallback: the config and the tensor table disagree, and
//! no number read out of that pair means anything. `Binder.trace` names the tensor that failed and
//! the layer it was looked for at, because the parsed table holds every name of the model and the
//! one that is wrong has to be findable.

const std = @import("std");
const assert = std.debug.assert;

const model_config = @import("config.zig");
// test-only: the writer the fixtures build with
const gguf_builder = @import("../gguf/builder.zig");
const gguf_file = @import("../gguf/file.zig"); // test-only: the fixtures parse a whole file
const gguf_model_files = @import("../gguf/model_files.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // the width of a stored dimension

const Config = model_config.Config;
const ModelFiles = gguf_model_files.ModelFiles;
const Tensor = gguf_model_files.Tensor;

/// One tensor's stored shape, the four slots a GGUF tensor info holds. Units: elements. A slot
/// this runtime does not use stays 1, which is what the real checkpoint writes there.
pub const Dims = [gguf_tensor_info.dimension_count_max]u64;

/// Room for one tensor name. Units: bytes. `name_of` builds into this and the trace copies it out.
const name_bytes_max: u64 = 64;

/// Every per-block name sits behind this prefix; a model-level name does not.
const layer_prefix: []const u8 = "blk.";

/// The `layer` a model-level tensor's refusal carries: no block owns it.
pub const layer_none: u32 = std.math.maxInt(u32);

comptime {
    // The buffer holds the longest name `name_of` can build: the prefix, the ten digits a `u32`
    // layer index can write, the dot, and the longest per-block name of the table below.
    assert(name_bytes_max > layer_prefix.len + 10 + 1 + "ffn_gate_inp_shexp.weight".len);
    assert(name_bytes_max > "per_layer_token_embd.weight".len); // the longest model-level name
    assert(name_bytes_max <= 4096); // a buffer inside one Binder, not a heap allocation
}

/// Why a binding stopped. Each one is reachable from a real file or a real config: a name the
/// checkpoint does not write, a tensor whose shape is not the config's, a shape the config prices
/// outside what a tensor can hold, and a PLE layer that is also a full-attention layer. The set
/// carries `model/config.zig`'s refusals too, because `derived` runs that file's `validate` over
/// the config before it prices a shape from it, and a config that fails it is refused with the
/// name of the count that failed, not with a binder's own.
pub const Error = error{
    MissingTensor,
    WrongShape,
    ShapeOutOfRange,
    PleLayerIsAttention,
} || model_config.Error;

/// What the last lookup refused, filled by `refuse` and read by the caller that reports the error.
/// `expected` is the shape the config priced; `found` is the shape the file stored, or all zeros
/// when the name was missing. Both are the shape of `name`, which `name_of` reads back.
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
/// holds `hc * embedding_length` values in one column, not the `embedding_length` the reference's
/// own declaration says (`src/models/qwen4exp.cpp:275`).
pub const Hc_mix = struct {
    norm: Tensor,
    down: Tensor,
    up: Tensor,
    inject: Tensor,
};

/// A recurrent block's mixer: the DeltaNet tensors the checkpoint writes under `attn_*` and
/// `ssm_*`. `conv_columns` is `2 * group_count * state_size + time_step_rank * state_size`.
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

/// A full-attention block's mixer: the attention projections and the four-factor indexer's
/// projections and norms. `q` holds `q` and `gate` side by side, twice the rows `out` maps to.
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

/// The MoE FFN: the router, the shared expert's three projections and gate, and the stacked
/// experts' three. The stacked rows are the `[n, ff, experts]` cube the checkpoint stores.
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
/// `conv1d` stores `[conv_kernel, ple_dim]`, transposed against the reference's declaration.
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

/// One model block: the two hyper-connection mixes, the mixer, the FFN, and the PLE injection
/// when the config injects at this layer. `index` is the layer these names were built from.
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
/// `per_layer_token_embd` is null exactly when `config.ple.head_count` is 0, the same condition
/// that makes `Layer.ple` null.
pub const Model = struct {
    token_embd: Tensor,
    output: Tensor,
    hc_head_norm: Tensor,
    hc_head_down: Tensor,
    hc_head_up: Tensor,
    per_layer_token_embd: ?Tensor,
    output_tied: bool,
};

/// Dimensions the names are priced from, computed from `Config` once per bind. Every one is a
/// product of config counts: `hc_dim` is `hyper_connection_count * embedding_length`, the DeltaNet
/// projections' columns are `2 * ssm_group_count * ssm_state_size + ssm_time_step_rank *
/// ssm_state_size`, and `attn_q`'s columns are `head_count * attention_key_length * 2`.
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
    /// `embedding_length_per_layer_input` prices. The mix's own `blk.N.ple_*` tensors are `hc_dim`
    /// wide instead — in the real checkpoint 160 against 10 240 — so the two never trade places.
    /// A PLE block whose conv kernel or per-layer width is 0 is refused by the config's own
    /// `validate`, so neither price below is a window of no taps or a stream of no columns.
    ple_dim: u64,
    ple_conv_kernel: u64,
    ple_rows_min: u64,
};

/// How many `Tensor` fields the struct `S` declares: the count every bind function asserts its own
/// lookups against, so a field added without its lookup, or a lookup dropped, fails the run.
fn tensor_field_count(comptime S: type) u64 {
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

    /// The refused `name`, its `layer`, and the two shapes, in `trace`; then `reason`. Every
    /// refusal in this file goes through here, so a caller that reports a binding failure has the
    /// whole story without the file's name list.
    fn refuse(
        self: *Binder,
        name: []const u8,
        layer: u32,
        reason: Error,
        expected: Dims,
        found: Dims,
    ) Error {
        // Precondition: the trace copies the whole name
        assert(@as(u64, name.len) <= name_bytes_max);
        self.trace.name_length = @intCast(name.len);
        self.trace.layer = layer;
        self.trace.expected = expected;
        self.trace.found = found;
        @memcpy(self.trace.name[0..name.len], name);
        // Postcondition: the refused name is stored
        assert(std.mem.eql(u8, self.trace.name_of(), name));
        return reason;
    }

    /// The name of `suffix` under `layer` — `blk.<layer>.<suffix>`, or `suffix` alone when `layer`
    /// is `layer_none`. The buffer is reused by the next lookup: the answer's own name views the
    /// shard's bytes, never this buffer.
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

    /// One lookup. `rows_slot` is the slot whose value the file chooses rather than the config —
    /// the row count of an embedding — and must be at least `expected[rows_slot]`; `null` prices
    /// every slot. A name that is missing and a shape that disagrees both fill `trace` first.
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

    /// A tensor whose second stored dimension is the file's own row count: at least
    /// `expected[1]` rows, more rows than the config needs being the checkpoint's business.
    fn require_rows(self: *Binder, layer: u32, comptime leaf: []const u8, dims: Dims) Error!Tensor {
        return self.lookup(layer, leaf, dims, 1);
    }

    /// The dimensions the names are priced from. `model/config.zig`'s `validate` runs first, over
    /// every count below: it is the one place a `Config`'s relations and ranges are checked, and it
    /// reaches a `Config` assembled by hand, which is what `ple_rows_min` walks. Its refusals carry
    /// their own names. Then this refuses a count that is a valid config number but no valid
    /// dimension (`ShapeOutOfRange`), which covers every product of two counts and the conv sum of
    /// two products too large for one: the guard is the same one `gguf/tensor_info.zig` prices a
    /// tensor's element count with, so a config that cannot be priced never reaches a lookup.
    pub fn derived(self: *const Binder) Error!Derived {
        const config: *const Config = self.config;
        // Every count priced below comes out of this config, and `ple_rows_min` walks the two
        // per-head arrays at `head_count`, so the config's own bounds run before a price does.
        try model_config.validate(config);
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
        out.n_embd = try dimension_range(@intCast(config.embedding_length));
        out.hc = try dimension_range(@intCast(config.hyper_connection_count));
        out.hc_lr = try dimension_range(@intCast(config.hyper_connection_low_rank));
        out.key_len = try dimension_range(@intCast(config.attention_key_length));
        out.value_len = try dimension_range(@intCast(config.attention_value_length));
        out.state_size = try dimension_range(@intCast(config.ssm_state_size));
        out.time_step_rank = try dimension_range(@intCast(config.ssm_time_step_rank));
        out.conv_kernel = try dimension_range(@intCast(config.ssm_conv_kernel));
        out.expert_count = try dimension_range(@intCast(config.expert_count));
        out.ff_expert = try dimension_range(@intCast(config.expert_feed_forward_length));
        out.ff_shared = try dimension_range(@intCast(config.expert_shared_feed_forward_length));
        const groups: u64 = try dimension_range(@intCast(config.ssm_group_count));
        const heads: u64 = try dimension_range(@intCast(config.head_count));
        const heads_kv: u64 = try dimension_range(@intCast(config.head_count_kv));
        out.index_key_len = try dimension_range(@intCast(config.indexer_key_length));
        const index_heads: u64 = try dimension_range(@intCast(config.indexer_head_count));
        out.hc_dim = try product(out.hc, out.n_embd);
        out.attn_out_rows = try product(heads, out.key_len);
        out.attn_q_columns = try product(out.attn_out_rows, 2); // `attn_q` holds `q` and `gate`
        out.attn_kv_columns = try product(heads_kv, out.key_len);
        out.attn_v_columns = try product(heads_kv, out.value_len);
        out.indexer_heads = index_heads;
        out.index_q_columns = try product(index_heads, out.index_key_len);
        const key_dim: u64 = try product(out.state_size, groups);
        out.value_dim = try product(out.state_size, out.time_step_rank);
        // The sum of two stored dimensions, so past what one dimension can hold on its own.
        out.conv_columns = try dimension_range(try product(2, key_dim) + out.value_dim);
        // The config's own check refuses a PLE block with neither taps nor width, so what
        // `dimension_range` refuses here is a width past what a stored dimension can hold.
        out.ple_dim = try dimension_range(@intCast(config.ple.embedding_length_per_layer_input));
        out.ple_conv_kernel = try dimension_range(@intCast(config.ple.conv_kernel));
        out.ple_rows_min = ple_rows_min(config);
        assert(out.ple_rows_min >= 1 or config.ple.head_count == 0); // the head walk found its rows
        return out;
    }

    /// The model-level tensors. `token_embd` is bound first: the checkpoint has no vocabulary
    /// count in its metadata, so its own row count is what `output.weight` is priced against.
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
        var ple_table: ?Tensor = null;
        if (self.config.ple.head_count != 0) { // the config says whether there is a table
            ple_table = try self.require_rows(
                layer_none,
                "per_layer_token_embd.weight",
                .{ d.ple_dim, d.ple_rows_min, 1, 1 },
            );
        }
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
        // A tied `output` reuses `token_embd`'s view instead of standing on a lookup of its own,
        // so one fewer name was bound than this struct has fields.
        const tied: u64 = @intFromBool(model.output_tied);
        const bound: u64 = tensor_field_count(Model) + optional - tied;
        assert(self.tensors_bound - before == bound); // Postcondition: every lookup is counted
        // Paired with the count above: the flag it subtracted names the view `output` holds.
        assert(model.output_tied == std.mem.eql(u8, model.output.info.name, "token_embd.weight"));
        // `down` and `up` share `hc_dim`
        assert(model.hc_head_down.info.dimensions[0] == model.hc_head_up.info.dimensions[1]);
        return model;
    }

    /// The tensors of block `layer`, its kind taken from the config's interval. Refuses
    /// `PleLayerIsAttention` when the config injects PLE at a layer the interval makes
    /// full-attention: the checkpoint holds `ple_*` for that block and none of `indexer.*`, and a
    /// struct cannot hold both halves of that contradiction.
    pub fn bind_layer(self: *Binder, layer: u32) Error!Layer {
        const before: u64 = self.tensors_bound;
        const d: Derived = try self.derived();
        // `is_full_attention` is total: it answers `false` for every layer when the interval is 0,
        // and `from_metadata` has already refused that config (`src/model/config.zig`'s
        // `check_recurrent_layers`), so no error can come out of the interval here.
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
        // the low-rank face is shared
        assert(mix.down.info.dimensions[1] == mix.up.info.dimensions[0]);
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
        // nine tensors, no more
        assert(self.tensors_bound - before == tensor_field_count(Delta_net));
        assert(mixer.out.info.dimensions[1] == d.n_embd); // `out` writes back into the stream
        // `qkv` and `conv` agree on the channel count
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
        // ten tensors, no more
        assert(self.tensors_bound - before == tensor_field_count(Attention));
        assert(mixer.q.info.dimensions[1] == mixer.out.info.dimensions[0] * 2); // `out` transposed
        // `q_proj` is one `index_key_len` table per indexer head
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
        // and its `n_embd` face matches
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
        // `value` is a square table over the stream, and the three norms price `key`'s width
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

/// The product of two config counts, refused when it leaves that range: a config whose derived
/// dimension cannot be a stored one prices a tensor no checkpoint can hold. Units: elements.
fn product(a: u64, b: u64) Error!u64 {
    const wide: u128 = @as(u128, a) * @as(u128, b);
    if (wide > gguf_tensor_info.element_count_max) return error.ShapeOutOfRange;
    return @intCast(wide);
}

/// The least number of rows `per_layer_token_embd.weight` can hold: the highest
/// `head_offsets[h] + head_vocab_sizes[h]` over the heads the config declares. Units: rows. The
/// reference takes its maximum over that same sum (`src/models/qwen4exp.cpp:175`). It prices no
/// error of its own: the caller has run `model/config.zig`'s `validate`, which bounds `head_count`
/// by the length of the two arrays walked here and each half of the pair, and their sum, by
/// `model_config.ple_head_range_max` -- the `comptime` block below is what makes that bound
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
    // Two `ple_head_range_max` halves sum inside a `u64`, and the bound sits inside the range a
    // stored dimension may hold: what `model/config.zig`'s `validate` guarantees of every head is
    // what lets `ple_rows_min` add and price without a guard of its own.
    assert(2 * model_config.ple_head_range_max < std.math.maxInt(u64));
    assert(model_config.ple_head_range_max < gguf_tensor_info.element_count_max);
}

// --------------------------------------------------------------------------- fixtures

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

/// Test helper: the fixture file's alignment. Units: bytes. `gguf/file.zig`'s default, and every
/// stored offset must be a multiple of it.
const fix_alignment: u64 = 32;

/// Test helper: `bytes` rounded up to a whole number of alignment units. Units: bytes.
fn fix_align_up(bytes: u64) u64 {
    return (bytes + fix_alignment - 1) / fix_alignment * fix_alignment;
}

/// Test helper: the four hyper-connection tensors of one mix, in the order `Hc_mix` declares its
/// fields. `fix_under` puts the block and the mix tag in the prefix and the leaf opens with the
/// underscore that joins them: `blk.0.hc_attn` plus `_norm.weight` is the checkpoint's
/// `blk.0.hc_attn_norm.weight`, the name `tests/golden/ops/README.md` records.
const fix_hc = [_]Fix_row{
    .{ .name = "_norm.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "_down.weight", .dims = .{ 16, 4, 1, 1 } },
    .{ .name = "_up.weight", .dims = .{ 4, 16, 1, 1 } },
    .{ .name = "_inject.weight", .dims = .{ 16, 2, 1, 1 } },
};

/// Test helper: the MoE FFN of one block, names below the block prefix, in the order `Ffn`
/// declares its fields.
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

/// Test helper: the nine DeltaNet tensors of a recurrent block, in the order `Delta_net`
/// declares its fields.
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

/// Test helper: the ten attention and indexer tensors of a full-attention block, in the order
/// `Attention` declares its fields. `attn_v` is 6 columns to `attn_k`'s 4: the config prices a
/// wider value than key, which is what tells those two names apart.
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

/// Test helper: the six PLE tensors of the one block the config injects at, in the order `Ple_mix`
/// declares its fields.
const fix_ple = [_]Fix_row{
    .{ .name = "ple_key.weight", .dims = .{ 8, 16, 1, 1 } },
    .{ .name = "ple_value.weight", .dims = .{ 8, 8, 1, 1 } },
    .{ .name = "ple_norm_key.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "ple_norm_query.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "ple_norm_conv.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "ple_conv1d.weight", .dims = .{ 2, 16, 1, 1 } },
};

/// Test helper: the tensors that are not inside a block. `token_embd` holds 12 rows and
/// `output.weight` the same 12: the vocabulary count the metadata does not carry.
const fix_model = [_]Fix_row{
    .{ .name = "token_embd.weight", .dims = .{ 8, 12, 1, 1 } },
    .{ .name = "output.weight", .dims = .{ 8, 12, 1, 1 } },
    .{ .name = "output_hc_norm.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "output_hc_down.weight", .dims = .{ 16, 4, 1, 1 } },
    .{ .name = "output_hc_up.weight", .dims = .{ 4, 16, 1, 1 } },
    .{ .name = "per_layer_token_embd.weight", .dims = .{ 4, 9, 1, 1 } },
};

/// Test helper: `rows` with `prefix` put in front of every name.
fn fix_under(comptime prefix: []const u8, comptime rows: []const Fix_row) [rows.len]Fix_row {
    var out: [rows.len]Fix_row = undefined;
    for (rows, 0..) |row, index| out[index] = .{ .name = prefix ++ row.name, .dims = row.dims };
    return out;
}

/// Test helper: the whole two-block model: block 0 recurrent and PLE-injected, block 1
/// full-attention, the interval of 2 deciding which is which. Units: tensors.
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

/// Test helper: the tensor count of the full fixture. Units: tensors. Six model-level, 16
/// hyper-connection and FFN for each of two blocks, nine DeltaNet and six PLE for block 0, ten
/// attention and indexer for block 1.
const fix_tensor_count: u64 =
    6 + 2 * (4 * 2 + fix_ffn.len) + fix_delta.len + fix_ple.len + fix_attn.len;

/// Test helper: the backwards-branch quota the three helpers that walk `fix_rows` comparing names
/// need at compile time: 63 rows times the length of the name each is matched against.
const fix_eval_branch_quota = 100_000;

/// Test helper: the fixture with one name left out of its tensor table. `count` is how many rows
/// survive; the rows past it are never handed to the builder.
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

/// Test helper: the complete fixture table, no name dropped. No row of `fix_rows` has an empty
/// name, so dropping `""` removes nothing and the count stays `fix_rows.len`.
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

/// Test helper: the fixture with every name of `drops` left out — more than one name for a config
/// that declares no PLE, whose table loses its per-layer row with the six mix rows of the block.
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

/// Test helper: the room a fixture file needs: 60 bytes of info per tensor at most, the names all
/// shorter than that, and a data section past the largest offset any table reaches. Units: bytes.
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

/// Test helper: the config the fixture's shapes are priced from. Every count is small and distinct
/// from the counts it could be confused with, so a dimension priced from the wrong one cannot
/// match a tensor bound under another name: 8 streams wide, 2 hyper-connection streams of 4 low
/// rank, 3 attention heads of 4 with 1 KV head and a value length of 6, 2 indexer heads of 2, a
/// DeltaNet of 2 by 2 groups and a rank of 3, 3 experts of width 5, and a PLE of two heads holding
/// 5 and 4 rows.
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
    // Precondition: the config prices the shapes the fixture's table stores, each pair an
    // expression `derived` computes, and every two counts a binding could trade places with a
    // different number here.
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

/// Test helper: the rows of `subset` written to a fixture file, parsed back, and assembled into
/// `files`. `buffer` and `data` belong to the caller and hold the bytes every view points at, and
/// the caller releases the two arrays the parse allocated with `gguf_file.deinit`.
fn fix_parse(
    buffer: *[fix_buffer_bytes]u8,
    data: *[fix_data_bytes]u8,
    file: *gguf_file.File,
    files: *ModelFiles,
    comptime subset: Fix_subset,
) !void {
    const bytes: []const u8 = try fix_file(buffer, data, subset.rows[0..subset.count]);
    file.* = try gguf_file.parse(std.testing.allocator, bytes);
    // Postcondition: the reader found the number of tensor infos the writer was told to write,
    // so a helper that dropped the wrong rows is caught before any binding reads the table.
    assert(file.*.tensors.len == subset.count);
    // Paired: the reader's first info answers the writer's first row, so a subset that wrote the
    // table in another order shows here rather than as a wrong lookup below.
    assert(std.mem.eql(u8, file.*.tensors[0].name, subset.rows[0].name));
    fix_files(files, file);
}

/// Test helper: what one fixture answered, and the trace it left behind. The parsed shard is
/// released before this returns, so only the refusal code and the trace's own copy of the refused
/// name outlive it: a test that wants a bound field parses the fixture itself with `fix_parse`.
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
    // The answer, kept as the reason it refused, or `null` when the bind succeeded.
    const answer: Error!Model = binder.bind_model();
    const reason: ?Error = if (answer) |_| null else |err| err;
    // Postcondition: every name `bind_model` asks for is a model-level one, so a trace filled by a
    // refusal names no block.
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
    // The answer, kept as the reason it refused, or `null` when the bind succeeded.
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
    // The seven names the no-PLE fixture loses: the per-layer table and the six rows of the mix.
    assert(fix_drop(&fix_no_ple_names).count == fix_rows.len - 7);
    // Each table holds one row per `Tensor` field of the struct it names, in field order, which is
    // how the two whole-block tests pair a name with the field that must hold it.
    assert(fix_hc.len == tensor_field_count(Hc_mix));
    assert(fix_delta.len == tensor_field_count(Delta_net));
    assert(fix_attn.len == tensor_field_count(Attention));
    assert(fix_ffn.len == tensor_field_count(Ffn));
    assert(fix_ple.len == tensor_field_count(Ple_mix));
}

// --------------------------------------------------------------------------- tests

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
    // The view is the shard's own bytes: 8 * 12 `f32`, none of them read.

    try std.testing.expectEqual(@as(u64, 384), model.token_embd.data.len);
    try std.testing.expectEqual(@as(u64, 144), model.per_layer_token_embd.?.data.len);
}

test "a name the file does not hold is refused, and the trace names it" {
    var config: Config = fix_config();
    // An absent `output.weight` is the tied case a test below covers, not a refusal, so the
    // model-level name dropped here is one the binder has no fallback for.
    const hc_norm: Fix_answer = try fix_bind_model(fix_without("output_hc_norm.weight"), &config);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), hc_norm.reason);
    try std.testing.expectEqualStrings("output_hc_norm.weight", hc_norm.trace.name_of());
    try std.testing.expectEqual(layer_none, hc_norm.trace.layer); // no block owns a model name
    // A name the file does not hold has no stored shape, and the config's price is still kept.
    try std.testing.expectEqual(Dims{ 16, 1, 1, 1 }, hc_norm.trace.expected);
    try std.testing.expectEqual(Dims{ 0, 0, 0, 0 }, hc_norm.trace.found);

    // One case per struct below it: the hyper-connection mix, the DeltaNet, the indexer, the
    // stacked FFN cube, and the PLE mix.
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
    // The config prices 8 rows of the stream; the file stores 7 of them.
    try std.testing.expectEqual(Dims{ 8, 1, 1, 1 }, emb.trace.expected);
    try std.testing.expectEqual(Dims{ 7, 12, 1, 1 }, emb.trace.found);

    // The stream count of a hyper-connection mix: 2 by the config, 3 as stored.
    const inject: Fix_answer = try fix_bind_layer(
        fix_patched("blk.0.hc_attn_inject.weight", .{ 16, 3, 1, 1 }),
        &config,
        0,
    );
    try std.testing.expectEqual(@as(?Error, error.WrongShape), inject.reason);
    try std.testing.expectEqual(Dims{ 16, 2, 1, 1 }, inject.trace.expected);
    try std.testing.expectEqual(Dims{ 16, 3, 1, 1 }, inject.trace.found);

    // The convolution window: 2 taps priced, 3 stored, and the channels agree.
    const conv: Fix_answer =
        try fix_bind_layer(fix_patched("blk.0.ssm_conv1d.weight", .{ 3, 14, 1, 1 }), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), conv.reason);
    try std.testing.expectEqual(Dims{ 2, 14, 1, 1 }, conv.trace.expected);
    try std.testing.expectEqual(Dims{ 3, 14, 1, 1 }, conv.trace.found);

    // The doubled columns of `attn_q`: half of them stored, a wrong width either way.
    const q: Fix_answer =
        try fix_bind_layer(fix_patched("blk.1.attn_q.weight", .{ 8, 12, 1, 1 }), &config, 1);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), q.reason);
    try std.testing.expectEqual(Dims{ 8, 24, 1, 1 }, q.trace.expected);
    try std.testing.expectEqual(Dims{ 8, 12, 1, 1 }, q.trace.found);

    // The depth of the stacked-expert cube: 3 experts by the config, 4 as stored.
    const gate_exps: Fix_answer =
        try fix_bind_layer(fix_patched("blk.0.ffn_gate_exps.weight", .{ 8, 5, 4, 1 }), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), gate_exps.reason);
    try std.testing.expectEqual(Dims{ 8, 5, 3, 1 }, gate_exps.trace.expected);
    try std.testing.expectEqual(Dims{ 8, 5, 4, 1 }, gate_exps.trace.found);

    // `ple_key`'s width, stored at `ple_dim` instead of the `hc * n_embd` the mix maps to.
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
    // The same view twice, not a copy: one run of bytes, one length.
    try std.testing.expectEqual(model.token_embd.data.ptr, model.output.data.ptr);
    try std.testing.expectEqual(Dims{ 8, 12, 1, 1 }, model.output.info.dimensions);
    // Five lookups rather than six: the tied `output` stands behind no lookup of its own.
    try std.testing.expectEqual(@as(u64, 5), binder.tensors_bound);
    // The absent name was refused and the trace kept it; the caller caught that refusal.
    try std.testing.expectEqualStrings("output.weight", binder.trace.name_of());
    try std.testing.expectEqual(layer_none, binder.trace.layer);
}

test "a config with no PLE heads binds no per-layer table" {
    var config: Config = fix_config();
    config.ple.head_count = 0; // the marker `model/config.zig`'s `Ple` doc names for no PLE block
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

    // The second block of the fixture, bound whole: the only test that reaches every name of the
    // full-attention block, whose indexer and attention tensors no refusal test gets past.
    const other: Layer = try binder.bind_layer(1);
    try std.testing.expectEqual(@as(u32, 1), other.index);
    try std.testing.expectEqual(model_config.Layer_kind.attention, other.kind);
    try std.testing.expect(other.ple == null);
    // Every name of the whole full-attention block, paired with the struct field that must hold
    // it. Among the pairs the fixture prices at the same four dimensions are
    // `attn_q_norm.weight`/`attn_k_norm.weight`, `indexer.q_norm.weight`/
    // `indexer.k_norm.weight`, `attn_k.weight`/`indexer.q_proj.weight` and
    // `ffn_gate_exps.weight`/`ffn_up_exps.weight`, so no shape comparison tells the two of a pair
    // apart. The fixture row at a field's index names the tensor that field holds, and 4 plus 4
    // plus 10 plus 8 covers every field of this block.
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
    // The table is left complete, so a missing name cannot be what this config answers.
    const refused: Fix_answer = try fix_bind_layer(fix_all, &config, 1);
    try std.testing.expectEqual(@as(?Error, error.PleLayerIsAttention), refused.reason);
    // Nothing was looked up, so the trace names no tensor and no block.
    try std.testing.expectEqualStrings("", refused.trace.name_of());
    try std.testing.expectEqual(layer_none, refused.trace.layer);

    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_all);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);
    // The model level holds no PLE mix, so the contradictory config binds it whole.
    const model: Model = try binder.bind_model();
    try std.testing.expect(model.per_layer_token_embd != null);
    // And block 0, recurrent and not injected at, binds with its `ple` field null.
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
    // The conv window is the config's two taps over the `hc_dim` channels the mix maps to.
    try std.testing.expectEqual(Dims{ 2, 16, 1, 1 }, ple.conv.info.dimensions);
    try std.testing.expectEqualStrings("blk.0.ple_conv1d.weight", ple.conv.info.name);
    // The two projections face the stream at both ends, and the three norms price its width.
    try std.testing.expectEqual(Dims{ 8, 16, 1, 1 }, ple.key.info.dimensions);
    try std.testing.expectEqual(Dims{ 8, 8, 1, 1 }, ple.value.info.dimensions);
    try std.testing.expectEqual(Dims{ 16, 1, 1, 1 }, ple.norm_conv.info.dimensions);
    // Eight hyper-connection, nine DeltaNet, eight FFN, and the six this mix holds.
    try std.testing.expectEqual(@as(u64, 31), binder.tensors_bound);
    // The 31 names behind that count, each paired with the field that must hold it. Among the
    // pairs of this block priced at the same four dimensions are `ssm_dt.bias`/`ssm_a`,
    // `ssm_alpha.weight`/`ssm_beta.weight`, `ffn_gate_shexp.weight`/`ffn_up_shexp.weight`, and all
    // three `ple_norm_*` — so a field holding one of its neighbours answers every shape comparison
    // of the binder with the right number.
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
    // `dimension_range` answers for one config count at a time, before any name is looked up.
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

    // Every name of the fixture is present, and the config is refused before one is looked up.
    const refused: Fix_answer = try fix_bind_layer(fix_all, &config, 0);
    try std.testing.expectEqual(@as(?Error, error.ShapeOutOfRange), refused.reason);
    try std.testing.expectEqualStrings("", refused.trace.name_of()); // no tensor was named
    // The same guard answers the pricing call itself, with no shard behind it at all.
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
    // One row more in the second factor passes the bound, and this time the config is refused.
    var past_bound: Config = at_bound;
    past_bound.embedding_length = 4_194_305;
    var past_binder: Binder = Binder.init(&no_shards, &past_bound);
    try std.testing.expectError(error.ShapeOutOfRange, past_binder.derived());

    // The same pair around a sum instead of a product. The conv columns are `2 × key_dim +
    // value_dim`, `key_dim` is `state_size × group_count` and `value_dim` is `state_size ×
    // time_step_rank`: at 2^22 states, 4_194_303 groups and a rank of 2 the sum is 2^45 exactly,
    // which is what one stored dimension may hold.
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

    // A PLE block with no conv window or no per-layer width is refused by `model/config.zig`'s
    // `validate`, naming the field that is zero, before either count is priced into a shape.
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
    // which `src/ops/ple_rows.zig:27` prices at 64, so 64 heads is the most the walk can read. Its
    // highest pair is the head starting at row 630 and holding 7, which reaches row 637.
    var full_heads: Config = fix_config();
    full_heads.ple.head_count = 64;
    for (0..64) |head| {
        full_heads.ple.head_offsets[head] = head * 10;
        full_heads.ple.head_vocab_sizes[head] = 7;
    }
    var full_binder: Binder = Binder.init(&no_shards, &full_heads);
    const priced: Derived = try full_binder.derived();
    try std.testing.expectEqual(@as(u64, 637), priced.ple_rows_min);

    // One head past those two arrays: the walk below would read rows the config never stored.
    // `model/config.zig`'s `validate` answers this one, and not `ShapeOutOfRange`, because the
    // count that indexes an array is the config's business, not the price's.
    var past_arrays: Config = full_heads;
    past_arrays.ple.head_count = 65;
    var past_binder: Binder = Binder.init(&no_shards, &past_arrays);
    try std.testing.expectError(error.PleHeadCountInvalid, past_binder.derived());

    // The same config through the binder's own entry point: the refusal arrives with the config's
    // name for it, and no tensor was named, so `derived` priced nothing.
    const refused: Fix_answer = try fix_bind_layer(fix_all, &past_arrays, 0);
    try std.testing.expectEqual(@as(?Error, error.PleHeadCountInvalid), refused.reason);
    try std.testing.expectEqualStrings("", refused.trace.name_of()); // no lookup happened

    // A pair whose sum would overflow the `u64` it is added in: each half is bounded before the
    // sum is taken, in the config's own check, and that is the answer the binder passes on.
    var wrapped: Config = fix_config();
    wrapped.ple.head_count = 1;
    wrapped.ple.head_offsets[0] = std.math.maxInt(u64);
    wrapped.ple.head_vocab_sizes[0] = 1;
    var wrapped_binder: Binder = Binder.init(&no_shards, &wrapped);
    try std.testing.expectError(error.PleHeadRangeInvalid, wrapped_binder.derived());

    // The same pair one row short of the row index the gather addresses, summing to exactly that
    // bound: a guard of `>=` there would refuse a config whose table is not one row too large.
    var at_rows: Config = fix_config();
    at_rows.ple.head_count = 1;
    at_rows.ple.head_offsets[0] = model_config.ple_head_range_max - 1;
    at_rows.ple.head_vocab_sizes[0] = 1;
    var rows_binder: Binder = Binder.init(&no_shards, &at_rows);
    const rows: Derived = try rows_binder.derived();
    try std.testing.expectEqual(model_config.ple_head_range_max, rows.ple_rows_min);

    // One row past it, and the price is refused before the walk that would add it.
    var past_rows: Config = at_rows;
    past_rows.ple.head_offsets[0] = model_config.ple_head_range_max;
    var past_rows_binder: Binder = Binder.init(&no_shards, &past_rows);
    try std.testing.expectError(error.PleHeadRangeInvalid, past_rows_binder.derived());
}
```
