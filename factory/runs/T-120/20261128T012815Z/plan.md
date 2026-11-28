PLAN
## T-120: Move the weight binder's fixture and tests out of `src/model/weights.zig`

## 1. Goal

Move the 844-line fixture-and-test tail of `src/model/weights.zig` into a new
`src/model/weights_test.zig`, registered in `src/model.zig`, and split the two functions that only
fell under 70 lines because their fixtures had left: `derived` (69 lines) and `bind_model` (55).
The product file keeps its behaviour name for name; `app inspect` on the real model is unchanged.

## 2. Assumptions

- **What is shared goes nowhere.** At the task base, `src/model/weights.zig` imports no
  `testing.zig` of any area (`grep -n "@import" src/model/weights.zig` lists `std`, `config.zig`,
  `../gguf/builder.zig`, `../gguf/file.zig`, `../gguf/model_files.zig`,
  `../gguf/tensor_info.zig`), and no other file uses the weight fixture. Nothing is therefore a
  *shared* fixture helper, so `src/model/testing.zig` is not touched and the fixture moves whole
  into `weights_test.zig`. This is the T-108 rule read correctly, not skipped: T-108 moved
  `config.zig`'s fixture to `testing.zig` because a second test file needed it.
- **`src/model.zig` is registered by its `test {}` block**, not by `const` imports: the area root's
  block is `_ = @import("model/weights.zig");` and the new line is
  `_ = @import("model/weights_test.zig");` (Appendix C).
- **One private product name becomes `pub`.** The fixture's `comptime` block calls
  `tensor_field_count` (5 uses in the moved text); it is `fn tensor_field_count(comptime S: type) u64`
  at base `src/model/weights.zig:216`. It becomes `pub fn` and nothing else changes visibility.
- **The split is chosen by the file's own shape**, not invented: `derived` prices four unrelated
  groups of names (the stream and hyper-connection, attention and its indexer, the recurrent mixer,
  the MoE experts, and the PLE group), and `bind_model` already has a PLE sub-decision with its own
  guard. Each group becomes one private `Binder` method that fills part of a `Derived`.
- **Statement order inside `derived` is regrouped, and that is safe**: every price below
  `model_config.validate` fails only with `Error.ShapeOutOfRange`, so a config with two bad counts
  refuses with a different group's *call* but the same error, and no test names a group order. The
  scratch run (§8) keeps all 538 tests passing.
- A mutation pass over the new file plants `limit` mutants on three fixture constants that the move
  makes "changed" lines (`fix_alignment`, `fix_data_bytes`, `fix_eval_branch_quota`). Two of them
  already have claims in `tests/equivalent_mutants.jsonl` naming `src/model/weights.zig`, which no
  longer matches the new path. If the run reports them as survivors, the implementer **appends**
  claims naming `src/model/weights_test.zig` (§7 item 9, §8, §9).

## 3. Files

| File | Change |
|---|---|
| `src/model/weights_test.zig` | **New** (Appendix B, 878 lines): the file header, its imports, 16 alias lines, then the whole fixture-and-test tail of the base file **byte for byte** — `Fix_row`, `fix_row_bytes`, `fix_alignment`, `fix_align_up`, `fix_hc`, `fix_ffn`, `fix_delta`, `fix_attn`, `fix_ple`, `fix_model`, `fix_under`, `fix_rows`, `fix_tensor_count`, `fix_eval_branch_quota`, `Fix_subset`, `fix_without`, `fix_all`, `fix_no_ple_names`, `fix_drop`, `fix_patched`, `fix_buffer_bytes`, `fix_data_bytes`, `fix_file`, `fix_config`, `fix_files`, `fix_parse`, `Fix_answer`, `fix_bind_model`, `fix_bind_layer`, the fixture's `comptime` block, and the 11 `test` blocks. No fixture body, row, name, dimension, assertion or comment is edited. |
| `src/model/weights.zig` | (Appendix A, 747 lines, was 1557): base lines 1–712 minus the two `// test-only:` imports (`gguf_builder`, `gguf_file`), with `tensor_field_count` made `pub`, `derived` (base 324–392) replaced by the five `price_*` methods, and `bind_model`'s PLE block (base 410–417) replaced by `bind_ple_table`. Lines 713–1557 of the base are gone from this file. |
| `src/model.zig` | (Appendix C, 13 lines, was 12): one line in the `test {}` block. |
| `tests/equivalent_mutants.jsonl` | Append-only, **only if** §7 item 9's condition is met. Nothing else outside `src/model/` changes. |

`src/model/testing.zig`, `src/model/config.zig`, `src/model/config_test.zig`, `src/gguf/`,
`build.zig`, `build.zig.zon`, `bench/`, `fitness/`, `docs/` and `factory/` do not change.

## 4. Design

**What moves.** `src/model/weights.zig` after the change holds no `test` block and no `fix_*`
declaration — measured in the scratch tree: `grep -c "^test \|test \"" src/model/weights.zig` → `0`
and `grep -c "fix_" src/model/weights.zig` → `0`. Every one of its 11 test blocks and all 29
fixture declarations land in `weights_test.zig`, in base order.

**Imports.** `weights.zig` keeps `std`, `std.debug.assert`, `model_config`, `gguf_model_files`,
`gguf_tensor_info`, and drops `gguf_builder` and `gguf_file`, which the product code never names —
its own base comments say so: `// test-only: the writer the fixtures build with` and
`// test-only: the fixtures parse a whole file`. `weights_test.zig` imports those two plus
`gguf_model_files` (for `ModelFiles`, which `weights.zig` aliases privately), `gguf_tensor_info`
(`element_count_max`, 4 uses in the tests), `config.zig` as `model_config` (`Ple`, `Layer_kind`,
`ple_head_range_max`, 7 uses) and `weights.zig` as `weights_module`. The 16 alias lines are exactly
the base's bare names in the moved text: `Attention, Binder, Config, Delta_net, Derived, Dims,
Error, Ffn, Hc_mix, Layer, Model, ModelFiles, Ple_mix, Trace, layer_none, tensor_field_count` —
appendix-verified against `grep -cw` over the moved block; `Tensor` and `Mixer` appear in the moved
text only inside comments and need no alias.

**New in `src/model/weights.zig`** (Appendix A owns the text; the signatures are exactly these):

```zig
pub fn tensor_field_count(comptime S: type) u64                    // was private
pub fn derived(self: *const Binder) Error!Derived                  // unchanged signature
fn price_stream(self: *const Binder, out: *Derived) Error!void     // 8 body lines
fn price_attention(self: *const Binder, out: *Derived) Error!void  // 13 body lines
fn price_delta_net(self: *const Binder, out: *Derived) Error!void  // 9 body lines
fn price_experts(self: *const Binder, out: *Derived) Error!void    // 5 body lines
fn price_ple(self: *const Binder, out: *Derived) Error!void        // 8 body lines
pub fn bind_model(self: *Binder) Error!Model                       // unchanged signature
fn bind_ple_table(self: *Binder, d: *const Derived) Error!?Tensor  // 5 body lines
```

- `derived` keeps its base doc comment, calls `model_config.validate(self.config)`, zero-inits
  `Derived` with the base's own 24-field block verbatim, then calls the five `price_*` methods in
  the order stream, attention, delta-net, experts, PLE, and returns `out`. Its own body is 21 lines.
- Each `price_*` method re-reads `const config: *const Config = self.config;` and writes only the
  `Derived` fields of its group, with the base's statements and the two base comments
  (`// `attn_q` holds `q` and `gate``, `// The sum of two stored dimensions, ...`) kept with their
  statements. **Invariant: every `price_*` writes each of its fields exactly once, and the union of
  the five groups is the base's field list** — the zero-init block is the seventh writer of each and
  runs first, so a dropped group leaves a field at 0 and the fixture refuses it (§7 item 4).
- `price_ple` keeps the base's `if (config.ple.head_count != 0)` guard, its three-line comment, and
  the postcondition `assert(out.ple_rows_min >= 1 or config.ple.head_count == 0); // the head walk
  found its rows`, which is the only assert the split keeps in the pricing path. **Precondition:
  `model_config.validate` has already run** — stated in `derived`'s doc comment, which is why the
  methods carry no validate guard of their own.
- `bind_model`: the base block
  `var ple_table: ?Tensor = null; if (self.config.ple.head_count != 0) { ple_table = try
  self.require_rows(...); }` (8 lines) becomes one line
  `const ple_table: ?Tensor = try self.bind_ple_table(&d);`, and `bind_ple_table` (placed
  immediately after `bind_model`) states the same decision as a guard:
  `if (self.config.ple.head_count == 0) return null;` followed by `return try self.require_rows(...)`.
  **Postcondition: `Model.per_layer_token_embd` is null exactly when `config.ple.head_count == 0`**,
  which is the sentence `Model`'s doc comment already makes ("`per_layer_token_embd` is null exactly
  when `config.ple.head_count` is 0, the same condition that makes `Layer.ple` null") and which the
  `tensors_bound` count in `bind_model` keeps pinned through
  `const optional: u64 = @intFromBool(self.config.ple.head_count != 0);` — unchanged.
- **No new asserts are written.** The split moves the pricing postcondition and keeps the three
  `bind_model` asserts; adding a restatement of a line the split just moved is the vacuous shape the
  gate catches. `vacuous_asserts` measured 0 in the scratch run (§8).
- `fn_lines_max` for the tree goes from 69 to 66 — the 66 is in another area's file and is out of
  scope; the three functions over 50 lines that this task named are now, measured in scratch, none
  of them over 50: `grep`-verified by the script in §6 step 5, which prints nothing.

## 5. Template

`src/model/config_test.zig` (T-108) is the model for the new file: its `//!` header says what the
fixture builds, its imports carry the `// test-only:` comments, and it names the area's types
through `const Attention = ...` alias lines from `config_module`. Follow its import/alias block, not
its fixture. `src/model/weights.zig`'s own `bind_*` family (`bind_layer`, `bind_mixer`,
`bind_hc`, `bind_delta_net`, `bind_attention`, `bind_ffn`, `bind_ple_mix`) is the model for the
new private methods: `Binder` methods taking a `layer`/`Derived` and returning `Error!T`, doc
comment first, `tensor_field_count` asserts only where a lookup count is at stake — the new
`price_*` methods bind nothing, so they hold no count assert. `bind_ple_mix`'s one-line style
(`.norm_key = try self.require(...)`) is what `bind_ple_table` copies.

## 6. Steps

1. In a scratch copy, cut the base file at its own banner: `sed -n '714,1557p'` is the fixture and
   tests (base line 714 is the `// ---- fixtures` banner, the file ends at 1557), and `sed -n '1,712p'`
   is the product part. Save both; do not retype them.
2. Write `src/model/weights_test.zig` as header + imports + 16 aliases + the saved tail unchanged.
3. In the product part: delete base lines 21–22 (`gguf_builder`, `gguf_file`); prefix `pub ` to the
   `tensor_field_count` line; replace base 324–392 and base 410–417 as §4 says.
4. Add `_ = @import("model/weights_test.zig");` to `src/model.zig`'s `test {}` block.
5. Check the acceptance greps: `grep -c "^test \|test \"" src/model/weights.zig` → 0;
   `grep -c "fix_" src/model/weights.zig` → 0; the §4 length script over `src/model/weights.zig`
   prints nothing. In scratch this returns nothing (measured).
6. `zig fmt .` then `zig build test`; read the exit code (`zig build test` here prints
   `failed command:` for the machine-dependent golden/ulp failures that already fail at the base and
   still exits 0). Compare the failure set with the base tree's, not with silence.
7. `fitness/run.sh "$scratch" "$out"` and read the table: §8 lists what it printed.
8. Mutation pass, one call over the changed product files against the task base
   (`fitness/mutate.sh . "$TMPDIR/m" 88280945 src/model/weights.zig src/model/weights_test.zig
   src/model.zig`), and §7 item 9 if it reports a `limit` survivor in a fixture constant.
9. Confirm the real-model output is byte-identical: `app inspect` on both shards through a build of
   the changed tree, diffed against `app inspect` of the base tree. This task changes no `cli` or
   `gguf` file and no `Derived` field, so the diff must be empty; `inspect_real_ok` measured 1.

## 7. Tests

The 11 test blocks move **unchanged** — names, bodies, asserts, comments. They are listed here so
the reviewer can count them, and each keeps the coverage it already had:

1. `the model's own tensors bind, and the views are priced rather than read` — every `Model` field,
   the exact stored `Dims` of each, and `Binder.tensors_bound` against `tensor_field_count(Model)`.
2. `a name the file does not hold is refused, and the trace names it` — one case per required
   `blk.N` name (`hc_*`, `attn_*`, `ffn_*`, `ple_*`, `ssm_*`): `expectError(error.MissingTensor)`
   plus the trace's `last_missing`. This is the chain that keeps every `price_*` field live: a field
   that stops being priced mis-prices the name and lands in `WrongShape` instead.
3. `a stored shape that disagrees with the config's price is refused` — the `WrongShape` refusal,
   which is what kills a dropped or mis-grouped price (§6 step 3's risk).
4. `every model-level name is required, each with its own refusal` — the five model-level names,
   including `per_layer_token_embd.weight`: its case is the negative half of `bind_ple_table`'s
   guard, and it fails if that guard is negated.
5. `the layer kinds decide which mixer's names are required` — both `Layer_kind`s, the
   forward-reference trace rule, and the delta-net block that declares no `ple_*` tensors while
   `head_count != 0`: that case is what pins `bind_ple`'s two `@intFromBool` counts.
6. `the PLE mix of the injected block binds whole` — all six `Ple_mix` fields with their shapes.
7. `the full-attention block carries the PLE tensors and no indexer` — `Layer_kind.attention`
   holds `ple_*` and none of `indexer.*`, which pins `price_attention`'s indexer fields.
8. `the dimensions that may reach a stored dimension are checked, not assumed` — every `Derived`
   count pushed past `gguf_tensor_info.element_count_max` for a `ShapeOutOfRange` refusal: this is
   the test that reaches each `price_*` method's refusal path, one field each.
9. `a conv window of exactly 2*key_dim+value_dim binds, and one more is refused` — the bound
   `price_delta_net` computes, on each side and at it.
10. `the PLE row count prices the largest head's rows` — `ple_rows_min` over the head walk,
    including the `ple_head_range_max` case that reaches `price_ple`'s assert.
11. `the config's own bounds run before any price` — a hand-assembled `Config` refused by
    `model_config.validate` before a group runs.
12. `a config with no PLE heads binds no per-layer table` — `head_count == 0`: `Model
    .per_layer_token_embd` is null, no `ple_*` is required, and `price_ple` leaves `ple_dim` and
    `ple_conv_kernel` at 0. This is the positive half of `bind_ple_table`'s guard and the only case
    that reaches the `head_count == 0` side of it, so it is the mutant-killer for a negated guard.

**New tests: none.** Every claim in the split is a claim the fixture already tests; a test of a
`price_*` method that is not a test of `derived` would re-ask the same question through a private
method the file does not expose.

9. **If** the mutation run reports a `limit` survivor on `fix_alignment: u64 = 32`,
   `fix_data_bytes: u64 = 16_384` or `fix_eval_branch_quota = 100_000` in
   `src/model/weights_test.zig`, `cat >>` one claim line per survivor into
   `tests/equivalent_mutants.jsonl` naming the new file. `fix_data_bytes` and
   `fix_eval_branch_quota` already have claims naming `src/model/weights.zig`; those lines stay as
   they are — the file is a log. `analyzer --mutants src/model/weights_test.zig` over the three
   constants: not run.

## 8. Fitness risks

| Fitness function (manifest) | Risk | How the plan avoids it |
|---|---|---|
| `tests` / `tests-never-shrink` (`>= 0`, no_decrease from 538) | a moved test stops running because the file is unregistered | Appendix C registers it; scratch measured `tests` 538, same as the base |
| `function-length` (`fn_lines_max <= 70`) and the task's 50-line rule | a new `price_*` method longer than its group; `derived` still too long | the five groups are 5–13 body lines; scratch measured `fn_lines_max` 66 (was 69) and no `weights.zig` function over 50 |
| `assertion-density` (`>= 2`) | six new functions dilute the denominator | measured `assert_density` 2.0924 (base 2.1331), still above the floor; the margin is the cost of the split, and adding a restated assert to buy it back is the vacuous shape the next gate catches |
| `no-vacuous-asserts` (`no_increase` from 0) | a `price_*` assert restating the guard two lines above, or the moved `ple_rows_min` assert read as a re-check of `validate` | no assert is written; scratch measured `vacuous_asserts` 0 |
| `comment-ratio` (`<= 0.38`) | six doc comments plus a file header | measured `comment_ratio` 0.372 at 29 084 lines (base 0.372 at 29 014) |
| `line-length` (`<= 100`) | a split line pushed past 100 by `self.config` | `awk 'length > 98'` over the three files in scratch printed only lines already at 99–100 in the base text; `line_length_max` 100, unchanged |
| `referenced-files`, `registered-files`, `layering`, `no-import-cycles` | an unregistered or over-layered new file | the file is imported by `src/model.zig` and imports only `model/` and `gguf/`; scratch measured 0 offenders on all four |
| `citations-never-grow`, `line-citations-never-grow` | the new header naming a symbol nothing holds, or a `file:NN` comment | no line number is written anywhere; scratch measured `citations_bad` 0 (base 0) and `line_citations` 347 (base 347) |
| `real-model-inspect` (`== 1`) | a `derived` group that changes a `Derived` value would change `app inspect` | §6 step 9 diffs the two `inspect` outputs; scratch measured `inspect_real_ok` 1 |
| `mutation-runs`, `no-surviving-mutants` (`<= 0`) | the move makes three fixture constants "changed" lines, so `limit` mutants are planted on them, and their existing claims name the old file path | §7 item 9 appends claims for the new path; the base's two claims are not rewritten |
| `fuzz-coverage`, `size` | nothing here changes a fuzz input | `fuzz_edges` 867 (base 846, track only); `loc` 29 084 (base 29 014) |

Mutation numbers for this change: **not run** — the scratch mutation pass did not complete in the
planner's budget, so `mutants_planted`, `mutants_survived` and `mutation_score` are not predicted.

```fitness-prediction
{"loc": 29084, "tests": 538, "fn_lines_max": 66, "line_length_max": 100, "assert_density": 2.0924, "comment_ratio": 0.372, "line_citations": 347, "inspect_real_ok": 1, "fuzz_edges": 867}
```

## 9. Out of scope

- Do not touch `src/model/testing.zig`, `src/model/config.zig`, `src/model/config_test.zig`,
  `src/gguf/`, `src/ops/`, `src/cli/`, `src/main.zig`, `build.zig`, `build.zig.zon`, `bench/`,
  `fitness/`, `docs/` or `factory/`. The only file created is `src/model/weights_test.zig`.
- Do not rewrite a fixture row, name, dimension, comment, `comptime` block, or test body. The moved
  text is Appendix B's bytes from base line 714 on; a reviewer diffs it against the base tail.
- Do not add tests, and do not add asserts. Do not rename a test or move one to another file.
- Do not make any other declaration `pub` than `tensor_field_count`.
- Do not split `derived` differently (no allocation, no `struct` of group results, no `switch` on a
  group enum), and do not change which fields each group prices or the guard on `ple.head_count`.
- Do not shorten `bind_model` by moving its asserts into `bind_ple_table`, and do not touch
  `tensor_field_count`'s body or the `tensors_bound` arithmetic.
- Do not split the 66-line function the gate now names in another area, and do not raise
  `fn_lines_max` in `fitness/manifest.json`.
- Do not delete a line from `tests/equivalent_mutants.jsonl`; appending is allowed as §7 item 9 says.
- Do not run a whole-tree mutation pass; the pass §6 step 8 names is the one to run, once.

## Appendix A: `src/model/weights.zig` (whole file, 747 lines)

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
    /// `validate`, so neither price below is a window of no taps or a stream of no columns; a
    /// config that declares no PLE block at all -- the group `read_ple` leaves at zero -- prices
    /// neither of them, and so what `dimension_range` refuses for a block that has heads is a count
    /// past what a stored dimension can hold, never one of these two zeros.
    ple_dim: u64,
    ple_conv_kernel: u64,
    ple_rows_min: u64,
};

/// How many `Tensor` fields the struct `S` declares: the count every bind function asserts its own
/// lookups against, so a field added without its lookup, or a lookup dropped, fails the run.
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

    /// The dimensions the names are priced from. `model/config.zig`'s `validate` runs before the
    /// first price below: it is the one place a `Config`'s relations and ranges are checked, and it
    /// reaches a `Config` assembled by hand, which is what `ple_rows_min` walks. Its refusals carry
    /// their own names. Then this refuses a count that is a valid config number but no valid
    /// dimension (`ShapeOutOfRange`), which covers every product of two counts and the conv sum of
    /// two products too large for one: the guard is the same one `gguf/tensor_info.zig` prices a
    /// tensor's element count with, so a config that cannot be priced never reaches a lookup.
    pub fn derived(self: *const Binder) Error!Derived {
        // Every count priced below comes out of this config, and `ple_rows_min` walks the two
        // per-head arrays at `head_count`, so the config's own bounds run before a price does.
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

    /// The residual stream's width and the hyper-connection mix's two counts and their product.
    fn price_stream(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        out.n_embd = try dimension_range(@intCast(config.embedding_length));
        out.hc = try dimension_range(@intCast(config.hyper_connection_count));
        out.hc_lr = try dimension_range(@intCast(config.hyper_connection_low_rank));
        out.hc_dim = try product(out.hc, out.n_embd);
    }

    /// The full-attention mixer's shapes: the two head lengths, the projections that price their
    /// columns off them, and the four-factor indexer's own two counts.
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

    /// The recurrent mixer's shapes: the DeltaNet state's width and rank, the conv window, and
    /// the channel count the `qkv` projection and its conv share.
    fn price_delta_net(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        out.state_size = try dimension_range(@intCast(config.ssm_state_size));
        out.time_step_rank = try dimension_range(@intCast(config.ssm_time_step_rank));
        out.conv_kernel = try dimension_range(@intCast(config.ssm_conv_kernel));
        const groups: u64 = try dimension_range(@intCast(config.ssm_group_count));
        const key_dim: u64 = try product(out.state_size, groups);
        out.value_dim = try product(out.state_size, out.time_step_rank);
        // The sum of two stored dimensions, so past what one dimension can hold on its own.
        out.conv_columns = try dimension_range(try product(2, key_dim) + out.value_dim);
    }

    /// The MoE FFN's shapes: the router's expert count and the two stacked-expert widths.
    fn price_experts(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        out.expert_count = try dimension_range(@intCast(config.expert_count));
        out.ff_expert = try dimension_range(@intCast(config.expert_feed_forward_length));
        out.ff_shared = try dimension_range(@intCast(config.expert_shared_feed_forward_length));
    }

    /// The PLE shapes: the per-layer table's width and conv taps, and the least row count that
    /// table holds over the heads of a block.
    fn price_ple(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        // The two PLE counts price a dimension only for a config that declares a PLE block: a
        // file with no `qwen4exp.ple.layers` key leaves the group all zero, `validate` skips its
        // PLE guards at that zero head count, and `dimension_range` refuses a dimension of none.
        if (config.ple.head_count != 0) {
            out.ple_dim = try dimension_range(config.ple.embedding_length_per_layer_input);
            out.ple_conv_kernel = try dimension_range(config.ple.conv_kernel);
        }
        out.ple_rows_min = ple_rows_min(config);
        assert(out.ple_rows_min >= 1 or config.ple.head_count == 0); // the head walk found its rows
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

    /// `per_layer_token_embd.weight`, whose row count is the least a head of a block's
    /// PLE group prices: null exactly when the config declares no PLE block, the same
    /// condition that makes `Layer.ple` null.
    fn bind_ple_table(self: *Binder, d: *const Derived) Error!?Tensor {
        if (self.config.ple.head_count == 0) return null; // the config says whether one exists
        return try self.require_rows(
            layer_none,
            "per_layer_token_embd.weight",
            .{ d.ple_dim, d.ple_rows_min, 1, 1 },
        );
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
```

## Appendix B: `src/model/weights_test.zig` (whole file, 878 lines)

```zig
//! The tests of `weights.zig`: each one builds a small model as the bytes
//! `gguf/builder.zig` writes, parses them back with `gguf/file.zig`, and asks the binder the
//! question under test, so the tensor table every shape is priced against is one this
//! repository's own writer wrote. The fixture's rows are the checkpoint's tensor names and
//! dimensions, and its `Config` prices them through `config.zig`; no tensor byte is ever read.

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
    // highest pair is the head starting at row 630 and holding 7, which reaches row 637. The two
    // factors derive that count: n-grams of 2 over 64 heads per n-gram.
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

    // One head past those two arrays: the head walk in `ple_rows_min` would index a slot neither
    // array holds.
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

    // A `head_count` its two factors do not derive: 3 is what (2 - 1) * 3 gives and the config
    // names 2, so the count that indexes the two arrays matches no model. The config answers its
    // own name for it, through `derived` and through `bind_layer` alike.
    var no_shape: Config = fix_config();
    no_shape.ple.heads_per_ngram = 3;
    var shape_binder: Binder = Binder.init(&no_shards, &no_shape);
    try std.testing.expectError(error.PleHeadCountMismatch, shape_binder.derived());
    const refused_shape: Fix_answer = try fix_bind_layer(fix_all, &no_shape, 0);
    try std.testing.expectEqual(@as(?Error, error.PleHeadCountMismatch), refused_shape.reason);

    // A pair whose sum would overflow the `u64` it is added in: each half is bounded before the
    // sum is taken, in the config's own check, and that is the answer the binder passes on.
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

    // One row past it, and the price is refused before the walk that would add it.
    var past_rows: Config = at_rows;
    past_rows.ple.head_offsets[0] = model_config.ple_head_range_max;
    var past_rows_binder: Binder = Binder.init(&no_shards, &past_rows);
    try std.testing.expectError(error.PleHeadRangeInvalid, past_rows_binder.derived());
}
```

## Appendix C: `src/model.zig` (whole file, 13 lines)

```zig
//! The area root of `src/model/`: `src/main.zig`'s test block names this file, and this file
//! names every file of the area, so a file added under `src/model/` is referenced here rather
//! than in `src/main.zig`. Zig analyzes only what it references: a file no other file names
//! reaches the build through the block below, and the tests of `src/model/` run because of it.
//! Nothing is re-exported; the area's files are imported by path from the files above them.

test {
    _ = @import("model/config.zig");
    _ = @import("model/config_test.zig");
    _ = @import("model/testing.zig");
    _ = @import("model/weights.zig");
    _ = @import("model/weights_test.zig");
}
```
