PLAN
## T-145: PLE across tokens: the n-gram predecessors and the conv history

## 1. Goal

Give the PLE block the per-token state it needs for a multi-token walk: the n-gram's predecessor
tokens, and the dilated causal convolution's input history. Both are caller-owned and reset at the
start of a sequence, and a one-token walk at position 0 keeps answering exactly what it answers now.

## 2. Assumptions

- The walk visits one sequence in order, so a token's predecessors are the tokens the walk has
  already stepped. `llama_kv_cache::get_prev_tokens` resolves them by position out of its KV cells;
  the product's caller hands the PLE a ring of the tokens it has stepped instead, and a slot the
  sequence does not reach reads as `ple_eos_token_id` in `ops_ple_rows.token_rows`, which already
  says so.
- The n-gram window itself, the EOS that cuts it, and the token's own EOS not cutting it stay in
  `ops_ple_rows.fill_window`. `src/model/ple.zig` supplies the window and the state, not a second
  copy of those rules.
- The conv history ring lives in `model_ple.Buffers.conv_state` and holds
  `(kernel - 1) * ngram_size` columns per wide element instead of `kernel - 1`. `model_ple.Buffers`
  is already carved out of memory the caller owns, so this stays caller-owned state; what changes is
  that `inject` no longer clears it.
- `src/ops/conv1d.zig` gains a dilation parameter rather than growing a second copy of the operator:
  the DeltaNet conv is the same depthwise causal convolution with dilation 1, and its state roll is
  identical.
- The model declares one PLE layer, and the walk builds one PLE stage reused by every injecting
  block. The token ring and the conv ring are per stage, which is per layer for that model. Two PLE
  layers would need one stage each; that is T-148's question, not this task's.

## 3. Files

- `src/ops/conv1d.zig` — modify: the operator takes `dilation`, its state holds
  `(taps - 1) * dilation` columns per channel, and tap `k` reads column `(taps - 1 - k) * dilation`
  back from the token. Its tests gain the dilation argument and the dilated cases.
- `src/model/delta_net.zig` — modify: its call passes the dilation its conv has always had, a named
  `conv_dilation` of 1.
- `src/model/ple.zig` — modify: `Shape` gains `dilation` and `conv_state_elements`;
  `Buffers.conv_state` is that length; `parts_of` prices it; new `History` (the caller-owned ring of
  stepped tokens) with `reset`, `append` and `window`; `row_indices` takes the predecessors; `inject`
  reads the ring instead of clearing it; new `zero_state` clears it.
- `src/model/ple_test.zig` — new tests for the token ring and the n-gram rows at positions 0, 1, 2
  and 5, for an EOS token and EOS predecessors, and for the conv history over more tokens than the
  ring holds. Existing tests follow the new signatures and the new buffer length.
- `src/cli/forward.zig` — modify: `Ple_run` carries a `model_ple.History`; `gather_ple` reads the
  window from it and steps it after the lookup; each walk clears the conv ring once at its start.
- `src/cli/forward_test.zig` — modify only if a PLE row test there reads the changed signature.

## 4. Design

`src/ops/conv1d.zig`:

```zig
pub const Error = error{ KernelWidthInvalid, DilationInvalid, BufferLengthMismatch };
pub fn conv1d(
    out: []f32,
    state: []f32,
    token: []const f32,
    kernel: []const f32,
    taps: u32,
    dilation: u32,
) Error!void
```

- `kernel_taps_max: u32 = 16` (unchanged), units: taps. `dilation >= 1`, units: input columns between
  two taps of the same channel.
- State layout per channel: `state_columns: u64 = (taps - 1) * dilation` columns, oldest first. Tap
  `k` of `0..taps - 1` multiplies the column `column = (taps - 1 - k) * dilation` positions back from
  the token, so `column == 0` is the token itself and the ring holds columns `1..state_columns`.
- Ring roll unchanged in kind: each column takes the one after it, the newest takes the token, so the
  column `state_columns + 1` positions back is dropped.
- `assert(state.len == channel_count * state_columns)` (caller-owned ring, as today).
- Refusals: `taps == 0 or taps > kernel_taps_max` → `KernelWidthInvalid`; `dilation == 0` →
  `DilationInvalid`; the three lengths unequal → `BufferLengthMismatch`.

`src/model/ple.zig`:

```zig
pub const History = struct {
    ids: [predecessor_slots_max]u32 = @splat(0), // token ids, oldest first
    written: u64 = 0, // slots filled so far, at most predecessor_slots_max
};
pub fn reset(self: *History) void
pub fn append(self: *History, token: u32) void
pub fn window(self: *const History) []const u32
pub fn row_indices(
    config: *const model_config.Config,
    token: u64,
    predecessors: []const u32,
    rows: []u32,
) !void
pub fn zero_state(b: *const Buffers) void
```

- `predecessor_slots_max: u64 = ops_ple_rows.ngram_size_max - 1` (7), units: tokens: the ring holds
  every predecessor `token_rows` can address for any model the config binder accepts.
- `append` shifts the ring by one only once it is full, so `written` never exceeds `ids.len` and
  `window` never returns a slot the sequence never reached.
- Invariants asserted: `assert(written <= ids.len)` after the step; `assert(predecessors.len <=
  predecessor_slots_max)` in `row_indices`; `assert(b.conv_state.len > 0)` in `zero_state`; in
  `shape`, `assert(dilation >= 2)`, because the PLE conv's dilation is the n-gram size and
  `model/config_rules.zig` refuses an n-gram below 2.
- `Shape.dilation: u64 = config.ple.ngram_size` (units: input columns between taps) and
  `Shape.conv_state_elements: u64 = hc_dim * (taps - 1) * dilation` (units: f32). `parts_of` names
  `s.conv_state_elements` for `b.conv_state` in place of `s.hc_dim * (s.taps - 1)`; `total_elements`
  grows by `hc_dim * (taps - 1) * (dilation - 1)`.
- `inject` passes `Shape.dilation` to `conv1d` and no longer memsets the ring; `zero_state` is the
  only thing that clears it, and the caller calls it where it clears the DeltaNet state.

`src/cli/forward.zig`: `Ple_run` gains `history: model_ple.History`. `gather_ple` reads
`history.window()` for the lookup, then `history.append(token)` — the token is never its own
predecessor. Each walk calls `model_ple.zero_state` on its stage's buffers once, beside the
`model_delta_net.zero_state` that starts a sequence.

## 5. Template

`src/model/delta_net.zig:zero_state` for the state-clearing entry point, and
`src/ops/conv1d.zig:conv1d` for the operator's own structure (length guard, per-channel loop,
state roll). The token ring follows `src/ops/ple_rows.zig:fill_window`'s oldest-first window.

## 6. Steps

1. `conv1d` gains `dilation`; update its doc comment, its guards and its state indexing. Check: its
   own test module passes with every existing call passing `dilation = 1`, and the DeltaNet call
   site compiles.
2. Add the dilated operator tests. Check: `zig build test` green, and a one-hot-kernel fixture pins
   which column each tap reads.
3. `model/ple.zig`: `Shape.dilation`, `Shape.conv_state_elements`, `parts_of`, `zero_state`,
   `inject` passing the dilation and not clearing. Check: `zig build test` green once
   `ple_test.zig`'s buffer sizes are updated; measure the new `total_elements` and pin it.
4. `model/ple.zig` `History` and `row_indices(predecessors)`. Check: `zig build test` green.
5. `src/cli/forward.zig`: `Ple_run.history`, `gather_ple` window-then-append, `zero_state` at each
   walk's start. Check: `zig build test` green; `app forward --check` output byte-identical to the
   capture of the base (`cmp`).
6. New PLE tests for positions 0, 1, 2, 5, the EOS cases, and the conv history over more tokens than
   the ring holds. Check: `grep -c '^test '` grows and `zig build test` is green.
7. `zig fmt`, the fitness run, and the mutation pass; kill every survivor.

## 7. Tests

- `conv1d: a dilation of zero is refused` — `conv1d(out, state, token, kernel, 3, 0)` answers
  `error.DilationInvalid`; negative space: dilation 1 and 2 are accepted.
- `conv1d: each tap reads the column dilation positions back from the token` — taps 3, dilation 2,
  so 4 history columns per channel, a one-hot kernel per channel (channel 0 tap 0, channel 1 tap 1,
  channel 2 tap 2), and distinct token values walked through; asserts each channel's answer is the
  value 4, 2 and 0 positions back, and that the column 3 positions back answers 0 for a channel that
  never reads it.
- `conv1d: a dilated state is rolled by one column and drops the oldest` — after the step, the
  columns hold the previous columns shifted by one with the token newest, and the column that was
  `state_columns + 1` back is gone; the dilation-1 tests keep their current names and arguments.
- `history: an appended token is the window of the next one` — append tokens, and after each append
  `window()` holds exactly the tokens stepped, oldest first, and is empty before the first
  (`window().len == 0`).
- `history: a ring full of tokens drops the oldest and keeps the newest` — append
  `predecessor_slots_max` tokens, then one more: `window().len == predecessor_slots_max` and its
  first element is the token that was second, so the first dropped out; negative space: an
  `append` before the ring is full leaves `written` short of `ids.len`.
- `history: reset starts a sequence` — after `reset`, `window().len == 0` while `ids` still holds the
  previous sequence's ids, so a reset sequence hashes no stale predecessor.
- `the n-gram rows at positions 0, 1, 2 and 5 of a walked sequence` — a synthetic table,
  `ngram_size = 3`, stepping 6 tokens through `History` and `row_indices`; each position asserts the
  row its own hash of the reached window answers: position 0 and 1 hash the EOS id in the slots the
  sequence does not reach, position 5 hashes the three tokens the ring holds. The negative space is
  the position-0 row: it is not the row the token alone would hash if a stale slot were read.
- `an EOS cuts the n-gram window behind it` — three fixtures on the same token at the same position:
  the token itself is `eos_token_id` (its own n-gram is not cut: it hashes its own id in every slot),
  the newest predecessor is the EOS id (older slots read EOS, so the row equals the all-EOS row), and
  the second predecessor is the EOS id while the newest is a real token (the newest slot keeps its
  token, the two older slots read EOS).
- `the conv ring keeps the last (kernel - 1) * ngram_size inputs` — a PLE run stepped over more
  tokens than the ring holds, `taps = 3`, `ngram_size = 2`, so 4 columns: per step `out` is asserted
  against the tap fixture, and after 6 tokens the first token's input contributes nothing at the
  oldest tap, while the column 1 and 3 positions back contributes nothing at all.
- `zero_state clears the conv ring` — fill the ring with a value the walk never writes (a NaN-free
  sentinel such as 7.0), call `zero_state`, and assert every element is 0.0 and that an injected
  token after it answers the undilated zero-history value.

## 8. Fitness risks

Measured at the task base `03059ff` with `fitness/run.sh` (`/tmp` prefix), all gates pass.

| function | metric | base → expected | threshold |
|---|---|---|---|
| build | build_ok | 1 → 1 | == 1 |
| tests | test_ok | 1 → 1 | == 1 |
| tests-releasesafe | test_releasesafe_ok | 1 → 1 | == 1 |
| function-length | fn_lines_max | 69 → 69 | <= 70 |
| line-length | line_length_max | 100 → 100 | <= 100 |
| assertion-density | assert_density | 2.005050505050505 → above 2 | >= 2 |
| tests-never-shrink | tests | 812 → above 812 | no_decrease |
| explicit-int-sizes | usize_count | 0 → 0 | no_increase |
| comment-ratio | comment_ratio | 0.301 → <= 0.307 | <= 0.307 |
| pub-documented | pub_undocumented | 20 → 20 | no_increase |
| line-citations-never-grow | line_citations | 100 → 100 | no_increase |
| citations-never-grow | citations_bad | 0 → 0 | <= 0 |
| symbols-never-grow | symbols_bad | 0 → 0 | <= 0 |
| registered-files / referenced-files | unregistered_files, unreferenced_files | 0 → 0 | <= 0 |
| forward-check-runs-gate | forward_ok | 1 → 1 | == 1 |
| forward-layers-never-shrink | forward_layers | 36 → 36 | no_decrease |
| allocation-failure-tests | alloc_untested_files | 0 → 0 | <= 0 |

The risk is `assertion-density` (2.005 over a 2.0 gate): the new product functions each carry
assertions, and every new test adds `expect` calls. `comment_ratio` is the second tight one, so new
comments are limited to doc comments on the new public declarations and a `why` where the index
arithmetic is not obvious. No new `path:N` citation goes in: `line_citations` is at its cap of 100.

```fitness-prediction
{"files":88,"functions":737,"tests":812,"loc":44932,"fn_lines_max":69,"line_length_max":100,"asserts":1221,"assert_density":2.005050505050505,"density_asserts":1191,"density_functions":594,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":28,"vacuous_asserts":0,"guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":842,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.301,"pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":7.8104485826178E-8,"forward_routes_matched":3}
```

## 9. Out of scope

- Walking more than one token: `app forward` still steps the capture's single token at position 0.
  The state and its rules land here; the multi-token walk lands with the task that reads the
  capture's positions.
- The multimodal `embd` batch: `ple.image_token_id` substitution for image positions, and the
  `get_prev_tokens` gap case where a cell's position is not the previous one.
- A second PLE layer, `ple_context_len` and `pre_context_lengths` sharing across layers.
- The per-layer PLE embedding (`per_layer_token_embd`, `to_embd`, `ple_from_token`), which the
  gathered-table path in this task does not use.
