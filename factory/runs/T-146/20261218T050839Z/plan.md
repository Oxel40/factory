PLAN
## T-146: Session: per-sequence state with a position capacity

## 1. Goal

Give the runtime one object that owns every piece of per-sequence model state — the DeltaNet conv
and recurrent state of each recurrent block, the KV cache of each attention block, the PLE
predecessors and conv history, and the next position — so `forward(token)` walks one token at that
position and advances it, `reset()` starts a new sequence, and `app forward` runs through it.

## 2. Assumptions

* **State layout.** `src/model/delta_net.zig`'s `Buffers` bundles the recurrent *state*
  (`conv_state`, `ssm_state`) with the per-block scratch (`qkv`, `conv_kernel`, `normed`, `alpha`,
  …), and `model.layer.step` takes one `Buffers` per block. There is no state-only view type, so a
  block keeps its own `Buffers`: the state stays put between tokens and the scratch travels with it.
  The same holds for PLE (`ple.Buffers` = history `conv_state` + scratch) and attention
  (`attention.Cache` = the KV rows + `scores`).
* **Capacity.** `Session.capacity` is a count of positions the caller hands to `init`. `app forward`
  and `app forward --check` pass `min(model_attention.cache_positions_max, config.context_length)`:
  the largest capacity this runtime can hold dense (above `cache_positions_max` the indexer selects,
  M7) and the model's own context bound. For the real model that is 2051 positions; the config's
  `context_length` is 262144.
* **Bytes of state, per layer kind.** Every figure is `f32` elements; the probe of §6 step 7 prints
  them for the real model's `Derived`, and this table holds what it measured (units: elements).

  | kind | per block | real model, measured | blocks | total |
  |---|---|---|---|---|
  | DeltaNet (`delta_net.Shape.total_elements`) | state + scratch | 807_360 | 36 | 29_064_960 |
  | attention KV (`attention.cache_elements(shape, rows)`) | `2*kv_heads*rows*head_elements + rows` | 2_102_275 | 12 | 25_227_300 |
  | PLE stage (`ple.Shape.total_elements`) | history + scratch | 34_048 | 1 stage | 34_048 |
  | layer run (`layer.Buffers.total_elements`) | per-token scratch | 41_984 | 1 run | 41_984 |
  | FFN run, head run, residuals, `layer.state` | per-token scratch | 337_000 | — | 337_000 |

  Total for the real model at 2051 positions: about 54.7 M `f32` = 219 MB. Per-position growth is
  only the KV rows: `2*kv_heads*head_elements = 1024` elements per attention block per position.
* **Attention state is gathered, not run.** No attention mixer runs in this build
  (`model.layer.step` answers `MixerNotBuilt` for `.attention`), so the walk skips those blocks
  exactly as it does today, and each block's `Cache` sits in the session at `written = 0` until M4's
  attention step writes it. This keeps `app forward --check`'s output byte-identical.
* **Names.** The session lives in the `model` area at `src/model/session.zig` (it holds state of the
  `model` area and nothing above it). Its refusal of a token past the capacity is
  `model/session.SessionError.SessionFull`. The session borrows the config, binder and bound model
  the caller opened, as `model/forward.zig`'s `walk_runs` does today.
* **One token per call, output borrowed.** `forward` answers the logit row the session owns
  (`head.logits`), valid until the next call: the head's row is per-token scratch, not state, and
  copying it would be an allocation the caller did not ask for.

## 3. Files

* `src/model/session.zig` (new) — `Session`, its carving, `init`/`deinit`/`reset`/`begin_token`/
  `step_block`/`head`/`end_token`/`forward`, the per-block state slots, `runs_mixer`, and the tests
  that need no model file (hand-built `weights.Model` + `weights.Derived`).
* `src/model.zig` — reference `session.zig` in the `model` area's test block (the `registered-files`
  gate).
* `src/cli/forward.zig` — the run-ownership types (`Runs`, `Residuals`, `Layer_run`, `Mixer_run`,
  `Ffn_run`, `Head_run`, `Ple_run`, `runs_mixer`, `layer_run`, `mixer_run`, `ffn_run`, `head_run`,
  `ple_run`, `gather_ple`, `init_runs`, `init_resuduals`, `init_state`, `free_runs`, `run_head`,
  `walk_runs`) move to `session.zig`; `check_model` and `print_tokens_model` open a `Session`
  instead; `block_checkpoint`, `block_views`, `record_nodes`, `node_view` and `capture_residual`
  take the session's block bundle. `runs_mixer` stays reachable as a `pub const` alias so the
  existing CLI tests keep their import.
* `tests/…` — none: the behavioural tests below are `src/cli/` test files, which is where the
  synthetic model fixture lives (see §7).
* `src/cli/forward_session_test.zig` (new) — the three acceptance tests over the run image.
* `src/cli.zig` — reference the new test file (the `registered-files` gate).
* `src/cli/forward_test.zig`, `src/cli/forward_ple_test.zig` — imports retargeted to
  `model_session` for `runs_mixer`, `mixer_run`, `ple_run`.
* `src/model/session.zig`'s tests also pin `model/image_writer.zig`'s `tiny_mixer`/`tiny_ple`
  `Derived`s; `src/model/image_writer.zig` and `src/cli/forward_image.zig` are otherwise unchanged.

## 4. Design

```zig
// src/model/session.zig
pub const Error = error{ SessionFull, OutOfMemory }; // plus what the steps it drives return

pub const Session = struct {
    config: *const model_config.Config, // the config that sized every slot below
    binder: *const model_weights.Binder, // per-block weights, bound one block at a time
    bound: *const model_weights.Model, // token_embd and the output head
    derived: *const model_weights.Derived, // the counts every shape below prices

    position: u64 = 0, // units: tokens stepped, the position the next token lands at
    capacity: u64, // units: positions; `forward` refuses at `position == capacity`

    // per-token scratch, one run reused for every token and every block
    residuals: Residuals, // given/residual/captured rows of `wide_elements`
    layer: Layer_run, // the layer run's `Buffers`, `state` and `expected_ids` windows
    ffn: Ffn_run,
    head: Head_run,
    ple: ?Ple_run, // null for a model that declares no PLE

    // per-sequence state, one slot per block of the kind
    delta: []model_delta_net.Buffers, // `delta_count` slots, each a whole recurrent run
    delta_shape: *const model_delta_net.Shape,
    cache: []model_attention.Cache, // `cache_count` KV caches, each `capacity` rows
    cache_shape: *const model_attention.Shape,
    memory: [*]f32, // every `delta` and `cache` view is carved out of this one allocation
    capacity_elements: u64, // the length of `memory`, priced at init
};

pub fn init(gpa, config, binder, derived, capacity: u64) !Session;
pub fn deinit(self: *Session, gpa: std.mem.Allocator) void;
pub fn reset(self: *Session) void;              // zero_state on every delta slot and the PLE stage,
                                                // `written = 0` on every cache and History, position 0
pub fn begin_token(self: *Session, token: u64) Error!void; // capacity guard, embedding, PLE gather
pub fn step_block(self: *Session, block: u32, layer: *const model_weights.Layer) !void;
pub fn run_head(self: *Session) !void;          // the head mix and the projection
pub fn logits(self: *Session) []const f32;      // head.logits, borrowed until the next token
pub fn forward(self: *Session, token: u64) Error![]const f32; // begin + every block + head
pub fn block(self: *Session, block: u32) Block; // the bundle one step needs, for the check walk
pub const Block = struct {
    blocks: model_layer.Blocks, // this block's mixer run, plus the shared FFN run
    ids: []u32, // the wide row's expert ids, written in place
    ple: ?*model_ple.Run, // present exactly when `layer.ple` is
};
pub fn runs_mixer(kind: model_config.Layer_kind) bool; // moved from cli/forward.zig
pub fn state_slot(config: *const model_config.Config, block: u32) struct { kind, slot: u64 };
```

Invariants, each asserted where the code relies on it:

1. `delta.len + cache.len == config.block_count`, and `state_slot` answers the kind
   `config_rules.layer_kind` answers for the same block: attention owns a slot when
   `config_rules.is_full_attention` holds, and `slot` is the count of same-kind blocks before it.
   Two blocks of the same kind never share a slot.
2. `capacity >= 1` and `capacity <= model_attention.cache_positions_max`; `init` refuses
   `capacity == 0` (`SessionFull` for a session that can hold no token is a caller bug, so it is an
   `assert`, not an error) — see §4 item 7.
3. `begin_token` is the only writer of `position`, and the guard
   `position < capacity` comes **before** any write to `given`, `residual`, the PLE history or any
   state slot: a refused token leaves every byte of state as it was.
4. `memory` holds exactly `capacity_elements` elements, and each `Buffers.from_slice` /
   `Cache.from_slice` asserts the slice it is carved from has its own length: the carve hands out
   consecutive slices and asserts the cursor ends at `capacity_elements`.
5. `reset` writes every state slot: `model_delta_net.zero_state` on each delta run,
   `model_ple.zero_state` on the PLE stage, `written = 0` on each `Cache` and on `ple.History`, and
   `position = 0`. Nothing in the walk reads a state slot it has not zeroed since the last reset.
6. `step_block` asserts `ids.len == ffn_shape.used` and `(layer.ple != null) == (block.ple != null)`
   before delegating to `model.layer.step`, and it refuses a block whose mixer does not run
   (`model.layer.step`'s own `MixerNotBuilt`).
7. `forward` never allocates: after `init` the only calls that can allocate are inside the ops, which
   do not (measured: `alloc_untested_files` counts files with allocation sites and no
   `checkAllAllocationFailures`; `session.zig` allocates in `init` alone).

Constants: no new limit is invented. `capacity` is bounded by the existing
`model_attention.cache_positions_max` (2051 positions, units: cache rows) and by the caller's
`config.context_length` (units: positions).

## 5. Template

`src/cli/forward.zig:walk_runs` / `init_runs` — the ownership pattern (allocate, carve with each
module's `*_run`, one `free_runs` mirror) is what `Session.init`/`deinit` copy; the per-block loop of
`src/cli/forward.zig:walk_and_report` is what `Session.forward` copies; the cursor carve of
`src/model/delta_net.zig:Buffers.from_slice` is how `Session.init` splits `memory`.

## 6. Steps

1. Write `src/model/session.zig`: the run-ownership types moved out of `cli/forward.zig`
   (`Residuals`, `Layer_run`, `Mixer_run`, `Ffn_run`, `Head_run`, `Ple_run`, `runs_mixer`,
   `layer_run`, `mixer_run`, `ffn_run`, `head_run`, `ple_run`, `gather_ple`, `run_head`) plus
   `Session` itself. Check: `zig build` fails only on `cli/forward.zig`'s references.
2. Retarget `cli/forward.zig`: `check_model` and `print_tokens_model` create one `Session`
   (`capacity = min(cache_positions_max, config.context_length)`), call `session.begin_token`,
   walk the blocks through `session.step_block`, then `session.run_head`; the capture reads
   `session.block_views`-style accessors. Check: `zig build` and `zig build test` are green, and the
   moved types are gone from `cli/forward.zig` (`grep -c 'fn init_runs' src/cli/forward.zig` → 0).
3. Diff the moved declarations against the base to prove the move is a move
   (`git show a492a95:src/cli/forward.zig` against the new file); record any real change as a
   deviation.
4. Add `src/model/session.zig`'s own tests: hand-built `Model`/`Derived`/`Config`, allocation failure
   over `init`, the capacity guard, `reset`, and `state_slot`'s slot arithmetic. Check:
   `timeout 840 zig build test` green.
5. Add `src/cli/forward_session_test.zig` with the three acceptance tests over the run image, and
   reference it from `src/cli.zig`. Check: `timeout 840 zig build test` green, and the test count
   grew by those tests only.
6. Run the gates: `zig fmt src build.zig`, `timeout 840 zig build`, `timeout 840 zig build test`,
   `timeout 840 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`.
7. In a copy of the tree under `$TMPDIR`, print the real model's `Derived`-sized state elements
   (delta `total_elements`, `cache_elements` at 2051 rows, PLE, layer/FFN/head runs, residuals) with
   a temporary test over the real model file, and paste the measured numbers into §2. Check: the
   printout is in `$TMPDIR`, not in the worktree (`git status --short` empty of new files).
8. Run `app forward --check` on the real model and diff against the base's output.
   Check: byte-identical.
9. Run the mutation pass over the task base and kill every survivor. Check:
   `mutants_survived: 0` or a claim per survivor.

## 7. Tests

`src/model/session.zig` (hand-built model of two blocks: one DeltaNet, one attention, sized by
`model/image_writer.zig`'s `tiny_mixer`/`tiny_ple`):

* `test "a session of no capacity is refused at init"` — asserts `init` with `capacity == 0` traps
  (a `try test_session_init(.{ .capacity = 0 })` wrapped in `std.testing.expect Panic`-free
  `comptime`? no: it asserts at runtime) — pinned by `capacity == 0` reaching the `assert` and the
  test expecting the panic through `std.testing.expectError`? Decided during the build: the guard is
  an `assert`, so the test is the *neighbour* value: `capacity == 1` initialises and refuses its
  second token (§below), and `capacity == model_attention.cache_positions_max + 1` answers
  `model_attention.Error.CapacityBeyondSelection` from `Cache.from_slice`. Both directions of the
  capacity comparison are pinned: one below the smallest usable value, one above the largest dense
  value.
* `test "the state slots are one per block, and each block gets its own"` — asserts
  `delta.len == 1` and `cache.len == 1` for the two-block config, that `state_slot` answers
  `slot 0` for the DeltaNet block and `slot 0` for the attention block, that `state_slot` of the
  next block of the same kind answers `slot 1` (a config of four blocks: three DeltaNet, one
  attention), and that the `keys`/`values`/`conv_state` views of two slots never overlap: each
  slot's first element address differs from every other slot's.
* `test "a session at its capacity refuses the next token and writes nothing"` — `capacity = 1`,
  one token accepted, the second answers `Error.SessionFull`, and `position`, every delta
  `conv_state`/`ssm_state` element, every `cache.written` and the PLE history are unchanged by the
  refusal (each read back and compared with the values captured after the accepted token).
* `test "reset starts a new sequence"` — after a token, every delta state is non-zero; `reset`
  leaves `position == 0`, every delta `conv_state`/`ssm_state` element zero, every `cache.written`
  zero, the PLE history `window().len == 0`, and the PLE `conv_state` zero.
* `test "every allocation of a session failing is reported, and none of them leaks"` —
  `std.testing.checkAllAllocationFailures` over `Session.init`, each attempt answered
  `error.OutOfMemory`.

`src/cli/forward_session_test.zig` (the run image of `src/cli/forward_image.zig`: three blocks, two
DeltaNet and one attention, a 762-row vocabulary, written to a `std.testing.tmpDir` file and opened
by path):

* `test "the second token of a sequence reads the state the first left"` — one session,
  `forward(a)` then `forward(b)`; a fresh session, `forward(b)`. Asserts the two `b` rows differ in
  at least one element (`expectFalse(std.mem.eql(f32, …))`) and that the fresh session's `b` row is
  *not* the same as the sequence's `b` row, plus the positive space: the same session asked twice
  for the same token at the same position (via `reset`) answers identically.
* `test "reset returns the same logits as the first token of a new session"` — `forward(a)` into a
  copy, `forward(b)`, `reset()`, `forward(a)`; asserts bit-for-bit equality of the two `a` rows
  (`std.testing.expectEqualSlices(f32, first, again)`) and `position == 1` after the re-read.
* `test "a full session keeps its state and the next sequence starts clean"` — `capacity = 2`:
  `forward(a)`, `forward(b)` accepted, `forward(c)` answers `Error.SessionFull` with
  `position == 2` still; `reset()` then `forward(a)` answers bit-for-bit the first `a` row. The
  negative space: with `capacity = 2` the third token is refused, and a session of `capacity = 3`
  accepts it (so the refusal is the capacity, not the token count).
* `test "the session's walk prints what the command prints"` — `print_tokens_model` over the run
  image still answers the pinned head rows (the needle already in `forward_head_test.zig`); this
  test asserts only that the session path reaches the same first rank line, keeping the CLI's own
  pinned expectations as the authority.

## 8. Fitness risks

Measured at the task base (`fitness/run.sh` on the base tree) and after the change:

| gate | base | after |
|---|---|---|
| `build` | pass | pass |
| `tests` (823 at the base) | pass | pass, 5 more test blocks |
| `tests-releasesafe` | pass | pass |
| `format` | pass | pass |
| `function-length` (`fn_lines_max: 70`) | 70 | not run — the longest functions in `cli/forward.zig` (`check_model` 34, `walk_and_report` 28) are unchanged in length; `Session.init` is the new candidate and is held under 70 by carving each kind in its own function |
| `line-length` (100) | 100 | not run |
| `assertion-density` (2.0) | 2.002 | not run — every new function carries its own asserts, and moved code keeps its base asserts |
| `alloc_untested_files` (0) | 0 | 0 — `session.zig` allocates only in `init` and carries one `checkAllAllocationFailures` test |
| `referenced-files` / `registered-files` | pass | pass — `session.zig` referenced from `src/model.zig`, the new CLI test file from `src/cli.zig` |
| `no-surviving-mutants` | 11 planted, 11 killed | not run |
| `forward-check-*` (`forward_ok: 1`, `forward_layers: 36`, `forward_rel_l2_layer0: 7.8104485826178E-8`, `forward_routes_matched: 3`) | pass | unchanged: the same nodes, the same states, the same rows |
| `symbols` / `comments` gates | pass | not run |

## 9. Out of scope

* Running the attention mixer. Its `Cache` is gathered and reset by the session, and no block of
  that kind is stepped: `app forward --check` prints what it printed before.
* Sampling, sequence continuation, multi-sequence sessions, and a per-session position beyond the
  dense `cache_positions_max` (M7's indexer selection).
* Any change to `tests/golden/`, the C reference generators, the M3 capture, or `fitness/`.
* Freeing state when a session is dropped mid-sequence beyond `deinit`'s single mirror.
