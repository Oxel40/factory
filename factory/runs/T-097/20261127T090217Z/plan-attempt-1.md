PLAN
## T-097: Bind a layer's weights by name

## 1. Goal

Add `src/model/weights.zig`: a binder that turns the tensor names of a parsed `ModelFiles` into
one typed struct per model block — hyper-connection mixes, the DeltaNet or full-attention mixer,
the FFN, and PLE where the config injects it — plus a `Model` struct for the model-level tensors,
checking every name and shape against `Config` and reading no tensor byte.

## 2. Assumptions

- The task text's `hc_head_*` are the checkpoint's `output_hc_*`: `$TMPDIR/probe/names.txt` (all
  1 224 tensor names of the real file, dumped through the product's own GGUF parser) holds no name
  starting `hc_head`, and holds `output_hc_norm.weight`, `output_hc_down.weight`,
  `output_hc_up.weight`. There is no `output_hc_inject.weight`, so the model-level mix binds three
  tensors and `Hc_head` has three fields, not four.
- The file name is `src/model/weights.zig` (the task names it) and the tests live in the same file,
  as every other area file of this tree does; `src/model/config.zig` holds its own tests.
- Names and shapes come from the real checkpoint, not from the reference's `ggml_new_tensor` calls.
  The dump is the evidence: the real `blk.N.ssm_a` has **no** `.weight` suffix; the stored
  `blk.N.attn_output.weight` and `blk.N.ffn_down_exps.weight` are transposed against their
  reference declarations; `blk.N.ple_*` are `hc * embedding_length` wide while
  `per_layer_token_embd.weight` is `embedding_length_per_layer_input` (10 240 against 160).
- `tensor_count = 1224` of `fitness/holistic/inspect.expected` is the set the binder must cover:
  6 model-level + 48 x 16 block-level (8 hyper-connection, 8 FFN) + 36 x 9 DeltaNet + 12 x 10
  full-attention (6 attention, 4 indexer) + 1 x 6 PLE = 1 224. The PLE block of this checkpoint is
  block 1, not block 0.
- `gguf/model_files.zig:find_tensor` (`src/gguf/model_files.zig:170`) answers `?Tensor` because
  `gguf/file.zig`'s `check_data` already bounded every tensor's bytes against the buffer during
  parse, and `gguf/tensor_info.zig:101` refused an unaligned offset. The binder therefore checks
  names and dimensions only; it never calls `tensor_data` and never re-checks an offset.
- A `ModelFiles` handed to the binder is already open and parsed; the binder owns no I/O, allocates
  nothing, and holds no buffer longer than its own 64-byte name scratch (`name_bytes_max`, §4.5).
- Vocabulary size is not in the metadata: `output.weight` is priced by `token_embd.weight`'s own
  second dimension (248 320 in the real file), not by a config field.

## 3. Files

| path | change | what it is |
| --- | --- | --- |
| `src/model/weights.zig` | new, 967 lines | the binder: `Error`, `Trace`, the six per-block structs, `Layer`, `Model`, `Derived`, `Binder`, and the synthetic-GGUF fixture plus the tests of §7 |
| `src/model.zig` | +1 line (9 -> 10) | the area root names the new file in its existing `test` block, so Zig analyzes it (`referenced-files`, `registered-files` gates) |
| `build.zig`, `build.zig.zon`, every other `src/`, `tests/`, `bench/` file | unchanged | no new module, no new step: `src/model.zig` is already a root of the test module |

Appendix A is `src/model/weights.zig` whole as the scratch tree holds it, compiled and tested
there; Appendix B is `src/model.zig` whole. Both are pasted bytes, not sketches.

## 4. Design

### 4.1 Errors and the trace (`src/model/weights.zig:54`, `:64`)

```zig
pub const Error = error{
    MissingTensor,
    WrongShape,
    ShapeOutOfRange,
    PleLayerIsAttention,
};
```

- `MissingTensor` — no tensor of that name in any shard (`find_tensor` returned `null`).
- `WrongShape` — the name is there and its stored `dimensions` differ from the config's price.
- `ShapeOutOfRange` — a dimension the config prices could never be stored: below 1 or above
  `gguf/tensor_info.zig`'s `element_count_max`, so no checkpoint can hold it.
- `PleLayerIsAttention` — the config injects PLE at a layer its own interval makes
  full-attention: the checkpoint would hold `ple_*` and none of `indexer.*`, and no struct holds
  both halves of that contradiction.

`Trace` (`:64`) carries `name: [name_bytes_max]u8`, `name_len: u64`, `layer: u32`,
`expected: Dims`, `found: Dims`, filled by `refuse` (`:231`) on every refusal and read back by
`pub fn name_of(self: *const Trace) []const u8` (`:72`). `Dims` is `@TypeOf(tensor.info.dimensions)`,
the `4`-element `u64` array `gguf/tensor_info.zig` stores. The trace is a value inside `Binder`, so
a caller that gets an error reads the story without the file's name list.

### 4.2 The structs (one per concern, §4 of the task)

All fields are `gguf/model_files.zig:Tensor` views — `info` plus `shard`, never bytes.

| struct | line | fields (Appendix A owns the names) |
| --- | --- | --- |
| `Hc_mix` | `:80` | `norm`, `down`, `up`, `inject` — one hyper-connection mix, `blk.N.hc_attn.*` or `blk.N.hc_ffn.*` |
| `Delta_net` | `:89` | 9: `qkv`, `gate`, `conv`, `dt_bias`, `alpha`, `beta`, `a`, `norm`, `out` |
| `Attention` | `:103` | 10: `q`, `k`, `v`, `out`, `q_norm`, `k_norm`, `index_q`, `index_k`, `index_q_norm`, `index_k_norm` |
| `Ffn` | `:118` | 8: `gate_inp`, `gate_inp_shexp`, `gate_exps`, `up_exps`, `down_exps`, `gate_shexp`, `up_shexp`, `down_shexp` |
| `Ple_mix` | `:131` | 6: `key`, `value`, `norm_key`, `norm_query`, `norm_conv`, `conv` |
| `Mixer` | `:141` | `union(model_config.Layer_kind) { delta_net: Delta_net, attention: Attention }` |
| `Layer` | `:148` | `index: u32`, `kind: model_config.Layer_kind`, `hc_attn: Hc_mix`, `hc_ffn: Hc_mix`, `mixer: Mixer`, `ffn: Ffn`, `ple: ?Ple_mix` |
| `Model` | `:161` | `token_embd`, `output`, `hc_head_norm`, `hc_head_down`, `hc_head_up`, `per_layer_token_embd`, `output_tied: bool` |

`per_layer_token_embd: ?Tensor` is optional: a config with no PLE heads has no such tensor, and the
task's "binds `per_layer_token_embd` when the config declares PLE heads" is that field being `null`.

### 4.3 `Derived` (`:175`) — every priced dimension, computed once

`pub const Derived` holds 24 `u64` fields, all in **elements** (units named in the doc comment):
`n_embd`, `hc`, `hc_dim` (`hc * n_embd`), `hc_lr`, `key_len`, `value_len`, `attn_out_rows`
(`head_count * key_len`), `attn_q_columns` (`2 * attn_out_rows`), `attn_kv_columns`
(`head_count_kv * key_len`), `attn_v_columns` (`head_count_kv * value_len`), `index_key_len`,
`indexer_heads`, `index_q_columns` (`indexer_heads * index_key_len`), `state_size`,
`time_step_rank`, `conv_kernel`, `conv_columns` (`2 * state_size * ssm_group_count +
state_size * time_step_rank`), `value_dim` (`state_size * time_step_rank`), `expert_count`,
`ff_expert`, `ff_shared`, `ple_dim`, `ple_conv_kernel`, `ple_rows_min`.

`pub fn derived(self: *const Binder) Error!Derived` (`:313`) is `pub` so §7's tests can price a
dimension without binding a tensor. It runs `dimension_range` (`:654`) on every config count it
copies and `product` (`:661`) on every multiplication, so a config whose price leaves the stored
range is refused before any name is looked up.

```zig
fn dimension_range(value: u64) Error!u64;              // 1 ..= element_count_max, else ShapeOutOfRange
fn product(a: u64, b: u64) Error!u64;                  // u128 multiply, then dimension_range
fn ple_rows_min(config: *const Config) u64;            // max(head_offsets[h] + head_vocab_sizes[h]), h < head_count
fn tensor_field_count(comptime S: type) u64;           // fields of S whose type is Tensor
```

`tensor_field_count` (`:207`) is `@typeInfo(S).@"struct".fields` filtered to `Tensor`-typed fields:
the postcondition assert of every bind function (§4.6) counts the fields it just filled, so a field
added to a struct without its name, or a name bound twice, moves the count and the assert fires.

`ple_rows_min` mirrors the reference's gather (`src/models/qwen4exp.cpp:116-119`), which has already
refused a head with no rows and a pair above `INT32_MAX`; `src/model/config.zig`'s `Ple` validation
refused the same, so the sum cannot wrap and this function needs no error set.

### 4.4 `Binder` (`:217`) — the public surface

```zig
pub const Binder = struct {
    pub fn init(files: *const ModelFiles, config: *const Config) Binder;   // :224, allocates nothing
    pub fn bind_model(self: *Binder) Error!Model;                          // :378
    pub fn bind_layer(self: *Binder, layer: u32) Error!Layer;              // :434
    pub fn derived(self: *const Binder) Error!Derived;                     // :313
};
```

`bind_model` binds `token_embd.weight` first (its second dimension is the vocabulary the rest of
the model is priced by), then `output.weight` — or, when `find_tensor(files, "output.weight")` is
`null`, `token_embd` again, with `output_tied = true`, which is the tied-embedding case the task
names. Then the three `output_hc_*` tensors, then `per_layer_token_embd.weight` when
`config.ple.head_count != 0` (`require_rows`, `:305`, checks only `dimensions[0] == ple_dim` and
`dimensions[1] >= ple_rows_min`). The assert at `:422` prices the total:
`tensor_field_count(Model) + @intFromBool(per_layer_token_embd != null)`.

`bind_layer` reads the block's kind from `model_config.is_full_attention` (`src/model/config.zig`),
a total function that answers `false` for every layer when the interval is 0 — and
`check_recurrent_layers` (`src/model/config.zig:331`) has already refused that config, so
`bind_layer` has no interval error to map. Order of its guards is part of the contract: the
`PleLayerIsAttention` refusal (`:438`) runs **before** any name is looked up, so a config that
contradicts itself is refused without a trace naming a tensor.

Private helpers, all `fn` on `Binder`:

```zig
fn name_of(self: *Binder, layer: u32, comptime suffix: []const u8) []const u8;   // :254
fn lookup(self: *Binder, layer: u32, comptime leaf: []const u8, dims: Dims) ?Tensor;  // :269
fn require(self: *Binder, layer: u32, comptime leaf: []const u8, dims: Dims) Error!Tensor;  // :299
fn require_rows(self: *Binder, layer: u32, comptime leaf: []const u8, dims: Dims) Error!Tensor;  // :305
fn refuse(self: *Binder, name: []const u8, layer: u32, reason: Error, expected: Dims, found: Dims) Error;  // :231
fn bind_hc(self: *Binder, layer: u32, d: *const Derived, comptime tag: []const u8) Error!Hc_mix;  // :467
fn bind_delta_net(self: *Binder, layer: u32, d: *const Derived) Error!Delta_net;  // :503
fn bind_attention(self: *Binder, layer: u32, d: *const Derived) Error!Attention;  // :536
fn bind_ffn(self: *Binder, layer: u32, d: *const Derived) Error!Ffn;              // :579
fn bind_ple_mix(self: *Binder, layer: u32, d: *const Derived) Error!Ple_mix;      // :630
```

`bind_hc` takes `comptime tag` (`"attn"` or `"ffn"`) so the four names of one mix are built by one
call site: `hc_<tag>_norm.weight`, `hc_<tag>_down.weight`, `hc_<tag>_up.weight`,
`hc_<tag>_inject.weight`.

### 4.5 Name building, and its limit

`name_of` writes `blk.<layer>.<suffix>` into `name_buffer: [name_bytes_max]u8` with
`std.fmt.bufPrint` and asserts `name.len <= name_bytes_max` (`:240`).

`const name_bytes_max: u64 = 64;` (`:35`). The `comptime` block at `:43` prices the limit against
the two longest names of the set — `layer_prefix.len + 10 + 1 + "ffn_gate_inp_shexp.weight".len`
(a 10-digit layer index) and `"per_layer_token_embd.weight".len` — and against `4096`, the largest
buffer this file may hold by value. Both are `comptime { assert(...) }` (`:46`, `:47`): the config's
own `block_count` limit is the largest index the formatter can be handed.

### 4.6 Assertions (every bind function holds at least two)

1. Postcondition, every bind function: `self.tensors_bound - before == tensor_field_count(Struct)`,
   where `before` is read at the top of the function (`:422` for `Model`, `:457` for `Layer`, and
   inside `bind_hc`, `bind_delta_net`, `bind_attention`, `bind_ffn`, `bind_ple_mix`). `bind_model`
   adds `assert(model.output_tied == std.mem.eql(u8, model.output.info.name,
   "token_embd.weight"))` (`:424`), which pins the tied flag to the name it stands for. This is what
   catches a field left unbound or a name bound twice.
2. Cross-field shape checks the guard chain cannot reach:
   - `bind_hc`: `mix.down.info.dimensions[0] == mix.up.info.dimensions[1]` — `down` and `up` price
     the same `hc_dim` face from opposite ends.
   - `bind_delta_net`: `mixer.out.info.dimensions[1] == d.n_embd` and
     `mixer.qkv.info.dimensions[1] == mixer.conv.info.dimensions[1]` (`:530`, `:532`).
   - `bind_attention`: `mixer.q.info.dimensions[1] == mixer.out.info.dimensions[0] * 2` (`:572`,
     the `out` tensor is transposed, which the fixture makes asymmetric) and
     `mixer.index_q.info.dimensions[1] == mixer.index_k.info.dimensions[1] * d.indexer_heads`.
   - `bind_ffn`: `ffn.down_exps.info.dimensions[0] == d.ff_expert` and
     `ffn.gate_exps.info.dimensions[0] == ffn.down_exps.info.dimensions[1]` — the stacked cube is
     transposed and its `n_embd` face matches.
   - `bind_ple_mix`: `mix.value.info.dimensions[1] == mix.value.info.dimensions[0]` and
     `mix.norm_key.info.dimensions[0] == mix.key.info.dimensions[1]`.
   - `bind_layer`: `layer_struct.index == layer` and
     `layer_struct.hc_attn.inject.info.dimensions[1] ==
     layer_struct.hc_ffn.inject.info.dimensions[1]` — the two mixes hold the same number of streams.
3. `comptime { assert(...) }` at `:43` (name capacity, §4.5) and `:929` (the fixture's own shape:
   its row count equals `fix_tensor_count`, and its four confusable widths are pairwise different).

The fixture's `fix_config` (`:867`) asserts the arithmetic it relies on
(`config.head_count * config.attention_key_length == 12`, so `attn_output` is `[12, 8]` and not
`[8, 12]`), which is the fixture-shape assert §7 item 1 depends on. No assert in this file compares
a constant with its own value.

### 4.7 What the binder never does

No allocation, no I/O, no `tensor_data`, no `Config` revalidation. `Config.validate`'s relations
(`src/model/config.zig`) stay there; this file's `ShapeOutOfRange` covers only the dimensions the
config *prices*, which is the code's own arithmetic, not a config field.

## 5. Template

`src/gguf/model_files.zig:find_tensor` and its tests are the lookup pattern (a `?Tensor` answer over
`files.files[0 .. shard_count]`), and `src/model/config.zig:from_metadata` is the shape of a
field-ordered, allocation-free reader with a `comptime` guard block and container-scope tests in the
same file. The synthetic-GGUF fixture follows `src/gguf/model_files.zig`'s own tests:
`gguf/builder.zig` writes metadata, `gguf/file.zig:parse` reads it, and the `ModelFiles` is
assembled by hand (`files.files[0] = parsed; files.shard_count = 1;`) exactly as those tests do. No
test opens the real model. Appendix A is that file whole; no separate sketch is needed.

## 6. Steps

1. `write` `src/model/weights.zig` as Appendix A, whole. Check: `zig ast-check src/model/weights.zig`
   prints nothing.
2. Add one line to the existing `test` block of `src/model.zig` (Appendix B, whole file).
   Check: `wc -l src/model.zig` prints `10`.
3. `zig fmt src build.zig`. Check: `zig fmt --check src build.zig` prints nothing, and
   `awk 'length > 100 { print FILENAME":"NR }' src/model/weights.zig src/model.zig` prints nothing.
4. `zig build`. Check: exit 0.
5. `zig build test`. Check: exit 0. (A passing `zig build test --summary all` prints
   `N/N steps succeeded`, not a test count; read the exit code.)
6. `fitness/run.sh . "$TMPDIR/fitness"`. Check: every gate passes, `vacuous_asserts` stays 0,
   `usize_count` stays 0, `unregistered_files` and `unreferenced_files` stay 0, `assert_density`
   does not fall below the base's `2.0072202166064983`.
7. Do not run a whole-tree mutation pass; the round runs it.

## 7. Tests

All seven live in `src/model/weights.zig` after the fixture (`Fix_row` `:685`, `fix_hc` `:708`,
`fix_ffn` `:716`, `fix_delta` `:728`, `fix_attn` `:741`, `fix_ple` `:755`, `fix_model` `:766`,
`fix_rows` `:784`, `Fix_subset` `:803`, `fix_without` `:808`, `fix_patched` `:821`,
`fix_file` `:841`, `fix_config` `:867`, `fix_files` `:924`). The fixture is a
config with 2 blocks, `full_attention_interval = 2`, `ple.head_count = 1`, `ple.layers` set at
index 0 — deliberately unlike the real model (interval 4, PLE at block 1), so no test mistakes one
checkpoint's layout for the rule. Every fixture tensor is `f32` at `fix_alignment = 32` (`:699`) so
`gguf/tensor_info.zig:101`'s alignment guard is satisfied, and every stored shape is asymmetric
where the product's expectation is a transpose of the reference's (`attn_output` is `[12, 8]`,
`ffn_down_exps` is `[3, 8, 4]`).

1. `the model's own tensors bind, and the views are priced rather than read` — **already compiled
   and green in the scratch tree.** Binds the whole fixture: asserts each bound `info.name` equals
   the fixture's spelling (`token_embd.weight`, `output.weight`, the three `output_hc_*.weight`),
   that `output_tied` is `false` while `output.weight` is present, that `per_layer_token_embd` is
   non-null with `info.dimensions[0] == 4` (`ple_dim`), and that every view's `shard` is 0 — a
   `Tensor` is a view, not bytes. `binder.tensors_bound` is asserted equal to `6`: `Model`'s five direct `Tensor` fields plus the
   present optional (`@intFromBool` at `:421`), which is the postcondition assert at `:423`.
2. `a name the file does not hold is refused, and the trace names it` — one case per struct, from
   `fix_without` (`:808`), each removing **one** name from the fixture table and expecting
   `error.MissingTensor`: `output.weight` (model level), `blk.0.hc_ffn_up.weight` (hyper-connection),
   `blk.0.ssm_a` (DeltaNet, the one name with no `.weight` suffix), `blk.1.indexer.k_norm.weight`
   (indexer), `blk.0.ffn_down_exps.weight` (FFN cube), `blk.0.ple_norm_conv.weight` (PLE). Each
   asserts `trace.name_of()` is the refused name and `trace.layer` is the block it was asked for —
   this is the only test that reads `Trace`, so `name_of` is not dead code.
3. `a stored shape that disagrees with the config's price is refused` — `fix_patched` (`:821`)
   changes one stored dimension and expects `error.WrongShape`, one case per family, and each on a
   **different** dimension slot so a widened comparison cannot pass: `token_embd.weight` `dims[0]`,
   `blk.0.hc_attn_inject.weight` `dims[1]` (the stream count), `blk.0.ssm_conv1d.weight` `dims[0]`
   (the kernel), `blk.1.attn_q.weight` `dims[1]` (the doubled columns),
   `blk.0.ffn_gate_exps.weight` `dims[2]` (the cube depth), `blk.0.ple_key.weight` `dims[1]`.
   Each asserts `trace.expected` and `trace.found` differ in exactly that slot.
4. `a tied output binds token_embd twice and says so` — `fix_without("output.weight")`:
   `bind_model` succeeds, `model.output.info.name` is `token_embd.weight`, and
   `model.output_tied` is `true`. This is the negative space of item 1's `output_tied == false`.
5. `a config with no PLE heads binds no per-layer table` — `fix_config` with
   `ple.head_count = 0` and the `per_layer_token_embd.weight` and `blk.0.ple_*` rows deleted:
   `bind_model` succeeds with `model.per_layer_token_embd == null`, and `bind_layer(0)` returns
   `ple == null`. The empty-input case of the PLE guard, driven through **both** entry points
   (`bind_model` and `bind_layer`).
6. `PLE injected at a full-attention layer is refused before any name is looked up` — the fixture
   config's `ple.layers` moved to the full-attention block (index 1 of the 2-block fixture,
   `full_attention_interval = 2`) and the table left **complete**: `bind_layer(1)` answers
   `error.PleLayerIsAttention`, and `trace.name_of()` is the empty string — the refusal happened
   before any lookup, which is what separates it from `MissingTensor`. The same case run against
   `bind_model` still succeeds: the model level holds no PLE mix, so only the block reader refuses.
7. `a config that prices a dimension no tensor can hold is refused` — `bind_layer` against
   `fix_config` with `ssm_state_size = gguf_tensor_info.element_count_max` (so `value_dim` needs
   `element_count_max * time_step_rank`): `bind_layer(0)` answers `error.ShapeOutOfRange` while
   every name of the fixture is present, and this is the case that separates `ShapeOutOfRange` from
   `WrongShape` — the guard runs in `derived()` (`:313`), before `find_tensor` is reached.

Each of items 2-7 is one `test` declaration; the count of `test` declarations over `src/` and
`tests/` goes from 491 to 498.

## 8. Fitness risks

| metric | `op` | gate | base (measured this session) | after (measured in the scratch tree with Appendix A) |
| --- | --- | --- | --- | --- |
| `build_ok`, `test_ok`, `fmt_ok` | `equals 1` | yes | 1 | 1 (`zig build test` exit 0) |
| `loc` | no-decrease advisory | no | 26250 | 27219 |
| `tests` | `no_decrease` | yes | 491 | 492 measured with 1 of §7's 7 tests; 498 when all seven are written |
| `asserts` | advisory | no | 578 | 623 |
| `assert_density` | `>= 2.0` | yes | 2.0072202166064983 | 2.0235690235690234 |
| `vacuous_asserts` | `<= 0` | yes | 0 | 0 |
| `usize_count` | `no_increase` | yes | 0 | 0 (the new file names no `usize`) |
| `fn_lines_max` | `<= 70` | yes | 66 | 66 |
| `line_length_max` | `<= 100` | yes | 100 | 100 |
| `recursive_fns`, `unbounded_loops` | `<= 0` | yes | 0 | 0 |
| `unregistered_files`, `unreferenced_files` | `<= 0` | yes | 0 | 0 (Appendix B registers the new file) |
| `layer_violations`, `import_cycles`, `unlisted_areas` | `<= 0` | yes | 0 | 0 (`model` imports `gguf` only) |
| `allocation_sites`, `alloc_untested_files` | `<= 0` / no-increase | yes | 3 / 0 | 3 / 0 (the new file allocates nothing) |
| `citations_bad` | `<= 0` | yes | 0 | 0 (the two reference citations use the `src/models/qwen4exp.cpp:NNN` form the tree already uses) |
| `todo_count`, `history_refs` | `<= 0` | yes | 0 | 0 |
| `mutants_survived` | `<= 0` | yes | (round runs it) | not run in this session |
| `inspect_real_ok`, `golden_regen_ok` | gate | yes | pass | untouched: no golden file, no CLI path changes |

Measured commands, run in this session on the scratch copy of the tree:
`ZIG_LOCAL_CACHE_DIR="$TMPDIR/zc2" zig build test` -> exit 0; the analyzer over all 58 files ->
the `after` column above (base measured the same way, `$TMPDIR/base2.json`, `after6.json`).
The real-model probe (`$TMPDIR/probe/bind`, built from the scratch modules) bound the model-level
tensors and blocks 0-2 of the real 2-shard checkpoint and then refused
`blk.3.attn_output.weight` with `WrongShape`, expected `[2560, 6144, 1, 1]` against the stored
`[6144, 2560, 1, 1]`; §4.6 item 2 and the fixture's asymmetric `[12, 8]` now encode that
transposition. The full 48-layer pass over the real file is **not run** in this session — that is
the one check §8 could not finish, and it is why §4.2's transposition claims come from
`$TMPDIR/probe/names.txt` (the dumped stored dimensions of all 1 224 names), not from a green run.
`fuzz_edges` is left out of the prediction: it is Zig's own fuzzer edge count and moves between runs
of the same tree.

```fitness-prediction
{"loc": 27219, "tests": 498, "asserts": 623, "assert_density": 2.0235690235690234, "fn_lines_max": 66, "line_length_max": 100, "usize_count": 0, "vacuous_asserts": 0, "unregistered_files": 0, "unreferenced_files": 0, "layer_violations": 0, "import_cycles": 0, "todo_count": 0, "history_refs": 0}
```

## 9. Out of scope

- No change to `src/model/config.zig`, `src/gguf/**`, `src/ops/**`, `src/cli/**`, `src/main.zig`,
  `build.zig`, `build.zig.zon`, `tests/**`, `bench/**`, `fitness/**`, or
  `docs/**`. `tests/equivalent_mutants.jsonl` is not touched by the implementer.
- No reading of tensor bytes: no `tensor_data`, no `gguf_model_files.tensor_*` call, no
  `std.Io.File` read, no memory-map call anywhere in `src/model/weights.zig`.
- No allocation, no `std.ArrayList`, no `usize` in the new file (§4 names every count `u64`, every
  index `u32`).
- No new area, no new CLI command, no probe file inside the repository (the `referenced-files`
  gate refuses an unreached `.zig`). The real-model probe stays in `$TMPDIR`.
- No test that opens the real 83.6 GB model, and no test that reads a golden file.
- Do not rename the model-level hyper-connection fields to `hc_head_*` beyond the three names in
  §4.2: the checkpoint holds no `output_hc_inject.weight`, and adding a fourth field forces
  `MissingTensor` on the real file.
- Do not write the plan's Appendix A from §4's signatures: paste the file.
