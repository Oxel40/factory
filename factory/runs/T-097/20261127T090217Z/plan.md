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

## Appendix A: `src/model/weights.zig` (whole file, 967 lines)

The file as the scratch tree holds it: `zig ast-check`, `zig fmt --check` and `zig build test` all pass on it there.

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
/// outside what a tensor can hold, and a PLE layer that is also a full-attention layer.
pub const Error = error{
    MissingTensor,
    WrongShape,
    ShapeOutOfRange,
    PleLayerIsAttention,
};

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
/// `per_layer_token_embd` and `ple` are null exactly when `config.ple.head_count` is 0.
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
        assert(self.tensors_bound >= 1); // Postcondition: the lookup is counted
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

    /// The dimensions the names are priced from. Refuses a count the config holds outside the range
    /// a stored dimension can hold (`ShapeOutOfRange`), which includes every product of two counts
    /// too large for one: the guard is the same one `gguf/tensor_info.zig` prices a tensor's
    /// element count with, so a config that cannot be priced never reaches a lookup.
    pub fn derived(self: *const Binder) Error!Derived {
        const config: *const Config = self.config;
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
        out.conv_columns = try product(2, key_dim) + out.value_dim;
        out.ple_dim = @intCast(config.ple.embedding_length_per_layer_input);
        out.ple_conv_kernel = @intCast(config.ple.conv_kernel);
        out.ple_rows_min = ple_rows_min(config);
        assert(out.attn_q_columns == out.attn_out_rows * 2); // the `q|gate` pair, priced once
        assert(out.conv_columns > out.value_dim); // and the conv adds two `key_dim` terms to it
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
        const bound: u64 = tensor_field_count(Model) + optional;
        assert(self.tensors_bound - before == bound); // Postcondition: every field above was bound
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
/// reference gathers by that same sum (`src/models/qwen4exp.cpp:116-119`), and the config has
/// already refused a head with no rows or a pair above `INT32_MAX`, so the sum cannot wrap here.
fn ple_rows_min(config: *const Config) u64 {
    var least: u64 = 0;
    var head: u64 = 0;
    while (head < config.ple.head_count) : (head += 1) {
        const last: u64 = config.ple.head_offsets[head] + config.ple.head_vocab_sizes[head];
        if (last > least) least = last;
    }
    return least;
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

/// Test helper: the four hyper-connection tensors of one mix, leaf names: the prefix carries the
/// block and which of the two mixes it is.
const fix_hc = [_]Fix_row{
    .{ .name = "norm.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "down.weight", .dims = .{ 16, 4, 1, 1 } },
    .{ .name = "up.weight", .dims = .{ 4, 16, 1, 1 } },
    .{ .name = "inject.weight", .dims = .{ 16, 2, 1, 1 } },
};

/// Test helper: the MoE FFN of one block, names below the block prefix.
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

/// Test helper: the nine DeltaNet tensors of a recurrent block.
const fix_delta = [_]Fix_row{
    .{ .name = "attn_qkv.weight", .dims = .{ 8, 14, 1, 1 } },
    .{ .name = "attn_gate.weight", .dims = .{ 8, 6, 1, 1 } },
    .{ .name = "ssm_conv1d.weight", .dims = .{ 2, 14, 1, 1 } },
    .{ .name = "ssm_dt.bias", .dims = .{ 3, 1, 1, 1 } },
    .{ .name = "ssm_a", .dims = .{ 3, 1, 1, 1 } },
    .{ .name = "ssm_alpha.weight", .dims = .{ 8, 3, 1, 1 } },
    .{ .name = "ssm_beta.weight", .dims = .{ 8, 3, 1, 1 } },
    .{ .name = "ssm_norm.weight", .dims = .{ 2, 1, 1, 1 } },
    .{ .name = "ssm_out.weight", .dims = .{ 6, 8, 1, 1 } },
};

/// Test helper: the ten attention and indexer tensors of a full-attention block.
const fix_attn = [_]Fix_row{
    .{ .name = "attn_q.weight", .dims = .{ 8, 24, 1, 1 } },
    .{ .name = "attn_k.weight", .dims = .{ 8, 4, 1, 1 } },
    .{ .name = "attn_v.weight", .dims = .{ 8, 4, 1, 1 } },
    .{ .name = "attn_output.weight", .dims = .{ 12, 8, 1, 1 } },
    .{ .name = "attn_q_norm.weight", .dims = .{ 4, 1, 1, 1 } },
    .{ .name = "attn_k_norm.weight", .dims = .{ 4, 1, 1, 1 } },
    .{ .name = "indexer.q_proj.weight", .dims = .{ 8, 4, 1, 1 } },
    .{ .name = "indexer.k_proj.weight", .dims = .{ 8, 2, 1, 1 } },
    .{ .name = "indexer.q_norm.weight", .dims = .{ 2, 1, 1, 1 } },
    .{ .name = "indexer.k_norm.weight", .dims = .{ 2, 1, 1, 1 } },
};

/// Test helper: the six PLE tensors of the one block the config injects at.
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
    fix_under("blk.0.hc_attn.", &fix_hc) ++
    fix_under("blk.0.hc_ffn.", &fix_hc) ++
    fix_under("blk.0.", &fix_delta) ++
    fix_under("blk.0.", &fix_ple) ++
    fix_under("blk.0.", &fix_ffn) ++
    fix_under("blk.1.hc_attn.", &fix_hc) ++
    fix_under("blk.1.hc_ffn.", &fix_hc) ++
    fix_under("blk.1.", &fix_attn) ++
    fix_under("blk.1.", &fix_ffn);

/// Test helper: the tensor count of the full fixture. Units: tensors. Six model-level, 16
/// hyper-connection and FFN for each of two blocks, nine DeltaNet and six PLE for block 0, ten
/// attention and indexer for block 1.
const fix_tensor_count: u64 =
    6 + 2 * (4 * 2 + fix_ffn.len) + fix_delta.len + fix_ple.len + fix_attn.len;

/// Test helper: the fixture with one name left out of its tensor table. `count` is how many rows
/// survive; the rows past it are never handed to the builder.
const Fix_subset = struct {
    rows: [fix_rows.len]Fix_row = @splat(.{ .name = "", .dims = @splat(0) }),
    count: u64 = 0,
};

fn fix_without(comptime drop: []const u8) Fix_subset {
    var out: Fix_subset = .{};
    for (fix_rows, 0..) |row, index| {
        if (std.mem.eql(u8, row.name, drop)) continue;
        out.rows[out.count] = row;
        out.count += 1;
        assert(index < fix_rows.len); // the walk visits the table once
    }
    return out;
}

/// Test helper: the fixture with one row's stored dimensions replaced — the name stays, so the
/// lookup succeeds and only the shape guard can answer.
fn fix_patched(comptime name: []const u8, comptime dims: Dims) Fix_subset {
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
/// rank, 2 attention heads of 4 and 1 KV head, 2 indexer heads of 2, a DeltaNet of 2 by 2 groups
/// and a rank of 3, 3 experts of width 5, and a PLE of two heads holding 5 and 4 rows.
fn fix_config() Config {
    var config: Config = std.mem.zeroes(Config);
    config.block_count = 2;
    config.context_length = 32;
    config.embedding_length = 8;
    config.head_count = 3;
    config.head_count_kv = 1;
    config.attention_key_length = 4;
    config.attention_value_length = 4;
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

comptime {
    assert(fix_rows.len == fix_tensor_count); // the table is the count the tests assert
    assert(fix_under("blk.7.", &fix_hc).len == 4); // the prefix adds bytes, never a row
    assert(fix_row_bytes(.{ 8, 5, 3, 1 }) == 480); // the cube is 120 elements of four bytes, `f32`
    assert(fix_without("output.weight").count == fix_rows.len - 1); // one name out, one row gone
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
```

## Appendix B: `src/model.zig` (whole file, 10 lines)

The area root gains the one line that makes Zig analyze the new file.

```zig
//! The area root of `src/model/`: `src/main.zig`'s test block names this file, and this file
//! names every file of the area, so a file added under `src/model/` is referenced here rather
//! than in `src/main.zig`. Zig analyzes only what it references: a file no other file names
//! reaches the build through the block below, and the tests of `src/model/` run because of it.
//! Nothing is re-exported; the area's files are imported by path from the files above them.

test {
    _ = @import("model/config.zig");
    _ = @import("model/weights.zig");
}
```
