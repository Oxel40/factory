PLAN
## T-128: `error.ShapeOutOfRange` names the quantity that is out of range

## 1. Goal

Make `error.ShapeOutOfRange` say which priced quantity left the range a GGUF stored dimension can
hold: `Binder.trace` gains a field naming that dimension or product, written before every refusal,
and tests pin one quantity per pricing group plus the order of the five price calls.

## 2. Assumptions

- The trace field is a `[]const u8` naming the quantity as the program text spells it, not an enum:
  the bytes are string literals in the program, so they outlive the trace and need no buffer, unlike
  `Trace.name`, which copies a name that views a parsed shard.
- A quantity name is the config count for a single count (`"attention_key_length"`) and the `Derived`
  field for a product or a sum (`"attn_q_columns"`, `"conv_columns"`).
- The name is written only on the `ShapeOutOfRange` path; every other refusal leaves it `""`, which is
  what the existing tests already assume when they ask for an empty `trace.name_of()`.
- The trace keeps the established stale-trace semantics: a successful price does not clear what an
  earlier refusal wrote, exactly as `Trace.name` behaves today (the tied-output test reads a name a
  swallowed `MissingTensor` left behind).
- The PLE pricing group can never price a quantity out of range, so its acceptance case is the
  negative one. Every config count is a `u32` (max 4_294_967_295) and
  `gguf_tensor_info.element_count_max` is 1 << 45 (35_184_372_088_832), so a single count is refused
  only when it is 0 -- and `model/config.zig`'s `validate`, which `derived` runs first, already
  refuses a zero `ple.conv_kernel` and a zero `ple.embedding_length_per_layer_input` (`PleConvKernelZero`,
  `PleEmbeddingLengthZero`) whenever `ple.head_count != 0`, the only case in which the group prices
  anything. `price_ple` takes no product. Measured: not run yet; the scratch run of the new tests
  settles it and the numbers land here and in §8.
- `derived`, the five `price_*` functions, `dimension_range` and `product` take `*Binder` (not
  `*const Binder`) because the refusal writes the trace. No caller outside `src/model/weights.zig`
  holds a `*const Binder`: `grep -rn "Binder" src tests` over the base tree matches only
  `src/model/weights.zig` and `src/model/weights_test.zig`.

## 3. Files

| file | purpose |
|---|---|
| `src/model/weights.zig` | `Trace.out_of_range`; `dimension_range` and `product` become `Binder` methods that name what they price and write the trace before refusing; the 27 call sites in the five `price_*` functions pass the quantity name |
| `src/model/weights_test.zig` | one test per pricing group naming its quantity, the four adjacent-pair order tests, and the PLE-group negative test |

Nothing else changes: no new file, no `build.zig` change, no golden touched.
Appendix rows and their comment-line counts: not run yet.

## 4. Design

`Trace` gains one field, after `found`:

    out_of_range: []const u8 = "",

The two leaf guards move inside `Binder` and take the quantity name as a `comptime` parameter, so
the name is program text and no buffer is needed:

    fn dimension_range(self: *Binder, comptime quantity: []const u8, value: u64) Error!u64
    fn product(self: *Binder, comptime quantity: []const u8, a: u64, b: u64) Error!u64

Each writes `self.trace.out_of_range = quantity;` on the line before `return error.ShapeOutOfRange;`
-- that is the whole of acceptance item 1, and the only two `return error.ShapeOutOfRange` lines in
the file. `derived` and the five `price_*` functions change `self: *const Binder` to `self: *Binder`;
`pub fn derived(self: *Binder) Error!Derived`.

Quantity names, in call order. Group 1 `price_stream`: `embedding_length`, `hyper_connection_count`,
`hyper_connection_low_rank`, `hc_dim`. Group 2 `price_attention`: `attention_key_length`,
`attention_value_length`, `head_count`, `head_count_kv`, `attn_out_rows`, `attn_q_columns`,
`attn_kv_columns`, `attn_v_columns`, `indexer_key_length`, `indexer_head_count`, `index_q_columns`.
Group 3 `price_delta_net`: `ssm_state_size`, `ssm_time_step_rank`, `ssm_conv_kernel`,
`ssm_group_count`, `key_dim`, `value_dim`, and `conv_columns` twice (its inner `product(2, key_dim)`
and the sum that is range-checked). Group 4 `price_experts`: `expert_count`,
`expert_feed_forward_length`, `expert_shared_feed_forward_length`. Group 5 `price_ple`:
`embedding_length_per_layer_input`, `ple_conv_kernel`.

Assertions to add (the two leaves are new functions, so they carry their own):
- `comptime assert(quantity.len > 0);` in each leaf: an empty name would make the trace report
  nothing, and the new tests compare the name with a literal.
- In the file's closing `comptime` block, `assert(gguf_tensor_info.element_count_max >
  std.math.maxInt(u32));` -- the invariant behind §2's PLE claim: a single config count is refused
  only by zero, so only a product can leave the top of the range.
- The tests assert the negative space: a `WrongShape` refusal leaves `out_of_range` empty, and a
  priced `Derived` holds a name that was never written.

## 5. Template

`src/model/weights.zig:Binder.refuse` is the existing "record, then return the reason" shape, and
`Trace.name_of` the accessor shape. No new accessor is needed: the field is a slice already. The
test shape is the existing `test "a config that prices a dimension no tensor can hold is refused"`:
`fix_config()`, one field changed, `Binder.init(&no_shards, &config)`,
`try std.testing.expectError(error.ShapeOutOfRange, binder.derived())`.

## 6. Steps

1. Scratch copy of the repo; `zig build test` green at the base (measured: 29/29 steps,
   694/694 tests passed).
2. Add `out_of_range` to `Trace`, with its doc comment.
3. Move `dimension_range` and `product` into `Binder`; add `comptime quantity`; write the trace
   before the return; add the two `comptime assert`s.
4. Change `derived` and the five `price_*` to `self: *Binder`; add the name argument to all 27 call
   sites.
5. `zig build test`: the existing tests still pass unchanged (no existing test names a quantity).
6. Add the tests of §7 to `src/model/weights_test.zig`.
7. `zig fmt --check`, `zig build test`, `fitness/run.sh`; paste the table into §8.
8. `awk` each appendix out of the plan, `zig ast-check` and `zig fmt --check` it, and compare its
   line count with the heading and with §3.

## 7. Tests

All in `src/model/weights_test.zig`. Each reads `binder.trace.out_of_range` after `derived()`
refuses, and each compares with a string literal written in the test.

1. `stream group names its own quantity`: `embedding_length = 0` -> `ShapeOutOfRange`,
   `out_of_range == "embedding_length"`.
2. `attention group names its own quantity`: `attention_key_length = 0`, everything before it priced
   -> `out_of_range == "attention_key_length"`.
3. `delta net group names its own quantity`: a `ssm_state_size` / `ssm_time_step_rank` pair whose
   `value_dim` product leaves the range -> `out_of_range == "value_dim"`.
4. `experts group names its own quantity`: `expert_count = 0` ->
   `out_of_range == "expert_count"`.
5. `ple group prices its widest counts and names nothing`: `ple.embedding_length_per_layer_input =
   std.math.maxInt(u32)`, `ple.conv_kernel = 4_294_967_295`, `derived()` succeeds, and
   `out_of_range == ""` -- §2's claim, as a test.
6. `two bad counts in the stream and attention groups name the stream's` (pair 1-2).
7. `two bad counts in the attention and delta net groups name the attention's` (pair 2-3).
8. `two bad counts in the delta net and experts groups name the delta net's` (pair 3-4).
9. `two bad counts in the experts and ple groups name the experts'` (pair 4-5; the PLE side is the
   widest counts it can hold, since §2 shows no PLE count can leave the range).
10. `a refusal of another kind names no quantity`: the existing `WrongShape`, `MissingTensor` and
    `PleLayerIsAttention` cases each get `out_of_range == ""`, one per entry point
    (`bind_model` and `bind_layer`).
11. Each group's bad count is also reached through `bind_layer` (the entry point that calls
    `derived` once per block), so the name survives a bind and not only a direct `derived()` call.

Exact fixture values and their arithmetic: not run yet; they come out of the scratch run and are
pasted with the test code.

## 8. Fitness risks

| function | op | gate | base (scratch run of this tree) | after |
|---|---|---|---|---|
| tests | no_decrease | yes | 549 | rises with §7's tests |
| assertion-density | >= 2 | yes | 2.03680981595092 (691 asserts / 326 functions) | not run |
| comment-ratio | <= 0.32 | yes | 0.311 | not run |
| function-length | <= 70 | yes | 65 | unchanged; `price_*` grow by the name arguments only |
| line-length | <= 100 | yes | 100 | unchanged; keep every changed call under 100 columns |
| no-vacuous-asserts | <= 0 | yes | 0 | the new asserts compare a `comptime` parameter and two named constants |
| no-surviving-mutants | <= 0 | yes | not run | the 27 changed `price_*` lines plant mutants; §7's per-quantity tests are what kill a mutant on one |
| explicit-int-sizes | no_increase | yes | 0 | stays 0 |
| line-citations-never-grow | no_increase | yes | 100 | stays 100 -- no new `path:N` citation |
| symbols-never-grow | no_increase | yes | 1 | stays 1 |

```fitness-prediction
{"fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.03, "tests": 559, "comment_ratio": 0.311, "loc": 27458, "usize_count": 0}
```

## 9. Out of scope

- No change to `src/model/config.zig`, `src/gguf/tensor_info.zig`, the CLI, or any golden file.
- No new error tag, no error *message*, no printing of the trace: the trace is read by tests, and
  how the CLI reports it is a later task.
- No clearing of the trace on success, no renumbering or renaming of `Derived` fields, no change to
  the order of the five `price_*` calls, no change to `ple_rows_min`.
- Do not touch `Trace.name`, `Trace.expected`, `Trace.found`, or `refuse`.
- No whole-tree mutation pass. The mutation pass named in the implementer's prompt, over
  `src/model/weights.zig` and `src/model/weights_test.zig` against the task base, is expected.
- Do not edit `tests/equivalent_mutants.jsonl` except by appending a claim for a survivor.
