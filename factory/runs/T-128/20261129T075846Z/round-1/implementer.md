# T-128 round 1 — implementer

## Summary

`ShapeOutOfRange` now says which quantity it priced. `Trace` gained one field, the two guards that
answer it record that field on the line before returning, and every `price_*` call site passes the
quantity it prices.

`src/model/weights.zig`, after `found`:

```zig
    /// The count or product a `ShapeOutOfRange` refusal priced: program text, so it outlives the
    /// trace. Empty until such a refusal names one.
    out_of_range: []const u8 = "",
```

`dimension_range` and `product` moved from free functions into `Binder` methods and take
`comptime quantity: []const u8`; each writes the trace before it refuses:

```zig
    fn dimension_range(self: *Binder, comptime quantity: []const u8, value: u64) Error!u64 {
        comptime assert(quantity.len > 0); // an empty name would report nothing
        if (value < 1 or value > gguf_tensor_info.element_count_max) {
            self.trace.out_of_range = quantity;
            return error.ShapeOutOfRange;
        }
```

```zig
    fn product(self: *Binder, comptime quantity: []const u8, a: u64, b: u64) Error!u64 {
        comptime assert(quantity.len > 0); // an empty name would report nothing
        const wide: u128 = @as(u128, a) * @as(u128, b);
        if (wide > gguf_tensor_info.element_count_max) {
            self.trace.out_of_range = quantity;
            return error.ShapeOutOfRange;
        }
```

Those are the only two lines that answer the error, before and after:

```
$ grep -n "return error.ShapeOutOfRange" src/model/weights.zig
287:            return error.ShapeOutOfRange;
299:            return error.ShapeOutOfRange;
```

`derived` and the five `price_*` functions take `self: *Binder` (`pub fn derived(self: *Binder)
Error!Derived`). Every call site passes a name, in §4's order: `embedding_length`,
`hyper_connection_count`, `hyper_connection_low_rank`, `hc_dim`; `attention_key_length`,
`attention_value_length`, `head_count`, `head_count_kv`, `attn_out_rows`, `attn_q_columns`,
`attn_kv_columns`, `attn_v_columns`, `indexer_key_length`, `indexer_head_count`,
`index_q_columns`; `ssm_state_size`, `ssm_time_step_rank`, `ssm_conv_kernel`, `ssm_group_count`,
`key_dim`, `value_dim`, `conv_columns` (twice, its inner product and the sum); `expert_count`,
`expert_feed_forward_length`, `expert_shared_feed_forward_length`;
`embedding_length_per_layer_input`, `ple_conv_kernel`.

The closing `comptime` block gained the invariant behind the PLE claim:

```zig
    // Past a config count's own width, so only a product of counts can leave the top of the
    // range: a single count is refused by being zero, and `validate` refuses that first.
    assert(gguf_tensor_info.element_count_max > std.math.maxInt(u32));
```

`src/model/weights_test.zig` gained 10 tests, named exactly as §7 items 1-11, plus one
`/// Test helper` that holds §5's shape (`expectError` cannot read the trace afterwards):

```zig
/// Test helper: `derived()` over `config` with no shards at all, the reason it answered, and the
/// quantity a `ShapeOutOfRange` refusal named. The name is program text, so it outlives `binder`.
fn fix_price(config: *const Config) struct { reason: ?Error, out_of_range: []const u8 } {
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors
    var binder: Binder = Binder.init(&no_shards, config);
    const answer: Error!Derived = binder.derived();
    return .{
        .reason = if (answer) |_| null else |err| err,
        .out_of_range = binder.trace.out_of_range,
    };
}
```

Each test compares with a literal written in the test, e.g.
`try std.testing.expectEqualStrings("embedding_length", priced.out_of_range);`. Groups 1-4 (the
four groups that have a bad count) also go through `fix_bind_layer`, §7 item 11. The PLE group's
case is the negative one §2 shows: its two counts are `u32` and `element_count_max` is `1 << 45`,
so the widest counts of all price and the field stays `""`. The other-kind test covers
`WrongShape` (`bind_model`), `MissingTensor` (`bind_layer`) and `PleLayerIsAttention` (`bind_layer`),
each asserting `out_of_range == ""`.

## Files changed

```
$ git diff --numstat cd1379c76e5d15cff2925c778a0b0c1a2df9cbcf -- src tests
92	47	src/model/weights.zig
137	0	src/model/weights_test.zig
```

Nothing else: `git status --short` prints ` M src/model/weights.zig` and
` M src/model/weights_test.zig`. `tests/equivalent_mutants.jsonl` is untouched — no claim.

## Deviations from the plan

1. The plan counts 27 call sites (§3 "the 27 call sites in the five `price_*` functions", §6 step 4
   "add the name argument to all 27 call sites"). The five functions hold 28:
   `grep -c "self.dimension_range(\|self.product(" src/model/weights.zig` → `28`. All 28 pass a
   name; no call site was left un-named.
2. §7 items 4, 8 and 9 give `expert_count = 0` as the experts group's bad count. As written the
   fixture answers `TooManyExperts`, because `validate` runs before any price and
   `expert_used_count > config.expert_count` refuses. Deleting the added
   `config.expert_used_count = 0;` from the group test (hand-plant, restored from a `$TMPDIR`
   copy) fails with:

   ```
   expected error.ShapeOutOfRange, found error.TooManyExperts
   Build Summary: 27/29 steps succeeded (1 failed); 394/395 tests passed (1 failed)
   ```

   so the three experts fixtures set `expert_used_count = 0` alongside `expert_count = 0`. That is
   the only way the case reaches a price at all; the bad quantity is still `expert_count`.
3. §4 dictates each name argument inline in one line per call. Two forms exceed the 100-column
   line-length gate, so they are wrapped over two lines (the name and the value on separate lines):
   `hyper_connection_low_rank`, `attention_value_length`, `indexer_key_length`,
   `indexer_head_count`, `ssm_time_step_rank`, `expert_feed_forward_length`,
   `expert_shared_feed_forward_length`, `embedding_length_per_layer_input`, `ple_conv_kernel`.
   The `@intCast` that wrapped each config count is gone: a `u32` config count widens to the
   `u64` parameter implicitly, so the value is identical.
4. `price_delta_net`'s sum is now two statements — `const columns: u64 = try self.product(
   "conv_columns", 2, key_dim) + out.value_dim;` then `out.conv_columns = try
   self.dimension_range("conv_columns", columns);` — because the base one-liner with two names
   added exceeds 100 columns. §4's "`conv_columns` twice (its inner `product(2, key_dim)` and the
   sum that is range-checked)" is kept: both prices name `conv_columns`.
5. §5's test shape ends in `try std.testing.expectError(error.ShapeOutOfRange,
   binder.derived())`, which cannot read `binder.trace` afterwards, and every §7 test needs the
   reason and the name. The shape is therefore one `/// Test helper` (above) and
   `expectEqual`/`expectEqualStrings` in each test. The helper is marked `/// Test helper`, so the
   mutation tool plants nothing in it.
6. The plan ships no appendix fence, so §6 step 8 (`awk` each appendix out of the plan,
   `zig ast-check` it) had nothing to apply, and §3's "Appendix rows and their comment-line
   counts: not run yet" and §7's "Exact fixture values and their arithmetic: not run yet" are
   gaps. The code and fixtures were written from §4's signatures, §4's name list and §7's list;
   the measured numbers are below.

## Feedback addressed

None — round 1.

## Fitness

`zig fmt --check src build.zig` → clean (exit 0).

```
$ zig build test --summary all      # fresh ZIG_LOCAL_CACHE_DIR
Build Summary: 29/29 steps succeeded; 704/704 tests passed
```

Base was 694/694 (§6 step 1); +10 tests.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/final"` — every gate passes:

```
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0304878048780486 | >= 2 | 2.03680981595092 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 559 | no_decrease - | 549 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 1 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.310 | <= 0.32 | 0.311 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| fuzz-coverage | fuzz_edges | 847 | track - | 842 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 1 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 10 | no | pass |
| mutants-planted | mutants_planted | - | track - | 25 | no | pass |
| size | loc | 27640 | track - | 27458 | no | pass |
```

The run's own note lists one cited name that exists nowhere, `src/cli/inspect.zig:142
dual_hidden_size`; it is pre-existing (`symbols_bad` 1, unchanged) and outside this task's two
files.

The three mutation rows print `-` because that run had no `FITNESS_MUTATION_BASE`. The mutation
pass over the diff ran separately, against the task base:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 830 /home/erik/factory/fitness/mutate.sh . \
      "$TMPDIR/mut2" cd1379c76e5d15cff2925c778a0b0c1a2df9cbcf
### Mutation: 27 of 27 mutants killed (lines changed since `cd1379c76e5d`)

4 did not compile and count for nothing; 22 s.

No mutant survived.
```

`mutation.json`: `generated 31, planted 27, killed 27, survived 0, invalid 4, seconds 22`.
Mutation score 27/27 = 1, the base's 1, so it does not fall. The two `Trace` writes
(`statement-delete` at `weights.zig:286` and `:298`) are the mutants §7's per-quantity tests
exist to kill; the guard mutants at `:285`, `:296`, `:297` and the `conv_columns` arithmetic at
`:394` were already killed by the at-bound tests in the base, and each deleted `price_*`
assignment fails a shape test. No equivalent-mutant claim was needed.

## Concerns

- §4 names the two PLE quantities asymmetrically: `embedding_length_per_layer_input` is the config
  count, `ple_conv_kernel` is the `Derived` field, while §2's rule says a single count takes the
  config count's name (which would be `conv_kernel`). I followed §4's list. Unifying it is a
  one-line change; no test asserts a PLE quantity's *name*, only that the group's widest counts
  price and name nothing.
- The two `conv_columns` prices in `price_delta_net` share one name, so a refusal at the inner
  product and a refusal at the sum report the same string. No input can tell them apart: the sum
  is the product plus `value_dim`, so whenever the product leaves the range the sum would too.
- `assert_density` reads 2.0305 against the base's 2.0368. Its gate is `>= 2`, not no-decrease,
  and it passes; the new tests add `expectEqualStrings` comparisons and 10 test functions.
- A `ShapeOutOfRange` refusal still reaches no user-facing output: `Trace.out_of_range` is read
  only by these tests today, so acceptance item 4 ("`app inspect` output unchanged") holds by
  construction — no CLI or report code was touched.
