# T-097 round 2 — implementer

## Summary

Round 1's file stood; every change this round answers a numbered item in `round-1/feedback.md`.

1. **PLE head table cannot be driven by the config.** `derived()` now refuses
   `config.ple.head_count > config.ple.head_offsets.len` with `ShapeOutOfRange` before `ple_rows_min`
   indexes anything, and `ple_rows_min` is fallible (`Error!u64`): each head's
   `head_offsets[h] + head_vocab_sizes[h]` is summed in `u128` and refused by the same
   `gguf_tensor_info.element_count_max` range guard `product` uses, before any `u64` addition. Two
   new tests drive both inputs, plus the at-bound pair.
2. **Assertions that restate the code above them.** Deleted
   `assert(self.tensors_bound >= 1);`, `assert(out.attn_q_columns == out.attn_out_rows * 2);`,
   `assert(out.conv_columns > out.value_dim);` and `assert(index < fix_rows.len);`. The two
   equivalent-mutant claims that rested on now-unreachable guards were dropped from
   `tests/equivalent_mutants.jsonl`, and the `while (head <= …)` mutant they covered is now killed by
   the 64-head test instead of claimed (plant (c) below).
3. **Field mapping is asserted nowhere.** Both whole-block tests now pair every `Tensor` field with
   the name that field must hold, by walking `@typeInfo(Struct).@"struct".field_names` against the
   fixture table for that struct (`Hc_mix` twice, `Attention`/`Delta_net`, `Ffn`, `Ple_mix`), and a
   `comptime` block asserts each fixture table's length equals `tensor_field_count` of the struct it
   names. The fixture also stops making `attn_k`/`attn_v` twins: `attention_value_length = 6` while
   `attention_key_length = 4`, with `assert(config.attention_value_length !=
   config.attention_key_length);` in the fixture builder.
4. **A shape bound nothing reaches.** `out.conv_columns` is now
   `try dimension_range(try product(2, key_dim) + out.value_dim)`: the *sum* is range-checked, not
   only the two products. The `u32` config fields cannot spell `element_count_max` (that was round 1's
   accepted plan-impossible item), so the bound is pinned with factors that fit it: 4 194 304 states ×
   4 194 303 groups + 4 194 304 × 2 prices `conv_columns == element_count_max` exactly, and one state
   more prices 8 388 608 elements past it and is refused.
5. **Claimed equivalents.** `tests/equivalent_mutants.jsonl` is 19 lines (two round-1 claims removed,
   nothing added); the four claims the pass reports are all still claims about code this round did
   not touch.

`zig build test` 337/337 in this file's binary, `### Fitness: all gates pass`, and
`No mutant survived.` — the commands and their output are under `## Fitness`.

## Files changed

```
$ git status --short
 M src/model/weights.zig
 M tests/equivalent_mutants.jsonl

$ git diff --numstat                       # round 2, against the round-1 commit
175	31	src/model/weights.zig
0	2	tests/equivalent_mutants.jsonl

$ git diff --numstat 28a7009693597ea11c482da509c9ac5a8a52f196 -- src tests   # the whole task
1	0	src/model.zig
1477	0	src/model/weights.zig
4	0	tests/equivalent_mutants.jsonl
```

`src/model.zig` (the `_ = @import("model/weights.zig");` anchor) is unchanged this round. No file
outside `src/` and `tests/` was written.

Production lines, in `src/model/weights.zig`:

```zig
if (config.ple.head_count > config.ple.head_offsets.len) return error.ShapeOutOfRange;
…
out.conv_columns = try dimension_range(try product(2, key_dim) + out.value_dim);
…
fn ple_rows_min(config: *const Config) Error!u64 {
    …
    const sum: u128 = @as(u128, config.ple.head_offsets[head]) +
        @as(u128, config.ple.head_vocab_sizes[head]);
    if (sum > gguf_tensor_info.element_count_max) return error.ShapeOutOfRange;
```

New tests: `a PLE head table that cannot be priced is refused` (64 heads priced at 637 rows, 65 heads
refused, `maxInt(u64) + 1` refused, `element_count_max - 1 + 1` priced at `element_count_max`).
Extended: `a config that prices a dimension no tensor can hold is refused` (at-bound and past-bound
`conv_columns`), `a config with no PLE heads binds no per-layer table` (block 1 walked field by
field), `the PLE mix of the injected block binds whole` (block 0 walked field by field).

## Deviations from the plan

None of substance. Two acceptance items in the plan stay impossible and were audited as such in
round 1's feedback; round 2 worked around one of them:

1. **Plan: `ssm_state_size = gguf_tensor_info.element_count_max`.** `Config.ssm_state_size` is `u32`,
   so that literal cannot be assigned — the evaluator recorded this as plan-impossible. Feedback item
   4 asked instead for an input that *reaches* the bound, so the test spells the bound as a product of
   `u32` factors and asserts `conv_columns == gguf_tensor_info.element_count_max`. The whole product
   `2 × key_dim` (`2 × 2^44 − 2`) and every stored count stay inside the range in that config, so the
   refusal one state further out can only come from the sum's guard; the plant below proves it.
2. **Plan: a `MissingTensor` case naming `output.weight`.** Absent `output.weight` *is* the tied path
   (round 1's feedback agreed it is not a refusal); unchanged this round.

## Feedback addressed

Each item below names the change and the plant that shows a test catches it. Plants were made in the
worktree file, run through `zig build test`, and restored from a `$TMPDIR` copy of the file (not
`git checkout`); `diff -q` against that copy printed `restored` after each.

**1 — "the PLE head table is the one part of `Derived` no config in the tests can drive" (feedback
1).** Guard in `derived()` + fallible `ple_rows_min` + the new test. Before the guard existed, the
past-the-arrays input crashed inside the walk; after it, the same input answers `ShapeOutOfRange`:

```
thread 2514532 panic: index out of bounds: index 64, len 64
src/model/weights.zig:682:60: in ple_rows_min (main.zig)
        const sum: u128 = @as(u128, config.ple.head_offsets[head]) +
```

That panic is what plant (c) below measures. The overflow input (`head_offsets[0] = maxInt(u64)`,
`head_vocab_sizes[0] = 1`) and the at-bound pair (`element_count_max - 1`, `1`, priced at
`element_count_max`) are both in the same test.

**2 — "four assertions restate what the code a few lines above guarantees" (feedback 2).** All four
deleted (listed in the Summary). `assert(out.ple_rows_min >= 1 or config.ple.head_count == 0);` and
the count postconditions stayed, and the claim that used to cover the `while` bound was replaced by a
test: with the head count now guarded, `while (head <= config.ple.head_count)` crashes on the 64-head
fixture, so the mutant is killed rather than claimed.

```
--- plant (c): while (head < …) → while (head <= …) ---
Build Summary: 27/29 steps succeeded (1 failed); 336/337 tests passed (1 crashed)
error: 'model.weights.test.a PLE head table that cannot be priced is refused'
       thread 2514532 panic: index out of bounds: index 64, len 64
```

**3 — "no test compares `Attention.q` with the tensor named `attn_q.weight`" (feedback 3).** Both
whole-block tests walk the struct fields against the fixture rows, so a field holding another field's
tensor fails on the name. Feedback's two plants, re-run here:

```
--- plant (a): the two name literals in bind_attention swapped, prices unchanged ---
Build Summary: 27/29 steps succeeded (1 failed); 335/337 tests passed (2 failed)
error: 'model.weights.test.a config with no PLE heads binds no per-layer table'
error: 'model.weights.test.a name the file does not hold is refused, and the trace names it'

--- plant (b): bind_layer's "attn"/"ffn" mix tags swapped ---
Build Summary: 27/29 steps succeeded (1 failed); 335/337 tests passed (2 failed)
error: 'model.weights.test.a config with no PLE heads binds no per-layer table' failed:
       ====== expected this output: =========
       blk.1.hc_attn_norm.weight␃
       ======== instead found this: =========
       blk.1.hc_ffn_norm.weight␃
```

Plant (a) is caught twice over now: the fixture prices `attn_v` at 6 columns and `attn_k` at 4, so the
swap also breaks the shape the binder asks for. A twin the fixture cannot separate by shape is caught
by the walk alone — the two stacked-expert projections have identical dimensions:

```
--- plant (e): ffn_gate_exps.weight / ffn_up_exps.weight swapped, prices unchanged ---
Build Summary: 27/29 steps succeeded (1 failed); 335/337 tests passed (2 failed)
error: 'model.weights.test.a config with no PLE heads binds no per-layer table' failed:
       ====== expected this output: =========
       blk.1.ffn_gate_exps.weight␃
       ======== instead found this: =========
       blk.1.ffn_up_exps.weight␃
```

**4 — "the range guard in `derived()` … nothing in the suite reaches it" (feedback 4).** The sum is
now guarded, and the test sits on both sides of it. Deleting only the guard on that line — the finding
itself — fails a test:

```
--- plant (f): out.conv_columns = try dimension_range(…) → try product(2, key_dim) + out.value_dim ---
Build Summary: 27/29 steps succeeded (1 failed); 336/337 tests passed (1 failed)
error: 'model.weights.test.a config that prices a dimension no tensor can hold is refused'

--- plant (d): dimension_range's `value > element_count_max` → `value >= …` ---
Build Summary: 27/29 steps succeeded (1 failed); 336/337 tests passed (1 failed)
error: 'model.weights.test.a config that prices a dimension no tensor can hold is refused'
```

**5 — "two claims … are no longer claims the tool can plant" (feedback 5).** The lines for the
`dimension_range` one-sided guard and the `while (head < …)` bound were removed from
`tests/equivalent_mutants.jsonl` (`0 2` in the numstat above); nothing was appended. The pass still
reports four claims, all about code round 2 left alone:

```
Claimed equivalent (the evaluator judges each reason):
  src/model/weights.zig:686  boundary   if (last > least) least = last;   →  if (last >= least) …
  src/model/weights.zig:35   limit      const name_bytes_max: u64 = 64;   →  65
  src/model/weights.zig:820  limit      const fix_eval_branch_quota = 100_000;  →  100001
  src/model/weights.zig:892  limit      const fix_data_bytes: u64 = 16_384;  →  16385
```

## Fitness

```
$ zig fmt src build.zig && echo "fmt ok"
fmt ok
$ timeout 600 zig build test; echo "test exit=$?"
test exit=0
$ timeout 900 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 66 | <= 70 | 66 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.006644518272425 | >= 2 | 2.0072202166064983 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 501 | no_decrease - | 491 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
```

(The table above is the run's first 16 rows; the run exited 0 and printed
`### Fitness: all gates pass`, which covers the remaining gates including
`real-model-inspect`, `fuzz` and `golden-regen`.)

```
$ timeout 840 env MUTATION_BUDGET_S=600 /home/erik/factory/fitness/mutate.sh . \
      "$TMPDIR/mutation2" 28a7009693597ea11c482da509c9ac5a8a52f196
### Mutation: 62 of 66 mutants killed (lines changed since `28a700969359`)

11 did not compile and count for nothing; 88 s.

No mutant survived.
```

66 planted against 63 in round 1 (the new guard and range-check lines), 62 killed, 4 claimed
equivalent, 0 surviving. `mutation.json`:
`"mutants_planted": 66, "mutants_killed": 62, "mutants_survived": 0, "mutants_equivalent": 4,
"mutants_invalid": 11, "seconds": 67`.

## Concerns

- `line_length_max` is exactly 100 and `assert_density` 2.0066, both at their gate thresholds. Any
  further line in this file that is longer than 100 columns, or any assert-free code added to it,
  fails a gate. `awk 'length > 100' src/model/weights.zig` prints nothing now.
- The head-count guard compares against `config.ple.head_offsets.len` only. `model/config.zig:208-209`
  declares both per-head arrays at the same `ple_head_count_max` length, so the two lengths cannot
  differ; a future split of those declarations would need a second guard.
- The fixture keeps `attn_k` and `attn_v` apart by shape only through `attention_value_length = 6`.
  If a later task re-unifies the two prices, the shape check goes blind to that pair again; the
  field-name walk still catches it, which is why plant (a) is reported under both.
- `ple_rows_min`'s refusal is on the *pair* sum. Nothing prices the sum over all 64 heads against
  `element_count_max`; the reference `src/models/qwen4exp.cpp:116-119` does not either, and the
  per-head guard is what bounds a table's last row.
- The 11 mutants that did not compile are counted for nothing by the tool, so the pass says 62 of 66;
  none of them is a behavioural survivor.
