# T-109 round 1 — implementer

## Summary

The plan's three appendices were already committed by the orchestrator (`0f39d4e`, on
`a62479bdb85a`), so this round verified them, ran every step §6 leaves to the implementer, and
repaired what the appendices got wrong. `pub fn validate(config: *const Config) Error!void`
(`src/model/config.zig:548`) is now the one place the three relations and every PLE range is
checked, `from_metadata` still calls it last, and `Binder.derived()`
(`src/model/weights.zig:325`) calls `model_config.validate(config)` before its first
`dimension_range`/`product`, with the binder's own head-count guard deleted and `weights.Error`
extended by `|| model_config.Error`. All 14 tests §7 enumerates are present (12 new in
`src/model/config_test.zig`, 2 in `src/model/weights.zig`), and no file outside `src/model/` and
`tests/equivalent_mutants.jsonl` changed.

T-097's two nits from T-090 are fixed, as the task asks: the bare casts
`out.ple_dim = @intCast(config.ple.embedding_length_per_layer_input);` and
`out.ple_conv_kernel = @intCast(config.ple.conv_kernel);` are gone, and both counts now go
through the binder's own dimension guard — the calls in the tree are
`out.ple_dim = try dimension_range(config.ple.embedding_length_per_layer_input);` and
`out.ple_conv_kernel = try dimension_range(config.ple.conv_kernel);`
(`src/model/weights.zig:386-387`), so T-090 can drop the nits. There is no `@intCast` left on a
config count anywhere in `derived()`: `dimension_range` takes `u64`, so the `u32` config counts
widen at the call site, and `validate` has bounded them before it.

My own diff (on top of the committed appendices): the guard described under Deviation 1, one
existing fixture strengthened to match what `read_ple` returns, six comment corrections, and one
claimed-equivalent mutant appended to `tests/equivalent_mutants.jsonl`.

## Files changed

`git diff --numstat a62479bdb85a8c18377f5795453d823fbb480e0f -- src tests`:

```
41	11	src/model/config.zig
291	0	src/model/config_test.zig
100	34	src/model/weights.zig
1	0	tests/equivalent_mutants.jsonl
```

`wc -l` at report time (task base in brackets): `src/model/config.zig` 612 [582],
`src/model/config_test.zig` 1520 [1229], `src/model/weights.zig` 1543 [1477].

What I changed line by line is `git diff 0f39d4e -- src tests` (the appendices are the part before
it): `src/model/config.zig` 4 comment blocks re-flowed or corrected plus the reverted-to-plan
trailing comment at `:564`; `src/model/config_test.zig` the `hand_config` doc and one fixture
comment; `src/model/weights.zig` the `Derived.ple_dim` doc, the `derived` doc, the PLE pricing
block, one test fixture and one test comment.

## Deviations from the plan

1. **The plan prices the two PLE dimensions unconditionally; that is a regression for a model with
   no PLE block, so `derived()` now guards them with `if (config.ple.head_count != 0)`.** Plan
   §4.2 (`plan.md:114-115`) dictates
   `out.ple_dim = try dimension_range(@intCast(config.ple.embedding_length_per_layer_input));` and
   `out.ple_conv_kernel = try dimension_range(@intCast(config.ple.conv_kernel));` with no guard.
   `read_ple` (`src/model/config.zig:345-346`) returns `std.mem.zeroes(Ple)` for a file with no
   `qwen4exp.ple.layers` key, and `validate` returns at `if (ple.head_count == 0) return;` without
   bounding `conv_kernel` or `embedding_length_per_layer_input` — so for exactly that config both
   counts are 0 and `dimension_range`'s `value < 1` refuses the whole binder with
   `ShapeOutOfRange`, where the task base binds the model whole. Evidence, from the tree with the
   appendices as committed and the existing no-PLE test's fixture set to what `read_ple` returns
   (Deviation 2), before I added the guard:

   ```
   error: 'model.weights.test.a config with no PLE heads binds no per-layer table' failed:
          /home/erik/.local/state/factory/worktrees/T-109/src/model/weights.zig:671:66: 0x13f1463 in dimension_range (main.zig)
              if (value < 1 or value > gguf_tensor_info.element_count_max) return error.ShapeOutOfRange;
                                                                           ^
          /home/erik/.local/state/factory/worktrees/T-109/src/model/weights.zig:381:23: 0x13e9e1e in derived (main.zig)
                  out.ple_dim = try dimension_range(@intCast(config.ple.embedding_length_per_layer_input));
                                ^
          /home/erik/.local/state/factory/worktrees/T-109/src/model/weights.zig:392:28: 0x13f976f in bind_model (main.zig)
                  const d: Derived = try self.derived();
                                     ^
          /home/erik/.local/state/factory/worktrees/T-109/src/model/weights.zig:1255:26: 0x140280e in test.a config with no PLE heads binds no per-layer table (main.zig)
              const model: Model = try binder.bind_model();
   ```

   With the guard the same test passes (`zig build test` exit 0). The condition is the one the
   consumer already uses: `bind_model` asks for `per_layer_token_embd.weight` under
   `if (self.config.ple.head_count != 0)` (`src/model/weights.zig:410`), and `bind_ple_mix` is
   reached only through `injects_ple`, which answers false at the same marker
   (`src/model/config.zig:455`), so the two fields left at the `Derived` literal's 0 price nothing
   that is ever looked up. Every §7 case of items 13 and 14 still runs: their configs declare 2 or
   64 heads, so both prices are taken and asserted (`ple_dim == maxInt(u32)`,
   `ple_conv_kernel == 7`).

2. **The existing test `a config with no PLE heads binds no per-layer table` now zeroes the whole
   `Ple`, not only `head_count`.** The plan leaves it as `config.ple.head_count = 0;`, which is not
   the config a file produces: `read_ple` hands back all 12 fields zero. That fixture is what
   reaches the regression in Deviation 1, and it is the only test in the tree that gets a no-PLE
   config through `bind_model`/`bind_layer`. The change strengthens it: `config.ple =
   std.mem.zeroes(model_config.Ple);`, and its assertions are untouched
   (`per_layer_token_embd == null`, 5 lookups, `layer.ple == null` at both blocks).

3. **No `@intCast` in the new pricing.** Plan §4.2 writes `@intCast(...)` in both calls and says
   "Both casts are `u32` -> `u64`, so they cannot lose a bit"; the tree passes the `u32` counts
   straight to `dimension_range(value: u64)`, which is the same widening with one fewer call. It
   also keeps `derived` inside the function-length gate: with the plan's two `@intCast` lines plus
   the guard and its comment, `derived` measures 74 lines and `fn_lines_max` fails at `<= 70`; as
   shipped it is 69.

4. **Comment claims the plan dictates that are false, corrected in place.**
   - `validate`'s doc: "the three `u32` tiling relations first, because their two divisors are what
     every later count is grouped by". `expert_used_count > expert_count` is a comparison with no
     divisor, and no later count is grouped by any of them; the reason the relations come first is
     that the PLE guards are skipped at a zero head count. Now: "the three `u32` relations first,
     because a `Config` that declares no PLE block returns at its zero head count and still has to
     satisfy them".
   - `derived`'s doc: "`validate` runs first, over every count below". `validate` bounds none of
     `embedding_length`, `hyper_connection_*`, `ssm_*`, `indexer_*` or `rope_*` — the counts
     `derived` prices first — so the sentence overstates it. Now "runs before the first price
     below".
   - `hand_config`'s doc: "Every count differs from every other count a nearby guard reads, so a
     guard pointed at the wrong field answers another error". In that helper
     `head_count_kv`, `expert_used_count`, `ssm_conv_kernel`, `ssm_state_size`,
     `hyper_connection_low_rank`, `indexer_head_count`, `indexer_key_length` and
     `ple.conv_kernel` are all 2; `head_count`, `attention_key_length`, `rope_dimension_count`,
     `indexer_top_k`, `ple.ngram_size` and `head_vocab_sizes` are all 4; `block_count`,
     `attention_value_length`, `ssm_inner_size` and `ple.head_count` are all 6. What is true, and
     what the replacement states, is that the two counts each guard compares are different numbers
     (4 vs 2, 2 vs 5, 6 vs 3, 6 vs 0, 2 vs 0, 16 vs 0, 4 vs the bounds 2 and 8, 6 vs the array
     length 64, 5 vs 6, and the pair 7 + 4 against `ple_head_range_max`).
   - Fixture comment `wider_kv.head_count_kv = 3; // the other side of the relation: more KV heads
     than heads`: that config's `head_count` is 4, so 3 is fewer, not more. Now "3 KV heads tile no
     whole number of the 4 heads", which is what `divides(4, 3)` refuses.
   - Test comment "One head past those two arrays: the walk below would read rows the config never
     stored" sat above a `derived()` call that refuses before any walk runs. Now it names the walk:
     "the head walk in `ple_rows_min` would index a slot neither array holds".
   - `read_ple`'s comment "`validate` reads the whole `Config`" → "takes the whole `Config`" (the
     parameter is `*const Config`; nothing is read there).
   - `Config`'s doc claimed a `Config` "only ever comes out of `from_metadata`" while the same
     paragraph documents a hand-built one. Now "a `Config` of a real model only ever comes out of
     `from_metadata`" — `from_metadata` is the only producer of one in `src/`
     (`src/cli/inspect.zig:198`) — and the hand-built case says its holder owes the `validate` call
     to its consumers, which is what this task makes true.
   - The plan's trailing comment `// a layer of this model` on
     `if (ple.layers >= config.block_count)` was rewritten in an early pass and restored
     word-for-word; it holds.

5. **§6's line-count predictions for the two files I touched are short** — §6 step 1 predicts
   `wc -l src/model/config.zig` → `609` (612), step 4 predicts `wc -l src/model/weights.zig` →
   `1533` (1543). Step 3's `1520` for `config_test.zig` is exact. The difference is Deviations 1-4.

6. **§7's header count is one high**: "13 new tests in `src/model/config_test.zig`", and the list
   enumerates 12 items for that file (items 1-12) plus 2 for `weights.zig` (items 13-14). All 14
   enumerated tests are in the tree; 12 are in `config_test.zig`. Nothing was dropped — the count
   labels the block, the fence holds 12.

## Feedback addressed

None — this is round 1, and the round's feedback file was the task and plan only.

## Fitness

`zig build`, `zig build test`, `zig fmt --check src build.zig`, `zig ast-check` on the three
changed files: all exit 0. `awk 'length > 100 {print FILENAME":"FNR": "length}' src/model/*.zig`
prints nothing.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness4"` → exit 0, **all gates pass**. The rows
that moved or sit near a threshold:

```
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 66 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.1298701298701297 | >= 2 | 2.035830618892508 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 537 | no_decrease - | 524 | yes | pass |
| citations-never-grow | citations_bad | 9 | no_increase - | 9 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
```

`tests` is 537, the number §6 step 6 predicts. The nine `citations_bad` entries are the pre-existing
ones (`src/ops/delta_net.zig:43`, `src/ops/hyper.zig:15`, `src/ops/ple_rows.zig:39`,
`src/ops/rope.zig:119` and five under `tests/golden/`); none is a line this task wrote.

Mutation pass, run four times as the tree changed, final run on the reported tree —
`MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation4" a62479bdb85a8c18377f5795453d823fbb480e0f`:

```
### Mutation: 18 of 19 mutants killed (lines changed since `a62479bdb85a`)

0 did not compile and count for nothing; 20 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/model/weights.zig:701` boundary: `if (sum > least) least = sum;` → `if (sum >= least) least = sum;`: ...
```

The single survivor is claimed in `tests/equivalent_mutants.jsonl` (appended, one line; the file
now has 22 lines). It is a true equivalence: `ple_rows_min` seeds `least` to
`std.math.maxInt(u64)`, and `validate`'s `check_ple_head_ranges` refuses any pair whose
`offset + size` exceeds `model_config.ple_head_range_max` (`maxInt(i32)` = 2 147 483 647), so no
`sum` can equal the seed and the first head always takes the arm; in a later iteration a `sum`
equal to `least` assigns `least` the value it already holds, and `head_count == 0` returns from
`ple_rows_min` before the loop. No input separates the two.

Shipping modes, in case a gate-untouched mode breaks: `timeout 600 zig build -Doptimize=ReleaseFast
--prefix "$TMPDIR/zf"` and `timeout 600 zig build -Doptimize=ReleaseSmall --prefix "$TMPDIR/zs"`
both exit 0.

## Concerns

- The no-PLE marker `config.ple.head_count != 0` now decides three things: whether `ple_dim` and
  `ple_conv_kernel` are priced (`weights.zig:385`), whether `per_layer_token_embd.weight` is looked
  up (`weights.zig:410`), and whether a block binds a PLE mix (`injects_ple`). Three sites, one
  line each, so I did not add a helper; if a fourth consumer appears, it wants one.
- `check_ple_head_ranges` is `pub` and opens with
  `assert(ple.head_count <= ple.head_offsets.len)` (`src/model/config.zig:401`). A caller that
  reaches it without `validate` can still panic on an array index. It is safe from inside
  `validate` (the head-count guard runs first) and from the binder, but the assertion, not an
  error, is what a direct caller meets — the same shape the task's own measured panic had, one
  level up. Out of this task's scope; worth a backlog line.
- `ple_rows_min` prices "the highest pair" over `head_count` heads and the plan's test pins 637 for
  64 heads and `ple_head_range_max` for a pair at the bound. A config with `head_count` 64 and a
  pair at the bound is therefore priced, not refused; that is `validate`'s contract, and the two
  tests on both sides of it are in the tree.
- `assert_density` moved from 2.036 to 2.130 (the appendices deleted asserts along with the
  binder's duplicated guards and added asserts in `config_test.zig`). It is above the 2.0 floor, and
  `vacuous_asserts` is 0, but the rise comes from a test-only file, so it will not follow future
  `src/` work.
