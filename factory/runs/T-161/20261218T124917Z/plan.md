PLAN
## T-161: The attention mixer refuses a step before it changes the cache

## 1. Goal

`step` in `src/model/attention.zig` writes the token's key and value row and advances
`cache.written` before it runs the attention, so a token the attention refuses leaves the cache one
row ahead of the session and its position can never be stepped again. The mixer reads every refusal
it can meet after that point before it touches the cache, so a refused token leaves the cache
byte-for-byte as it found it and the same position steps successfully afterwards.

## 2. Assumptions

- The task names two routes; this change takes the first ("check everything that can refuse first,
  and change the cache only once nothing can fail"). The second ("write the row after the attention
  succeeded") does not fit the layout: `ops.attention` reads the row the token is writing, since it
  attends rows `0..position` and the token's own row is `position`.
- Exactly one refusal can happen behind the cache write today: `ops.attention`'s `AllKeysMasked`,
  which is a property of the mask values it reads, not of any value in the cache or the weights. The
  three shape guards -- mask length, capacity, position order -- already run ahead of every write.
- That mask rule has one owner: the scan moves out of `attention` into a predicate of
  `src/ops/attention.zig` that `attention` calls and the mixer calls on the same slice of mask
  values (`mask[0 .. position + 1]`, the rows the op reads). Duplicating the scan in the mixer would
  leave two rules that can drift apart.
- `AllKeysMasked` becomes a named refusal of the mixer's own `Error` set. It is already reachable
  from `step` through `try ops_attention.attention`; naming it there is what lets the mixer return
  it from its own guard.
- An empty mask slice answers "hidden" (no value is visible). `attention` never reaches that case
  because its `NoCachedKeys` guard runs first, and the mixer never hands it one because
  `position + 1 >= 1` and the capacity guard keeps `position + 1 <= cache.rows == mask.len`.
- The predicates keep no assertion of their own: an empty mask is a value a caller can hand a public
  function, so a panic there would turn a documented answer into a crash.

## 3. Files

- `src/ops/attention.zig` -- new `pub fn every_key_hidden(mask: []const f32) bool`, the mask scan
  `attention` already does, and the call `attention` makes to it in place of the inline scan.
- `src/model/attention.zig` -- `Error` gains `AllKeysMasked`; `step` calls `every_key_hidden` over
  the visible mask rows before the first projection; a new test block for the refusal, the untouched
  cache, the retry, and the window the guard reads.

## 4. Design

`src/ops/attention.zig`:

```
pub fn every_key_hidden(mask: []const f32) bool
```

true when the largest value of `mask` is not finite -- every row hidden, or one value `+inf`. Body
is the scan `attention` held: `top` from `-std.math.inf(f32)`, folded with `@max` over every value,
answered with `!std.math.isFinite(top)`. `attention`'s guard becomes
`if (every_key_hidden(mask)) return error.AllKeysMasked;`, still after the head width, the key count
and the scratch guards, so the refusal order of the four `AttentionError`s is what its own guards
test names.

`src/model/attention.zig`:

- `Error` gains `AllKeysMasked`, documented as the mixer's own words for the op's refusal: every
  mask value for the rows this token reads hides its key, so the softmax would price
  `exp(-inf - -inf)`, which is NaN.
- `step`'s guard chain, in this order: `MaskLengthMismatch`, `CacheFull`, `PositionOutOfOrder`, then
  the new `AllKeysMasked`. It reads `mask[0 .. position + 1]`: the capacity guard has already
  answered `position < cache.rows`, and the length guard that `cache.rows == mask.len`, so the
  window is inside the slice the caller handed.
- The chain's fourth guard sits before the first projection, so between it and
  `cache_token` / `cache.written += 1` the only calls left are the three projections and the two
  norm-row dequantizes, none of which reaches the cache: `project` and `dequantize_vector` write only
  `Buffers` views.

## 5. Template

`src/ops/attention.zig:attention` -- the mask scan the new predicate is lifted from, same three
statements. `src/model/attention.zig:step` keeps its own guard block; the new guard is written in
the shape of the three it already holds.

## 6. Steps

1. `src/ops/attention.zig`: add `every_key_hidden`, point `attention` at it. Check: `zig build test`
   green, and the op's own refusal-order test ("The key count comes next: a mask scan that ran first
   would answer `AllKeysMasked`") still passes.
2. `src/model/attention.zig`: `Error.AllKeysMasked` and the guard in `step`, placed after the
   `PositionOutOfOrder` guard. Check: `zig build test` green -- no existing test hands `step` a mask
   that hides every visible row, so nothing changes color.
3. The new test block, then `zig fmt` and `zig build test` again.
4. `fitness/run.sh` with the task base, then `mutate.sh` sliced to the last mutant. Check: every gate
   green, no survivor left.

## 7. Tests

One new test block in `src/model/attention.zig`,
`a mask that hides every visible row leaves the cache and the position untouched`, on the one-head
fixture. Its cache memory holds a pattern no token writes, and each fresh cache snapshots those
bytes before the call it judges:

1. A fresh cache, position 0, mask `.{ -inf, -inf }`: returns `Error.AllKeysMasked`, `cache.written`
   is still 0, and every byte of the cache memory equals the snapshot.
2. The same cache, the same position, mask `.{ 0.0, -inf }`: steps successfully, `cache.written` is
   1, and `b.attn` is the one-visible-row answer the one-row cache test pins,
   `.{ 8.977747, 1.998178, 2.99963, 3.928055 }`.
3. That cache, position 1, mask `.{ 0.0, -inf }`: succeeds -- a row below the position is visible and
   the token's own row is hidden -- and `cache.written` is 2. This is the input that tells a guard
   reading `mask[0 .. position + 1]` apart from one reading `mask[position]` alone.
4. A fresh cache, position 0, mask `.{ -inf, 0.0 }`: returns `AllKeysMasked` -- the window is row 0
   alone, so the visible value one row past it names no key this token reads -- with the cache bytes
   still the snapshot and `written` still 0. It tells the guard apart from one that scans the whole
   mask or one row too many.
5. A fresh cache, position 0, mask `.{ inf, -inf }`: returns `AllKeysMasked` (the largest value is
   not finite on the other side), cache untouched.
6. A fresh cache, position 1, mask `.{ -inf, -inf }`: returns `PositionOutOfOrder`, not
   `AllKeysMasked` -- the order guard sits ahead of the new one, the adjacent pair of the chain.
7. A fresh cache, position 1 after a step wrote row 0: mask `.{ -inf, 0.0 }` steps successfully,
   `cache.written` is 2. It tells the guard apart from one that reads only `mask[0]`.

The existing attention tests, the golden tests and the `ops.attention` tests are not edited.

## 8. Fitness risks

Both columns are measured by `/home/erik/factory/fitness/run.sh` on this tree: the base at
`c0bdc533fb92` in `$TMPDIR/fit/base.json`, the change in `$TMPDIR/fitness.json`.

- `function-length` (<= 70). The change lengthens `step`, from 66 lines to 68 (one guard, one
  comment): `fn_lines_max` 68 -> 68, because the tree's longest function was already 68.
- `assertion-density` (>= 2). `every_key_hidden` enters the denominator with no assertion of its own
  (§2 says why an empty mask must not panic): `density_asserts` 1228 -> 1228, `density_functions`
  612 -> 613, `assert_density` 2.0065359477124183 -> 2.0032626427406197. No other function's assert
  count moves.
- `comment-ratio` (<= 0.303): three doc comments and three inline comments added, none deleted;
  `comment_ratio` 0.301 -> 0.301.
- `line-length` (<= 100): the guard line is 92 columns. `line_length_max` 100 -> 100. An earlier
  draft of the test's comments ran 101 and failed this gate; the shipped sentences are shorter.
- `tests-never-shrink`: `tests` 855 -> 856, the one new test block.
- `explicit-int-sizes`, `line-citations-never-grow`, `pub-documented`, `citations-bad`,
  `symbols-never-grow`, `no-history-comments`, `no-vacuous-asserts`, `no-guarded-asserts`:
  0 -> 0 and 100 -> 100 and 20 -> 20 -- no `usize`, no new citation, the new public declaration is
  documented.
- The real-model gates: `grep -rn '\.step(' src` shows no caller of this `step` in `src/` at all
  today -- `src/model/layer.zig` runs `delta_net` and `ffn` and has no attention branch -- so no CLI
  path reaches the change and no golden byte moves. `forward_ok` 1 -> 1, `forward_layers` 36 -> 36,
  `forward_rel_l2_layer0` 7.8104485826178E-8 -> 7.8104485826178E-8, `forward_routes_matched`
  3 -> 3, `golden_regen_ok` 1 -> 1, `inspect_real_ok` 1 -> 1, `fuzz_ok` 1 -> 1, `fuzz_edges`
  844 -> 846, `loc` 46568 -> 46722.
- Mutation on the changed lines: 5 generated, 5 planted, 5 killed, 0 unrun (`mutate.sh` on
  `c0bdc533fb92`); six hand-plants the tool does not generate -- the guard deleted, the window taken
  as `mask[0 .. position]`, `mask[0..]`, `mask[position .. position + 1]`, `@max` as `@min`, and
  `!isFinite(top)` as `top == -inf` -- each fails the build.

```fitness-prediction
{"files":96,"functions":766,"tests":856,"loc":46722,"fn_lines_max":68,"line_length_max":100,"asserts":1260,"assert_density":2.0032626427406197,"density_asserts":1228,"density_functions":613,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":36,"vacuous_asserts":0,"guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":846,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.301,"pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":7.8104485826178E-8,"forward_routes_matched":3}
```

## 9. Out of scope

- A malformed `attn_output.weight` -- the output projection that runs after the cache write can still
  return a `matvec` shape error with the row written. Its inputs are facts of the tensor, not of the
  token, and pinning them up front would copy `matvec`'s own guard list into the mixer.
- Any change to `Cache`, its carve or `written`'s meaning; to the session, which does not call `step`
  yet; and to the selection path above `cache_positions_max`.
- Reserving or restoring cache bytes: no byte of the cache is written by a refused step, so nothing
  is undone by an undo.
