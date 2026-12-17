# T-144 round 1 — implementer report

## Summary

`src/model/attention.zig` now runs the attention mixer at any position `p`: the token's mRoPE-turned
key and unrotated value land in row `p` of every KV head's block, the token attends rows `0..p`, and
the cache is allocated once for a capacity that never changes. `step` takes `position: u64` in place
of `positions: [4]i32` and splats it into mRoPE's four section positions; `cache_token` indexes
`(head * cache.rows + position) * width`. The attention is one `ops.attention` call per KV head over
that head's first `position + 1` rows (the op reads `mask.len` rows per head, so the prefix is what
keeps a row past the position out of the read). Three refusals: `CapacityBeyondSelection` when
`Cache.from_slice` is asked for more rows than `cache_positions_max` (2051, named constant, derived
from the model's `indexer_top_k` 2048 plus a 4-token index block, `top_k + 4 - 1`), `CacheFull` when
the position is at or past the capacity, `PositionOutOfOrder` when the position is not the next one
`Cache.written` offers — so no attended row is one nothing wrote. `tests/equivalent_mutants.jsonl`
is untouched: no mutant was claimed.

Measured against the task base `2a098a0869db049df3c614da1eaa87ee83843d33`:

```
$ git diff --numstat 2a098a0869db049df3c614da1eaa87ee83843d33 -- src tests bench build.zig build.zig.zon
426	82	src/model/attention.zig
$ grep -c '^test ' src/model/attention.zig
16
```

The base count of that file's test blocks was 12 (`grep -c '^test '` at the task base). All 12 kept
their names: 7 changed (position arguments, and the two-or-three cache capacities they run
against), 5 are byte-identical to the base, and 4 blocks are new. Position-0 behaviour is unchanged:
`zig build run -- forward --check /home/erik/.local/share/factory/reference/m3 --json` writes the
same bytes before and after,

```
d012c97036915f05a725676446d2d658ff70743ceb677022985f33a877e87b09  forward-after.jsonl
d012c97036915f05a725676446d2d658ff70743ceb677022985f33a877e87b09  forward-before.jsonl
```

214 lines in both runs.

## Files changed

- `src/model/attention.zig` — the whole product change and all its tests: `cache_positions_max`,
  `Error.CapacityBeyondSelection`, `Error.PositionOutOfOrder`, the capacity guard in
  `Cache.from_slice`, `position: u64` in `step` and `cache_token`, the row-`position` index, the
  per-KV-head attention loop over rows `0..position`, the doc comments that stated the old
  written-row rule, and four new `test` blocks.
- `factory/runs/T-144/20261217T051317Z/plan.md` — §8 filled in with the measured values and the
  `fitness-prediction` fence pasted from this session's last `fitness/run.sh` (`.metrics` of
  `$TMPDIR/fitness.json`), and `Revised during the build:` notes under §7 items 17-19 and the two
  existing-test bullets.
- Nothing else: `git status --short` prints `M src/model/attention.zig` and the untracked plan file.

## Deviations from the plan

1. §7 item 18 is named `18. "the token attends rows 0 to its position and no further"`. The shipped
   block is named "the token attends the rows up to its position and no further". Same fixture
   (2-row cache, token at position 0, mask `.{ 0.0, 0.0 }`) and both directions of the negative
   space; the difference from the both-rows attention is also pinned as a magnitude,
   `@abs(both[0] - b.attn[0]) > 0.0001`.
2. §7 item 19 says the refusals are run with "one fresh" "2-row cache per case". Shipped: one 2-row
   cache walked through them — hole, capacity with nothing written, accepted boundary row, capacity
   with one row written, rewind — which is what lets the block assert `cache.written` unchanged
   across three refusals. It also adds the mask-before-capacity pin inside that block (position 2 of
   a 2-row cache with a 3-value mask answers `MaskLengthMismatch`).
3. §7 item 17 says "the four answers differ from each other". Shipped as two pairs,
   `answers[0]` against `answers[3]` and `answers[1]` against `answers[2]`, not all six pairs. The
   per-position attention oracle in the same loop is the pin that every mutant needed.
4. For "four query heads and two KV heads, normed, turned, cached and attended", the plan keeps
   "the whole-cache oracle (one call, 4 query heads, 2 KV heads) is kept" as the independent path.
   That oracle runs at position 0 of a 1-row cache, where `head * cache.rows` and `head * width`
   differ by nothing the answer can see, so a per-head key-offset plant survives it. The shipped
   block adds a second oracle at position 1 — one `ops.attention` per KV head over the two rows of
   that head alone — which pins `k_at = head * head_block` and `q_at`.
5. For "the mask reads the cache in row order, and -inf hides a row", the plan says the
   `"-inf hides a row" oracle becomes attention over row 1 alone`. It does, through `one_token(t,
   position, answer)`; that helper also writes the rows before `position` with a filler token (a
   step now refuses a position whose earlier rows are unwritten), and each filler carries a mask of
   its own, `0.0` up to its own position: the mixer reads only rows `0..position`, so a mask that
   hides all of them makes `ops.attention` answer `AllKeysMasked`.
6. §4 gives the signature `cache_token(b, s, cache, position: u64, rope)`. Shipped
   `cache_token(b, s, cache, position: u64, positions: [4]i32, rope)`: §4 also dictates
   `const positions: [4]i32 = @splat(@intCast(position));` in `step` "feeding both rope calls", and
   the turned key is written by `cache_token`, so the splatted array is passed down rather than
   rebuilt there.
7. §6 step 2 was to land the position guards with "the attention call still reading the whole
   capacity" as a separate checkable state. It never existed: the guards and the per-KV-head loop
   landed in one pass, with `zig build test` green between the signature change, the test rewrites
   and the new blocks.

## Feedback addressed

None — round 1; no feedback file exists for this run.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` exit 0, `### Fitness: all gates pass`.
The rows this change touches:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 69 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.005050505050505 | >= 2 | 2.0016835016835017 | yes | pass |
| tests-never-shrink | tests | 812 | no_decrease - | 808 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| comment-ratio | comment_ratio | 0.301 | <= 0.307 | 0.302 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
```

`density_asserts` 1191 over `density_functions` 594 (base 1189 over 594): two asserts added, none
deleted. `loc` 44588 → 44932, `files` 88 and `functions` 737 unchanged. `zig build`,
`zig build test` (exit 0) and `zig fmt src build.zig` all clean; no other optimize mode was
touched by this diff.

Mutation, both slices of the 46 mutant lines changed since `2a098a0`:

```
### Mutation: 29 of 29 mutants killed (lines changed since `2a098a0869db`)
1 did not compile and count for nothing; 621 s. 21 of the lines are in `/// Test helper` functions,
which are never mutated (`src/model/attention.zig` 21): only a hand plant tests them.
Only the first 30 of 46 ran.
No mutant survived.

### Mutation: 15 of 15 mutants killed (lines changed since `2a098a0869db`)
1 did not compile and count for nothing; 340 s. ... Only mutants 31 to 46 of 46 ran.
No mutant survived.
```

44 mutants planted, 44 killed, 0 survived, 0 claimed equivalent; 2 of the 46 generated did not
compile and count for nothing; 21 changed lines were skipped under the `test-helper` rule. No entry
was appended to `tests/equivalent_mutants.jsonl`.

## Concerns

- `step` is 66 lines after the guards and the per-KV-head loop (`awk '/^pub fn step\(/,/^}/'`, base
  47), four under the 70-line ceiling that `function-length` enforces and one below the tree's
  current maximum of 69. Whoever wires the mixer into the forward graph should check that ceiling
  before adding a branch to `step`.
- The mixer still has no caller outside its own tests: `grep -rn "model_attention" src/` prints only
  `src/model.zig:7:    _ = @import("model/attention.zig");`, and `src/model/forward.zig` names no
  attention symbol. That is why the forward bytes cannot move, and why the capacity guard has never
  been exercised against a real model image.
- `cache_positions_max` is a constant, not a derivation: it holds for a model whose
  `indexer_top_k` is 2048 with a 4-token index block. A config with a larger `indexer_top_k` needs
  the constant raised with it, and nothing in `config_rules.zig` ties the two.
- `Cache.scores` is capacity-sized and used only as the op's scratch: at the limit the fixture cache
  image is 18 459 f32 (asserted equal to `cache_elements(&small_shape, cache_positions_max)` in the
  new capacity test), and the real shape's image is larger by the model's own head counts. Not
  measured here.
- 21 changed lines sit in the `/// Test helper` functions `one_token` and `two_steps`, which the
  mutation tool never mutates; only a hand plant would test them. Their arithmetic is exercised by
  the existing blocks, whose oracles are hand-computed rather than helper-computed.
