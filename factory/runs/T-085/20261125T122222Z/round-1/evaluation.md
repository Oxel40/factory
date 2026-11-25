VERDICT: APPROVE

Measured this session in a writable copy of `src tests build.zig build.zig.zon` under `$TMPDIR`
(the trimmed copy ran the ops unit binary and the `tests/golden/dense_attn_test.zig` binary only;
`zig build test` in the read-only worktree, and a warm-cache re-run of an unmodified copy, print
nothing and exit 0 — my first such log was empty, so nothing below rests on those).

Baseline reproduced: exit 0 and exactly §6 step 5's three lines — `dense attention op case 0: 5910
of 6144 values exact, worst 3 ulps at element 240`, `... case 1: 3653 ... 3760 at element 4814`,
`... case 2: 4115 ... 3985 at element 3179` — beside the base file's own `dense attention case`
lines, and `ops.attention.test.*` failing in the same binaries proves the new unit tests run.

## Plan conformance

Appendix A was compared as bytes: the fenced block at `plan.md:416-889` (474 lines) against
`src/ops/attention.zig` differs in exactly the five places the report lists — the deleted duplicate
header line (`plan.md:416` and `plan.md:418` are literally the same line, verified), and four comment
rewrites at file lines 90, 94, 252-254, 337-339. `src/ops.zig` is byte-identical to Appendix B
(`plan.md:899-950`). `build.zig:88` matches Appendix C. Appendix D (`plan.md:978-2006`) differs in
four hunks: the three `padded_*` literals (file:126-129), `file:889`, `file:953`, and the 8-line
record-copy block at `file:979-986`. `wc -l` 474 / 52 / 1037 / 9 and `grep -c usize
src/ops/attention.zig` → 0. Nothing outside the five files; §9's forbidden paths (`.bin`,
`gen/dense_attn.c`, `ops/README.md`) are untouched. No scope creep.

All seven `## Deviations from the plan` items were audited against `plan.md`, and each citation was
grepped — items 2 (plan.md:262 and plan.md:671 both state `4.2, not 1`), 3 (plan.md:339 "a query of
1, 1"), 4 (plan.md:92, 96), 5-6 (plan.md:126-129, 889, 953), 7 (plan.md:2015). Six of the seven are
comment or fixture-correctness fixes; item 5 fixes a real defect: Appendix D's padded call handed
`k[0 .. kv_values]` / `v[0 .. kv_values]` while `case_operands` fills only 512 of those 3 584 slots
for case 0, so the plan's three constants measured uninitialized memory. My own plant (delete the
new copy loop) reproduces the plan's number exactly — `expected 5127, found 5631` — which is the
proof that the plan's `5 631` came from stack residue and the committed values measure the record.
The line-count deviation the report names (259 vs 251, `loc` 21 978 vs 21 970) is that copy block.

## Correctness

Traced by hand and by plant, not by the gates. The guard chain runs before any write to `out` or
`scores`; `@as(u64, scores.len) < keys` with `keys == 0` is false for every `scores.len`, so no
division-by-zero route opens (`elements >= 1` and `keys >= 1` give `row_elements >= 1`;
`heads_per_kv == 0` only when `query_heads == 0`, whose loop body never runs; `@divExact` is guarded
by the divisibility assert above it). Every u64 index product is bounded by the slice lengths. The
arithmetic order is line for line `rederive_head` of the same test file, which is why `bits_apart
(&out, &made) == 0` holds for all three cases. Fixture literals re-derived independently:
`-2*sigmoid(-2) = 0xBE74_20A9`, `4*0.5 = 0x4000_0000`, `7*0.5 = 0x4060_0000`, `0.5 = 0x3F00_0000`,
`0.25 = 0x3E80_0000`, and the mask fixture's ignored-mask answer is 94.37 (deviation 2's figure, not
the plan's 4.2). The mask-row remap in `case_operands` (`(kv*rows+row)` → `(kv*n_kv+row)`) and the
zero padding of case 0 are confirmed against `tests/golden/gen/dense_attn.c:428-430` and the
README's `n_kv` / mask rows. Every external citation in the new header comment is a real line:
`qwen4exp.cpp:838, 843, 849, 852` (under `third_party/strata-llama/src/models/`), `ops.cpp:5637,
5647, 5655, 5663, 5667-5668, 5675, 5682-5683, 4474`, `vec.h:319`, `vec.h:936`, `vec.cpp:531`, and
`attn_mask_hidden` at `tests/golden/gen/dense_attn.c:97`.

## TigerStyle

One `pub fn`, 65 lines, no recursion, every loop bounded by a parameter or a fixture literal, no
allocation, `u64` index arithmetic with `usize_count` 0 in `src/`, errors for the counts a caller can
legitimately get wrong and asserts for the tensor-length relations, positive-form comparisons,
`@divTrunc`/`@divExact` intent. Tests cover the negative space: four refusals, two double-condition
inputs pinning the chain order, the scratch bound tested from both sides (`scores[0..1]` refused,
`scores[0..2]` accepted), unwritable slots prefilled with a NaN no fixture can produce, and
literal bit patterns as every expectation. Comments explain why and none restates its line; no task
or review history.

## Mutants (this session's runs)

The tool's pass is informative, not vacuous: `round-1/fitness.json` reports 55 generated, 47
planted, 46 killed, 8 invalid (did not compile), 1 equivalent, 0 survived.

The single claim in `tests/equivalent_mutants.jsonl:9` holds, and its measurement reproduces: with
the two guards exchanged by hand the trimmed run exits 0 (`guardswap_equiv exit=0`, all three golden
lines printed). The argument is sound independently — a u64 length is never `< 0`, so with
`keys == 0` the swapped order still falls through to `NoCachedKeys`, and with `keys != 0` that guard
is false in either order, with nothing between the lines that writes or allocates.

Hand plants for what the operators cannot reach — 14 planted, 13 killed, the survivor is the claim
above (one plant per bash call, one scratch copy and one shared cache directory):

1. `head / heads_per_kv` → `%` — killed (unit head test, and three golden tests panic out of bounds).
2. softmax without the row maximum — killed (unit score and 1e8 tests; golden assert panic).
3. score without `+ mask[row]` — killed (`expected 0, found 4595`; unit mask test; refusal test).
4. gate multiply dropped — killed (all four relevant tests).
5. `var top` hoisted out of the head loop (state carried between heads) — killed, panic.
6. `sum` in f32 instead of f64 — killed (`bits_apart` `expected 0, found 1312`; `padded_*` moved).
7. scratch guard `<` → `<=` — killed (seven tests).
8. deleted the new record-copy loop in the padding test — killed (`expected 5127, found 5631`), so
   deviation 5's copy block is load-bearing and the pins are sensitive.
9. deleted the V half of the KV exchange in the swap test — killed (`expected 2179754182, found
   2179822977`).
10. `from`/`to` row stride swapped inside `case_operands` (a test helper the tool never plants in) —
    killed (`expected 0, found 3072`).
11. `k`/`v` swapped as call arguments in a golden test — killed (`expected 0, found 6144`).
12. guard chain junction 1↔2 — killed (`expected error.HeadElementsInvalid, found error.NoCachedKeys`).
13. guard chain junction 3↔4 — killed (`expected error.ScratchTooSmall, found error.AllKeysMasked`).
14. the claimed guard-swap — survived, and is equivalent (above).

## Nits (non-blocking)

- None

## Notes

- `fitness/mutants.zig` skips any line holding `assert(` ("Mutating an assert tests the assert, not
  the tests"), so the eight asserts in `attention` were never planted against. That is not a gap for
  this change: no fixture hands it a mis-shaped slice, which is the plan's stated division between
  errors and asserts (`plan.md` §2).
- For the retro, measured in this tree (a new file, so nothing compares at the task base): a `NaN`
  mask value passes `!isFinite(mask_top)` because `@max` skips NaN, then aborts at
  `src/ops/attention.zig:128` (`assert(sum >= 1.0)`) — a probe call printed `panic: reached
  unreachable code` at that line, exit 134 — while a `+inf` mask is refused as `AllKeysMasked`. That
  is the position of ggml's own `assert(!isnan(wp[i]))` at `ops.cpp:5663`, so the op mirrors the
  reference; widening the guard would need a new error name, which is a planner decision and not an
  implementer defect.
- For the retro, read from `src/ops/attention.zig:98-107` and pinned by no test: `kv_heads` is
  inferred as `k.len / (mask.len * elements)`, so a caller that hands a longer cache with a shorter
  `mask` gets a different head mapping (an assert if the quotient is not exact, silently different
  rows if it is). `plan.md` §2 chooses that framing ("no row count parameter is added"), and the new
  padding test is what pins the count for the recorded cases.
- Two asserts are implied by what sits just above them rather than independent — `case_operands`'s
  `kv_head_count * n_kv * head_elements <= k.len` (given `k.len == kv_values`, it restates
  `case_n_kv`'s own `declared <= rows`) and the golden tests' `report.worst_ulp <=
  dense_attn_ulp_max` (implied by the `expectEqual` to `case_worst_ulp[index]` two lines above, which
  the base file already pairs the same way). Both are true and both were dictated by the plan; they
  cost nothing to read and are not restatements of a guard on the same value.
