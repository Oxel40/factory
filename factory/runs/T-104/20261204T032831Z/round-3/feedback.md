VERDICT: APPROVE

Round 3 is the four round-2 items, in the one file, and all four are done and measured. Nothing in
the change exceeds the plan; the mixer still does what task and §4 ask, and the tests still pin the
arithmetic. Every number below is from a command run in this session.

## Round-2 feedback, item by item

1. **Buffer longer than the price.** Addressed, and the kill is real. I re-ran the round-2 survivor
   myself in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (fresh build, shared
   `ZIG_LOCAL_CACHE_DIR`, one `zig build test -j4` per plant). Control: `31/31 steps succeeded`,
   exit 0, `run test 564 pass (564 total)` for the `model.attention` module. With `attention.zig:157`
   `!=` → `<` (the mutant that survived round 2 at `564/564, exit 0`): `563 pass, 1 crash`, exit 1,
   `error: 'model.attention.test.Buffers carves exactly the run it was given' terminated with signal
   ABRT`. The four refusals §7 asks for (plan.md:155 "one value short and one long of each fixture's
   `total_elements`") are now in the test: `[46]`/`[48]` for `small` (47) and `[70]`/`[72]` for
   `wide` (71), and the two older runs are named for what they are. Their arithmetic is right and
   round 2's was not: 47 − 42 = 5, so `five_short` is correct, `[44]` is three short.
2. **The false value count.** `:632` now says 47, which is `small_shape.total_elements`; the same
   test's `last == first + 44 * 4` and `b.out`'s 3 values sum to 47, and `parts_of` for the real
   model (12288, 6144, 6144, 6144, 512, 512, 256, 256, 6144, 6144, 2560) sums to 47104, matching the
   `47 104` comment at `:123`.
3. **The `step` doc stutter.** `:369-370` reads "`cache` comes back with this token appended as one
   more row per KV head" — a sentence, and the true one (my statement-order plant below proves the
   code does exactly that).
4. **The four restating asserts.** Exactly those four deleted, no others. I checked each is a
   restatement: `project`'s pair repeats `:282-283`; `split_norm_query`'s sum follows from
   `:304-305` (`q_columns == 2 * out_rows`, both halves `out_rows`); `cache_token`'s modulo follows
   from `:352` (`keys.len == kv_heads * rows * width`); `step`'s `b.out.len == s.embd` repeats its
   own guard at `:388`. No coverage lost, and the density floor keeps room: `1045 / 516 =
   2.0251937984496124` against the `>= 2` floor, i.e. 13 asserts of headroom (round-3
   `fitness.json`).

## Plan conformance

`git diff --numstat b6391d5b` is `1 0 src/model.zig` and `1222 0 src/model/attention.zig` — exactly
§3's two files; `src/cli/`, `src/model/layer.zig`, `src/model/forward.zig` untouched, so the task's
"No change to `src/cli/`" and `forward_layers` 36 are real (gate table). The twelve `test` blocks
are §7's twelve names verbatim (`:606, 620, 663, 694, 717, 738, 806, 852, 965, 1009, 1076, 1159`).
Round 3's own delta is only the four items. I grepped every citation in the round-3 report
(`plan.md:155`, "Deviations from the plan: None"): the sentence it quotes exists, and the deviation
list is empty, so there was nothing false to catch this round.

## Mutants I planted this session (same copy, one build per plant)

| plant | result |
|---|---|
| `:157` `!=` → `<` (`Buffers.from_slice` length guard) | killed, 1 crash (`Buffers carves…`) |
| `:157` `!=` → `>` | killed, 2 crash (`Buffers carves…`, `a full cache…`) |
| `:225` `!=` → `<` (`Cache.from_slice` length guard) | killed, 1 crash (`cache_elements…`) |
| `:398/399` `mixer.q_norm` ↔ `mixer.k_norm` (call-argument swap, no operator plants it) | killed, 2 fail |
| `:409` delete `cache.written += 1;` | killed, 4 fail |
| `:408/409` swapped: advance `written`, then write the row | killed, 7 crash |
| `:392` `mask.len != cache.rows` → `<` (one-sided; `negate` only makes `==`) | killed, 1 fail |
| `:393` `cache.written >= cache.rows` → `>` | killed, 1 crash |
| `parts_of` table permutation (`s.q_columns` ↔ `s.embd`) | survived — provably equivalent, see Notes |

Nine real plants, all killed; one equivalence, reported rather than claimed.

**The mutation tail is now closed.** The round-3 footer reads `88 of 88 killed`, `30 did not
compile`, `only the first 118 of 144 ran`, so 26 generated mutants were never attempted. I
enumerated all 144 with `analyzer --mutants src/model/attention.zig`: they end in 26 consecutive
`statement-delete` mutants, and the round-3 report hand-plants 22 of them (lines 292…422, 791, 803,
938, 950). The four it omits are `@153`, `@203`, `@261`, `@284`, which I ran: `@203` killed (`555
pass, 9 crash`, exit 1), and `@153`, `@261`, `@284` are **invalid** — they do not compile
(`local variable is never mutated`, `unused capture`, `unused function parameter`), so they count
for nothing. Every plantable mutant of this file has now been run in some round.

## Correctness and metric gaming

Traced `two_steps` by hand: row `(head, written) * width` is the layout `src/ops/attention.zig`
walks (`kv_base + row * elements`, `row_elements = mask.len * elements`), `mask.len == cache.rows`
is what makes them agree, and `written += 1` before the attention call is what the reference does
(K is concatenated before the softmax) — the mask test's `alone` comparison pins it. `parts_of` and
the `from_slice` carve order agree field by field (`8 4 4 4 4 4 4 4 4 4 3` = 47). The tests are
oracles, not echoes: the multi-head case re-runs three `matvec`s, per-head `rms_norm`, two `mrope`s,
`attention` and the output projection, and the one-head case pins decimal literals written by hand;
refusals check `written` afterwards. Nothing was split to dodge `fn_lines_max` (65), no assert
restates itself (`vacuous_asserts` 0), and the new expects all compare a value the code produced
against a fixture the code did not write.

## Nits (non-blocking)

- `src/model/attention.zig:80-82` — the `shape` doc comment says "Each guard states a relation
  between the file's dimensions that `derived` established, so it is asserted rather than answered
  with an error: **no record that function returns breaks one**." That is false for the guard at
  `:87`: `weights.zig:357-360` prices `attention_key_length` and `attention_value_length` through
  `dimension_range` independently and `config_rules.zig:161-165` checks only that `head_count` is
  tiled by `head_count_kv` — no relation between the two lengths. The tree proves the gap:
  `src/model/weights_test.zig:239-240` is the fixture every weights test binds from, with
  `attention_key_length 4` and `attention_value_length 6`, and `:278` asserts they differ, green.
  So `derived()` returns a `Derived` that `shape` stops the process over. Fix: drop the umbrella
  clause (delta_net's `shape` at `src/model/delta_net.zig:74-82` names the source per guard and
  makes no such claim), or say which guards come from `derived`/`validate` and that `key_len ==
  value_len` is one this file adds. plan.md:53-56 orders the assert itself and claims nothing about
  `derived`, so rewording contradicts no plan line.
- `src/model/attention.zig:219-220` — `Cache.from_slice`'s doc: "Nothing here is zeroed: every row
  the mixer has not written is one the caller's mask hides." Measured false as a safety claim. In
  the same copy I filled a 2-row cache run with NaN (what an unwritten `alloc` can hold) and ran one
  `step` with mask `{0.0, -inf}`: `src/ops/attention.zig:102` `assert(sum >= 1.0)` fires, `564 pass,
  1 crash`, exit 1 — a hidden row whose values are not finite makes the score NaN, the sum NaN, and
  stops the process. Every test zeroes its cache (`std.mem.zeroes`), so nothing pins the boundary.
  Fix either side: `@memset(memory, 0)` in `Cache.from_slice`, or state that the caller must hand a
  zeroed (or at least finite) run and that `-inf` alone only neutralizes a finite score. This is
  the caller `app forward`/M4 will be.
- `src/model/attention.zig:336` — `assert(@as(u64, b.k.len) == s.kv_heads * width); //
  postcondition: every head was normed` is the same class as the four round 2 deleted: `:326`
  already asserts `b.k.len == s.kv_columns and s.kv_columns == s.kv_heads * width` in the same
  function, and no slice length changes across `rms_norm`, so the assert can never fire — and what
  its comment claims it proves ("every head was normed") is not what it states. Delete it: density
  moves `1045 → 1044` of 516 functions, `2.0232`, still 12 asserts above the `>= 2` floor.

## Notes

- The `no-surviving-mutants` gate was informative this round (88 planted, 88 killed), and the round
  closed the blind spot that cost round 2: `fitness/analyzer/src/mutants.zig` maps `!=` only to
  `==`, so the one-sided `<`/`>` plants above are hand work, forever, for every length guard.
- My `parts_of` table permutation survived (`564/564`, exit 0) and is **equivalent**, not a missing
  test: `parts_of` is only ever summed (`shape` at `:122-125`, `from_slice` at `:151-155`), never
  used to drive the carve, so its order is unobservable — only the sum is. The `:185` doc sentence
  "in the declaration order `from_slice` carves in" is true today (I checked field by field) but no
  input can pin it; that is why I file no nit for it. No entry is needed in
  `tests/equivalent_mutants.jsonl`, since the tool never generates a table permutation.
- `cache_elements` (`:245`) is `pub`, returns `u64` and asserts `rows >= 1`, so a caller that hands
  it 0 panics; `Cache.from_slice:223` guards `rows == 0` first, so nothing in the tree can reach it.
  plan.md:74 dictates that exact signature, so turning the panic into an error is a plan decision
  for T-139, not an implementer edit — unchanged from round 2's note.
- `rope_parameters` refuses a negative section and a `rope_dimension_count` past a head, as §4 says;
  it does not check `n_rot >= 2`, `n_rot % 2 == 0`, or `sections` summed ≤ `n_rot / 2`, which
  `ops/rope.zig:43-51` asserts. A config that breaks those would stop the process rather than
  return an error. Not asked for by the plan, unreachable from this model's config, and no test
  input in the tree can reach it; recording it so T-139 knows where the assertions live.
- Round 3's own mutation run died once on "the tests fail without any mutant" under host memory
  pressure (52 GB of 61 GB used here) and passed on the identical re-run; the fitness table's
  mutation columns are from the gate's pass, and the suite is green — my control build in this
  session confirms it.