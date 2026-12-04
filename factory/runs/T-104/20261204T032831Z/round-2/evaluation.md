VERDICT: REVISE

1. **A buffer longer than the price is never refused, and the plan asks for that input.**
   `src/model/attention.zig:157` guards the carve with
   `if (@as(u64, memory.len) != total) return Error.BufferLengthMismatch;`, and the test at
   `src/model/attention.zig:643-646` only ever hands a run *shorter* than 47: `short: [42]f32`
   (5 short) and `long: [44]f32`, which is 3 short of 47, so its name is false as well as
   useless as a case. plan.md:155-156 asks for "`BufferLengthMismatch` for one value short and
   one long of each fixture's `total_elements`", and round 1's Deviation 5 claims "every refusal
   it names (`NoMemory`, `BufferLengthMismatch` one value short and one long, …) is still
   asserted" — that sentence is false, and it is the reason the gap is invisible in the approved
   record. Measured in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR`: mutating
   `!=` to `<` at `:157` leaves `zig build test` at **564/564 tests passed, exit 0** (the `negate`
   operator only generates `!=` → `==`, so the gate's `91 of 91 killed` never planted this). Do:
   hand `Buffers.from_slice` a 48-value run for `small` and a 72-value run for `wide`, both
   expecting `BufferLengthMismatch`, and rename the two short runs to say what they are
   (`[42]` four short of 47, `[44]` three short). I ran that fix in the copy without the mutant:
   564/564, exit 0; with the `!=` → `<` mutant: `test "Buffers carves exactly the run it was
   given"` crashes on `assert(cursor.at == memory.len)` (`:173`), exit 1. The four lines are
   feasible; they are the kill.
2. **A false value count in a comment.** `src/model/attention.zig:636` reads "the buffer holds 43
   values and the carve walks it in order". `small_shape.total_elements` is 47 — asserted at
   `:615`, and the same test asserts `out` starts 44 values in with 3 values of its own
   (44 + 3 = 47). 43 is the ten-view sum from before the `q_turned` view, the same stale-number
   class as the `40 960` this round fixed at `:123`. Say 47, or drop the count.
3. **The `step` doc comment still contains the stutter this round set out to fix.**
   `src/model/attention.zig:372-373`: "`cache` comes back with this token's back holding this
   token as one more row per KV head" is not a sentence, and it is the clause that states
   `step`'s one state change — what T-139 needs to get right. Write it plainly: "`cache` comes
   back with this token appended as one more row per KV head".
4. **Three asserts that restate a guard above them in the same function** (TigerStyle: an assert
   must pin something independent; name the edit above that would make it fire):
   `src/model/attention.zig:285` (`out.len == row_count and x.len == row_elements` after `:281-282`
   asserted exactly that, and a slice length cannot change across `matvec`), `:320`
   (`b.q.len + b.gate.len == s.q_columns` after `:305-306` asserted both halves and `q_columns ==
   2 * out_rows`), `:369` (`cache.keys.len % (cache.rows * width) == 0`, which the multiplication
   asserted at `:354` makes arithmetically impossible to fail), and `:427` restates `:391`.
   Delete at most those four; leave every cross-checking assert alone (`cursor.at == memory.len`,
   `total == s.total_elements`, `q_columns == 2 * out_rows`, the walk-bound asserts). Margin:
   round-2 `fitness.json` reports `density_asserts 1049`, `density_functions 516`, so the `>= 2`
   floor has 17 asserts of headroom and removing four leaves 1045/516 = 2.025.

## Round-1 feedback (audited)

Round-1 `feedback.md` carried one substantive item — `src/model/attention.zig:394 guard-swap
survives` — plus "The evaluator did not run". I re-planted that exact swap in a scratch copy:
`563/564 tests passed (1 failed)`, exit 1. The new case at `:1106-1120` (a full cache *and* a
mask of the wrong length, expecting `MaskLengthMismatch`, then `cache.written` still 1) kills it.
Addressed. The `rows == 0` guard is pinned (deleting it crashes `cache_elements prices the two
blocks and the score scratch`, exit 1), and the `40 960` comment is now the measured `47 104`:
from `app inspect` on the real shard (`embedding_length 2560`, `head_count 24`,
`head_count_kv 2`, `key_length = value_length = 256`), `parts_of` prices
`[12288, 6144, 6144, 6144, 512, 512, 256, 256, 6144, 6144, 2560] = 47104`, which matches the
implementer's paste exactly.

## Plan conformance and deviations

Diff against the task base touches exactly the two §3 files (`src/model.zig` +1,
`src/model/attention.zig` +1219); round 2 itself is +27/-7 in the one file. `src/cli/`,
`src/model/layer.zig`, `src/model/forward.zig` untouched, so `forward_layers` staying 36 is real.
All twelve test blocks match §7's names. I grepped every deviation citation:

- Round 2 Deviation 1: plan.md:158 "`rows` 0 refused" exists, and plan §4's
  `cache_elements(s: *const Shape, rows: u64) u64` has no error set, so the guard in the carve is
  the smallest honest reading. (`assert(rows >= 1)` is its own line, not the plan's; the sentence
  reads as if §4 wrote it.) The guard is not cosmetic: without it `Cache.from_slice(memory, s, 0)`
  reaches `cache_elements` and panics, so it converts a panic into `CacheLengthMismatch`, and
  together with `cache.rows >= 1` it makes `mask.len == 0` unreachable through `step`.
- Round 2 Deviation 2: true — `grep -n "40 960\|47 104" plan.md` finds nothing in the plan, and my
  own measurement above gives 47104.
- Round 2 Deviation 3, and round 1's Deviations 1-4: real. plan.md:135 names the shipped helper
  names; §4 carries the `Revised during the build:` note about `@memcpy` aliasing; §7 line ~186
  carries the "four drafted cases were not shipped as drafted" sentence; and
  `tests/golden/mrope_test.zig:489-493` does hold `freq_scale 1.0, ext_factor 0.0, attn_factor 1.0,
  beta_fast 32.0, beta_slow 1.0`, the five values the rope comment claims. Only round 1's
  Deviation 5 is false, and it is item 1 above.

## Mutants (planted this session, in a copy under `$TMPDIR`, one build per call)

Control: unmutated copy `zig build test --summary all` → `31/31 steps succeeded; 564/564 tests
passed`, exit 0. Then 16 hand plants (the tool's operators generate `!=` → `==` only, and plant
nothing in `/// Test helper` bodies or test bodies — round 2's footer says 17 helper lines skipped
and only the first 125 of 144 mutants ran, so 19 generated mutants were never attempted):

| plant | result |
|---|---|
| `:395-396` guard-swap (round 1's survivor) | killed, exit 1 |
| `:157` `!=` → `<` (Buffers length guard, one-sided) | **survived: 564/564, exit 0** |
| `:418-419` `cache.keys`/`cache.values` swapped in the `attention` call | killed, 4 failed |
| `:416-417` `b.q_turned`/`b.gate` swapped (both `out_rows` long) | killed, 4 failed |
| `:416` score with the unturned `b.q` | killed by the one test meant for it |
| `:223` `if (rows == 0) …` deleted | killed (crash), exit 1 |
| `:412` `cache.written += 1;` deleted | killed, 4 failed |
| `:358` cache row `(head*rows+written)` → `(written*rows+head)` | killed (1 failed, 2 crashed) |
| `:401` `dequantize_vector(mixer.k_norm, b.q_norm_weight)` | killed, 2 failed |
| `:513` `tensor_bytes` `.little` → `.big` (helper, unmutated by the tool) | killed, 6 failed |
| `:318` gate read from the query half of the interleaved row | killed, 2 failed |
| `:367` value row copied from `b.k` instead of `b.v` | killed, 4 failed |
| `:546` `tensor_of("attn_q.weight", 3, 8)` → `(8, 3)` (helper, equal product) | killed (5 crashed) |
| `:550-551` fixture `q_norm`/`k_norm` tensors swapped | killed, 2 failed |
| `:263` `rope_dimension_count > key_length` → `>=` (the at-boundary case) | killed, 1 failed |
| `:260` `section < 0` → `<= 0` (the fixture's legal 0 section) | killed, 2 failed |

15 of 16 killed. No new entry is claimed in `tests/equivalent_mutants.jsonl` and none is needed:
the one survivor is not equivalent, item 1 names the input that tells it apart.

I also read the code for the things no operator reaches. `step`'s guards run before any write, so
`written` and every view are unchanged on a refusal (the test pins `written`). The cache layout
`(head * rows + written) * width` is the layout `src/ops/attention.zig:86` walks
(`kv_base + row * elements` with `row_elements = mask.len * elements`), and `mask.len ==
cache.rows` is what makes those agree. `Cache.scores`'s comment ("the attention's weights of the
last query head") is true: `src/ops/attention.zig:82` reuses `scores[0..keys]` per query head, so
the last head's weights remain. The file's `comptime { _ = &step; }` anchor means the mixer is
analyzed, so nothing here is a declaration no test reaches.

## Nits (non-blocking)

- None

## Notes

- The `no-surviving-mutants` gate was **informative** this round (91 planted, 91 killed, and the
  footer reports 34 non-compiling and 125 of 144 attempted — not the vacuous `0 planted` case), but
  it cannot see one-sided comparison mutants: `fitness/analyzer/src/mutants.zig:160` maps
  `bang_equal` only to `==`. Item 1 is what that blind spot cost.
- `cache_elements` is `pub`, returns `u64`, and panics on `rows == 0` (`:246`). The implementer
  flagged this in Concerns and I am not ordering a fix: plan §4 dictates that exact signature, so
  changing the panic into an error is a plan decision, not an implementer edit. If T-139 calls
  `cache_elements` directly with a caller-chosen row count, that assert becomes a panic a caller
  can hand the product.
- The mutation pass is truncated at 125 of 144 generated mutants in both rounds. That is a tool
  ceiling (`MUTATION_BUDGET_S`), not a code finding; the 19 unattempted mutants are on lines this
  change did not write since round 1, and my 16 hand plants cover the helper lines the tool skips.
- The `app forward --check` numbers are unchanged because nothing calls the mixer yet (T-139
  wires it); the mixer's only exercise is the in-memory fixtures, which is what the task asks for.
