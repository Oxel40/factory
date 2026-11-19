VERDICT: APPROVE

Both round-1 blocking items are closed, and closed in the way the feedback specified. Nothing else
changed: `git diff HEAD -- src tests bench build.zig build.zig.zon` is 17 insertions and 4 deletions
in `src/gguf/tensor_info.zig` only; the cumulative diff touches `tensor_info.zig` and the 4-line
reachability block in `src/main.zig`, exactly the plan's two files. No test was deleted or weakened,
no public surface added.

**Round-1 item 1 (`:481`, the untested "division before the multiply") — closed, verified.** The new
`wrap` case (`{element_count_max, element_count_max}`, true product 2^90) is the case that
distinguishes the two forms. I re-ran the round-1 mutant in a scratch copy of the *round-1* tree
(`git archive HEAD` at the pre-round-2 commit, cap replaced by
`product *= dimension; if (product > element_count_max) …`): all tests pass, the mutant survives.
The same mutant in the round-2 tree dies with `panic: integer overflow`. That is the exact
difference the feedback asked for, and it is the difference between reporting a corrupt info as
corruption and crashing the process on it. Traced by hand: dim 0 = 2^45 passes
`dimension > element_count_max / product` (2^45 > 2^45 is false), `product` becomes 2^45, dim 1 is
refused by `2^45 > 2^45 / 2^45 == 1`, and the `errdefer` rewinds to 0, which the case's second
assertion pins. The inclusive boundary is pinned too: `>` → `>=` in that guard now fails
(`test 55 pass, 1 fail`).

**Round-1 item 2 (`:137`, the postcondition restating the guard above it) — closed.** The loop is now
`for (dimensions[dimension_count..]) |dimension| assert(dimension == 1);`, over the slots the reads
cannot reach. It is live, not a tautology: changing its expected value to `0` panics
(`reached unreachable code`), and it catches a real off-by-one — `for (0..dimension_count)` →
`for (0..info_dimensions_len)` is killed *even with `parse`'s `info_size` assert also deleted*, so it
pins the spare-slot contract independently. The round-1 form could not fire at all; this one can.

**Check 2 (correctness), re-derived rather than trusted:** Q4_K `[2560, 512]` = 10 blocks × 144 B ×
512 = 737,280; IQ3_S `[2560, 640, 512]` = 10 × 110 × 327,680 = 360,448,000; `element_count` =
838,860,800; `row_bytes(.q8_0, 2^45)` = 2^40 × 34 = 37,383,395,344,384 and `maxInt(u64) /` that =
493,447 with `row × 493,448 > maxInt`, so the `factor_max` boundary pair is right; `maxInt(u64) -
4096 ≡ 4095 (mod 4096)`, so `data_start(top, 4096) == top + 1`; `info_size` = 8+10+4+16+4+8 = 50 =
the asserted `written`. Every loop is bounded (≤ 4 iterations); no allocation; every error handled;
no `usize`.

**Check 4 (metric gaming), kill evidence — scratch copies, one implementation mutant restored per
run, `zig build test`:** 18 of 21 mutants die.

| mutant | outcome |
|---|---|
| multiply-first product cap (`:131`) — the round-1 blocker | **killed** (was surviving in round 1) |
| cap `>` → `>=` (exclusive at the limit) | killed |
| cap per dimension, not on the product | killed |
| `@splat(1)` → `@splat(0)` | killed |
| spare-slot loop expects 0 (liveness) | killed |
| `read_dimensions` always reads 4 dimensions | killed |
| …same mutant with `parse`'s `info_size` assert also deleted | killed (new loop alone) |
| zero-dimension guard removed | killed |
| `errdefer` rewind removed / rewinds to 0 | killed, both |
| offset alignment guard removed | killed |
| count guard removed / moved after the reads | killed, both |
| offset validated before the type id | killed |
| `byte_count` loops `dimensions[0..]` (row twice) | killed |
| `byte_count` factor guard removed | killed |
| `data_start` pads at remainder 0 / rounds down | killed, both |
| `data_start` precondition `<=` → `<` (liveness) | killed |
| test helpers write dimensions / type id big-endian | killed, both |
| delete the spare-slot loop | survived (behaviour-neutral by construction; see Nits) |
| delete `element_count`'s `dimension_count <= max` precondition | survived (same) |
| `byte_count` guard `>` → `>=` | survived (see Nits) |

`zig build test` passes (56 tests, up from 42, none removed); `zig fmt --check` clean; longest line
98 columns; `parse` 40 lines.

## Nits (non-blocking)

1. `src/gguf/tensor_info.zig:166` — `byte_count`'s factor guard `bytes > maxInt(u64) / factor`
   survives a `>=` mutation: `maxInt/493_447` = 37,383,435,452,459 > `row`, so the `fits` case cannot
   tell the two apart. The false-positive band is a byte total within `factor` of `maxInt(u64)`, which
   no real tensor reaches, so this is not worth a case; note it so a later task does not read the
   `factor_max` pair as pinning the comparison form.
2. `:137` and `:146` — deleting the spare-slot loop, or `element_count`'s
   `dimension_count <= dimension_count_max` precondition, changes no test outcome. Both are live
   guards (each fires when its own expectation is flipped), and asserting programmer contracts is
   what TigerStyle asks for, so keeping them is right; they are simply not exercised by data.
3. `:143` — `element_count`'s doc says a hand-built info past the limit "is the caller's bug", but
   `product` at `:149` is the unchecked four-way multiply: calling it on the `huge` info this file
   itself hand-builds at `:565` (`{element_count_max, element_count_max, 1, 1}`) panics with an
   integer overflow rather than tripping an assert. Unchanged from round 1 and harmless today; if
   T-009 hand-builds infos, give it a real bound then.
4. `parse` uses an inferred error set, so its five validation tags
   (`InvalidDimensionCount`, `ZeroDimension`, `MisalignedTensor`, plus the inherited
   `TooManyElements`/`UnsupportedTensorType`) are named nowhere in one place, unlike
   `header.zig:20`/`metadata.zig:25` (though `tensor_type.zig` matches `parse`'s form). The task text
   specifies `!TensorInfo`, so this is the plan's call, not the implementer's; worth a line in T-007
   where the caller has to name them.
5. Carried from round 1 and outside these paths: `alignment == 0` is an `assert` here on a
   file-derived value, and T-007 owns refusing it. Put that in T-007's task text so the precondition
   is not inherited silently.
