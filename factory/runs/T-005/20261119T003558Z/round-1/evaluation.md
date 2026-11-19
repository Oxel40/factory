VERDICT: REVISE

The module is correct: I re-derived every number in it (Q4_K `[2560,512]` = 1440 × 512 = 737,280;
IQ3_S `[2560,640,512]` = 1100 × 640 × 512 = 360,448,000; `maxInt(u64) / row_bytes(.q8_0, 1<<45)`
= 493,447, so the boundary pair 493,447/493,448 is right; `maxInt(u64) - 4096 ≡ 4095 (mod 4096)`,
so `data_start(top, 4096) == top + 1`), traced one parse byte by byte (name prefix 0..8, name
8..18, count 18..22, dims 22..38, id 38..42, offset 42..50 = `written` = 50), and killed 19
mutants in a scratch copy. Nineteen minus one of the nineteen behavioural mutants die. The one
that survives is the plan's central safety claim, so the round cannot be approved yet.

The three plan deviations the implementer flagged are all correct and minimal: `493_297` really
does fit (`maxInt(u64)/row = 493_447`), rounding `4097..4111` *up* really gives 4112, and infos
with non-1 spare slots really do trip `assert(declared == product)` rather than return a product.
Fixing the plan's arithmetic in the code and flagging it is the right call.

1. **`src/gguf/tensor_info.zig:130` — the "division before the multiply" ordering is untested, and
   all 56 tests pass on an overflow-prone implementation of it.** Replace the cap with the
   multiply-first form in a scratch copy:

   ```zig
   product *= dimension;
   if (product > element_count_max) return error.TooManyElements;
   ```

   and `zig build test` passes. The existing cases cannot tell the two apart: `{element_count_max
   / 2 + 1, 2}` and `{element_count_max + 256}` both have products that fit a `u64`, so the
   multiply-first form gives the same `error.TooManyElements`. Add to the test at
   `src/gguf/tensor_info.zig:451` (after the `over_limit` case at :471) one case whose product is
   past `maxInt(u64)`, not merely past the limit —

   ```zig
   // A product past u64, not merely past the limit: a cap that multiplied first would overflow
   // here instead of refusing.
   const wrap = [_]u64{ element_count_max, element_count_max };
   written = write_info(&buffer, "k", &wrap, 12, 0);
   cursor = Cursor{ .bytes = buffer[0..written], .position = 0 };
   try std.testing.expectError(error.TooManyElements, parse(&cursor, 32));
   try std.testing.expectEqual(@as(u64, 0), cursor.position);
   ```

   Verified in a scratch copy: the shipped implementation returns `error.TooManyElements` for it,
   and the multiply-first mutant dies with `panic: integer overflow`. That is the difference
   between a corrupt tensor info being reported as corruption and crashing the process (UB in a
   ReleaseFast build) — the same class of hostile-input overflow `cursor.zig`'s `read_string`
   refuses "before any advance" for. The file's doc comment (`:9`) and `read_dimensions`' own doc
   (`:117`) both claim this property; nothing pins it.

2. **`src/gguf/tensor_info.zig:134` — `for (dimensions[0..dimension_count]) |dimension|
   assert(dimension >= 1);` restates the guard four lines above over the same slots.**
   `dimensions[0..dimension_count]` is exactly the range the read loop at :127..:133 wrote, and
   each of those values was already refused if it was 0 at :129; the plan's justification ("it
   also covers slots the loop never touched") is false for this range. Deleting the loop changes
   nothing (measured: the tests still pass), which is the test for a non-firing assertion. Either
   delete it — the spare-slot contract is already paired at `:111` (`parse`) and `:144`
   (`element_count`), and the `@splat(0)` mutant dies to both — or move it to the range the reads
   never touched, `for (dimensions[dimension_count..]) |dimension| assert(dimension == 1);`, which
   pins the contract independently of the per-read guard.

Both items are inside the plan's files and touch no public surface; everything else is good and
should stay as it is.

## Kill evidence (scratch copy, implementation mutated, one mutant restored per run)

| mutant | outcome |
|---|---|
| multiply-form product cap (`:130`) | **SURVIVED** — item 1 |
| postcondition loop deleted (`:134`) | **SURVIVED** — item 2 (behaviour-neutral by construction) |
| `element_count` returns `declared` instead of `product` | survived (equivalent under the spare-slot contract) |
| `dimensions[index] = dimension` moved before the guards | survived (equivalent; the `errdefer` rewinds) |
| `errdefer` rewind removed | killed |
| rewind to `0` instead of `before` | killed |
| `@splat(0)` instead of `@splat(1)` | killed |
| cap applied per dimension, not to the product | killed |
| row priced after multiplying the dimensions in `byte_count` | killed |
| `byte_count` looping `dimensions[0..]` (double-counting the row) | killed |
| `byte_count` factor overflow guard removed | killed |
| `offset % alignment` guard removed | killed |
| `ZeroDimension` guard removed | killed |
| dimension-count guard moved after the reads | killed |
| offset validated before the type id | killed |
| `info_size` missing the `name.len` term | killed |
| `read_dimensions` always reading 4 dimensions | killed |
| `data_start` padding `alignment - remainder` even at remainder 0 | killed |
| `data_start` rounding down instead of up | killed |
| test-helper endianness flipped (u32 id, u64 dimension) | killed, both |

Limit constants are pinned against drift too: lowering `element_count_max` breaks the comptime
`assert(element_count_max == gguf_tensor_type.row_elements_max)` in the `byte_count` test; raising
it breaks the comptime `assert(element_count_max <= row_elements_max)` at `:54`.

## Nits (non-blocking)

- `parse`/`data_start` take `alignment` as an `assert` precondition while the value is file-derived
  (`general.alignment`). That is the plan's decision and T-007's stated responsibility, and the
  module comment says so — but nothing here enforces the caller's half, and the round-1 report
  flags it too. Worth a line in T-007's task text so it is not inherited silently.
- `element_count` (`:141`..`:153`) documents that a hand-built info past the limit
  "is the caller's bug",
  yet has no precondition assert pinning that, while this same file hand-builds infos whose
  product exceeds `u64` (`huge` at :538, the `TooManyElements` case at :511). Calling
  `element_count` on one of those panics with an integer overflow instead of tripping an assert.
  Prose-only is fine today; if T-009 hand-builds infos, the plan should give `element_count` a real
  bound rather than a comment.
- `assert(offset % 32 != 0)` (`:381`) and `assert(count < 1 or count > dimension_count_max)`
  (`:346`) restate the literals a few lines above and the following `expectError` would fail
  anyway. Harmless negative-space documentation, but they are the weakest asserts in the file.
- `byte_count` handles a zero `dimensions[0]` by returning 0 and a zero other dimension by
  asserting. Plan-specified and tested (`:551`), just an asymmetry a reader will ask about.
