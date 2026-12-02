# T-135 round 1 — evaluation

VERDICT: APPROVE

Measured in this session, in writable copies of `src tests build.zig build.zig.zon` under
`$TMPDIR` (never in the read-only worktree): a clean copy runs `31/31 steps succeeded`,
`843/843 tests passed`.

## 1. Plan conformance

All five §6 steps are present: `quantize_q8_0` and its unit tests (`src/quant/q8_0.zig`),
`nearest_int` + `quantize_q8_k` and its unit tests (`src/quant/q8_k.zig`, new), registration of
`q8_k.zig` in `src/quant.zig`'s test block, the re-exports from `src/quant.zig` (+5) and
`src/ops.zig` (+4) — the plan's exact line budgets — and the one golden test (§7) plus its
`quant_row_bytes_max` helper constant. Every plan-named test exists, with the two shortenings the
plan itself records (plan.md:198-200). Diff is 6 files: the four `src/` files of §3,
`tests/golden/matvec_test.zig`, and 3 appended lines in `tests/equivalent_mutants.jsonl`. No golden
file, README or generator touched, no new `TensorType`/`row_bytes`, no allocation, no `ops` change —
the report's "nothing else departs" is true against the diff.

Two additions beyond §7's lists, both test-only and both strengthening the acceptance evidence:
`nearest_int rounds a half to the even neighbour and leaves a whole number alone`
(`src/quant/q8_k.zig:301`) and `the f16 scale is rounded, and the block's largest value still
reaches 127` (`src/quant/q8_0.zig:328`). Not scope creep worth a round.

## 2. Correctness

Traced against the reference (`ggml-quants.c`, read this session):

- Q8_K: `amax`/`max` scan is `ax > amax` strictly, keeping the signed element ✓; `iscale =
  -127.f/max` ✓; sums are read back from the **stored** (clamped) bytes in groups of 16 ✓; `d =
  1/iscale` written as the f32 at byte 0 ✓ — which for `max = -5.0` is positive `0x3D21_4285`, and
  the shipped test pins exactly that. Block stride, `quants_at = 4`, `sums_at = 260`, little-endian
  `i16` sums all match `block_q8_K`.
- Q8_0: `d = amax/127`, `id = d ? 1/d : 0`, `GGML_FP32_TO_FP16(d)` at the front, `roundf(x*id)` per
  byte ✓, with `@round` (ties away from zero) rather than `nearest_int` — measured: `@round` gives
  `0.5→1, 2.5→3, -2.5→-3` where `nearest_int` gives `0, 2, -2`.
- The unported `MIN(127, v)` clamp: unreachable, confirmed by bound (the largest magnitude element
  gives `|fl(fl(-127/L)·L)| ≤ 127·(1+2⁻²³)² < 127.5`, and every other element is smaller), and the
  70 golden rows (70 Q8_K blocks, 240 Q8_0 blocks) pass the checked `@intCast` in Debug.
- State over time: `amax`, `largest`, `reciprocal`, `largest_quant` are all re-declared inside the
  block loop, and every index carries `base` — my `base`-drop plant in the sums loop fails 2 tests.
  Loops are bounded by `@divExact(x.len, …)`; both guards run before any byte is written.
- Zero block: the reference is `if (!amax) { d = 0; memset(qs, 0, QK_K); continue; }` — it zeroes
  the 256 quants and leaves `bsums` as found. The Zig writer zeroes all 292 bytes. The deviation is
  real, measured, and plan-revised (§7's `Revised during the build` note); no golden block has
  `amax == 0`, since all 700 golden block windows match byte for byte.
- Acceptance items: all-zero block (both formats), largest magnitude negative (both), values that
  round to exactly ±127 (`0x7F`/`0x81` bytes pinned), non-whole-block and wrong-buffer refusals with
  the buffer untouched — all present and pinning the *error identity*, not just "an error".

## 3. Mutants (all counts from runs in this session)

Gate: 69 planted on the changed lines, 66 killed (21 of them by not compiling), 0 surviving, 8 lines
in `/// Test helper` bodies that no operator reaches. The footer is informative (45 killed by
behaviour), so the `no-surviving-mutants` gate carries weight this round.

Hand plants the operators cannot reach — 13 in Zig, 10 killed:

| plant | result |
| --- | --- |
| `q8_k` stored scale `1.0/reciprocal` → `largest/127.0` (mathematically equal, one ulp apart) | KILLED, 8 tests |
| `q8_k` `nearest_int(reciprocal*value)` → `@intFromFloat(@round(...))` | KILLED, 1 test (the tie test) |
| `q8_0` drop `@round` (truncate) | KILLED, 6 tests + crash |
| sums i16 endianness, **both** write and read-back assert → `.big` | KILLED, 8 tests |
| sums group base: `base + quants_at + …` → drop `base` | KILLED, 2 tests |
| test helper `stored_sum` offset `group` → `group + 1` | KILLED, 6 tests |
| test helper `stored_quant` offset `index` → `index + 1` | KILLED, 6 tests |
| `q8_0` guard error `NotBlockAligned` → `SizeMismatch` | KILLED, 1 test |
| `q8_k` size-guard error `SizeMismatch` → `NotBlockAligned` | KILLED, 1 test |
| `q8_k:86` scan `>` → `>=` | KILLED, 3 tests |

The three claimed equivalents were re-planted and all three survive (whole tree green), and the
reasons hold: each branch assigns the operand it compares, `@abs` is exact so a magnitude tie
re-assigns the identical `f32`/`u8`, NaN never wins either comparison, and the only reader of
`largest_quant` is the paired `assert`. The contrast the claims lean on — the Q8_K scan at
`q8_k.zig:86`, which assigns *both* the magnitude and the signed element — is killed by the
`-127.0`-then-`127.0` fixture, so the equivalence boundary is drawn in the right place.

Golden plants: `tests/golden/ops/matvec.bin` is **unchanged** this round, so the tool's
`golden-byte` operator never touched it and the new byte-for-byte test had no golden evidence. I
flipped two bytes in a copy: case 0's Q8_K `vec_dot` section, block 0 quant 10 (`0xBC → 0xBE`) and
block 9's sum byte 3 (`0xFE → 0xFF`). Both fail
`the two quantizers write each matvec case's vec_dot section byte for byte`. Scale, quants **and**
sums are therefore pinned by the goldens, and the test's counters (`7 / 3 / 3` cases,
`widest_row + 1 == quant_row_bytes_max`, the `0xFF` after each row) mean a walk that quantized
nothing cannot pass.

## 4. Metric gaming

No vacuous asserts: the read-back `assert`s fire under a single-sided endian edit (they only stay
silent when both sides are flipped, which my plant did and the tests then caught). The
`magnitude <= 127` loop in `q8_0.zig`'s first test is the weakest line in the diff — it cannot fire,
since the byte is read back from the `i8` that was stored — but every preceding
`expectEqualSlices` already pins the whole 34 bytes, so it is noise, not a fake. Tests assert real
behaviour on invalid input and limits (31/33 elements, 33/35 bytes, 255/257 elements, 291/293/584
bytes, empty row with a 34-byte buffer). No function split to dodge the length cap; longest new
function is 62 lines.

## 5. Deviations audit

Grepped all five against `plan.md`, with the lines I checked:

- **D1** cites §4 for "a block whose largest magnitude is 0 stores a zero scale and zero quants,
  exactly as ggml's `_ref` does". §4 has no such sentence — it says "all-zero block writes 292 zero
  bytes and moves on", i.e. it already dictated what shipped. The §7 half of the citation is real
  (plan.md:179 "scale, quants and sums all zero") and the underlying reference fact is true (I read
  the `if (!amax)` branch: `qs` only). Substance fine; the §4 quote is a paraphrase.
- **D2** cites §7 plan.md:168-169 ("256 values with `largest = 127.0`: the four scale bytes pinned
  by bit pattern") — real. Its measured facts reproduce: `1/(-127/11) = 0xBDB162C5` vs
  `-(11/127) = 0xBDB162C6`, and the test pins the first. Without the switch to 11.0 the byte assert
  would have pinned nothing, so this deviation is a strengthening.
- **D3** cites plan.md:198-200 — real, and the plan itself carries the shortening.
- **D4** cites plan.md:207 ("into a buffer prefilled with `0xFF`") — real; the added capacity pin is
  justified by the `limit` plant on `2920 → 2921` that the report says survived until pinned.
- **D5** cites "§3's row for the test helpers" — §3 (the Files table) has no such row, and §7's
  plan.md:161-163 already names exactly the shipped helpers (`stored_quant`/`stored_sum`/
  `stored_scale_bits`, `block_scale`/`block_quant`). So D5 is not a deviation at all; the shipped
  names are the plan's. Harmless (nothing out of scope follows), but it is a false line in the
  record.

**Unlisted deviation** (record, not code): plan §7 plan.md:187-189 drafts
`a Q8_K block whose largest magnitude is negative stores a negative scale` with "the scale's sign
bit is set … a positive element of the same magnitude quantizes below 127". The shipped test
(`src/quant/q8_k.zig:230`) renames it to "stores the scale of that magnitude" and asserts the
opposite: scale `0x3D21_4285` positive, and `±5.0` quantizing to `-127`/`+127`. The shipped code is
right — the reference stores `y[i].d = 1/iscale` with `iscale = -127.f/max`, so the sign is the
element's negated — and the plan is wrong. Similarly §7 drafts the Q8_0 negative-magnitude fixture
from `amax = -127.0`; the shipped fixture uses `-5.0/4.0/4.5`, which gives a non-trivial f16
(`0x290A`) instead of `1.0`. Both changes improve the tests, but neither appears under
`## Deviations from the plan`, and the false plan sentence will be read by T-136/T-137 as settled
fact.

## 6. Notes (no action requested)

- `assert_density` reads 2.0087 against the `>= 2` floor: roughly four asserts of headroom for the
  whole tree. Nothing in this diff should lose an assert; the `if (scale == 0.0)
  assert(largest_quant == 0)` half at `src/quant/q8_0.zig:101` can never fire (no input gives a
  zero-scale block a non-zero quant), but it is plan-dictated as the pair to the `else` half, which
  has teeth, so keeping it is the right call.
- The report's "not run" concern is accurate: the two writers have never been compiled by LLVM
  (`ReleaseFast`/`ReleaseSmall`), and I did not build them either. Nothing here is
  `runtime_safety`-dependent, so this is T-138's problem, not this round's.
- The `nearest_int` window assert (`q8_k.zig:52`) is the reference's own `GGML_ASSERT`, so a
  non-finite row panics rather than corrupts; no product path feeds either writer yet.
- Facts I re-measured rather than copied from the plan: `1/(-127/11)` vs `-(11/127)`; the Q8_K scale
  for `max = -5.0` (`0x3D21_4285`); `fl(127.5/127) = 0x3F808102`, its reciprocal `0x3F7EFEFF`
  (equal to `fl(127/127.5)`, not above it), and the largest product `0x42FE0000` = exactly `127.0`;
  `@round` vs `nearest_int` tie tables; the 13 matvec cases' framing (7 × 2920-byte Q8_K rows, 3 ×
  2720-byte Q8_0 rows, 3 untouched) reproduced by walking the golden file independently.

## Nits (non-blocking)

- `src/quant/q8_0.zig:70-71` — the public doc comment carries a duplicated dangling fragment: "…do
  not share a rounding step. A block of no" then "A block of no magnitude needs no branch of its
  own…". Delete the first "A block of no" so the sentence reads "…rounding step. A block of no
  magnitude needs no branch of its own: its scale and quants are all 0."
- `src/quant/q8_0.zig:270-271` — "Q8_K signs its scale by the element and would answer the other
  byte here" is false, and it is the same confusion the plan's §7 line 187 has. Measured:
  `quantize_q8_k` on this fixture (`largest = -5.0`) stores `0x3D21_4285`, whose sign bit is clear,
  because the stored scale is `1/(-127/largest)` = `-largest/127` — the element's sign *negated*, as
  `src/quant/q8_k.zig:231-232` correctly says. Replace the sentence with the real contrast (Q8_K
  stores an f32 signed `1/iscale` at the block's front, not the f16 of `amax/127`), or delete it.
- `src/quant/q8_0.zig:329-331` — the stated mechanism is measured false for the code as written:
  the reciprocal is taken from the **f32** scale (`0x3F808102`), giving `id = 0x3F7EFEFF`, equal to
  `fl(127/127.5)` and not "a little over" it, and the largest product is exactly `127.0`
  (`0x42FE0000`), not "a little over 127". Only a variant that inverted the *stored f16* answers
  127.00389. Reword to what the code does — the f16 `0x3C04` (1.00390625) is below `amax/127`, and
  the block's largest product is exactly 127 — keeping the true conclusion that no quant needs a
  clamp.
- `src/quant/q8_k.zig:3-4` — "16 signed sums, each one group of 16 quants added up, which is what a
  dot that sums 256 products in one `i32` keeps its partial results in" misstates what the sums are
  for: in the reference's Q8_K dots they are multiplied by the *other* operand's per-sub-block
  scale/min (`ggml-quants.c`: `sumi += y[i].bsums[j] * mins[j/2]`, `summs += y[i].bsums[j] *
  (sc[j] >> 4)`), not accumulators the dot keeps its partial results in. Drop that clause (or state
  the min/scale compensation) — the T-136 dot implementer is this sentence's reader.
