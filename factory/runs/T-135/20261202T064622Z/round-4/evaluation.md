VERDICT: REVISE

Round 4 changed no product line, so I judged the product of rounds 1-3 again, with the mutation
gate now actually run. The gates and the tool's mutants are clean, the Q8_K port matches
`quantize_row_q8_K_ref` line for line (I re-read the reference: `iscale = -127.f/max`,
`y[i].d = 1/iscale`, and `nearest_int`'s `4194303.f` / `12582912.f` / `0x007fffff` / `0x00400000`
all match `src/quant/q8_k.zig:54-59`), the golden byte-for-byte test is real, and the one claimed
equivalent mutant holds. One hand plant the operators cannot reach survives, and it lands on the
one thing this task exists to guarantee: ggml's order of operations. Measure everything below in a
copy of `src tests build.zig build.zig.zon` under `$TMPDIR`; `zig build test` in the read-only
worktree is not evidence.

1. **`src/quant/q8_0.zig:97` — the form of the reciprocal is unpinned: a reassociated
   implementation passes all 688 tests.** Plant the algebraically equal, bitwise different form:
   `const reciprocal: f32 = if (scale == 0.0) 0.0 else scale_limit / largest;` (i.e. `127/amax`
   instead of ggml's two-step `1.0f / (amax/127.0f)`). In my copy of this tree `zig build test`
   exits **0** — green, including the golden byte-for-byte test over the three Q8_0 cases
   (80 blocks each). No mutant operator reaches it: the tool replaces an operand with another
   name or a literal, never reassociates a division. The reference does the two-step
   (`ggml-quants.c`, `quantize_row_q8_0_ref`: `d = amax/127.0f; id = d ? 1.0f/d : 0.0f`), and the
   plan §4 dictates it ("`reciprocal = if (scale != 0) 1.0/scale else 0.0`"), so the shipped line
   is right and only the pin is missing.
   Fix: add a Q8_0 block whose bytes differ between the two forms, and pin it to the shipped
   direction. Fixtures I measured against the shipped function (not arithmetic — I called it, both
   ways, with `zig run` against the copy):
   - 32-element row, all zero except `[0] = @bitCast(@as(u32, 0x4164_5652))` (14.271074, the
     widest, prices the scale) and `[1] = @bitCast(@as(u32, 0x3E2C_99F1))` (0.16855599). Shipped:
     scale bytes `31 2F`, `blocks[3] = 0x02`. Mutant: same scale bytes, `blocks[3] = 0x01`.
   - Same shape with `[0] = 0x4166_BDFB` (14.421382), `[1] = 0x3ECB_7D36` (0.39743966): shipped
     quant `0x04`, mutant `0x03`.
   - One where the mutant rounds the *other* way, so the test cannot be satisfied by a symmetric
     slack: `[0] = 0x4637_D33C` (11764.809), `[1] = 0x4416_88B2` (602.13586): shipped `0x06`,
     mutant `0x07`.
   Put one of these in `src/quant/q8_0.zig` — either a second block inside
   `test "a Q8_0 block is an f16 scale and 32 quants priced by the block's own maximum"` (which
   already asserts each quant byte against a literal table) or its own test block — and assert the
   quant byte as a literal plus the two scale bytes, with the buffer prefilled `0xFF` as the
   neighbouring tests do. Do not touch `quantize_q8_k`: I planted the same class there
   (`write_scale(..., 1.0/iscale)` → `write_scale(..., -signed_max / scale_limit)`, and
   → `largest / scale_limit`) and both were killed by the golden test and by the Q8_K unit tests,
   so that side is pinned.
   Headroom, measured on this tree: comment ratio is 9867/32689 = 0.3018, and 243 comment-only
   lines can be added before the 0.307 ceiling, and `tests` only grows — this item cannot breach a
   gate.

2. **`src/quant/q8_0.zig:19` — a false comment about the boundary the assert just below it
   covers.** `//! block times the reciprocal of the block's own scale never passes 127, so a
   quant fits a byte.` The product *does* pass 127: over 621 415 sampled block magnitudes
   (`@bitCast(rand u32 & 0x7F7F_FFFF)` in `[1e-6, 1e6)`, `zig run`), `amax * (1.0/(amax/127.0))`
   exceeded 127.0 in **136 932 (22.04%)**, with worst excess `0.0000076293945` — one f32 ulp of
   127. What never passes 127 is the *rounded* product, which is what
   `src/quant/q8_0.zig:102` asserts. Rewrite the sentence to say that (e.g. `... never rounds past
   127`), and keep it one sentence; the plan §4 words this correctly ("`assert(quant >= -127 and
   quant <= 127)` on the rounded product (which is why the reference's cap never caps)").

## Plants this session (this round only, in a copy under `$TMPDIR`, one build per bash call)

Baseline in the copy: `zig build test -j4` exit 0 (52 s cold, then `31/31 steps succeeded`).

| plant | file:line | result |
| --- | --- | --- |
| `1.0/scale` → `scale_limit/largest` (reassociated reciprocal) | q8_0.zig:97 | **survived — exit 0, no test failed** (item 1) |
| stored scale `1.0/iscale` → `largest/scale_limit` | q8_k.zig:116 | killed (golden + 3 unit tests) |
| stored scale `1.0/iscale` → `-signed_max/scale_limit` | q8_k.zig:116 | killed (golden test) |
| `iscale = -scale_limit/signed_max` → drop the `-` | q8_k.zig:100 | killed (5 tests + golden) |
| magic constant `12582912.0` → `12582913.0` | q8_k.zig:56 | killed (5 tests + golden) |
| `- 0x0040_0000` → `- 0x0040_0001` | q8_k.zig:58 | killed (5 tests + golden) |
| sums read `quants[group*sum_elements+part]` → `quants[part*sum_elements+group]` | q8_k.zig:111 | killed (3 tests) |

6 of 7 hand plants killed; the survivor is item 1. I judged the round-2 `>`/`>=` claim (see
below), so the survivor count for this round is 1 hand plant plus 0 tool mutants.

## Judged

- **The one equivalent-mutant claim** (`tests/equivalent_mutants.jsonl`, q8_0.zig:94,
  `>` → `>=`): **accepted**. The assignment writes the value the guard just compared, so a tie
  writes what is already there; a NaN never reaches the compare because `isFinite` answers
  `NotFinite` on the line above; and unlike Q8_K no signed partner changes owner. No input tells
  them apart.
- **Mutation footer of `round-4/fitness.md`:** 76 planted, 75 killed, 19 rejected by the build
  (they count for nothing), 1 claimed equivalent — every planted mutant is accounted for, so the
  `no-surviving-mutants` gate is informative this round, unlike the T-051 footer case.
- **Deviation audit — all four items of the round-2 record, grepped against the current
  `plan.md` (192 lines).** Deviation 1's "§4 line 130" and "Appendix A", Deviation 2's "§8 line
  750", and Deviation 4's "Appendix B" cite text this `plan.md` does not contain: `grep -n
  "Appendix" plan.md` answers nothing, §4 is lines 44-93 and §8 is 164-186. The *substance* of
  Deviation 1 is now in the plan — §3 line 39 "Revised during the build: `src/ops.zig` also gains
  the two re-exports" — so the `src/ops.zig` re-exports in this diff are planned, not
  out-of-scope. Deviation 4's arithmetic is wrong about the tree: `git show
  8d4822ffcee8:src/quant/q8_0.zig | grep -c '^test '` answers **3** and `grep -c '^test '
  src/quant/q8_0.zig` answers **9**, not "10 at the task base and 16 now"; +6 is exactly §7's six
  Q8_0 unit blocks, and the diff adds exactly those six names. The false numbers live in the run
  record, not in a file an implementer may edit, so they are not a nit.
- **Scope:** the diff is §3's six paths plus `tests/equivalent_mutants.jsonl` (append-only,
  allowed). Nothing else. No SIMD, no allocation (`allocation_sites` 14, unchanged), no
  `gguf/tensor_type.zig` change, no golden file change.
- **Acceptance:** all-zero block, negative largest magnitude, values rounding to ±127, and a
  non-whole-block refusal are each covered by a named test in both files, with literals on both
  sides of the `ScaleNotFinite` boundary (1e-37 refused, 1e-36 written, expected bits written as
  literals `0x8055_BD8E`, `-2032`) and "every refusal wrote nothing" sweeps over a `0xFF`-prefilled
  buffer. I checked `sums_want` (-112, -32, 48 … -256) and the `group_quant` table by hand against
  the fixture: they are right, and `0x3D81_0204` is f32 8/127. The all-zero Q8_K branch zeroes the
  sums where the reference `memset`s only `qs`; the plan §2 dictates that and the test pins all 292
  bytes.
- **Correctness:** no overflow anywhere (16 × 127 = 2032 ≤ `maxInt(i16)`, comptime-asserted),
  `@intFromFloat` cannot trap (the product exceeds 127 by at most one ulp, so the rounded value is
  ≤ 127), `nearest_int` is bit-identical to the reference, `largest`/`signed_max` reset per block
  and the two-block test proves state does not leak, and `if (scale == 0.0)` matches the
  reference's `id = d ? 1/d : 0` for a subnormal magnitude that underflows the scale to zero.

## Nits (non-blocking)

- None

## Notes

- `comment_ratio` headroom measured this session: 9867 commented / 32689 non-blank = 0.3018; the
  ratio crosses 0.307 only after ~243 additional comment-only lines. Not a risk for item 1.
- The plan §2 scratch claim that Zig `@floatCast` and `ggml_compute_fp32_to_fp16` agree is
  consistent with the reference I read (`ggml-quants.c`: the `shl1_w > 0xFF000000` NaN/saturation
  path returns `0x7E00`, and finite overflow falls through the exponent-bias trick to ±inf, which
  is what `@floatCast` gives). It cannot be exercised here because `error.NotFinite` refuses every
  non-finite input, and the stored f16 scale is pinned byte-wise by the goldens and by
  `0x0000`/`0x3C00`/`0x4000` literals in the unit tests.
- A gap I did not plant because the shipped code is right and the plan forbids new goldens: a
  magnitude so small that `largest/127` underflows the scale to `+0.0` (e.g. all elements
  `1.4e-45`) writes scale 0 and 32 zero quants, exactly as the reference does. Nothing in the tree
  names that input; it matches the reference, so I record it rather than file it.
