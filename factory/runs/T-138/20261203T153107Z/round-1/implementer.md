# T-138 round 1 — implementer

## Summary

`ops.matvec` now computes what ggml computes: the input vector is quantized once per call into
the format's ggml `vec_dot_type`, and the row is dotted with the ggml-style dots that T-136/T-137
landed, in caller-owned byte scratch, with nothing allocated inside the op. The old
dequantize-then-f64 loop is gone; dequantize stays only where the model still dequantizes whole
tensors (`gamma`, the conv kernel).

Measured, this session:

- Base at the task commit, in a `$TMPDIR` copy: `Build Summary: 31/31 steps succeeded; 875/875 tests passed`.
- Shipped tree: `zig build test --summary all` → `Build Summary: 31/31 steps succeeded; 878/878 tests passed`.
- `zig fmt src build.zig` clean; the fitness run reports `fmt_ok: 1`.
- Golden matvec test: every one of the 13 cases' rows equals the case's ggml half **bit for bit**
  (`expectEqual(@as(u32, 0), count_differences(rows, at.ggml))`), and the input row the op leaves in
  its scratch equals the case's `vec_dot` section byte for byte for all 13 formats. The exact half
  remains in the file as documentation: the bound test now compares the file's two halves
  (`at.ggml` against `at.exact`), and the op is asserted to answer that half on no row of any case.
- Real model, `app forward --check /home/erik/.local/share/factory/reference/m3` (whole output below):
  `layer 0 max_abs 1.4901161193847656e-8 rel_l2 7.955551070242233e-8` (base:
  `rel_l2 1.0235526084745088e-2`) and the route line
  `ffn 0 route 71x215x32x286x309x130x342x160x46x226 x 10 match`. Both acceptance clauses hold:
  `rel_l2 7.96e-8 <= 1e-3`, and the layer-0 route line says `match`.
- F16/BF16 conversion: Zig's `@floatCast(f32 -> f16)` is **not** ggml's conversion, measured against
  the ggml headers in a C reference over 1 000 000 random f32 bit patterns:
  `n=1000000 f16 port diffs=0 bf16 port diffs=0 @floatCast diffs=3518`.
  The shipped `quant/float.zig` ports `ggml_compute_fp32_to_fp16` and `ggml_compute_fp32_to_bf16`
  operation for operation, and the port answers 0 diffs over the same sweep.
- Mutation pass (prompt command, base `dd0cfd37587fe7676a0f5cd4df60e5b8af12f17c`), first run:
  `45 of 48 mutants killed`, three survivors — two in `src/ops/matvec.zig:59` (the Q8_K row price:
  `>` → `>=` at the limit, and the limit/alignment guard swap) and one in `src/quant/float.zig:138`
  (`bias < 0x7100_0000` → `<=`). After the pins below, the same command reports
  `50 of 51 mutants killed` and `No mutant survived`, with the one float.zig claim listed as
  equivalent. `bias` equal to the clamp's own value assigns that value back, so no input tells the
  two comparisons apart; the claim is in `tests/equivalent_mutants.jsonl`.

## Files changed

`git diff --numstat dd0cfd37587f` (product and tests only; the run's `task.md`/`orchestrator.md`
lines are the orchestrator's):

```
10	9	src/model/delta_net.zig
20	14	src/model/ffn.zig
10	8	src/model/layer.zig
1	0	src/ops.zig
235	65	src/ops/matvec.zig
2	1	src/ops/vec_dot_float.zig
2	1	src/ops/vec_dot_iq.zig
2	2	src/ops/vec_dot_k_quants.zig
2	1	src/ops/vec_dot_q8_0.zig
127	4	src/quant/float.zig
4	4	src/quant/q8_k.zig
1	0	tests/equivalent_mutants.jsonl
59	39	tests/golden/matvec_test.zig
```

- `src/ops/matvec.zig` — `matvec(out, tensor, first_row, x, input_row: []u8) !void`; new
  `pub fn input_row_bytes` (prices the input row per format: the float type itself, Q8_0 for
  `q8_0`/`q2_0`/`iq4_nl`, Q8_K for the seven K/IQ-K formats, from `q8_k.block_elements` /
  `block_bytes`), `fn write_input` (one `from_float` per format), `fn q8_k_row_bytes`,
  `fn dot_of` (one arm per format of `gguf/tensor_type.zig`, every dot from the four
  `vec_dot_*` files). Guard order: empty row → weight-row price (`TooManyElements`,
  `NotBlockAligned`) → `x.len` → scratch size → row range → the one quantization → the row loop.
  Its unit tests were rewritten: row runs and range, vector length, scratch sizing and guard order,
  the input-row price for all 13 formats at the limit and one past it, the F32 arithmetic (the row
  is the input's own bytes), and a Q8_0 input row's quants.
- `src/quant/float.zig` — `pub fn f32_to_f16` / `pub fn f32_to_bf16` (ggml ports), `pub fn copy_f32`,
  `pub fn quantize_f16`, `pub fn quantize_bf16`, and their tests, including ggml's edge patterns
  measured against the C: `3F808001 → f16 3C04 / bf16 3F81`, `00800000 → f16 0000 / bf16 0080`,
  `7F7FFFFF → f16 7C00 / bf16 7F80`, `387FFFFF → f16 0400 / bf16 3880`.
- `src/quant/q8_k.zig` — `block_elements` and `block_bytes` are `pub`; the file's note says where the
  Q8_K row price is read.
- `src/ops.zig` — `pub const matvec_input_row_bytes = matvec_module.input_row_bytes;` next to `matvec`.
- `src/model/{layer,ffn,delta_net}.zig` — the one-row scratch field is `input_row`, and each `matvec`
  call passes `std.mem.sliceAsBytes(...)` of it; the surrounding asserts name the scratch's width.
- `src/ops/{vec_dot_float,vec_dot_q8_0,vec_dot_k_quants,vec_dot_iq}.zig` — doc-comment only (see D3).
- `tests/golden/matvec_test.zig` — op rows against the ggml half bit for bit; the scratch byte row
  against the case's `vec_dot` section; the per-format bound now compares the file's own two halves;
  refusals re-priced in bytes, including a one-byte-short input row.
- `tests/equivalent_mutants.jsonl` — one appended claim.

## Deviations from the plan

Quoted from `factory/runs/T-138/20261203T153107Z/plan.md` as it now stands.

1. **The model scratch field keeps its f32 type.** §4: "`input_row: []u8` =
   `std.mem.sliceAsBytes(cursor.take(s.row_elements))`" and "Asserts that named
   `b.row.len >= s.hc_dim` name `@as(u64, b.input_row.len) == 4 * s.row_elements` instead."
   Shipped: the field is `input_row: []f32`, carved by the same `cursor.take(s.row_elements)`, and
   the byte view is taken where the op is called (`std.mem.sliceAsBytes(row)` inside the one
   `project` helper of `ffn.zig` and `delta_net.zig`, and at `layer.zig`'s three calls). The three
   model files each own a `Cursor` that hands out `[]f32` views of one f32 run; a `[]u8` field would
   need either a byte method copied into all three cursors or an assignment after the literal. The
   plan's assert as written compares a byte length with an element count, and the first build with
   that shape failed: `panic: reached unreachable code` at
   `src/model/layer.zig:179: assert(@as(u64, b.input_row.len) >= 4 * s.hc_dim and ...)`, inside
   `cli.forward_test`'s walk (`mix` ← `step` ← `block_checkpoint`). The shipped assert keeps the
   base's element units:
   `assert(@as(u64, b.input_row.len) >= s.hc_dim and @as(u64, b.input_row.len) >= s.hc_lr);`
   §2's related row, "the caller's `[]f32` one-row buffer becomes a `[]u8` buffer of at least
   `input_row_bytes(type, row_elements)` bytes", holds of what the op receives.
2. **An added early return in `matvec`.** `if (rows == 0) return;`, after the row-range guard and
   before the quantization. Not in §4's order. It keeps the base's observable behavior that the
   file's own test pins — "an empty run is legal at the row limit and refused one past it" asserts
   `assert(untouched_bytes(&row)); // no row was asked for, so the input was never quantized`.
   Without it the empty run quantizes the scratch and that assert fires (measured:
   `panic: reached unreachable code` at `src/ops/matvec.zig:310`).
3. **Four files outside §3's table.** The doc comments of `src/ops/vec_dot_float.zig`,
   `vec_dot_q8_0.zig`, `vec_dot_k_quants.zig` and `vec_dot_iq.zig` stated the contrast with
   "`ops/matvec.zig`'s exact dot, which multiplies dequantized values in f64". This change deletes
   that dot, so those sentences went false where they sit; each now names the file's own reference —
   "an exact dot of the dequantized values in f64, the arithmetic the `exact_dots` half of
   `tests/golden/ops/matvec.bin` holds". Doc comments only, one or two lines per file.
4. **The golden test's scratch pin is stronger than §3's row says.** §3: "scratch buffers sized by
   `input_row_bytes`". Shipped additionally asserts the whole quantized row against the case's own
   `vec_dot` section, `expectEqualSlices(u8, at.vec_dot, scratch[0..price])`, for all 13 formats —
   which is what pins `f32_to_f16`/`f32_to_bf16` against ggml over 2560 real values per float case. A
   byte-sentinel check ("no slot of the row is left unwritten") was tried first and dropped: `0xFF`
   is a legitimate quant byte, so it fails on written rows too
   (`error: ... tests/golden/matvec_test.zig:169 ... expect(byte != unwritten_byte)`).
5. **Export name.** §3: "`src/ops.zig` — re-export `input_row_bytes` next to `matvec`". Shipped as
   `matvec_input_row_bytes`, the qualified name `ops.zig` uses for op-scoped helpers.
6. **§4's fence declares `fn f32_to_f16` / `fn f32_to_bf16` as file-private; they ship `pub`.** The
   row writers and the conversions are the pair a reader of `quant/float.zig` needs together, and
   both are documented — `pub_undocumented` measures 20, the base's value.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-final"` — exit 0, **all gates pass**, no
`FAIL` row. Against the base run of the same script at the task commit:

| gate | metric | base | shipped |
| --- | --- | --- | --- |
| build / tests / tests-releasesafe | build_ok, test_ok, test_releasesafe_ok | 1, 1, 1 | 1, 1, 1 |
| format | fmt_ok | 1 | 1 |
| function-length | fn_lines_max | 65 | 65 (≤ 70) |
| line-length | line_length_max | 100 | 100 (≤ 100; an earlier run failed at 104 and the five long lines were rewritten) |
| assertion-density | assert_density | 2.028747433264887 | 2.004024144869215 (≥ 2) |
| tests-never-shrink | tests | 723 | 726 |
| explicit-int-sizes | usize_count | 0 | 0 |
| size | loc | 37751 | 38077 |
| comment-ratio | comment_ratio | 0.303 | 0.304 (≤ 0.307) |
| line-citations-never-grow | line_citations | 100 | 100 |
| citations-bad / symbols-never-grow | citations_bad, symbols_bad | 0, 0 | 0, 0 |
| pub-documented | pub_undocumented | 20 | 20 |
| fuzz / fuzz-coverage | fuzz_ok, fuzz_edges | 1, 822 | 1, 843 |
| golden-regen | golden_regen_ok | 1 | 1 |
| real-model-inspect | inspect_real_ok | 1 | 1 |
| forward-check | forward_ok, forward_layers | 1, 36 | 1, 36 |
| forward-check-layer0 | forward_rel_l2_layer0 | 0.010235526084745088 | 7.955551070242233E-8 |
| forward-check-routes | forward_routes_matched | 0 | 0 (tracked, not gated; see Concerns) |
| no-surviving-mutants | mutants_survived | 0 | the separate `mutate.sh` pass below: 0 survived |

The `run.sh` table shows `mutation_ok`, `mutation_score` and `mutants_survived` as `-` because that
command line sets no `FITNESS_MUTATION_BASE`. The mutation pass the prompt gives, run twice:

- first: `### Mutation: 45 of 48 mutants killed (lines changed since dd0cfd37587f)` — 3 survivors,
  listed above, all three now killed or claimed.
- after the pins: `### Mutation: 50 of 51 mutants killed (lines changed since dd0cfd37587f)`,
  `13 did not compile and count for nothing; 603 s. 5 of the lines are in '/// Test helper'
  functions, which are never mutated ('src/ops/matvec.zig' 5): only a hand plant tests them. Only
  the first 64 of 80 ran.` — and `No mutant survived.`

The real-model output the acceptance clause asks for, whole (`app forward --check`, ReleaseSafe
not attempted; this is the default-mode binary):

```
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x309x130x342x160x46x226 x 10 match
ffn 1 route 157x86x320x19x225x165x60x131x427x128 x 10 differ
ffn 2 route 75x12x209x380x286x87x257x255x338x272 x 10 differ
ffn 3 route  x 0 missing
ffn 4 route 196x349x245x309x440x252x410x257x106x447 x 10 differ
ffn 5 route 456x96x180x20x236x216x71x11x169x420 x 10 differ
ffn 6 route 223x33x179x452x283x189x285x346x152x329 x 10 differ
ffn 7 route  x 0 missing
ffn 8 route 308x456x175x181x263x439x422x3x387x370 x 10 reordered
ffn 9 route 368x68x203x325x192x321x96x411x102x298 x 10 differ
ffn 10 route 461x325x107x495x322x508x164x246x379x243 x 10 differ
ffn 11 route  x 0 missing
ffn 12 route 28x139x406x433x248x364x421x297x435x201 x 10 differ
ffn 13 route 293x68x466x268x400x219x85x158x294x366 x 10 differ
ffn 14 route 398x495x339x138x312x29x40x17x266x168 x 10 differ
ffn 15 route  x 0 missing
ffn 16 route 228x132x487x243x272x32x361x142x392x473 x 10 differ
ffn 17 route 486x510x136x209x84x15x28x330x135x126 x 10 differ
ffn 18 route 449x185x464x46x35x116x19x420x124x357 x 10 differ
ffn 19 route  x 0 missing
ffn 20 route 451x497x363x179x439x40x39x407x268x375 x 10 differ
ffn 21 route 255x3x379x235x437x297x176x46x420x189 x 10 differ
ffn 22 route 456x426x461x276x422x150x54x218x351x402 x 10 reordered
ffn 23 route  x 0 missing
ffn 24 route 308x456x175x263x439x181x46x279x231x295 x 10 differ
ffn 25 route 192x370x150x218x147x350x298x321x182x314 x 10 differ
ffn 26 route 461x107x325x508x495x379x228x167x341x417 x 10 differ
ffn 27 route  x 0 missing
ffn 28 route 28x406x139x297x248x300x20x364x409x490 x 10 differ
ffn 29 route 293x294x466x400x170x262x68x219x165x192 x 10 differ
ffn 30 route 398x312x266x137x501x40x445x29x490x257 x 10 differ
ffn 31 route  x 0 missing
ffn 32 route 228x132x243x272x487x392x58x256x142x429 x 10 reordered
ffn 33 route 486x136x510x126x243x28x84x105x504x209 x 10 differ
ffn 34 route 449x185x464x201x19x116x46x194x501x196 x 10 differ
ffn 35 route  x 0 missing
ffn 36 route 451x497x363x76x407x439x155x78x354x55 x 10 differ
ffn 37 route 255x379x3x46x284x346x437x420x267x189 x 10 differ
ffn 38 route 456x461x426x54x276x422x150x112x179x351 x 10 differ
ffn 39 route  x 0 missing
ffn 40 route 309x425x87x178x449x341x492x229x40x357 x 10 differ
ffn 41 route 501x283x443x5x240x391x440x206x213x347 x 10 differ
ffn 42 route 83x426x56x55x225x418x105x21x366x455 x 10 differ
ffn 43 route  x 0 missing
ffn 44 route 79x167x119x33x274x364x145x141x24x56 x 10 differ
ffn 45 route 237x452x280x172x193x148x86x475x80x397 x 10 differ
ffn 46 route 283x196x25x128x404x319x348x435x186x7 x 10 differ
ffn 47 route  x 0 missing
layer 0 max_abs 1.4901161193847656e-8 rel_l2 7.955551070242233e-8
layer 1 max_abs 2.4712564889341593e-1 rel_l2 4.4154735825959807e-1
layer 2 max_abs 2.4673720262944698e-1 rel_l2 3.699504237558603e-1
layer 3 missing
layer 4 max_abs 2.4615349620580673e-1 rel_l2 3.883611064511467e-1
layer 5 max_abs 2.934455871582031e-1 rel_l2 1.998630724141653e-1
layer 6 max_abs 2.952847480773926e-1 rel_l2 2.0163857900683768e-1
layer 7 missing
layer 8 max_abs 2.629396915435791e-1 rel_l2 2.8466463423145105e-1
layer 9 max_abs 2.6297640800476074e-1 rel_l2 2.837263920644793e-1
layer 10 max_abs 2.6172327995300293e-1 rel_l2 2.7467593128306755e-1
layer 11 missing
layer 12 max_abs 2.2951672226190567e-1 rel_l2 3.0260991258413467e-1
layer 13 max_abs 2.2951942309737206e-1 rel_l2 3.0111889124824015e-1
layer 14 max_abs 2.2978362813591957e-1 rel_l2 2.819162615527633e-1
layer 15 missing
layer 16 max_abs 2.2927536070346832e-1 rel_l2 2.921547606926565e-1
layer 17 max_abs 2.2906285896897316e-1 rel_l2 2.901901008605738e-1
layer 18 max_abs 2.2906804457306862e-1 rel_l2 2.897405273132767e-1
layer 19 missing
layer 20 max_abs 2.292037196457386e-1 rel_l2 2.918842048182062e-1
layer 21 max_abs 2.7667129039764404e-1 rel_l2 2.921666677620855e-1
layer 22 max_abs 3.0552437901496887e-1 rel_l2 2.9154059096109214e-1
layer 23 missing
layer 24 max_abs 4.0208762884140015e-1 rel_l2 2.8625157684686975e-1
layer 25 max_abs 4.0665751695632935e-1 rel_l2 2.8830360824360846e-1
layer 26 max_abs 6.132049560546875e-1 rel_l2 2.7037156306956617e-1
layer 27 missing
layer 28 max_abs 4.95186448097229e-1 rel_l2 3.290025106426247e-1
layer 29 max_abs 5.795519053936005e-1 rel_l2 3.3667600091442174e-1
layer 30 max_abs 5.772222280502319e-1 rel_l2 3.195618735818713e-1
layer 31 missing
layer 32 max_abs 6.652147769927979e-1 rel_l2 3.9567934093101487e-1
layer 33 max_abs 6.896675825119019e-1 rel_l2 4.0558811493402763e-1
layer 34 max_abs 6.907041072845459e-1 rel_l2 4.0731471058299523e-1
layer 35 missing
layer 36 max_abs 1.2707033157348633e0 rel_l2 3.8661810828175625e-1
layer 37 max_abs 1.438323736190796e0 rel_l2 3.856918454956156e-1
layer 38 max_abs 1.600593090057373e0 rel_l2 4.220255618617942e-1
layer 39 missing
layer 40 max_abs 1.6224544048309326e0 rel_l2 4.917270952491585e-1
layer 41 max_abs 1.5784295797348022e0 rel_l2 4.866204347906165e-1
layer 42 max_abs 1.5763717889785767e0 rel_l2 4.884265736331375e-1
layer 43 missing
layer 44 max_abs 3.790116786956787e0 rel_l2 4.080486529779742e-1
layer 45 max_abs 3.7927117347717285e0 rel_l2 4.165997125227622e-1
layer 46 max_abs 3.8379292488098145e0 rel_l2 4.4127727445217324e-1
layer 47 missing
logits missing
```

(`app forward --check` is run again by the fitness run; its layer list and `layer 0 ... rel_l2
7.955551070242233E-8` are in the table above.)

## Feedback addressed

Round 1: no feedback file.

## Concerns

1. **`forward_routes_matched` is 0 while the printed route line for layer 0 says `match`.** The
   fitness filter is
   `select(.checkpoint == "ffn" and (.match == true or .match == "match"))` over `forward.records`,
   and the run prints `routes: 48, matching the capture in order: 0`. I did not inspect the JSON
   record `app forward --json` writes for an ffn checkpoint, so I cannot say whether the record
   carries a `match` field at all. The acceptance clause is the printed line, and it says `match`;
   the metric is tracked, not gated. This is unverified, not measured.
2. **Later layers are unchanged in kind**: layer 1 onward sits at `rel_l2` 0.2–0.49, and
   `layer 3/7/11/...` say `missing`. Those are the checkpoints this build does not route through
   matvec alone (the mixer and attention paths), and they are outside this task; the change moves
   `layer 0` and `ffn 0` only in the sense that they are the first checkpoint after the embedding.
3. **Mutation coverage the tool does not reach**, from its own line: 5 mutated lines sit in
   `/// Test helper` bodies in `src/ops/matvec.zig` and were never planted, and the pass ran
   "Only the first 64 of 80" in 603 s, so 16 mutants of the changed lines were never planted. I
   hand-planted nothing for those two gaps — the remaining budget went to the fitness run and this
   report. A follow-up round that re-runs the pass with a larger budget would close them.
4. **`write_input` calls the quantizers with `catch unreachable`** on the two guards they repeat
   (`NotBlockAligned`, the element ceiling), because `input_row_bytes` has already answered both for
   the same `row_elements`. §2 said this and it holds of the shipped code: `input_row_bytes` checks
   `% block_elements` and `> row_elements_max` with the block sizes the quantizer itself uses. No
   test can reach those arms, and they are not claimed as equivalent mutants (the tool does not plant
   `catch unreachable`).
5. `assert_density` fell to 2.004024144869215 over a gate of `>= 2`: 996 density asserts over 497
   functions. The margin is now 2 asserts wide, so the next change to this area has very little room
   to remove an assert or add a function.
