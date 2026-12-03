VERDICT: APPROVE

## What I checked, and how

Measured in this session, in a copy of `src tests build.zig build.zig.zon` under
`$TMPDIR/…/T138EVAL` with one shared build cache (never in the read-only worktree). Baseline in
the copy: `Build Summary: 31/31 steps succeeded`, exit 0.

**1. Plan conformance.** Every step of §4 (the `matvec`/`write_input`/`dot_of`/`input_row_bytes`
fence, the F32/F16/BF16/Q8_0/Q8_K input quantization, the T-136/T-137 dots, the `[]u8`
caller-owned scratch), §3's rows for `src/ops.zig`, `src/quant/float.zig`, the model files and
`tests/golden/matvec_test.zig`, and §6 step 6 are in the diff. Nothing beyond it is functional:
`copy_f32` (`src/quant/float.zig:96`) is not named in §3's row for that file, but the F32 arm of
`write_input` needs a writer and it is documented and tested — not scope creep.
`tests/golden/ops/matvec.bin` and the README are untouched, so the exact half stays documentation
as §1 requires.

**2. Deviations audited against `plan.md`** (all six quoted, grepped, real): Deviation 1 cites
plan.md:87-90 ("`input_row: []u8` = `std.mem.sliceAsBytes(cursor.take(s.row_elements))`", "`== 4 *
s.row_elements`") — present, and the shipped alternative keeps the three `Cursor`s handing out
`[]f32`; the bytes still reach the op as `[]u8`, so §2:46's intent holds. Deviation 2 (added
`if (rows == 0) return;`) — I planted its deletion: the tree fails with 1 crashed test, exactly
"an empty run is legal at the row limit and refused one past it". Deviation 3 names four `vec_dot_*`
doc comments; all four are in the diff and the new sentences are true — `exact_dots` in
`tests/golden/gen/ops_common.h:553` does sum dequantized values in `double`. Deviations 4-6 cite
plan.md:50 and plan.md:44 and §4's fence; all present.

**3. Correctness.** `catch unreachable` in `write_input` (src/ops/matvec.zig:75-76) is safe:
`quantize_q8_0`'s guards are `x.len % 32` and `blocks.len != blocks*34` (src/quant/q8_0.zig),
`quantize_q8_k`'s are `x.len % 256` and `blocks.len != blocks*292` (src/quant/q8_k.zig), and
`input_row_bytes` (src/ops/matvec.zig:44) prices exactly those pairs — every weight type in each
arm has `block_elements` 32, 64 or 256 (src/gguf/tensor_type.zig:118-127), so the guard chain can
never reach the writer with a length the price refused. `input_bytes ≤ 4·row_elements` rests on
`element_bytes_max == 4` plus `q8_k_row_bytes(256) = 292 < 1024`, both asserted in `comptime`
(:32-37). No overflow: `at = row_stride_bytes * (first_row + index) ≤ data_bytes`.
Model scratch: `input_row` is `s.row_elements` f32 slots = `4·row_elements` bytes, and the
`layer.zig:179` assert keeps the element units the sizing argument needs.

**4. The new f16/bf16 arithmetic, exhaustively.** I compiled ggml's own
`ggml_compute_fp32_to_fp16` / `ggml_compute_fp32_to_bf16` from `ggml-impl.h` (-O2) and hashed both
results over **all 2^32 f32 bit patterns**: `3001591167702401923 7606607086412956547`. The shipped
`src/quant/float.zig` ports give the same two hashes at ReleaseFast (6.6 s) and at Debug (31 s).
The ports are ggml's, for every input, in both build modes. `tests/golden/gen/run.sh:73-78`
compiles ggml with `-mno-avx`-family flags and refuses a target defining `__F16C__`, so the golden
bytes do come from that portable function, and the doc comment's "a build with no F16C" is true.

**5. Hand plants the tool cannot reach** (one build each, in the copy; all counts from this run):

| plant | result |
| --- | --- |
| delete the `write_input(...)` call (`src/ops/matvec.zig:137`) | killed: 850/878, 18 failed / 10 crashed |
| swap the `.iq3_xxs` / `.iq3_s` arms of `dot_of` (:94-95) | killed: 876/878, 2 crashed (golden bit-for-bit, refusal) |
| swap the `.f16` / `.bf16` arms of `write_input` (:72-73) | killed: 876/878, 2 failed (same two tests) |
| delete `if (rows == 0) return;` (:134) | killed: 877/878, 1 crashed — the intended empty-run test |
| move the `ScratchTooSmall` guard after both `RowOutOfRange` guards (:127) | killed: 876/878 — `ops.matvec.test.the buffer guards run before the range guard, and the row price before both` and the golden refusal test |
| `ffn.project` hands the op `row[0..1]` instead of the whole scratch (`src/model/ffn.zig:251`) | killed: 858/878, 18 failed / 2 crashed — the model wiring is pinned |

**6. The claimed equivalent mutant gets the plant, not the argument.**
`tests/equivalent_mutants.jsonl` line 44 (`src/quant/float.zig:138`, `bias <` → `bias <=`): planted
and re-ran the 2^32 sweep — hashes identical to the shipped code
(`3001591167702401923 7606607086412956547`). `bias` is read only as `(bias >> 1) +% 0x0780_0000`,
and at the one differing input the guarded assignment is idempotent. Claim accepted.

**7. Real model, re-run here** (`app forward --check …/m3 --json`, ReleaseSafe, exit 0 in 270 s):
`{"checkpoint":"layer","layer":0,"max_abs":1.4901161193847656e-8,"rel_l2":7.955551070242233e-8}`
— ≤ 1e-3 ✓; `{"checkpoint":"ffn","layer":0,"ids":[71,215,32,286,309,130,342,160,46,226],"count":10,
"expected":[71,215,32,286,309,130,342,160,46,226],"verdict":"match"}` — the route line says
`match` ✓, and it reproduces the implementer's paste exactly. 48 ffn records, exactly one matched
(layers 1+ still differ, as M2 expects).

**8. Metric gaming.** The rewritten golden test asserts more than the base one (rows bit for bit
against ggml's half, the whole quantized input row byte for byte against the case's `vec_dot`
section, price equality, rows-completed count, file consumed to the last byte). The bound test's
`expectApproxEqAbs(bound.relative_max, difference, bound.rounding)` with `rounding` at half a `%.6g`
digit is the tight form, and `want_differs = {16,…,5,16,16}` pins a fixture count by equality
rather than by a slack bound. No assert added restates a guard above it.

## Nits (non-blocking)

- `tests/golden/matvec_test.zig:41-43` — the comment kept from the base is now false: "and
  `src/ops/matvec.zig` runs that second arithmetic, so its output is pinned bit against the second
  half." The diff made the op run ggml's arithmetic and pinned it against `at.ggml`, the *first*
  half (the test below was renamed to "writes ggml's rows … bit for bit"). A reader of this block
  would believe the op is the exact dot. Fix: change the clause to say the op runs the first
  (ggml) arithmetic and is pinned bit against it, and that the exact half is only the reference the
  bound is measured between — the file header at :1-6 already says that correctly.
- `src/ops/matvec.zig:157` — the new `/// Test helper` `untouched_bytes` is a comparison helper no
  test pins, and the mutation pass reports it cannot reach it ("5 of the lines are in `/// Test
  helper` functions, which are never mutated"). I planted it neutered (`if (byte !=
  unwritten_byte) return true;`, so it always answers "untouched") and the whole tree stayed green:
  `Build Summary: 31/31 steps succeeded`, 878/878, exit 0. Every use is a positive
  `assert(untouched_bytes(...))` (:311, :331, :347), so those three claims ride entirely on this
  helper. The base's f32 `untouched` (:148) has the same gap — the same plant there is also green,
  pre-existing at the base. Fix inside `src/`: in the refusal test around :340-347, write one byte
  of the buffer it already holds (`short[0] = 0;`) and `assert(!untouched_bytes(&short));`, so the
  helper's false answer is pinned; the same two lines pin `untouched` for `f32` in the test at :330.

## Notes

- `fitness/run.sh:163-164` and `:173-174` read `.match` from the `forward --json` records, but
  `src/cli/forward.zig:118-124` emits `"verdict":"match"` and no `match` field — I counted the
  records this session: 48 ffn records, 1 with `verdict == "match"`, 0 carrying a `match` key. So
  `forward_routes_matched` is 0 for every run, and the advisory line "matching the capture in
  order: 0" under-reports the one route that does match. Pre-existing (the base's 0 is the same
  artifact), and `fitness/` is outside every role's paths, so this is for the humans, not a nit.
- The gate `no-surviving-mutants` was informative this round (60 planted, 59 killed, 1 claimed and
  proven). My six hand plants above are what the tool's operators do not reach: a call-argument
  swap inside `dot_of`/`write_input`, a guard reorder, a deleted early return, a model call-site
  argument, and the test helper it deliberately skips.
- Wording only, filed nowhere: `src/ops/matvec.zig:11` says the caller's `input_row` is priced "at
  the width of the weight row"; for 9 of the 13 formats the input row is wider than the weight row
  (Q4_K: 292 vs 144 bytes per 256 elements). The precise instruction is at :105 ("at least
  `input_row_bytes(...)` bytes"), which is what every caller sizes from, and the model's sizing
  comment at `src/model/layer.zig:177-179` is right. Likewise "the `exact_dots` half of
  `tests/golden/ops/matvec.bin`" (four `vec_dot_*` headers and `matvec_test.zig:41`) names the
  generator's C function; the section the tests read is `exact`. Nothing gets a boundary wrong.
- I did not plant against the bound table's `expectApproxEqAbs` line or the `want_differs` counts;
  both are pinned by equality with values the generator prints, and the table entries reproduce
  `tests/golden/ops/README.md` for all 13 formats in the passing run.
