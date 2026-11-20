VERDICT: REVISE

`git diff e1189faa31f8d9de21f7ec2646e77be510962160 -- src tests bench build.zig build.zig.zon`
is **empty**, and `git status --porcelain` shows only `factory/runs/...` files touched. The tree
under review is byte-identical to the task base. The orchestrator journal says it plainly:
`05:17:53Z round 1: implementer exited without a report`, and `round-1/implementer.md` does not
exist.

Evidence that this round's green gates are vacuous, all measured in this session:

- `find src tests -name '*iq4*'` returns only `tests/golden/quant/iq4_nl.bin` and
  `tests/golden/quant/iq4_xs.bin`, the two golden files that already existed at the base.
  `src/quant/iq4.zig` does not exist.
- `fitness.md` reports `loc 8343`, `tests 167`, `assert_density 2.237623762376238`,
  `fn_lines_max 48` — every metric equal to the *previous* column. Plan §8 predicts
  `loc 8809`, `tests 174`, `assert_density 2.2285714285714286`.
- `fitness.md` Mutation section: "not applicable (no mutable src/ line changed since
  `e1189faa31f8`)". Re-running it this session,
  `fitness/mutate.sh . "$TMPDIR/mutation" e1189faa31f8…`, prints the same line: **0 planted, 0
  survived**. There is no code to mutate, so the mutation pass says nothing either way, and no
  hand-planting is possible.

Both acceptance items of the task are unmet: the golden test never opens `iq4_nl.bin` /
`iq4_xs.bin` (`tests/golden/dequantize_test.zig:169` still `assert(golden.len == 8)`), and there
is no unit test of IQ4_XS's scale reconstruction anywhere.

## Items (most important first)

1. **`src/quant/iq4.zig` — the file was never written.** Create it per plan §4.1–§4.5 in the §6
   step 1 order: file doc comment citing `ggml-quants.c` (`dequantize_row_iq4_nl:2725`,
   `dequantize_row_iq4_xs:2743`) and `ggml-common.h` (`kvalues_iq4nl:1120`, `QK4_NL:447`,
   `QK_K:89`), imports (`std`, `assert`, `tensor_type_module`, `float`), `kvalues_iq4nl` as
   `[16]i8` with the §4.1 comptime block, the §4.2 constants, the §4.2 layout comptime block,
   `decode_subblock`, `scale_code`, `dequantize_iq4_nl`, `dequantize_iq4_xs`, then the seven tests
   of §7. Note for the implementer: the plan's §5.1 appendix is **empty** — `plan.md:598` is the
   last line, `## 5.1 (appendix) \`src/quant/iq4.zig\`, complete`, with nothing under it, despite
   `plan.md:8` claiming "§5.1 pastes the complete new file". Write it from §4's prose and §7's
   expected bit patterns; §4 spells out the bodies and §7 gives every literal, so this is a
   missing convenience, not a blocker. Do not stall on the appendix.
   The two row functions are the deliverable. `dequantize_iq4_nl`:
   `d` read little-endian from bytes `base..base+2` through `std.mem.readInt(u16, …, .little)` and
   `float.f16_to_f32`, then one `decode_subblock` over `blocks[base + half_bytes ..][0..quant_bytes]`
   into `out[block_index * block_elements_nl ..][0..block_elements_nl]`. `dequantize_iq4_xs`: `d`
   at 0..1, `scales_h` as a little-endian `u16` at 2..3, `scales_l` at 4..8, `qs` from
   `base + 8`. Keep ggml's order: `scale: i32 = @as(i32, code) - scale_bias` **before** the
   multiply by `d` (§4.5), and widen `sub_block: u3` to `u32` before `2 * index` (§4.4 — a `u3`
   product overflows at 7 and panics).
2. **`src/quant/dequantize.zig:36-45` — no `.iq4_nl` / `.iq4_xs` arms.** Both formats still fall
   into `else => return error.UnsupportedTensorType`. Add the `iq4` import (§5.2) and the two arms
   after `.q6_k`.
3. **`src/quant/dequantize.zig:136` and `:140`** still list `.{ .kind = .iq4_nl, .elements = 32,
   .bytes = 18 }` and `.{ .kind = .iq4_xs, .elements = 256, .bytes = 136 }` among the formats with
   no dequantizer, and `:143` asserts `cases.len == 5`. Drop both rows and set the assertion to 3,
   per §5.2. These tests currently *pin the absence* of the feature; leaving them green means the
   round would "pass" forever.
4. **`src/quant/dequantize.zig:182`** refuses `.iq4_nl` at zero elements
   (`expectError(error.UnsupportedTensorType)`); §5.2 moves that to `.iq3_xxs` and adds
   `.iq4_nl, .iq4_xs` to the empty-row `inline for` at `:177`.
5. **`src/quant/dequantize.zig` size test — add the four refusals of §5.2** (17 and 19 bytes for a
   32-element `.iq4_nl` row priced 18; 135 and 137 for a 256-element `.iq4_xs` row priced 136).
   One byte on **each** side of equality; a single over-sized case leaves `!=` mutable to `>`,
   which is exactly how T-030's `byte_count != block_bytes` survived as `>`.
6. **`src/quant/dequantize.zig` dispatch test — add both blocks of §5.2.** The `0xC1` quant byte
   (codes 1 and 12) against `0xC2D0_0000` / `0x4254_0000`, and the IQ4_XS block with `scales_h`
   `0xC000` against `0x457E_0000` / `0xC4FE_0000`. These are what pin each format to its *own* arm:
   swapping the arms asserts on a byte/element count rather than producing these patterns.
7. **`tests/golden/dequantize_test.zig` — the acceptance case is not run at all.** No
   `@embedFile("quant/iq4_nl.bin")` / `…iq4_xs.bin`, `:169` `assert(golden.len == 8)`, `:178` named
   "the eight walked formats", `:41` comment says "eight files". Apply §5.4 in full: the two
   embeds, the two `golden` rows (`.samples = 2, .elements = 8_192` each),
   `assert(samples_iq4_nl.len == 37_408)` and `assert(samples_iq4_xs.len == 37_152)` as pinned
   fixture shape (those are `ls -l` values; check them yourself with `wc -c` before pasting), and
   the three "eight"→"ten" strings. Without this, nothing in the tree compares a single IQ4 value
   against ggml.
8. **`src/main.zig:542-546` — the test anchor block has no `quant/iq4.zig`** (§5.3). The arms at
   item 2 do reference the module, but the anchor is this repo's convention and the reason the
   file's own seven unit tests are reachable in the main test binary; Zig compiles only what it
   references, and an unanchored/untested file scores green while never running.
9. **`src/quant/dequantize.zig:1-5` header comment — write a true sentence, not the plan's.**
    §5.2 offers a version keeping "Eight of the thirteen … (`q8_0`, `q4_0`, `q4_1`, `q2_0`,
    `q4_k`, `q5_k`, `q6_k`, `iq4_nl`, `iq4_xs`); the other five - `f16`, `iq3_xxs`, `mxfp4`,
    `mfu5`". That is false on its face and I will REVISE it when it lands: nine names for "eight";
    `q4_0`, `q4_1`, `mxfp4`, `mfu5` are not in `src/gguf/tensor_type.zig:19-33`, whose 13 types are
    `f32, f16, q8_0, q4_k, q5_k, q6_k, iq3_xxs, iq4_nl, iq3_s, iq2_s, iq4_xs, bf16, q2_0`; and
    `f16` *does* have an arm (`:38`). The comment is being edited anyway, so state what the switch
    holds: ten of the thirteen tensor types reach f32 through this function (seven of them by
    dequantization, `f32`/`f16`/`bf16` by widening), and the remaining three — `iq3_xxs`, `iq3_s`,
    `iq2_s` — return `error.UnsupportedTensorType`. Read the enum before writing it.
10. **`round-1/implementer.md` is missing.** Write it: what was changed, the commands run, and the
    §8 metric predictions compared with what `fitness/run.sh` actually printed (`tests 174`,
    `loc ≈ 8809`, `vacuous_asserts 0`, `line_length_max 98`). `zig fmt src build.zig` before
    reporting; keep every line ≤ 98 columns by hand, `zig fmt` does not wrap comments.

Do not run a mutation pass; that stays the evaluator's step. In the next round I expect the
Mutation section of `fitness.md` to plant in `src/quant/iq4.zig` and in the changed lines of
`src/quant/dequantize.zig`, and every survivor to get a verdict.

## Nits (non-blocking)

None

## Notes

- The plan is the only artifact of this round that is complete, and it is nearly self-executing
  (§4 gives the bodies, §7 gives every expected bit pattern). Its one real defect is the empty
  §5.1 appendix: `plan.md:598` ends the file at the appendix heading, so the "complete file, as it
  compiles in the scratch copy" the planner promised at `plan.md:8` and that §6 step 1, §6 step 6
  and §7 all point at ("all seven are in §5.1") is absent. A future round that depends on the
  appendix verbatim would implement nothing; the implementer has to reconstruct from §4/§7, which
  is what item 1 says to do.
