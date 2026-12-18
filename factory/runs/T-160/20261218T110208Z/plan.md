PLAN
## T-160: Q8 activation quantizers: no panic on tiny or non-finite blocks

## 1. Goal

Make the two Q8 activation quantizers store nothing a dot cannot multiply and never panic on data:
a block whose scale cannot survive its storage is written as scale 0 with all-zero quants, and a
non-finite input value answers `error.NonFiniteActivation`, which every caller already carries.

## 2. Assumptions

- "Its scale does not survive its storage" covers both ends of Q8_0's f16. A scale below half
  f16's smallest subnormal (2^-25) stores as 0, and one above f16's largest finite (65504) stores
  as +inf; either way the stored scale is not a finite non-zero number, and both answer the same
  zeroed block. Q8_0's guard is one `if` over those two shapes of the stored bits.
- Q8_K stores an f32 scale and cannot fail to store it: the stored scale is `1/iscale` = the
  block's `amax/127` by way of the reciprocal, so with a finite `amax` it is finite and non-zero.
  Its degenerate condition is the non-finite reciprocal alone, and that covers the current
  `amax == 0` branch: `-127.0 / 0.0` is `-inf`. The branch is one `if`, not two.
- The reciprocal itself needs no separate guard in Q8_0: a scale whose f16 round trip is a finite
  non-zero number is at least 2^-25, so `1.0 / scale` is at most 3.4e7, always finite. The old
  `if (scale == 0.0) 0.0 else 1.0 / scale` special case goes away with the branch that replaces it.
- A non-finite value is refused by one scan of the whole row *before* any block is written, so the
  refusal leaves the caller's buffer untouched the way every other refusal in these two files does.
  A NaN in block 5 of a 20-block row therefore writes no byte of any block.
- One error name for both formats, `error.NonFiniteActivation`, in the two functions' inferred error
  sets. `ops/matvec.zig` is the only caller whose signature changes: `write_input` goes from `void`
  to `!void` and `matvec` `try`s it. Every `model/` caller of `matvec` already uses `try` on an
  inferred error set, and `cli/forward.zig` prints the error name as the message, so no other file
  names the error.
- The ±127 bound is applied to the value that is rounded, in f32, in both formats:
  `std.math.clamp(value * reciprocal, -127.0, 127.0)`. It changes no reachable result, because the
  scale comes from the block's own `amax`: every `|value| <= amax`, so
  `|value * reciprocal| <= 127 * (1 + 2^-23)` before it is rounded, and rounding that answers at
  most 127. It is what makes the integer conversion total instead of a panic waiting for a value.
  ggml's `MIN(127, ...)` caps only the top; capping both ends is what "within ±127" asks for.
  Measured with the reference: the C `quantize_row_q8_0_ref` and `quantize_row_q8_K_ref` answers
  for every fixture below are pasted into §7 from a compiled copy of the two reference functions.
- The remaining assertion in each quantizer is `assert(largest_quant == quant_max)`: it claims the
  scale derivation made a ±127, which is a claim about the code, and it holds even when the clamp
  fired (a 128 clamped to 127 is still a 127).

## 3. Files

- `src/quant/q8_0.zig` — `quantize_q8_0` gains the row scan, the degenerate-block branch (replacing
  the `scale == 0` reciprocal special case) and the clamp; its doc comment states the new rule; the
  stale "A block of no magnitude needs no branch of its own" sentence and the duplicated fragment
  above it go. New tests in the file's own test block.
- `src/quant/q8_k.zig` — `quantize_q8_k` gains the same row scan and clamp, and its
  `if (amax == 0.0)` branch becomes the reciprocal guard. Its comment saying no quant needs the
  clamp goes, since the clamp is now written. New tests in the file's own test block.
- `src/ops/matvec.zig` — `write_input` returns `!void`, `matvec` `try`s it, its doc comment names
  the new refusal, and two tests run the refusal through each of the two quantizing arms.
- `tests/golden/*` — unchanged: the goldens and `tests/golden/matvec_test.zig`'s ten quantizer calls
  hold activations whose blocks are ordinary, and they must pass with their existing bytes.

## 4. Design

No signature changes but one, and no new constants: the clamp reuses the numbers each file already
names (`scale_divisor` in `q8_0.zig`, `quant_max` in `q8_k.zig`), both already tied to 127 by a
comptime assert.

- `fn quantize_q8_0(x: []const f32, blocks: []u8) !void` (unchanged signature; error set gains
  `NonFiniteActivation`). Per block, in this order: `amax` scan; `scale = amax / scale_divisor`;
  `stored_scale: u16` = the f16 bits of `scale`; degenerate test on `stored_scale`; then write the
  scale, read it back, and run the quant loop with the clamp and `reciprocal = 1.0 / scale`.
- `fn quantize_q8_k(x: []const f32, blocks: []u8) !void` (same). Per block: `amax`/`largest` scan;
  `reciprocal = -@as(f32, quant_max) / largest`; degenerate test on `reciprocal`; then the quant
  loop with the clamp, the 16 sums, then the scale.
- `fn write_input(tensor_type: TensorType, x: []const f32, input_row: []u8) !void`.
- The row scan in both quantizers is `for (x) |value| if (!std.math.isFinite(value)) return
  error.NonFiniteActivation;` — `isFinite`, not `isNormal`, so a subnormal value is data and not a
  refusal, and not `!std.math.isNan`, so an infinity is a refusal too.
- The degenerate branch in both formats is `@memset(blocks[base..][0..block_bytes], 0); continue;`,
  the shape `q8_k.zig` already uses for its zero block: scale 0, quants 0, sums 0.
- Invariants asserted (at least the two the file already has, per function):
  `assert(stored_scale == read-back)` after the scale write (both formats, unchanged);
  `assert(largest_quant == quant_max)` at the end of a non-degenerate block (both formats);
  in Q8_K the two `nearest_int` window asserts stay, and they now have a precondition to lean on:
  the reciprocal is finite and `|product| <= 127` by the clamp.
- New comptime assert in `q8_0.zig`: the two degenerate shapes of the stored f16 are the ones the
  guard names — `f16` smallest subnormal bit pattern `0x0001`, largest finite `0x7BFF`, and the
  exponent mask `0x7C00` (`@as(f16, @bitCast(@as(u16, 0x7C00)))` is `inf`). Pinned so the mask in
  the guard is not a magic number.

## 5. Template

`src/quant/q8_k.zig:quantize_q8_k`'s existing `amax == 0.0` branch — `@memset` of the block and
`continue` — is the shape `q8_0.zig` copies. The new tests copy the shape of
`src/quant/q8_0.zig:"a Q8_0 row of two blocks costs 68 bytes, and a short row or buffer is refused"`:
a 0xFF-filled buffer, the refusal, and the assertion that the buffer still holds 0xFF.

## 6. Steps

1. `q8_0.zig`: row scan + degenerate branch + clamp; keep every existing test green
   (`timeout 300 zig build test`).
2. `q8_0.zig` tests: the two tiny-block tests, the f16-overflow block, the smallest-subnormal-scale
   block, the three non-finite blocks, the two adjacent-guard refusals. Check each expected byte
   string against the compiled reference functions before running.
3. `q8_k.zig`: same three edits; existing tests green.
4. `q8_k.zig` tests: the two tiny-block tests, the block just inside the guard, the f32-max block,
   the three non-finite blocks, the two adjacent-guard refusals.
5. `ops/matvec.zig`: `write_input` error union, `try`, doc line, and the two refusal tests — one per
   quantizing arm (`.q8_0` and `.q4_k`).
6. Re-read every comment the diff leaves behind in the three files against the code beside it, and
   `grep -rn 'needs no branch\|no quant needs the clamp\|scale == 0' src tests` for prose that states
   the old rule.
7. `zig fmt`, `zig build test`, `zig build test -Doptimize=ReleaseSafe` in a `$TMPDIR` copy,
   `fitness/run.sh`, then the mutation pass, then `app forward --check` before/after capture.

## 7. Tests

In `src/quant/q8_0.zig` (block = 32 elements, 34 bytes; buffers are 0xFF-filled first):

- `a Q8_0 block of 1e-38 values stores a zero scale and zero quants` — a 2-block row, block 0 all
  1e-38, block 1 the 3.0/-1.5/... fixture of the existing scale test: block 0's 34 bytes are all 0
  and its `block_scale` is 0x0000, and block 1 keeps the 34 bytes that test already pins. This is
  the reciprocal-overflow side: `1.0 / (1e-38/127)` is +inf.
- `a Q8_0 block of f32 subnormals stores a zero scale and zero quants` — every element
  `@bitCast(@as(u32, 1))` = 1.4e-45: all 34 bytes 0. The negative space of the finiteness scan: a
  subnormal is a value, not a refusal.
- `a Q8_0 block whose f16 scale overflows is stored as 34 zero bytes` — every element
  `std.math.floatMax(f32)`: `scale` is 2.68e36, whose f16 is 0x7C00 (+inf), so the block is zeroed.
  The second shape of the guard; a guard whose `or` became `and` answers ±127 here with a 0 scale.
- `a Q8_0 block whose scale is f16's smallest subnormal is quantized` — `x[0] = 127 * 2^-24`,
  `x[1] = -127 * 2^-25`, rest 0: `scale` is 2^-24, whose f16 is `0x0001` (5.96e-8), so the block is
  *not* zeroed; the reference answers `block_scale == 0x0001`, quant 0 = 127, quant 1 = -64. This is
  the other side of the zero comparison, and the same guard holds for the overflow comparison at
  65504 (see the overflow test's neighbour below).
- `a NaN, an +inf and a -inf in a Q8_0 block are refused as NonFiniteActivation` — one block per
  value (index 0, 15, 31 of an otherwise-zero block): the error, and all 34 bytes still 0xFF.
- `a non-finite element in the second Q8_0 block writes no byte of the row` — 2 blocks, block 1
  holds an infinity, block 0 ordinary values: `error.NonFiniteActivation` and all 68 bytes still
  0xFF. This pins that the scan runs over the row, not per block.
- `a Q8_0 refusal answers the size guard before the finiteness scan` — 31 values with a NaN and a
  68-byte buffer → `NotBlockAligned`; 32 values with a NaN and a 33-byte buffer → `SizeMismatch`;
  both buffers untouched. The two adjacent-guard pairs of the chain
  `NotBlockAligned` → `SizeMismatch` → `NonFiniteActivation`.

In `src/quant/q8_k.zig` (block = 256 elements, 292 bytes):

- `a Q8_K block of 1e-38 values stores 292 zero bytes` — 2-block row: block 0 all 1e-38 (its
  reciprocal is -inf), block 1 all 1.0 (the scale 0xBC01_0204, quant -127 and sum -2032 that the
  existing refusal test already pins): block 0's 292 bytes are all 0, block 1 as pinned.
- `a Q8_K block of f32 subnormals stores 292 zero bytes` — every element `@bitCast(@as(u32, 1))`.
- `a Q8_K block one finite reciprocal short of the guard is quantized` — the largest magnitude
  4e-36 with one element at 1e-30 and one at 0: `iscale` = -3.175e37 is finite, so the block holds
  the reference's bytes, its scale non-zero. The other side of the guard's comparison.
- `a Q8_K block of the largest finite f32 is quantized` — every element `std.math.floatMax(f32)`:
  the f32 scale stores fine (2.68e36, unlike Q8_0's f16), so this block is not zeroed; the
  reference answers scale bits 0xCE7F_FFFF... (measured) and every quant -127.
- `a NaN, an +inf and a -inf in a Q8_K block are refused as NonFiniteActivation` — three blocks, the
  value at index 0, 128, 255: the error and all 292 bytes still 0xFF.
- `a non-finite element in the second Q8_K block writes no byte of the row` — 2 blocks, block 1
  holds a NaN: the error and all 584 bytes still 0xFF.
- `a Q8_K refusal answers the size guard before the finiteness scan` — 255 values with a NaN →
  `NotBlockAligned`; 256 values with a NaN and 291 bytes → `SizeMismatch`; buffers untouched.

In `src/ops/matvec.zig`:

- `a NaN in the vector of a Q8_0-arm tensor is refused as NonFiniteActivation` — the existing
  `quantized` 2-block Q8_0 tensor, a 32-value `x` with a NaN, 34-byte scratch: the error, `out`
  still `unwritten`, scratch still all 0xFF.
- `an infinity in the vector of a Q8_K-arm tensor is refused as NonFiniteActivation` — a `.q4_k`
  tensor of 256-element rows (its 144-byte row is a fixture no dot reaches), a 256-value `x` with
  +inf: the error, `out` untouched, scratch untouched. The same refusal through the other arm of
  `write_input`.

Revised during the build — the shipped tests keep these shapes instead of the ones above:

- The Q8_0 list gained `a Q8_0 block whose f16 scale stores as 0 is zeroed, finite reciprocal and
  all` (every element 1e-6: reciprocal 1.27e8, f16 0), which holds the storage half of the guard
  apart from the reciprocal half.
- The Q8_0 overflow test is named `a Q8_0 block whose f16 scale would be an infinity stores 34 zero
  bytes`; the non-finite elements sit at indices 0, 15 and 30 (not 31), and the smallest-subnormal
  fixture also sets `x[2] = 0x1p-30`.
- The Q8_K block-after-the-zeroed-one fixture is the existing test's 1e-3 / 5.0 / -4.0 row (scale
  bits 0xBD21_4285), not an all-1.0 row.
- The Q8_K "one finite reciprocal short" fixture is `-4e-37` at index 7 with `2e-37` at index 20,
  and it pins the reference's scale bits 0x0022_4BD2, quants -127 and 64 and sums -127 and 64. A
  new neighbour, `a Q8_K block whose reciprocal overflows writes 292 zero bytes`, puts `-3e-37` at
  index 7: the two fixtures straddle the point where `-127 / largest` stops being a number.
- The Q8_K float-max block pins scale bits 0xFC01_0204, quants -127 at 0 and 255 and sums -2032 at
  groups 0 and 15; the plan's 0xCE7F_FFFF was not measured and is wrong.
- The Q8_K non-finite elements sit at indices 0, 100 and 200, and the 292-byte-block refusal tests
  use `row_with` for the one-element fixtures.
- The two `matvec` tests hand over a 40-byte and a 300-byte scratch and pass `row[0..price]`; the
  Q4_K tensor is two 288-byte rows of 0x11.

## 8. Fitness risks

Baselines below are `fitness/run.sh` on the task base (c65c8a2 worktree, this session), not from
`history.jsonl`: not run yet at the time of writing; they are filled in below from the runs this
round makes, and the fenced block is the `.metrics` object of the last `run.sh` of the round.
Measured after the change (`run.sh` on the edited tree, all gates pass): `fn_lines_max` 68 (the
base's longest function is untouched), `line_length_max` 100, `assert_density`
2.0065359477124183, `tests` 855 (base 837: 18 new test blocks), `comment_ratio` 0.301, `loc` 46568.

- `function-length` (<= 70): `quantize_q8_0` and `quantize_q8_k` are 42 and 48 lines at the base and
  each gains about 5 lines; both stay under 70. `matvec` is 31 lines and gains one.
- `assertion-density` (>= 2.0): the diff removes one assert (Q8_0's two-branch `largest_quant`
  assert becomes the single `== quant_max` one) and adds asserts only in tests, whose
  `std.testing.expect*` calls count. Measured after the change, not predicted.
- `comment-ratio` (<= 0.303): the two doc comments are rewritten in place, not added to; the new
  tests carry one comment per fixture at most.
- `tests-never-shrink`, `fuzz-tests-never-shrink`: only growth (18 new test blocks, 837 -> 855).
- `pub-documented`, `usize_count`, `layering`, `no-recursion`: no new public declaration, no `usize`,
  no new import edge (all three files already import `std`).
- `forward-check-*` gates and `real-model-inspect`: the forward pass must print the same bytes. The
  degenerate branch fires only for a block whose stored scale is 0/inf, and the acceptance clause
  compares `app forward --check` output before and after; both runs are pasted in the report.
- `golden-regen`: no generator, no golden file changes.
- `line-citations-never-grow`, `citations-bad`, `symbols-bad`: the diff cites no `path:N` and names
  `quantize_row_q8_0_ref`, `quantize_row_q8_K_ref`, `nearest_int`, all already in the tree and in
  `ggml-quants.c`.

```fitness-prediction
{"files":96,"functions":765,"tests":855,"loc":46568,"fn_lines_max":68,"line_length_max":100,"asserts":1260,"assert_density":2.0065359477124183,"density_asserts":1228,"density_functions":612,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":36,"vacuous_asserts":0,"guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":842,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.301,"pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":7.8104485826178E-8,"forward_routes_matched":3}
```

## 9. Out of scope

- The dequantizing side (`dequantize_q8_0`, the `vec_dot_*` ports): a stored scale of 0 already
  dequantizes to zeros.
- The other row writers of `quant/float.zig` (`quantize_f16`, `quantize_bf16`, the copy) and the
  weight-format quantizers of the other formats: no `@intFromFloat` of a data value, and the model
  stores no Q8_K, Q2_0-by-activation or IQ row that this task's callers produce.
- What `cli/forward.zig` prints for an error beyond its name: unchanged.
