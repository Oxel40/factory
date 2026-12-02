PLAN
## T-136: ggml's dot product for the K-quants, Q8_0, Q2_0 and the float formats

### 1. Goal
One row of weight blocks dotted with one quantized input row, computing what ggml-cpu's `vec_dot`
computes on the path the goldens pin, for eight formats. The dot of a matvec case's operand row with
that case's `vec_dot` section must equal ggml's half of the case's output section bit for bit.

### 2. Assumptions
- The path the goldens pin is the `_generic` scalar code: the matvec goldens are compiled SSE2-only
  (`-mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3`), which leaves `GGML_SIMD` off, and
  `arch-fallback.h` maps the plain name to the `_generic` body. Measured at the task base by calling
  those eight functions on the committed goldens: a probe in `$TMPDIR/probe/vdot.cpp`, linked against
  the cached objects of `tests/golden/gen/run.sh`, prints `mismatches 0/16` for each of the eight
  cases of `tests/golden/ops/matvec.bin` (types 0, 1, 8, 12, 13, 14, 30, 42), i.e. all 128 rows
  bit for bit. So the port is of those bodies, arithmetic order and all.
- Accumulator type: `ggml_vec_dot_f32/f16/bf16` of `ggml-cpu/vec.cpp` sum into `ggml_float`, which
  `ggml-cpu/vec.h` typedefs to `double`, and store `(float)sum` at the end. The quantized dots of
  `ggml-cpu/quants.c` accumulate in `float`. Both are ported as they stand.
- A block of these formats is one operand of the dot: the row slice handed to a K-quant dot is a
  whole number of QK_K blocks, and the input row holds one block of the input type per weight block
  (two Q8_0 blocks per Q2_0 block). A row that does not divide is a caller bug, so it is an assert,
  as `src/quant/q8_k.zig:quantize_q8_k` does; no error set.
- Operands are byte slices, because that is how `src/ops/matvec.zig` holds a tensor row and how the
  golden holds the `vec_dot` section; every multi-byte field is read little-endian.
- `src/ops/matvec.zig` keeps its exact dot: switching matvec to these dots is a later task.
- No `@mulAdd`, no reassociation: `a += b * c` stays a separate multiply and add, which is what the
  golden build's `-ffp-contract=off` did.

### 3. Files
- `src/ops/vec_dot_q8_k.zig` (new): `dot_q4_k`, `dot_q5_k`, `dot_q6_k` - a row of K-quant blocks
  against a row of Q8_K blocks.
- `src/ops/vec_dot_q8_0.zig` (new): `dot_q8_0`, `dot_q2_0` - a row of blocks against a row of Q8_0
  blocks.
- `src/ops/vec_dot_float.zig` (new): `dot_f32`, `dot_f16`, `dot_bf16` - one row of elements against
  one row of elements of the same format, summed as `ggml_float`.
- `src/ops.zig` (modify): re-export the eight dots and register the three new files' tests, next to
  the existing `vec_dot_type` re-exports.
- `tests/golden/matvec_test.zig` (modify): two tests that dot each matvec case's operand row with
  that case's `vec_dot` section through the new dots and pin ggml's half bit for bit, plus the count
  of rows each format checked. The synthetic one-block / last-block / several-blocks cases go in the
  three new source files' own test blocks, in the house style of `src/quant/q8_0.zig`.
No other file changes: `build.zig` needs no new row, because the golden tests go into the module
that already embeds `ops/matvec.bin`.

### 4. Design
Every dot has the shape `pub fn dot_<format>(row: []const u8, input: []const u8) f32`, where `row`
is the operand of the weight format and `input` the row of that format's `vec_dot_type`.

Block sizes are named in each file and pinned to the table the parser uses, as
`src/quant/k_quants.zig:scale_min` does: `q4_k_block_bytes = 144`, `q5_k_block_bytes = 176`,
`q6_k_block_bytes = 210`, `q8_k_block_bytes = 292`, `q8_0_block_bytes = 34`,
`q2_0_block_bytes = 18`, `float_element_bytes = 4` / `2`, and `qk_k = 256`, `qk_8_0 = 32`,
`qk_2_0 = 64`. Each file holds a `comptime` block asserting its sizes against
`gguf.tensor_type.block_bytes`.

Invariants, asserted at the top of every dot before any read:
- `assert(row.len % <format>_block_bytes == 0);` and `assert(input.len == blocks * <input>_block_bytes);`
  - `dot_q8_0` measures `blocks` from `row`, so a one-block-short Q8_0 input trips the second.
  - `dot_q2_0`'s input row is twice as long as its weight row in bytes, so the assert reads
    `input.len * q2_0_block_bytes == row.len * (2 * q8_0_block_bytes)`, which is false for an input
    row of `blocks` Q8_0 blocks as well as for any other length.
  - The float dots assert `row.len % element_bytes == 0` and `row.len == input.len`.
- Inside each K-quant dot, `aux32` is `[8]i64`: a `q8 * q6` product reaches 16256, so a block's
  signed 32-term sum stays inside `i32`, and `aux32` holds eight `i64` sums rather than C's `int32_t`
  so a row of more than 66 K-blocks cannot wrap. `sumi` (the `bsums * min` sum) stays `i32`, its
  bound is 8 * 2032 * 128, and `assert(@abs(sumi) <= 2_147_483_647)` before the convert.
- Each block's float part reproduces ggml's order exactly: for Q4_K and Q5_K, `sums[l] += d *
  @floatFromInt(aux32[l])` per block and `sumf -= dmin * @floatFromInt(sumi)` per block, with the
  eight `sums` lanes added into `sumf` only at the end; Q6_K has the same eight lanes and no min
  term; Q8_0 folds the scales as `(dx * dy)` and adds `@floatFromInt(sumi) * that`; Q2_0 forms
  `sumi` as two `d1 * sumi_block` adds and then `sumf += d0 * sumi`.
- Q4_K, Q5_K and Q6_K unpack the 12 or 16 scale/min bytes with the shifts and masks of the reference
  (`0x3F`, `>> 4`, `>> 6`, `kmask1 = 0x03`, `kmask2 = 0x0F`, `kmask3 = 0x30`), the `scales` of Q6_K
  read as `i8`, and Q5_K's `hmask` bit `m` walked as `@as(u8, 1) << bit` with `bit` in `0..7` - C's
  `uint8_t m <<= 1` would wrap in Zig, so the shift count stands in for it.
- Q6_K's 6-bit value is `@as(i8, @bitCast(@as(u8, low nibble) | (h << 4))) -% 32`: the 6-bit field
  lands in `i8` as `0..63`, and the bias is subtracted after.

Assertions per function (at least two): the two length guards above, plus a `comptime` assert of the
block sizes against `block_bytes`, plus inside the Q8_K dots an assert that the row's block count is
the input row's block count.

### 5. Template
`src/quant/k_quants.zig:scale_min` for the block-offset table and the `comptime` size assert;
`src/quant/q8_k.zig:quantize_q8_k` for the byte-slice guards; `tests/golden/matvec_test.zig:matvec_sections`
for walking a case's five sections.

### 6. Steps
1. `src/ops/vec_dot_q8_0.zig`: `dot_q8_0`, `dot_q2_0`, its `comptime` size asserts. Check: a probe
   copy of the two functions in C, run over one synthetic row, prints the same hex as Zig.
2. `src/ops/vec_dot_q8_k.zig`: the scale/min unpacker, then `dot_q4_k`, `dot_q5_k`, `dot_q6_k`.
   Check: `zig build test` still exits 0 (nothing references the files yet, so this compiles only
   when step 4 lands).
3. `src/ops/vec_dot_float.zig`: `dot_f32`, `dot_f16`, `dot_bf16`. Check: `zig build test` exits 0.
4. `src/ops.zig` re-exports and test registration. Check: `zig build test` compiles the three files.
5. Synthetic unit tests in each new file. Check: `zig build test` green, and each expected hex
   equals the hex the C probe printed for the same fixture.
6. The two golden tests in `tests/golden/matvec_test.zig`. Check: `zig build test` green; 128 rows
   pinned bit for bit.
7. `zig fmt src build.zig`, `fitness/run.sh`, then the mutation pass.

### 7. Tests
- `test "the Q4_K dot with a Q8_K row answers one block, a row of blocks and the last block alone"`
  (and the same-named test for Q5_K, Q6_K, Q8_0, Q2_0): a fixture block built by a rule stated in the
  test file, whose bytes' checksum is asserted as a literal so a fixture edit cannot slip past the
  pinned answer; the fixture asserts its own shape (a Q6_K scale that reads negative, a Q5_K `hmask`
  bit 7 set, a Q2_0 byte whose four 2-bit fields are all different, Q8 quants that read negative).
  Three cases per format: one block (result == the reference hex), a row of three blocks (result ==
  the reference hex, which is not the sum of the three one-block answers, so the per-block float
  order is pinned), and a row of three blocks in which only the last is non-zero (result == the one
  block's hex, and a row whose last block is zero while the first is not answers the first block's
  hex - which is what pins that the loop reads the last block and stops after it).
- `test "the float dots answer a row of elements, one element and the last element alone"`: 16
  elements (one `QK16` group), 20 elements (a group plus a tail, the partial-group case), and a row
  whose only non-zero element is the last; F32 accumulates in `f64`, so its 20-element answer differs
  from the same sum taken in `f32` order - and F16 and BF16 each convert their halves with
  `src/quant/float.zig`, pinned by the same hexes.
- `test "each dot reproduces the ggml half of its matvec case bit for bit"` (in
  `tests/golden/matvec_test.zig`): for each of the eight matvec cases, `dot(row, vec_dot section)`
  over all 16 rows, compared with `expectEqual` on the bits of ggml's value, with a counter per
  format asserted at the end (16 each, 128 in all) and every compared value asserted not the
  all-ones pattern.
- `test "the vec_dot row of a case is what its own dot consumes"` : the same walk, asserting the
  operand `a` section divides by the format's block size and the `vec_dot` section by the input type's
  block count - so the length guards are shown true of the golden, not only asserted - and that the
  eight cases walked are the eight formats this task names, counted, with the five other formats
  skipped and named by count.
Negative space: a K-quant input row one block short, a Q8_0 input row of `blocks` instead of
`2 * blocks` for Q2_0, and a float row of an odd element count all trip a length assert, so those
rows are refused rather than dotted; no test hands them in, because a Zig assert panics and the tree
has no panic test.

### 8. Fitness risks
- `build_ok`, `test_ok`, `test_releasesafe_ok`, `fmt_ok`, `fuzz_ok`, `golden_regen_ok`,
  `inspect_real_ok`, `forward_ok`: new files only, no product path changes; measured after the last
  edit as `not run` until then.
- `comment_ratio` (gate at most 0.307, base 0.302): the new files carry one doc comment per `pub fn`
  and few line comments; measured.
- `assert_density` (gate at least 2.0, base 2.008695652173913, density terms 924 asserts over 460
  functions): the dots are long functions with few asserts, so they add to the denominator; each new
  function carries its two length guards and the `comptime` size asserts are not counted, so the
  density must be measured and any shortfall closed with asserts that pin the block layout, never
  with `assert(true)`.
- `fn_lines_max` (gate at most 70): Q4_K/Q5_K/Q6_K are near the limit and may need the scale unpacker
  and the quant unpack split into file-scope helpers; measured.
- `line_length_max` (gate at most 100), `pub_undocumented` (gate: no new undocumented `pub fn`),
  `usize_count`, `recursive_fns`, `layer_violations`: none of the new code uses `usize` as a token,
  recursion, or an import above `ops`; measured.
- `tests` / `test_blocks`: new test blocks only add.
```fitness-prediction
{"files":78,"functions":570,"tests":691,"loc":35617,"fn_lines_max":65,"line_length_max":100,"asserts":952,"assert_density":2.008695652173913,"density_asserts":924,"density_functions":460,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":14,"vacuous_asserts":0,"guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":843,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.302,"pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":0.010235526084745088,"forward_routes_matched":0}
```

### 9. Out of scope
- Rewiring `src/ops/matvec.zig` (or the forward pass) to these dots; the golden half of `matvec.bin`
  is already pinned to a bound there and stays as it is.
- The `bsums` of a Q8_K block being validated: the dots read them, they do not check them.
- Any format outside the eight: Q4_0, Q5_0, the IQ formats, and the mixed `iq4_nl`-with-Q8_0 pair.
- Any dot path other than the scalar one the goldens pin (no SIMD, no AVX, no `ggml_vec_dot`
  dispatch table).
