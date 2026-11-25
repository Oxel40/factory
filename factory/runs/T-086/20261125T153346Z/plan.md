PLAN
## T-086: Golden data for the hyper-connection mix and combine

## 1. Goal

Record golden data for the hyper-connection path of `llama_model_qwen4exp::graph`: the non-fused
`build_hc_mix` (`src/models/qwen4exp.cpp:267-321`), the non-fused `build_hc_combine`
(`:323-351`) and the final mixer of `:446-452`, as a ninth `tests/golden/ops/*.bin` file in the
second op framing, plus the Zig test that re-derives every elementwise step from the recorded
stage-boundary values.

## 2. Assumptions

- "Placement as in T-082" means: generator `tests/golden/gen/hc_mix.c` added to `ops_gen` in
  `tests/golden/gen/run.sh` (the same list `tests/golden/gen/gdn_step.c` is in, run.sh:77), test
  `tests/golden/hc_mix_test.zig` added to the test-module table in `build.zig`, one new `op_id` in
  `tests/golden/sample.zig`.
- Two cases, both one token, both with the model's own bf16 projection weights read from the real
  shards: case 0 is the attention mix (`blk.0.hc_attn_down/up/inject/norm`) with `inject` and the
  combine on top; case 1 is the final mixer (`output_hc_down/up/norm`, `inject == NULL`, no
  combine). Those are the two calls the task names, and the difference between them (inject row,
  combined streams, block/residual input rows) is the shape this file exists to pin.
- The stage-boundary values named by the task are recorded as sections of the case, and the
  projection weights are not: the three weights of one case are 13 189 120 bytes of bf16. The one
  weight row recorded whole is the f32 RMSNorm gamma row, 10 240 values, because it is the norm's
  scale and it is small.
- The streams, the block output and the residual are drawn from the generator's rng (streams 30 and
  31, after the earlier generators' streams), exactly as the conv1d / gdn_step / dense_attn
  generators draw theirs; no recorded case comes from a real forward pass.
- The fused branches `ggml_dsv4_hc_pre_gated` (:293) and `ggml_dsv4_hc_post` (:338) record nothing:
  this repository has no reference implementation of either node to port, so the golden is the
  non-fused path only. This is stated in the README, not left implicit.
- `zig build test` needs the artifacts in the tree, so `bash tests/golden/gen/run.sh` runs before
  the build steps (§6), and every other `.bin` of `tests/golden/ops/` must come out byte-identical.

## 3. Files

The `+N −N` column is the output of
`git diff --no-index --numstat <base>/<file> <new>/<file>` measured in the scratch copy; the
"(N lines" of each appendix is the fenced block's own line count (§Appendix headings).

| file | purpose | change |
|---|---|---|
| `tests/golden/gen/hc_mix.c` | the generator: reads the model's widths and bf16 weights, builds the non-fused ggml graph for two cases, computes it single-threaded, writes `hc_mix.bin`, prints the README section | new, 726 lines — Appendix A |
| `tests/golden/hc_mix_test.zig` | the golden test: walks both cases, re-derives the norm, the `silu`, the mixed stream and the combine in f32, pins the two cases' checksums, shapes and ranges, pins the README needles | new, 664 lines — Appendix B |
| `tests/golden/gen/run.sh` | `hc_mix` added to `ops_gen` (line 77) and to the README-generating second-framing loop; the header prose now says nine generators and six second-framing programs | +15 −12 — Appendix C.2 (81 lines) |
| `tests/golden/sample.zig` | `pub const op_id_hc_mix: u32 = 5;` and the framing doc comments that say six case kinds | +12 −6 — Appendix C.3 (43 lines) |
| `tests/golden/ops_test.zig` | embeds `ops/hc_mix.bin`, adds its 445 528 bytes to the budget total `2 837 244`, adds the README's hyper-connection section to the section-order test and to the named-string list | +31 −14 — Appendix C.4 (114 lines) |
| `tests/golden/gen/gdn_step.c` | the total the README prints for all op files, `2 391 716` → `2 837 244` | +2 −2 — Appendix C.5 (14 lines) |
| `build.zig` | `.{ .root = "tests/golden/hc_mix_test.zig", .takes_ops = false }` in the test-module table (after the `dense_attn` row, line 89) | +1 −0 — Appendix C.1 (10 lines) |
| `tests/golden/ops/hc_mix.bin` | the artifact; written by the generator, never by hand | new, 445 528 bytes, sha256 `9b80d3e42637bb3ac4d5eecf34489add5032b0e3a79845249cfff8f188a8ba24` |
| `tests/golden/ops/README.md` | the generators' stdout, regenerated whole | 35 984 → 42 884 bytes, sha256 `d0cd458409a4a9f29a6c2052e5bffae07395cae74e20f2ce446b2bddef221dbe` |

Nothing under `src/` changes. No `.bin` other than `hc_mix.bin` changes byte for byte.

## 4. Design

### 4.1 The case, as bytes

`hc_mix.bin` is two cases in the framing `tests/golden/sample.zig` already reads: a 16-byte header
`uint32_t op_id, element_count, aux_count, output_count` (`op_id = 5`), then `element_count` f32 of
input, `aux_count` f32 of aux, `output_count` f32 of output, little-endian, all sections contiguous.
Widths are the model's own: `streams = qwen4exp.hyper_connection.count = 4`,
`width = qwen4exp.embedding_length = 2560`, `rank = qwen4exp.hyper_connection.low_rank = 320`,
`dim = streams * width = 10240` (`hc_dim` at :276), epsilon
`qwen4exp.attention.layer_norm_rms_epsilon = 1e-06` (the `f_norm_rms_eps` at :281), `aux_count = 5`
for both cases. Element offsets are container-scope constants in the test file, and every one of
them is pinned to a measured literal in its `comptime` block:

| name | value (elements) | what sits there |
|---|---|---|
| input `gamma_at` | 10 240 | the f32 gamma row, `1 + w`, stream order |
| input `block_at` (case 0 only) | 20 480 | the block output, 2 560 values |
| input `residual_at` (case 0 only) | 23 040 | the four residual streams |
| `mix_input_elements` / `head_input_elements` | 33 280 / 20 480 | end of the input section, case 0 / case 1 |
| output `lo_at` | 10 240 | the down-projection result, 320 values |
| output `gate_at` | 10 560 | the up-projection result (the gate), 10 240 values |
| output `silu_at` | 20 800 | `silu(lo/4)`, 320 values |
| output `mixed_at` | 21 120 | the mixed stream, 2 560 values |
| output `inject_at` (case 0 only) | 23 680 | the inject row, 4 values |
| output `combine_at` (case 0 only) | 23 684 | the combined streams, 10 240 values |
| `mix_output_elements` / `head_output_elements` | 33 924 / 23 680 | end of the output section, case 0 / case 1 |

Case sizes and the file size, each a `comptime` pin in Appendix B:
`mix_case_bytes == 268_852`, `head_case_bytes == 176_676`, `file_bytes == 445_528`, and the four
section counts `mix_input_elements == 33_280`, `mix_output_elements == 33_924`,
`head_input_elements == 20_480`, `head_output_elements == 23_680`. A section moved or resized in
either case moves one of those six numbers, and `hc_mix.bin.len == file_bytes` and
`cases[1].last_byte == hc_mix_bin.len` hold the bytes against the constants.

Every section offset is guarded so a wrong offset cannot read past its section:
`assert(index < cases[case_index].input_elements);`,
`assert(index < aux_elements);`, `assert(index < cases[case_index].output_elements);`,
`assert(section.len % 4 == 0);`, `assert(index * 4 + 4 <= section.len);`,
`assert(first + len <= hc_mix_bin.len);` and, for the disjointness the byte map asserts,
`assert(first < aux_first and aux_first < out_first);`.

### 4.2 The two orders the record exists to pin

The mean over the streams is not a sum in any order: `build_hc_mix` starts `mixed` at stream 0's
view (:302-304) and adds streams 1, 2 and 3 in that order (:305-310), then multiplies by `1/4` once
(:311). So `mixed[e]` is
`((gated[0*2560 + e] + gated[1*2560 + e]) + gated[2*2560 + e]) + gated[3*2560 + e] * (1/4)` —
the Zig re-derivation writes that order, and the README prints it. The combine's add is
`residual + block*w` with the block output repeated over the streams (:343-344) and each stream
scaled by its own `2*sigmoid(inject/4)` (:332-333): the four `inject` values are four different
weights, pinned by `assert(output_at(0, inject_at) != output_at(0, inject_at + streams - 1));`.

### 4.3 Zig test helpers (Appendix B)

```zig
fn at(section: []const u8, index: usize) f32
fn input_at(case_index: usize, index: usize) f32
fn aux_at(case_index: usize, index: usize) f32
fn output_at(case_index: usize, index: usize) f32
fn section_of(case_index: usize, which: Section) []const u8
fn walk_all(bytes: []const u8, expect_case: usize) !void
fn header_of(bytes: []const u8) !usize
fn shape_of(case_index: usize) Shape            // streams, width, rank, epsilon, inject: u32, f32, bool
fn rms_scale(stream: usize, case_index: usize) f32       // 1/sqrt(mean(x^2)+eps), preconditions stream < streams, mean > 0
fn derive_xn(case_index: usize, stream: usize, element: usize, scale: f32) f32
fn derive_silu(case_index: usize, index: usize) f32      // index < rank
fn derive_mixed(case_index: usize, element: usize, scales: [streams]f32) f32
fn derive_mixed_divided_first(case_index: usize, element: usize, scales: [streams]f32) f32
fn derive_combine(case_index: usize, stream: usize, element: usize) f32
fn sigmoid(x: f32) f32
fn scales_of(case_index: usize) [streams]f32
fn ulp_difference(made: f32, golden: f32) u32
fn worst_ulp_difference(made: []const f32, golden: []const u8) Report  // worst_ulp: u32, worst_index: usize
fn bits_differing(made: []const f32, golden: []const u8) u32
```

Every one of them states its precondition and its postcondition: `assert(stream < streams);`,
`assert(stream < streams and element < width);`, `assert(index < rank);`, `assert(element < width);`,
`assert(cases[case_index].output_elements == mix_output_elements);` (only the mix case combines),
`assert(mean > 0);`, `assert(std.math.isFinite(gamma));`, `assert(std.math.isFinite(total));`,
`assert(std.math.isFinite(made) and std.math.isFinite(golden));` (a NaN has no ulp distance),
`assert(apart <= 2 * @as(i64, std.math.maxInt(i32)));`, `assert(made.len * 4 == golden.len);`,
`assert(made.len > 0);`, `assert(report.worst_index < made.len);`.

Measured limits, each pinned by equality to what the run measures, never as slack:
`hc_ulp_max: u32 = 20_480` (the worst over both cases, at the mixed stream, where four gated streams
of ~1e3 cancel to a small value), `measured_ulp = [_][3]u32{ .{16, 2, 17_408}, .{23, 2, 20_480} }`
(normed streams, `silu`, mixed, per case), `measured_combine_ulp: u32 = 8_192`,
`silu_step_differing: u32 = 320` (every element of the row differs in bits from `silu(lo)` without
the division by 4), `divided_first_differing = [_]u32{ 2_429, 2_488 }`,
`combine_weight_differing: u32 = 10_240` (the whole row differs from `sigmoid(2*inject/4)`), and the
gate census `20_459` of `20 480` gates strictly between 0 and 1. The pins that hold them together:
`try expectEqual(measured_ulp[case_index][0], report.worst_ulp);` for each step,
`assert(measured_ulp[1][2] == hc_ulp_max);`, `assert(measured_combine_ulp < hc_ulp_max);` and
`try expectEqual(@as(u32, 20_459), strict);`.

### 4.4 Generator (Appendix A)

```c
static int read_hc_parameters(const struct gguf_context *ctx, const char *architecture, ...);
static int read_tensor_bytes(const struct gguf_context *gguf, FILE *shard, const char *name, ...);
static int read_hc_tensors(const struct gguf_context *gguf, FILE *shard, int with_inject);
static uint32_t check_gamma(void);                       /* gammas of the row that are not 1.0 */
static void draw_case(uint32_t case_index, int with_combine);
static int run_hc_case(float epsilon, int with_combine, uint32_t *nodes);
static void reference_hc(float epsilon, int with_combine);   /* plain-f32 reference of the same steps */
static int32_t ulp_order(float value);
static uint32_t ulp_apart(float made, float golden);
static uint32_t largest_ulp_difference(const float *made, const float *golden, uint64_t count);
static void keep_case(uint32_t case_index, int with_combine);
static int same_case_as_pass_one(uint32_t case_index, int with_combine);
static uint32_t worst_reference_ulp(int with_combine);
static void print_hc_readme(const struct model *model, uint32_t worst_ulp, ...);
static void print_hc_case(uint32_t case_index, int with_combine, uint32_t nodes, ...);
static int write_hc_case(FILE *out, int with_combine, float epsilon);
static int load_case_tensors(const struct model *model, int with_combine);
int main(int argc, char **argv);
```

It is run twice and the two passes are compared (`same_case_as_pass_one`), so a case whose bytes
depend on heap order or on a second accumulation fails there rather than in the README: the largest
ulp difference between the recorded bytes and the plain-f32 reference of the same four steps is what
the README prints, `20480`, and the Zig file pins the same number. `main` refuses (returns 1) when a
tensor name does not resolve, and the README records the graph node counts of the two cases, 28 and
19, from the actual graph.

## 5. Template

- `tests/golden/gen/gdn_step.c:main` and `tests/golden/gen/conv1d.c:run_case` — the second-framing
  generator shape: read widths from the GGUF metadata, read the model's own bytes, draw the inputs,
  build the graph, compute on one thread, write one case per `write_*_case`, print the README
  section from `print_*_readme`. Appendix A follows it, including the `model` and rng helpers that
  file imports from the shared `tests/golden/gen/ops.h`.
- `tests/golden/gdn_step_test.zig` — the second-framing Zig shape: the `at`/`input_at`/`aux_at`/
  `output_at` accessors, `ulp_order`/`ulp_difference`/`within_ulp_bound`/`worst_ulp_difference`,
  `walk_all`, and the assert-after-each-loop that pins the bound constant to the measured worst.
  Appendix B follows it and adds `bits_differing`, because the two orders of §4.2 are pinned by
  counting the elements a *different* order moves, not by a bound.
- `tests/golden/ops_test.zig:"the op files fit the budget the README states"` — the byte-total and
  README-needle shape Appendix C.4 extends.

## 6. Steps

Run each Check in the tree its step leaves; every number below was measured in the scratch copy.

1. Write `tests/golden/gen/hc_mix.c` as Appendix A, whole.
   Check: `wc -l tests/golden/gen/hc_mix.c` → `726`.
2. Apply Appendix C.2 to `tests/golden/gen/run.sh` and Appendix C.5 to
   `tests/golden/gen/gdn_step.c`.
   Check: `grep -c hc_mix tests/golden/gen/run.sh` → `3`;
   `grep -n 'ops_gen=' tests/golden/gen/run.sh` →
   `77:ops_gen=( rms_norm matvec swiglu mrope router conv1d gdn_step dense_attn hc_mix )`;
   `grep -n '2 837 244' tests/golden/gen/gdn_step.c` →
   `396:           (unsigned) step_case_bytes, step_case_count, "2 837 244 bytes");`
3. Generate the artifacts before anything reads them: `bash tests/golden/gen/run.sh` (about 2 minutes;
   give it a `timeout` of its own).
   Check: `stat -c %s tests/golden/ops/hc_mix.bin` → `445528`;
   `sha256sum tests/golden/ops/hc_mix.bin` →
   `9b80d3e42637bb3ac4d5eecf34489add5032b0e3a79845249cfff8f188a8ba24`;
   `sha256sum tests/golden/ops/README.md` →
   `d0cd458409a4a9f29a6c2052e5bffae07395cae74e20f2ce446b2bddef221dbe`;
   `stat -c %s tests/golden/ops/README.md` → `42884`.
   The eight existing `.bin` files must be unchanged: `git status --porcelain tests/golden/ops/`
   lists only `hc_mix.bin` and `README.md`.
4. Apply Appendix C.3 to `tests/golden/sample.zig`.
   Check: `grep -n 'op_id_hc_mix' tests/golden/sample.zig` → `294:pub const op_id_hc_mix: u32 = 5;`
5. Write `tests/golden/hc_mix_test.zig` as Appendix B, whole.
   Check: `wc -l tests/golden/hc_mix_test.zig` → `664`.
6. Apply Appendix C.1 to `build.zig` and Appendix C.4 to `tests/golden/ops_test.zig`.
   Check: `grep -n 'hc_mix' build.zig` →
   `89:        .{ .root = "tests/golden/hc_mix_test.zig", .takes_ops = false },`;
   `grep -n '2_837_244' tests/golden/ops_test.zig` → `202:    try std.testing.expectEqual(@as(u64, 2_837_244), total);`
7. `zig fmt --check tests build.zig` and `zig build test` (exit 0; the log prints per-binary test
   counts, read the exit code, not the `--listen=-` line).
8. `FITNESS_STEP_TIMEOUT_S=600 bash fitness/run.sh . "$TMPDIR/fit"`: every gate passes; the numbers
   are §8's block.
9. Optional, cheap, and only over this diff: the mutation pass the round prompt shows, with the task
   base. Do not start a whole-`src/` pass.

## 7. Tests

The 12 `test` declarations of Appendix B and the four changed ones of Appendix C.4. Each entry names
what separates it from the weakened guard.

1. `the second framing's sixth kind walks two cases that cover the file exactly` — both cases'
   headers carry `op_id == 5` and the counts of §4.1; the three section slices are contiguous inside
   the file (`assert(first < aux_first and aux_first < out_first);`); the walk ends
   (`assert(try walk.next() == null);`); a file cut one byte short and a file whose input section is
   cut both refuse `error.TruncatedOpCase`, and an empty buffer refuses at `init`, not at the first
   `next`.
2. `a doubled file and a header of another kind are refused at both entry points` — the doubled file
   over `op_case_count_max` refuses `error.OpCaseCountTooLarge`; `sample.read_op_case(hc_mix_bin,
   sample.op_id_mrope)` refuses `error.UnknownOp` and so does the `OpCases.init` walk's `next()`:
   each refusal is named once per entry point, because the framing has two.
3. `the two cases' bytes carry the checksums the run measured` — the whole-file checksum and each
   case's three section checksums equal what the generator measured; this is what notices one
   section's bytes swapped for another's while the counts stay right.
4. `the aux sections name both shapes and only case 0 has an inject` — streams 4, width 2560, rank
   320 for both; `mix.inject` true and `head.inject` false; the two epsilons equal; and
   `assert(aux_at(0, 4) != aux_at(1, 4));`, the flag read as a non-zero asymmetric value rather than
   as a shared constant.
5. `the normed streams are the grouped rms norm times the recorded gamma row` — per case, the worst
   ulp distance equals `measured_ulp[case_index][0]` (16 and 23) and stays inside `hc_ulp_max`; and
   `assert(made[0] != made[width]);`, `assert(made[dim - 1] != made[width - 1]);` — the four streams
   are four different rows, so a re-derivation that used one row for all four cannot pass.
6. `the gamma row is the model's norm row and is not a row of ones` — the count of gammas that are
   not exactly 1.0 equals the `10240` the README prints, `try expect(not_one > 0);`, and
   `assert(input_at(0, gamma_at) != input_at(1, gamma_at));`: the two cases read different rows, so a
   fixture built of ones (which would make the norm's scale step a no-op) is refused by the file.
7. `the recorded silu is the silu of the down-projection's result divided by the streams` — worst ulp
   equals `measured_ulp[case_index][1]`, and `try expectEqual(silu_step_differing,
   bits_differing(&raw, golden));` pins that all 320 elements differ in bits from `silu(lo)` — the
   division by 4 is inside the recorded step, not outside it.
8. `the mixed stream is the gated mean of the four streams in the graph's own order` — worst ulp
   equals `measured_ulp[case_index][2]` (17 408 and 20 480, the latter setting `hc_ulp_max`), and the
   per-case count of elements that differ in bits from a mean that divides each stream before adding
   equals `divided_first_differing` (2 429 and 2 488): the two summation orders are separated by
   thousands of elements, so neither order can stand in for the other.
9. `the final mixer's case has no inject row and no combined streams` — case 1's `output_count` equals
   `head_output_elements` and its section ends exactly at `mixed_at + width`
   (`assert(inject_at == head_output_elements);`); its input ends at `block_at`
   (`assert(residual_at > head_input_elements);`). The negative space of the whole file.
10. `the combined streams add the scaled block output to each residual stream` — worst ulp equals
    `measured_combine_ulp` (8 192) and stays inside `hc_ulp_max`; all 10 240 elements differ from the
    weighting `sigmoid(2*inject/4)` instead of `2*sigmoid(inject/4)`; and the inject row holds four
    different values.
11. `every recorded value of both cases is finite and inside the ranges the README records` — every
    f32 of all three sections of both cases is finite and the count of them equals
    `(file_bytes - 32) / 4`; of the 20 480 gates, exactly `20_459` give a `sigmoid` strictly between
    0 and 1 (measured: smallest gate -13.440826, largest 23.037706, first gate that rounds to exactly
    1.0 at 16.650892, none reaching 0.0).
12. `the README's hyper-connection section states the counts, the order and the cost` — the nine
    needles of Appendix B are present in `ops/README.md`, including the section heading,
    `((gated[0*2560 + e] + gated[1*2560 + e]) + gated[2*2560 + e]) + gated[3*2560 + e]`,
    `residual + block*w`, `qwen4exp.hyper_connection.count`, `blk.0.hc_attn_down.weight`,
    `output_hc_down.weight` and `the nine .bin files this run writes cost 2 837 244 bytes in all`;
    and the section order is pinned by offsets, `assert(attn_section < hc_section);`, plus
    `assert(std.mem.indexOf(u8, ops_readme, "unknown") == null);` — the run resolved every tensor
    name. A needle pins presence, so the order needs the offset compare.
13. `ops_test.zig` byte accounting — `assert(hc_mix_bin.len == 445_528);`, the sum of the nine files
    `try std.testing.expectEqual(@as(u64, 2_837_244), total);` and
    `try std.testing.expect(std.mem.indexOf(u8, ops_readme, "cost 2 837 244 bytes in all") != null);`.
14. `ops_test.zig` named-string list gains `"hc_mix.bin"`; its hyper-connection section heading is
    the sixth kind's string of §7 item 12.
15. `ops_test.zig` section-order test gains the hyper-connection heading and
    `assert(attn_section < hc_section);`.

## 8. Fitness risks

- `line-length` (≤ 100, gate, fixed): the two new files are the risk. Measured after the change:
  `line_length_max = 100`, and `zig fmt` does not reflow anything, so the limits are typed in.
- `no-vacuous-asserts` (≤ 0, gate): the first draft of Appendix B had three the analyzer names
  (`own_definition` for a byte-map pair `residual_at + dim == mix_input_elements` and
  `combine_at + dim == mix_output_elements`, `comptime_twin` for a runtime copy of a comptime
  checksum compare). They are gone, replaced by the four measured-literal section-count pins of §4.1.
  Measured: `vacuous_asserts = 0`. Every pinned number in §4.1 and §4.3 is a literal the bytes
  produce, never a sum of the constants that define it.
- `assertion-density` (≥ 2.0, fixed): measured `2.02755905511811`, above the gate but close to it.
  Do not add restating asserts to pad it; do not delete asserts to fix anything else.
- `tests-never-shrink` / `fuzz-tests-never-shrink`: `tests` goes 408 → 420 (12 in the new file, plus
  the framing tests of C.3/C.4); `fuzz_tests` stays 6.
- `function-length` (≤ 70, fixed): the largest Zig and C functions here are below it; measured
  `fn_lines_max = 65` tree-wide.
- `referenced-files` / `registered-files`: the new Zig file must be in `build.zig`'s test table
  (C.1) or it is an unreferenced file; the new `.c` must be in `run.sh`'s `ops_gen` or nothing builds
  it. `build.zig` roots `hc_mix_test.zig` in exactly one module and it reaches `sample.zig` by the
  relative `@import("sample.zig")` the sibling test files use — not by adding a second module for
  `sample.zig`, which is a compile error (`file exists in modules ...`).
- `layering` / `no-import-cycles`: nothing in `src/` moves, so nothing can import upward.
- `explicit-int-sizes` (`usize_count`, advisory `no_increase`): 135 → 189. The new file declares
  `usize` shape constants the way its two newest siblings do (`dense_attn_test.zig` 91,
  `gdn_step_test.zig` 44). It is a warning, not a gate; do not retype the constants to `u32` to
  chase it.
- Artifacts: the eight existing `.bin` files must not move. Measured after `bash
  tests/golden/gen/run.sh`: all eight unchanged, and `hc_mix.bin` reproduces to the same sha256 on a
  second run.
- The README is the generators' stdout, not a hand-written file, so the counts in it are only as
  good as the `printf` that prints them; §7 item 12 and items 13-14 pin the number-bearing lines
  verbatim from the regenerated file.

```fitness-prediction
{"loc": 22666, "tests": 420, "asserts": 537, "assert_density": 2.02755905511811, "line_length_max": 100, "fn_lines_max": 65, "vacuous_asserts": 0, "usize_count": 189, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "inspect_real_ok": 1, "unreferenced_files": 0, "unregistered_files": 0, "layer_violations": 0, "parse_errors": 0, "todo_count": 0}
```

`fuzz_edges` is left out: the analyzer's edge count moves between runs of the same tree (844 here).
Every number in the block is measured by `fitness/run.sh` on the scratch copy that holds Appendices
A, B and C.1-C.5, not estimated.

## 9. Out of scope

- Nothing under `src/`: no `src/ops/hyper_connection.zig`, no change to `src/ops/rms_norm.zig`,
  `src/ops/attention.zig` or `src/model/config.zig`. The runtime op is a later task; this one records
  bytes. No `bench/` change either.
- Do not touch the other eight generators' case data or any existing `.bin`. If
  `tests/golden/gen/run.sh` rewrites one, the change is wrong: revert the generator, do not commit
  the new bytes.
- Do not hand-edit `tests/golden/ops/README.md`; it is regenerated in §6 step 3. Edit
  `tests/golden/gen/hc_mix.c` (and C.5's `gdn_step.c` line) instead.
- Do not record the fused branches `ggml_dsv4_hc_pre_gated` / `ggml_dsv4_hc_post`, and do not add a
  case for a second token or for `hc_count != 4`.
- Do not add a multi-token or batched case, no `--accuracy` mode, no new file under
  `tests/golden/gen/`, no new module in `build.zig`.
- No whole-tree mutation run, and do not write any report file other than your own round report.
- `tests/equivalent_mutants.jsonl`, `docs/`, `BACKLOG.md` and `fitness/` are not yours.

---

## Appendix A: tests/golden/gen/hc_mix.c (726 lines, the whole file as the scratch tree holds it)

Write it whole; the implementer must not reconstruct any of it from §4.

```c
/* hc_mix.c -- the hyper-connection mix, combine and final mixer of the second golden framing's
   sixth case kind.

   The three ops are the ones of src/models/qwen4exp.cpp: `build_hc_mix` at :267-321,
   `build_hc_combine` at :323-351 and the final mixer of the whole model, the same `build_hc_mix`
   called at :446-449 with `inject == NULL` and no combine after it. This file records the values
   at the *stage boundaries* of those functions and not the projections themselves: the down, up and
   inject projections of the model are bf16 matrices of 10 240 x 320, 320 x 10 240 and 10 240 x 4
   (`blk.0.hc_attn_down.weight` and friends), 6 553 600, 6 553 600 and 81 920 bytes, and a recorded
   copy of all three would be the megabytes the task refuses. What the file holds is what each step
   of the two functions is handed and what it writes back, so the steps between the projections --
   the grouped RMSNorm with its gamma, the `silu` of the down-projection's result divided by the
   stream count, the `sigmoid` gate, the mean over the streams and the `2*sigmoid` scatter of the
   combine -- are all checkable against ggml's own numbers.

   The projections are still ggml's, on the model's own bytes: the generator reads the four tensors
   of `blk.0.hc_attn_*` for case 0 and the three `output_hc_*` of the final mixer for case 1, and
   hands their block bytes to ggml as bf16 tensors, so `ggml_mul_mat` runs on exactly the weights
   the model runs on. Only their *results* are recorded, one stage at a time. The one projection
   small enough to record whole is the norm: `blk.0.hc_attn_norm.weight` is f32 and 10 240 values,
   40 960 bytes, and the model's gamma is folded to `1 + w` by the converter
   (src/models/qwen4exp.cpp:279-280), so the recorded row is the gamma the RMSNorm is scaled by.

   What is drawn is the input the streams carry and, for case 0, the block output and the residual
   the combine adds: no recorded case can come from a real forward pass of the model, because a real
   one of this model reads 83.6 GiB of shards. */

#include "ops_common.h"

#include <stddef.h>

/* The four counts of one hyper-connection case of the second framing: `op_id`, `element_count`,
   `aux_count`, `output_count`. The id is the sixth of the framing's case kinds; the five others are
   0 (mRoPE), 1 (the MoE router), 2 (the causal conv1d), 3 (the recurrent step) and 4 (the dense
   gated attention). */
#define hc_op_id            5u
/* Hyper-connection streams and their width: `qwen4exp.hyper_connection.count` and
   `embedding_length` (src/models/qwen4exp.cpp:355 reads the count, :276 multiplies it by n_embd).
   `hc_dim` is what `build_hc_mix` calls `hc_dim`, the row length of the three projections. */
#define hc_streams          4u
#define hc_width         2560u
#define hc_dim          10240u
/* Rank of the two projections: `qwen4exp.hyper_connection.low_rank`, and the row length of
   `blk.0.hc_attn_up.weight` (ne = [320, 10 240]) and the column count of `..._down` ([10 240, 320]). */
#define hc_low_rank        320u

/* Elements of one case's sections. The input section is every operand of the steps between the
   projections, in the order the graph reaches them; the output section is what those steps wrote. */
#define hc_stream_elements (hc_streams * hc_width)                    /* 10 240 */
#define hc_gate_elements   hc_stream_elements                         /* 10 240 */
#define hc_block_elements  hc_width                                   /*  2 560 */
/* Elements of the input section: case 0 carries the block output and the residual streams on top of
   the streams and the gamma row that case 1, the final mixer, has. Units: f32 elements. */
#define hc_head_in_elements (hc_stream_elements * 2u)                       /* 20 480 */
#define hc_mix_in_elements (hc_head_in_elements + hc_block_elements + hc_stream_elements)
                                                                            /* 33 280 */
/* Elements of the output section: the normed streams, the two projections' results, the `silu` of
   the scaled down-projection and the mixed stream; case 0 adds the inject row and the combined
   streams. */
#define hc_head_out_elements (hc_stream_elements + hc_low_rank + hc_gate_elements + hc_low_rank + \
                              hc_width)                                     /* 23 680 */
#define hc_mix_out_elements (hc_head_out_elements + hc_streams + hc_stream_elements)
                                                                            /* 33 924 */
/* The third section: the three widths of the shape, the RMSNorm epsilon and whether this case has
   an inject at all. Five f32, the way a dense-attention case carries its four counts. */
#define hc_aux_elements 5u
/* Bytes of one case header of the second framing: four little-endian `uint32_t`. */
#define hc_header_bytes 16u
/* Cases this file writes: the attn mix with its combine, and the final mixer. */
#define hc_case_count 2u
/* The two rng streams, after the dense-attention generator's three. */
#define hc_stream_base (2u * first_framing_case_count + 16u)
/* The drawn scale of the streams, the block output and the residual. Units: f32 values. It is
   `scale_large` of `ops_common.h`, the same span the RMSNorm goldens draw over: a sum of squares
   over 2 560 of them is 2.56e9, a value an f32 accumulator adds to with a rounding of its own. */
#define hc_draw_scale 1.0e3

/* The operands of one case, as the file holds them, and what the steps wrote. The two sections are
   whole cases at a time: case 1 leaves the three combine arrays alone. */
static float x_drawn[hc_stream_elements];
static float lo[hc_low_rank];
static float gate[hc_gate_elements];
static float inject[hc_streams];
static float block_drawn[hc_block_elements];
static float residual_drawn[hc_stream_elements];
static float xn_made[hc_stream_elements];
static float silu_made[hc_low_rank];
static float mixed_made[hc_width];
static float combine_made[hc_stream_elements];

/* The model's weight bytes of one case: the norm row (f32) and the three projections (bf16). One
   set, refilled per case, because case 0 reads `blk.0.hc_attn_*` and case 1 the `output_hc_*`. */
static float norm_words[hc_stream_elements];
static uint8_t down_bytes[hc_dim * hc_low_rank * 2u];
static uint8_t up_bytes[hc_low_rank * hc_dim * 2u];
static uint8_t inject_bytes[hc_dim * hc_streams * 2u];

/* The graph of one case holds the two projections (6 553 600 bytes of bf16 each), the norm row, the
   streams and the intermediates of the two functions, so its arena is sized for all of them. */
#define hc_context_bytes (24u << 20)
#define hc_work_bytes (1u << 20)
static uint8_t hc_context_buffer[hc_context_bytes];

/* The model's three hyper-connection widths, read the way the model reads them
   (src/models/qwen4exp.cpp:355 and the metadata of `inspect`). */
struct hc_shape {
    uint32_t streams;  /* qwen4exp.hyper_connection.count */
    uint32_t low_rank; /* qwen4exp.hyper_connection.low_rank */
};

/* Reads the two widths and refuses a model they do not describe. Returns 0 when `shape` holds them,
   -1 with the reason on stderr. */
static int read_hc_parameters(const struct gguf_context * ctx, const char * architecture,
                              struct hc_shape * shape) {
    const char * name[2] = { "hyper_connection.count", "hyper_connection.low_rank" };
    uint32_t * field[2] = { &shape->streams, &shape->low_rank };
    char key[128];
    for (unsigned index = 0; index < 2u; ++index) {
        snprintf(key, sizeof key, "%s.%s", architecture, name[index]);
        if (!meta_u32(ctx, key, field[index])) {
            fprintf(stderr, "no shard carries an integer %s\n", key);
            return -1;
        }
    }
    if (shape->streams != hc_streams || shape->low_rank != hc_low_rank) {
        fprintf(stderr, "%s is a model with hyper_connection.count=%" PRIu32 " and low_rank=%" PRIu32
                        ", not the 4 and 320 this file records\n",
                architecture, shape->streams, shape->low_rank);
        return -1;
    }
    return 0;
}

/* The model's own bytes of one tensor, whole. `ne0 x ne1` is the shape the tensor must have, and
   `bytes` the size it must have: a tensor of another shape or type is refused rather than read. */
static int read_tensor_bytes(const struct gguf_context * gguf, FILE * shard, const char * name,
                             enum ggml_type type, int64_t ne0, int64_t ne1, void * dst,
                             uint64_t bytes) {
    struct tensor_ref ref;
    memset(&ref, 0, sizeof ref);
    if (find_tensor(gguf, name, type, &ref) || !ref.found) {
        return 1;
    }
    const int64_t * ne = gguf_get_tensor_ne(gguf, ref.tensor_id);
    if (ne[0] != ne0 || ne[1] != ne1 || ne[2] != 1 || ne[3] != 1) {
        fprintf(stderr, "tensor '%s' is %" PRId64 " x %" PRId64 ", the graph expects %" PRId64
                        " x %" PRId64 "\n", name, ne[0], ne[1], ne0, ne1);
        return 1;
    }
    if ((uint64_t) gguf_get_tensor_size(gguf, ref.tensor_id) != bytes) {
        fprintf(stderr, "tensor '%s' is %" PRId64 " bytes, %" PRIu64 " were asked for\n", name,
                gguf_get_tensor_size(gguf, ref.tensor_id), bytes);
        return 1;
    }
    const off_t file_offset = (off_t)(gguf_get_data_offset(gguf) +
                                      gguf_get_tensor_offset(gguf, ref.tensor_id));
    if (fseeko(shard, file_offset, SEEK_SET) != 0 || fread(dst, bytes, 1, shard) != 1) {
        fprintf(stderr, "reading the whole of '%s' failed\n", name);
        return 1;
    }
    return 0;
}

/* The four tensors of one case, from the shard that holds all of them. `with_inject` is 0 for the
   final mixer, whose weights are the three `output_hc_*` and which has no inject at all. */
static int read_hc_tensors(const struct gguf_context * gguf, FILE * shard, int with_inject) {
    if (read_tensor_bytes(gguf, shard, with_inject ? "blk.0.hc_attn_norm.weight"
                                                   : "output_hc_norm.weight",
                          GGML_TYPE_F32, (int64_t) hc_dim, 1, norm_words,
                          hc_stream_elements * sizeof(float)) != 0) {
        return 1;
    }
    if (read_tensor_bytes(gguf, shard, with_inject ? "blk.0.hc_attn_down.weight"
                                                   : "output_hc_down.weight",
                          GGML_TYPE_BF16, (int64_t) hc_dim, (int64_t) hc_low_rank, down_bytes,
                          sizeof down_bytes) != 0) {
        return 1;
    }
    if (read_tensor_bytes(gguf, shard, with_inject ? "blk.0.hc_attn_up.weight"
                                                   : "output_hc_up.weight",
                          GGML_TYPE_BF16, (int64_t) hc_low_rank, (int64_t) hc_dim, up_bytes,
                          sizeof up_bytes) != 0) {
        return 1;
    }
    if (!with_inject) {
        return 0;
    }
    return read_tensor_bytes(gguf, shard, "blk.0.hc_attn_inject.weight", GGML_TYPE_BF16,
                             (int64_t) hc_dim, (int64_t) hc_streams, inject_bytes,
                             sizeof inject_bytes);
}

/* Every gamma is a number the norm can be scaled by: the model's converter folds each to `1 + w`
   (src/models/qwen4exp.cpp:279-280), and a non-finite one would make the recorded norm meaningless.
   Counts the gammas that are not exactly 1, which is what the README states about the row. */
static uint32_t check_gamma(void) {
    uint32_t not_one = 0u;
    for (uint32_t index = 0; index < hc_stream_elements; ++index) {
        assert(isfinite(norm_words[index]));
        not_one += (norm_words[index] != 1.0f) ? 1u : 0u;
    }
    return not_one;
}

/* Draws the streams a case mixes, and for the combine case the block output and the residual it
   adds to. The streams are the residual streams `res_hc` of src/models/qwen4exp.cpp:360, which the
   model carries from block to block and which grow with depth; they are drawn over the same span as
   the RMSNorm goldens' vector, because the one property that matters here is that the sum of
   2 560 of their squares is a value an f32 accumulator rounds on its own. */
static void draw_case(uint32_t case_index, int with_combine) {
    rng_seed_stream(rng_seed + hc_stream_base + case_index);
    rng_fill(x_drawn, hc_stream_elements, hc_draw_scale);
    if (with_combine) {
        rng_fill(block_drawn, hc_block_elements, hc_draw_scale);
        rng_fill(residual_drawn, hc_stream_elements, hc_draw_scale);
    }
}

/* The graph of one case: `build_hc_mix` node for node at the recorded widths, and for case 0
   `build_hc_combine` after it. The two bf16 projections and the norm row are the model's own bytes;
   what the graph hands back is copied out of every stage boundary the file records. Returns 0, or
   -1 with the reason on stderr. */
static int run_hc_case(float epsilon, int with_combine, uint32_t * nodes) {
    struct ggml_init_params params = {
        /* .mem_size   = */ hc_context_bytes,
        /* .mem_buffer = */ hc_context_buffer,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == NULL) {
        fprintf(stderr, "ggml_init refused the %u MiB arena of one hyper-connection case\n",
                hc_context_bytes >> 20);
        return -1;
    }
    /* The streams as the model carries them: [n_embd, hc, nt, 1] with nt = 1
       (src/models/qwen4exp.cpp:360,374). The gamma row is the same shape, which is what the
       [n_embd, hc] norm weight of `find_or_get_norm` reshapes to. */
    struct ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hc_width, hc_streams, 1, 1);
    struct ggml_tensor * w_norm = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hc_width, hc_streams, 1,
                                                     1);
    assert((uint64_t) ggml_nelements(x) == hc_stream_elements);
    assert((uint64_t) ggml_nbytes(w_norm) == hc_stream_elements * sizeof(float));
    memcpy(x->data, x_drawn, hc_stream_elements * sizeof(float));
    memcpy(w_norm->data, norm_words, hc_stream_elements * sizeof(float));

    /* The grouped RMSNorm and its gamma: `ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), w_norm)` at
       src/models/qwen4exp.cpp:281. ggml_rms_norm reduces over ne[0] only, so with ne[0] = n_embd it
       normalizes each stream on its own -- the "grouped" of the comment at :279-280. */
    struct ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, epsilon), w_norm);
    xn = ggml_reshape_2d(ctx, xn, hc_dim, 1); /* :282, the [hc_dim, nt] view the projections read */
    struct ggml_tensor * w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, hc_dim, hc_low_rank);
    struct ggml_tensor * w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, hc_low_rank, hc_dim);
    assert((uint64_t) ggml_nbytes(w_down) == sizeof down_bytes);
    assert((uint64_t) ggml_nbytes(w_up) == sizeof up_bytes);
    memcpy(w_down->data, down_bytes, sizeof down_bytes);
    memcpy(w_up->data, up_bytes, sizeof up_bytes);

    /* `build_lora_mm(w_down, xn)` is `ggml_mul_mat(w, cur)` (src/llama-graph.cpp:1518), and the
       result is divided by the stream count before the `silu` of src/models/qwen4exp.cpp:286. */
    struct ggml_tensor * lo_t = ggml_mul_mat(ctx, w_down, xn);
    struct ggml_tensor * silu_t = ggml_silu(ctx, ggml_scale(ctx, lo_t, 1.0f / (float) hc_streams));
    struct ggml_tensor * gate_t = ggml_mul_mat(ctx, w_up, silu_t); /* :287 */
    assert((uint64_t) ggml_nelements(lo_t) == hc_low_rank);
    assert((uint64_t) ggml_nelements(gate_t) == hc_gate_elements);

    /* The non-fused branch of :297-312: the sigmoid gate, and the mean over the streams as a view
       of stream 0 made contiguous, then one `ggml_add` per remaining stream, then the 1/hc scale.
       The fused branch (`ggml_dsv4_hc_pre_gated`, :293) is not this file: the fused node's
       `llm_dense_gemm`-style kernel has no reference in this repository to port from, exactly as
       for the recurrent step's `GGML_OP_GATED_DELTA_NET`. */
    struct ggml_tensor * gated = ggml_mul(ctx, xn, ggml_sigmoid(ctx, gate_t));
    gated = ggml_reshape_3d(ctx, gated, hc_width, hc_streams, 1); /* :299 */
    const int64_t stride = ggml_row_size(gated->type, hc_width) * hc_streams; /* :303 */
    struct ggml_tensor * mixed = ggml_cont(ctx, ggml_view_2d(ctx, gated, hc_width, 1, stride, 0));
    assert(ggml_is_contiguous(mixed));
    for (uint32_t stream = 1; stream < hc_streams; ++stream) {
        mixed = ggml_add(ctx, mixed, ggml_view_2d(ctx, gated, hc_width, 1, stride,
                                                  ggml_row_size(gated->type, hc_width) * stream));
    }
    mixed = ggml_scale(ctx, mixed, 1.0f / (float) hc_streams); /* :311 */
    assert((uint64_t) ggml_nelements(mixed) == hc_width);

    struct ggml_tensor * inject_t = NULL;
    struct ggml_tensor * cur = NULL;
    if (with_combine) {
        struct ggml_tensor * w_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, hc_dim, hc_streams);
        assert((uint64_t) ggml_nbytes(w_inject) == sizeof inject_bytes);
        memcpy(w_inject->data, inject_bytes, sizeof inject_bytes);
        inject_t = ggml_mul_mat(ctx, w_inject, xn); /* :316 */
        assert((uint64_t) ggml_nelements(inject_t) == hc_streams);
        /* build_hc_combine: `2*sigmoid(inject/hc)` (:332-333), the [1, hc, nt] reshape (:341), the
           block output repeated over the streams (:343-344) and the add (:346). */
        struct ggml_tensor * w = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject_t,
                                                                             1.0f / hc_streams)),
                                            2.0f);
        w = ggml_reshape_3d(ctx, w, 1, hc_streams, 1);
        struct ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc_width, 1, 1);
        memcpy(b->data, block_drawn, hc_block_elements * sizeof(float));
        b = ggml_reshape_3d(ctx, b, hc_width, 1, 1);
        b = ggml_repeat_4d(ctx, b, hc_width, hc_streams, 1, 1);
        struct ggml_tensor * residual = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hc_width, hc_streams,
                                                           1, 1);
        memcpy(residual->data, residual_drawn, hc_stream_elements * sizeof(float));
        cur = ggml_add(ctx, residual, ggml_mul(ctx, b, w));
        assert((uint64_t) ggml_nelements(cur) == hc_stream_elements);
    }

    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, mixed);
    if (cur != NULL) {
        ggml_build_forward_expand(graph, cur);
    }
    static uint8_t work_storage[hc_work_bytes];
    const struct ggml_cplan planned = ggml_graph_plan(graph, 1, NULL); /* one thread, no pool */
    if (planned.work_size > hc_work_bytes) {
        fprintf(stderr, "the hyper-connection graph needs %zu work bytes, the buffer holds %u\n",
                planned.work_size, hc_work_bytes);
        ggml_free(ctx);
        return -1;
    }
    struct ggml_cplan plan = planned;
    plan.work_data = work_storage;
    const enum ggml_status status = ggml_graph_compute(graph, &plan);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "the hyper-connection graph answered %d\n", (int) status);
        ggml_free(ctx);
        return -1;
    }
    *nodes = (uint32_t) ggml_graph_n_nodes(graph);
    /* Every stage boundary the file records, copied out of the tensor ggml wrote it into. */
    memcpy(xn_made, xn->data, hc_stream_elements * sizeof(float));
    memcpy(lo, lo_t->data, hc_low_rank * sizeof(float));
    memcpy(gate, gate_t->data, hc_gate_elements * sizeof(float));
    memcpy(silu_made, silu_t->data, hc_low_rank * sizeof(float));
    memcpy(mixed_made, mixed->data, hc_width * sizeof(float));
    if (with_combine) {
        memcpy(inject, inject_t->data, hc_streams * sizeof(float));
        memcpy(combine_made, cur->data, hc_stream_elements * sizeof(float));
    }
    ggml_free(ctx);
    return 0;
}

/* The generator's own plain-f32 reference for the four steps, from the recorded operands and with
   ggml's own scalar definitions: `1.0f/sqrtf(mean + eps)` for the norm
   (ggml/src/ggml-cpu/ops.cpp:3963-3964), `x/(1.0f + expf(-x))` for the `silu`
   (ggml/src/ggml-cpu/vec.h:1046-1048) and `1.f/(1.f + expf(-x))` for the `sigmoid`
   (ggml/src/ggml-cpu/vec.h:936). It is not what the file records: the recorded bytes are ggml's, and
   at the SSE2 baseline `ggml_vec_silu_f32` and `ggml_vec_sigmoid_f32` take their `__SSE2__` branch,
   whose `ggml_v_silu` / `ggml_v_sigmoid` work four values at a time through the `ggml_v_expf`
   polynomial (ggml/src/ggml-cpu/vec.cpp:390-394, ggml/src/ggml-cpu/vec.h:1046). The largest ulp
   distance between the two over the recorded values is printed into the README, and it is the size
   of the bound the comparison tests of `hc_mix_test.zig` set. */
static float ref_xn[hc_stream_elements];
static float ref_silu[hc_low_rank];
static float ref_mixed[hc_width];
static float ref_combine[hc_stream_elements];

static void reference_hc(float epsilon, int with_combine) {
    for (uint32_t stream = 0; stream < hc_streams; ++stream) {
        const float * sx = x_drawn + (uint64_t) stream * hc_width;
        float * dx = ref_xn + (uint64_t) stream * hc_width;
        float sum = 0.0f;
        for (uint32_t element = 0; element < hc_width; ++element) {
            sum += sx[element] * sx[element];
        }
        const float mean = sum / (float) hc_width;
        const float scale = 1.0f / sqrtf(mean + epsilon);
        for (uint32_t element = 0; element < hc_width; ++element) {
            dx[element] = (sx[element] * scale) * norm_words[(uint64_t) stream * hc_width + element];
        }
    }
    for (uint32_t index = 0; index < hc_low_rank; ++index) {
        const float scaled = lo[index] / (float) hc_streams;
        ref_silu[index] = scaled / (1.0f + expf(-scaled));
    }
    for (uint32_t element = 0; element < hc_width; ++element) {
        float total = 0.0f;
        for (uint32_t stream = 0; stream < hc_streams; ++stream) {
            const uint64_t at = (uint64_t) stream * hc_width + element;
            const float sigmoid = 1.0f / (1.0f + expf(-gate[at]));
            total += ref_xn[at] * sigmoid;
        }
        ref_mixed[element] = total / (float) hc_streams;
    }
    if (!with_combine) {
        return;
    }
    for (uint32_t stream = 0; stream < hc_streams; ++stream) {
        const float weight = 2.0f * (1.0f / (1.0f + expf(-inject[stream] / (float) hc_streams)));
        for (uint32_t element = 0; element < hc_width; ++element) {
            const uint64_t at = (uint64_t) stream * hc_width + element;
            ref_combine[at] = residual_drawn[at] +
                              block_drawn[element] * weight;
        }
    }
}

/* Test scaffolding of the generator itself: the ulp distance of the reference against ggml's. */
static int32_t ulp_order(float value) {
    int32_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits >= 0 ? bits : (int32_t) 0x80000000 - bits;
}

static uint32_t ulp_apart(float made, float golden) {
    assert(isfinite(made) && isfinite(golden));
    const int64_t difference = (int64_t) ulp_order(made) - (int64_t) ulp_order(golden);
    return (uint32_t) (difference < 0 ? -difference : difference);
}

static uint32_t largest_ulp_difference(const float * made, const float * golden, uint64_t count) {
    uint32_t worst = 0u;
    for (uint64_t index = 0; index < count; ++index) {
        const uint32_t apart = ulp_apart(made[index], golden[index]);
        if (apart > worst) {
            worst = apart;
        }
    }
    return worst;
}

/* Pass one's recorded outputs, kept so pass two can refuse a second run that does not write the
   same bytes: the README above states what the file below holds, and a run that drew or computed
   differently between the two would state a fact about bytes it did not write. */
static float kept_xn[hc_case_count][hc_stream_elements];
static float kept_silu[hc_case_count][hc_low_rank];
static float kept_mixed[hc_case_count][hc_width];
static float kept_combine[hc_case_count][hc_stream_elements];
static float kept_inject[hc_case_count][hc_streams];

static void keep_case(uint32_t case_index, int with_combine) {
    memcpy(kept_xn[case_index], xn_made, hc_stream_elements * sizeof(float));
    memcpy(kept_silu[case_index], silu_made, hc_low_rank * sizeof(float));
    memcpy(kept_mixed[case_index], mixed_made, hc_width * sizeof(float));
    if (with_combine) {
        memcpy(kept_combine[case_index], combine_made, hc_stream_elements * sizeof(float));
        memcpy(kept_inject[case_index], inject, hc_streams * sizeof(float));
    }
}

static int same_case_as_pass_one(uint32_t case_index, int with_combine) {
    if (memcmp(kept_xn[case_index], xn_made, hc_stream_elements * sizeof(float)) != 0 ||
        memcmp(kept_silu[case_index], silu_made, hc_low_rank * sizeof(float)) != 0 ||
        memcmp(kept_mixed[case_index], mixed_made, hc_width * sizeof(float)) != 0) {
        return 0;
    }
    if (!with_combine) {
        return 1;
    }
    return memcmp(kept_combine[case_index], combine_made, hc_stream_elements * sizeof(float)) == 0 &&
           memcmp(kept_inject[case_index], inject, hc_streams * sizeof(float)) == 0;
}

static uint32_t worst_reference_ulp(int with_combine) {
    uint32_t worst = largest_ulp_difference(ref_xn, xn_made, hc_stream_elements);
    worst = (worst > largest_ulp_difference(ref_silu, silu_made, hc_low_rank)) ? worst
                                                                              : largest_ulp_difference(ref_silu, silu_made, hc_low_rank);
    worst = (worst > largest_ulp_difference(ref_mixed, mixed_made, hc_width)) ? worst
                                                                             : largest_ulp_difference(ref_mixed, mixed_made, hc_width);
    if (with_combine) {
        const uint32_t apart = largest_ulp_difference(ref_combine, combine_made, hc_stream_elements);
        worst = (worst > apart) ? worst : apart;
    }
    return worst;
}

/* stdout: the README section of this file -- its heading, the two functions it records, the model
   tensors it reads, the byte map, and one row per case. */
static void print_hc_readme(const struct model * model, uint32_t worst_ulp,
                          uint32_t gammas_not_one) {
    printf("\n## Hyper-connections (the second framing's sixth case kind)\n\n");
    printf("`hc_mix.bin` holds the hyper-connection mix, combine and final mixer of one token, in the\n"
           "same framing: `uint32_t op_id = 5`, `uint32_t element_count`, `uint32_t aux_count` and\n"
           "`uint32_t output_count`, then that many little-endian f32 in three sections. The graph is\n"
           "the plain ggml one that `llama_model_qwen4exp::graph::build_hc_mix` builds at\n"
           "src/models/qwen4exp.cpp:267-321 -- `ggml_rms_norm`, `ggml_mul`, `ggml_reshape_2d`, two\n"
           "`ggml_mul_mat`, `ggml_scale`, `ggml_silu`, `ggml_sigmoid`, `ggml_reshape_3d`,\n"
           "`ggml_view_2d`, `ggml_cont`, three `ggml_add` and one more `ggml_scale` -- and, for case\n"
           "0, `build_hc_combine` at :323-351, which is `ggml_scale`, `ggml_sigmoid`, `ggml_scale`,\n"
           "`ggml_reshape_3d`, `ggml_reshape_3d`, `ggml_repeat_4d`, `ggml_mul` and `ggml_add`. The\n"
           "fused branches of those two functions, `ggml_dsv4_hc_pre_gated` at :293 and\n"
           "`ggml_dsv4_hc_post` at :338, build none of these bytes: this repository has no reference\n"
           "implementation of either node to port from.\n");
    printf("\nThe widths are the model's, read from its metadata: streams `%u` is\n"
           "`%s.hyper_connection.count`, width `%u` is `%s.embedding_length` and rank `%u` is\n"
           "`%s.hyper_connection.low_rank`; `%u` is the `%s.hyper_connection.count` times that width\n"
           "that `build_hc_mix` calls `hc_dim` at :276. The epsilon is the model's own\n"
           "`%s.attention.layer_norm_rms_epsilon`, `%g`, the `f_norm_rms_eps` handed to\n"
           "`ggml_rms_norm` at :281.\n",
           hc_streams, model->architecture, hc_width, model->architecture, hc_low_rank,
           model->architecture, hc_dim, model->architecture, model->architecture,
           (double) model->epsilon);
    printf("\nThe three projections are the model's own bytes and the model's own format -- bf16, read\n"
           "whole from the shard and handed to `ggml_mul_mat` without a copy through f32: case 0 uses\n"
           "`blk.0.hc_attn_down.weight` [%" PRIu64 " x %" PRIu64 ", %" PRIu64 " bytes],\n"
           "`blk.0.hc_attn_up.weight` [%" PRIu64 " x %" PRIu64 ", %" PRIu64 " bytes] and\n"
           "`blk.0.hc_attn_inject.weight` [%" PRIu64 " x %" PRIu64 ", %" PRIu64 " bytes]; case 1, the\n"
           "final mixer of :446-449, uses `output_hc_down.weight`, `output_hc_up.weight` and no\n"
           "inject, because that call passes `inject == NULL` and no `build_hc_combine` follows it.\n"
           "Their three results are recorded, not the weights: the weights of one case are\n"
           "%" PRIu64 " bytes of bf16, which is the megabytes this file refuses.\n",
           (uint64_t) hc_dim, (uint64_t) hc_low_rank, (uint64_t) sizeof down_bytes,
           (uint64_t) hc_low_rank, (uint64_t) hc_dim, (uint64_t) sizeof up_bytes,
           (uint64_t) hc_dim, (uint64_t) hc_streams, (uint64_t) sizeof inject_bytes,
           (uint64_t) (sizeof down_bytes + sizeof up_bytes + sizeof inject_bytes));
    printf("\nThe one projection the file does record whole is the norm: `blk.0.hc_attn_norm.weight`\n"
           "and `output_hc_norm.weight` are f32 rows of `%u` values, %u bytes, and the converter\n"
           "folds each gamma to `1 + w` (:279-280). Of the `%u` gammas of case 0, `%u` are not\n"
           "exactly 1.0, so the scale step of the grouped norm is not a no-op on this row.\n",
           hc_stream_elements, (unsigned) (hc_stream_elements * sizeof(float)), hc_stream_elements,
           gammas_not_one);
    printf("\nInput section, `%u` f32 for case 0 and `%u` for case 1, in this order and at these\n"
           "element offsets: the four streams at 0, stream `s` at `s * %u`; the gamma row at %u in\n"
           "the same stream order -- the model's `[hc_dim, 1]` norm row reshaped to `[n_embd, hc]`,\n"
           "already folded to `1 + w` by the converter; and for case 0 only the block output at %u\n"
           "(`%u` values) and the four residual streams the combine adds to at %u, again stream `s`\n"
           "at `s * %u`. Those two rows are what case 1 lacks: its section ends after the gamma row.\n"
           "Aux section, `%u` f32: streams, width, rank, the epsilon and whether this case has an\n"
           "inject at all (`1.0` for case 0, `0.0` for case 1), as f32 of their integer values the\n"
           "way a dense-attention case carries its four counts. Output section, `%u` f32 for case 0\n"
           "and `%u` for case 1: the normed streams at 0 (stream `s` at `s * %u`), the down-\n"
           "projection's result at %u (`%u` values), the up-projection's result -- the gate -- at %u\n"
           "(`%u` values, the same stream order as the streams), the `silu` of that down-projection's\n"
           "result divided by `%u` at %u, the mixed stream at %u, and for case 0 only the inject row\n"
           "at %u (`%u` values) and the combined streams at %u.\n",
           hc_mix_in_elements, hc_head_in_elements, hc_width, hc_stream_elements,
           hc_stream_elements * 2u, hc_block_elements, hc_stream_elements * 2u + hc_width, hc_width,
           hc_aux_elements, hc_mix_out_elements, hc_head_out_elements, hc_width, hc_stream_elements,
           hc_low_rank, hc_stream_elements + hc_low_rank, hc_gate_elements, hc_streams,
           hc_stream_elements + hc_low_rank + hc_gate_elements,
           hc_stream_elements + hc_low_rank + hc_gate_elements + hc_low_rank,
           hc_head_out_elements, hc_streams, hc_head_out_elements + hc_streams);
    printf("\nThe streams, the block output and the residual are drawn -- no recorded case can come\n"
           "from a real forward pass, which would read 83.6 GiB of shards -- uniform in\n"
           "(-%g, %g), case 0 from rng stream %u and case 1 from stream %u, both after the earlier\n"
           "generators' streams. Drawing the streams rather than reading them is also what keeps the\n"
           "norm's own precision in the record: the sum of squares of %u of them is around %g, a\n"
           "value an f32 accumulator adds to with a rounding of its own, which is why the same span\n"
           "is what the RMSNorm goldens draw over.\n",
           (double) hc_draw_scale, (double) hc_draw_scale, hc_stream_base, hc_stream_base + 1u,
           hc_width, (double) hc_draw_scale * hc_draw_scale * (double) hc_width);
    printf("\nTwo orders are the model's and are what the recorded bytes pin. The mean over the\n"
           "streams is not a sum in any order: `build_hc_mix` starts `mixed` at stream 0's view\n"
           "(:302-304) and adds streams 1, 2 and 3 in that order (:305-310), so `mixed[e]` is\n"
           "`((gated[0*%u + e] + gated[1*%u + e]) + gated[2*%u + e]) + gated[3*%u + e]` multiplied\n"
           "by `1/%u` once at the end (:311) -- not divided per stream. And the combine's add is\n"
           "`residual + block*w`, the block output first repeated over the streams (:343-344) and\n"
           "each stream scaled by its own `2*sigmoid(inject/%u)` (:332-333). ggml's `silu` and\n"
           "`sigmoid` at the SSE2 baseline this run pins are `ggml_v_silu` / `ggml_v_sigmoid` four\n"
           "values at a time through the `ggml_v_expf` polynomial; the largest distance between those\n"
           "bytes and a plain-f32 reference of the same four steps, measured over every recorded\n"
           "value of both cases, is `%u` ulps. The comparison tests of `hc_mix_test.zig` re-derive\n"
           "the steps in f32 with `@exp` and count the ulp difference per element against that size.\n",
           hc_width, hc_width, hc_width, hc_width, hc_streams, hc_streams, worst_ulp);
    printf("\nOne case costs 16 + %u + %u + %u bytes for case 0 and 16 + %u + %u + %u bytes for\n"
           "case 1, so the file costs %u bytes for its %u cases, and the nine .bin files this run\n"
           "writes cost 2 837 244 bytes in all.\n",
           hc_mix_in_elements * 4u, hc_aux_elements * 4u, hc_mix_out_elements * 4u,
           hc_head_in_elements * 4u, hc_aux_elements * 4u, hc_head_out_elements * 4u,
           (unsigned) (hc_header_bytes + (hc_mix_in_elements + hc_aux_elements +
                                         hc_mix_out_elements) * 4u +
                       hc_header_bytes + (hc_head_in_elements + hc_aux_elements +
                                         hc_head_out_elements) * 4u),
           hc_case_count);
    printf("\nrng stream | weights | inject | graph nodes | input section bytes | output section "
           "bytes\n");
    printf("--- | --- | --- | --- | --- | ---\n");
}

/* stdout: one row of that table, and the same claim in prose. */
static void print_hc_case(uint32_t case_index, int with_combine, uint32_t nodes,
                          uint32_t gammas_not_one) {
    printf("| %u | %s | %s | %u | %u | %u |\n", hc_stream_base + case_index,
           with_combine ? "`blk.0.hc_attn_*`" : "`output_hc_*`",
           with_combine ? "yes" : "no", nodes,
           (with_combine ? hc_mix_in_elements : hc_head_in_elements) * 4u,
           (with_combine ? hc_mix_out_elements : hc_head_out_elements) * 4u);
    printf("\nCase %u reads %s, carries %s inject, runs a graph of %u nodes, and records %u gammas\n"
           "that are not 1.0. Every recorded value of the case is finite, and every gate of its\n"
           "sigmoid steps is inside the range a `sigmoid` returns.\n",
           case_index, with_combine ? "`blk.0.hc_attn_*`" : "`output_hc_*`",
           with_combine ? "an" : "no", nodes, gammas_not_one);
}

/* One case: the four counts of the second framing and its three sections, in the order the README
   of this file prints. Returns 0, or 1 when a write fails. */
static int write_hc_case(FILE * out, int with_combine, float epsilon) {
    for (uint32_t index = 0; index < hc_stream_elements; ++index) {
        assert(isfinite(xn_made[index])); /* a non-finite output makes the tests vacuous */
        assert(isfinite(gate[index]));
    }
    for (uint32_t index = 0; index < hc_width; ++index) {
        assert(isfinite(mixed_made[index]));
    }
    for (uint32_t index = 0; index < hc_low_rank; ++index) {
        assert(isfinite(silu_made[index]));
    }
    float aux_f32[hc_aux_elements];
    aux_f32[0] = (float) hc_streams;
    aux_f32[1] = (float) hc_width;
    aux_f32[2] = (float) hc_low_rank;
    aux_f32[3] = epsilon;
    aux_f32[4] = with_combine ? 1.0f : 0.0f;
    const uint32_t input_elements = with_combine ? hc_mix_in_elements : hc_head_in_elements;
    const uint32_t output_elements = with_combine ? hc_mix_out_elements : hc_head_out_elements;
    if (write_u32(out, hc_op_id) || write_u32(out, input_elements) ||
        write_u32(out, hc_aux_elements) || write_u32(out, output_elements) ||
        fwrite(x_drawn, sizeof(float), hc_stream_elements, out) != hc_stream_elements ||
        fwrite(norm_words, sizeof(float), hc_stream_elements, out) != hc_stream_elements ||
        (with_combine &&
         (fwrite(block_drawn, sizeof(float), hc_block_elements, out) != hc_block_elements ||
          fwrite(residual_drawn, sizeof(float), hc_stream_elements, out) != hc_stream_elements)) ||
        fwrite(aux_f32, sizeof(float), hc_aux_elements, out) != hc_aux_elements ||
        fwrite(xn_made, sizeof(float), hc_stream_elements, out) != hc_stream_elements ||
        fwrite(lo, sizeof(float), hc_low_rank, out) != hc_low_rank ||
        fwrite(gate, sizeof(float), hc_gate_elements, out) != hc_gate_elements ||
        fwrite(silu_made, sizeof(float), hc_low_rank, out) != hc_low_rank ||
        fwrite(mixed_made, sizeof(float), hc_width, out) != hc_width ||
        (with_combine &&
         (fwrite(inject, sizeof(float), hc_streams, out) != hc_streams ||
          fwrite(combine_made, sizeof(float), hc_stream_elements, out) != hc_stream_elements))) {
        fprintf(stderr, "writing one hyper-connection case failed\n");
        return 1;
    }
    return 0;
}

/* The shard that holds all of one case's tensors, and those bytes read into the statics. Returns 0,
   or 1 when no shard holds them. */
static int load_case_tensors(const struct model * model, int with_combine) {
    for (uint32_t index = 0; index < model->shard_count; ++index) {
        if (read_hc_tensors(model->gguf[index], model->file[index], with_combine) == 0) {
            return 0;
        }
    }
    fprintf(stderr, "no shard holds the hyper-connection tensors of case %s\n",
            with_combine ? "0" : "1");
    return 1;
}

int main(int argc, char ** argv) {
    struct model model;
    if (model_open(&model, argc, argv) != 0) {
        return 1;
    }
    struct hc_shape shape;
    int found = 0;
    for (uint32_t index = 0; index < model.shard_count && !found; ++index) {
        found = read_hc_parameters(model.gguf[index], model.architecture, &shape) == 0;
    }
    if (!found) {
        fprintf(stderr, "no shard carries the hyper-connection widths of the architecture `%s`\n",
                model.architecture);
        model_close(&model);
        return 1;
    }
    assert(hc_width == model.embedding_length); /* the width of every row of the norm and streams */
    assert(hc_dim == hc_streams * hc_width);
    assert(hc_mix_in_elements > hc_head_in_elements); /* case 0's three combine operands */
    assert(hc_mix_out_elements > hc_head_out_elements); /* and its combined streams */

    /* Pass one: both cases, so the README can print the largest ulp distance its own reference
       measured, the node count of each graph and the shape of the recorded gamma row. */
    uint32_t worst_ulp = 0u;
    uint32_t nodes[hc_case_count];
    uint32_t gammas[hc_case_count];
    for (uint32_t case_index = 0; case_index < hc_case_count; ++case_index) {
        const int with_combine = case_index == 0u;
        if (load_case_tensors(&model, with_combine) != 0) {
            model_close(&model);
            return 1;
        }
        gammas[case_index] = check_gamma();
        draw_case(case_index, with_combine);
        if (run_hc_case(model.epsilon, with_combine, &nodes[case_index]) != 0) {
            model_close(&model);
            return 1;
        }
        keep_case(case_index, with_combine);
        reference_hc(model.epsilon, with_combine);
        const uint32_t apart = worst_reference_ulp(with_combine);
        if (apart > worst_ulp) {
            worst_ulp = apart;
        }
    }
    print_hc_readme(&model, worst_ulp, gammas[0]);

    /* Pass two: the same two cases again -- the same rng stream per case, the same tensors, so the
       same bytes -- written out one after the other. */
    char path[512];
    if (snprintf(path, sizeof(path), "%s/hc_mix.bin", model.out_dir) >= (int) sizeof(path)) {
        fprintf(stderr, "the path of hc_mix.bin does not fit the scratch buffer\n");
        model_close(&model);
        return 1;
    }
    FILE * out = fopen(path, "wb");
    if (out == NULL) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        model_close(&model);
        return 1;
    }
    int failed = 0;
    for (uint32_t case_index = 0; case_index < hc_case_count && !failed; ++case_index) {
        const int with_combine = case_index == 0u;
        if (load_case_tensors(&model, with_combine) != 0) {
            failed = 1;
            break;
        }
        assert(check_gamma() == gammas[case_index]); /* the same row pass one read */
        draw_case(case_index, with_combine);
        if (run_hc_case(model.epsilon, with_combine, &nodes[case_index]) != 0) {
            failed = 1;
            break;
        }
        assert(same_case_as_pass_one(case_index, with_combine)); /* the bytes the README measured */
        print_hc_case(case_index, with_combine, nodes[case_index], gammas[case_index]);
        failed = write_hc_case(out, with_combine, model.epsilon);
    }
    if (fclose(out) != 0 && !failed) {
        fprintf(stderr, "cannot close %s: %s\n", path, strerror(errno));
        failed = 1;
    }
    model_close(&model);
    return failed != 0;
}
```

## Appendix B: tests/golden/hc_mix_test.zig (664 lines, the whole file as the scratch tree holds it)

Write it whole. It embeds `ops/hc_mix.bin` and `ops/README.md`, so §6 step 3 has already run.

```zig
//! The hyper-connection mix and combine of `tests/golden/ops/hc_mix.bin`, the sixth case kind of
//! the second op framing. Two cases of one token: case 0 is `build_hc_mix` of `blk.0.hc_attn_*`
//! with its `inject` projection and `build_hc_combine` on top, and case 1 is the model's final
//! mixer, `output_hc_*`, which has no inject. Each case records the four streams, the gamma row the
//! grouped norm scales by, and the results of the two projections, and what the elementwise steps
//! between them wrote: the normed streams, the `silu` of the scaled down-projection, the mixed
//! stream and, for case 0, the combined streams. The bytes come from `tests/golden/gen/hc_mix.c`,
//! which builds the non-fused ggml graph of `llama_model_qwen4exp::graph` and computes it on one
//! thread.
//!
//! Three things are checked here and nowhere else: the elementwise steps between the projections,
//! re-derived in f32 and compared per element against a named ulp bound; the order the recorded
//! bytes hold, which is what pins the summation of the four streams and the combine's add; and the
//! shape of a case that has no inject at all, which is the difference between the two cases.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const sample = @import("sample.zig");

const hc_mix_bin: []const u8 = @embedFile("ops/hc_mix.bin");
const ops_readme: []const u8 = @embedFile("ops/README.md");

/// The case kind this file is named for, the sixth of the second framing. Units: none.
const hc_op_id: u32 = sample.op_id_hc_mix;
/// Hyper-connection streams of each case, `qwen4exp.hyper_connection.count`. Units: streams.
const streams: usize = 4;
/// Width of one stream, `embedding_length`. Units: elements.
const width: usize = 2560;
/// Elements of all four streams, `hc_dim` of `build_hc_mix`. Units: elements.
const dim: usize = streams * width; // 10 240
/// Rank of the two projections, `qwen4exp.hyper_connection.low_rank`. Units: elements.
const rank: usize = 320;
/// Values of one case's aux section. Units: values.
const aux_elements: usize = 5;
/// Cases of the file, `sample.op_case_count`. Units: cases.
const case_count: usize = 2;

/// Input element offsets: the streams, then the gamma row, then case 0's block output and the
/// residual streams the combine adds to. Units: elements.
const gamma_at: usize = dim; // 10 240
const block_at: usize = 2 * dim; // 20 480
const residual_at: usize = 2 * dim + width; // 23 040
/// Elements of each case's input section; case 1 stops after the gamma row. Units: elements.
const mix_input_elements: usize = residual_at + dim; // 33 280
const head_input_elements: usize = 2 * dim; // 20 480

/// Output element offsets: the normed streams, the down-projection's result `lo`, the
/// up-projection's result (the gate), the `silu` of `lo/4`, the mixed stream, and case 0's inject
/// row and combined streams. Units: elements.
const lo_at: usize = dim; // 10 240
const gate_at: usize = dim + rank; // 10 560
const silu_at: usize = gate_at + dim; // 20 800
const mixed_at: usize = silu_at + rank; // 21 120
const inject_at: usize = mixed_at + width; // 23 680
const combine_at: usize = inject_at + streams; // 23 684
/// Elements of each case's output section. Units: elements.
const head_output_elements: usize = mixed_at + width; // 23 680
const mix_output_elements: usize = combine_at + dim; // 33 924

/// Bytes of each case: its header and its three sections. Units: bytes.
const mix_case_bytes: usize = 16 + (mix_input_elements + aux_elements + mix_output_elements) * 4;
const head_case_bytes: usize = 16 + (head_input_elements + aux_elements + head_output_elements) * 4;
/// Bytes of the whole file. Units: bytes.
const file_bytes: usize = mix_case_bytes + head_case_bytes;

/// Widest f32 difference the re-derived steps may have from the recorded ones. Units: ulps. It is
/// the worst the two cases measure, at the mixed stream and the combined streams, where a sum of
/// four gated streams of ~1e3 cancels down to a small value and the difference lands in the low
/// bits of that value. The `measured_ulp` pins of each step test hold every case's own worst, and
/// the assert after each loop pins this constant to the largest of them as this run measures it.
const hc_ulp_max: u32 = 20_480;

/// Each case's worst ulp difference per re-derived step, as this run measures it: the normed
/// streams, the `silu`, the mixed stream and the combined streams (case 1 has none of the last).
const measured_ulp = [_][3]u32{
    .{ 16, 2, 17_408 }, // case 0: the attn mix and its combine
    .{ 23, 2, 20_480 }, // case 1: the final mixer
};
/// The combine's own worst, at element 8 160 of case 0's combined streams. Units: ulps. Case 1 has
/// no combined streams at all, so it has no part in this number.
const measured_combine_ulp: u32 = 8_192;
/// How many elements of each case's recorded `silu` section differ in bits from `silu(lo)` -- the
/// step without the division by the stream count. Units: elements; every element of the row.
const silu_step_differing: u32 = 320;
/// How many elements of each case's recorded mixed stream differ in bits from a mean that divides
/// each stream before adding it instead of the sum once. Units: elements.
const divided_first_differing = [_]u32{ 2_429, 2_488 };
/// How many of case 0's combined streams differ in bits from `sigmoid(2*inject/hc)` instead of
/// `2*sigmoid(inject/hc)`. Units: elements; the whole row.
const combine_weight_differing: u32 = 10_240;

/// One case of the file, measured from the generated bytes.
const Case = struct {
    first_byte: usize,
    last_byte: usize,
    input_elements: usize,
    output_elements: usize,
    input_checksum: u64,
    aux_checksum: u64,
    output_checksum: u64,
};

/// The two cases in file order: the attn mix with its combine, then the final mixer.
const cases = [_]Case{
    .{
        .first_byte = 0,
        .last_byte = mix_case_bytes,
        .input_elements = mix_input_elements,
        .output_elements = mix_output_elements,
        .input_checksum = 11_266_661_621_738_895_672,
        .aux_checksum = 7_844_864_262_382_133_787,
        .output_checksum = 14_793_593_696_044_912_927,
    },
    .{
        .first_byte = mix_case_bytes,
        .last_byte = file_bytes,
        .input_elements = head_input_elements,
        .output_elements = head_output_elements,
        .input_checksum = 15_005_831_111_181_495_619,
        .aux_checksum = 7_967_249_802_182_451_186,
        .output_checksum = 607_593_814_869_851_528,
    },
};

/// What no recorded value of either case can be: a quiet NaN. The operands are drawn values and
/// small integers, so a slot of a re-derived section still holding this pattern was never written.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

comptime {
    // The fixture, not the reader: a file that is not the one this table describes would make
    // every range and checksum below agree with the wrong bytes.
    assert(hc_mix_bin.len == file_bytes);
    assert(cases.len == sample.op_case_count);
    assert(cases[0].first_byte == 0);
    assert(cases[1].first_byte == cases[0].last_byte);
    assert(cases[1].last_byte == hc_mix_bin.len); // the two cases cover the file exactly
    assert(mix_case_bytes == 268_852);
    // The four section counts as the generated headers declare them: a section moved or resized
    // in either case moves one of these four numbers.
    assert(mix_input_elements == 33_280);
    assert(mix_output_elements == 33_924);
    assert(head_input_elements == 20_480);
    assert(head_output_elements == 23_680);
    assert(head_case_bytes == 176_676);
    assert(file_bytes == 445_528);
    // Neither case sits at the framing's count limits, so a header one value wider is an input
    // the walk reads rather than refuses: the limits are `gdn_step.bin`'s test to pin.
    assert(mix_input_elements < sample.op_element_count_max);
    assert(mix_output_elements < sample.op_output_count_max);
    assert(aux_elements < sample.op_aux_count_max);
    // The byte map: each operand's range ends before the next one begins, so an offset read
    // against one of them cannot land in its neighbour.
    assert(width < dim); // one stream ends well inside the four
    assert(gamma_at == dim and gamma_at + dim == block_at);
    assert(block_at + width == residual_at);
    assert(head_input_elements == block_at); // case 1 has no block row and no residual row
    assert(lo_at == dim and lo_at + rank == gate_at);
    assert(gate_at + dim == silu_at and silu_at + rank == mixed_at);
    assert(mixed_at + width == inject_at and inject_at + streams == combine_at);
    assert(head_output_elements == inject_at); // case 1 has no inject row and no combined streams
    // Neither case's bytes stand in for the other's: the two cases read different weights, and
    // case 0's two extra input rows and two extra output rows move every section.
    assert(cases[0].input_checksum != cases[1].input_checksum);
    assert(cases[0].output_checksum != cases[1].output_checksum);
    assert(cases[0].aux_checksum != cases[1].aux_checksum);
    assert(dim > rank); // the projection's result is the short row of the two
    // The two cases are not the same bytes, and neither case's shape is the other's.
    assert(mix_input_elements != head_input_elements);
    assert(mix_output_elements != head_output_elements);
}

/// Test helper: the `index`th f32 of `section`, little-endian like every section of this framing.
fn at(section: []const u8, index: usize) f32 {
    assert(section.len % 4 == 0); // a section of this framing holds whole f32 values
    assert(index * 4 + 4 <= section.len);
    return @bitCast(std.mem.readInt(u32, section[index * 4 ..][0..4], .little));
}

/// Test helper: the `index`th f32 of the `case_index`th case's input section.
fn input_at(case_index: usize, index: usize) f32 {
    assert(index < cases[case_index].input_elements); // that case's input, not its aux section
    return at(section_of(case_index, .input), index);
}

/// Test helper: the `index`th f32 of the `case_index`th case's aux section.
fn aux_at(case_index: usize, index: usize) f32 {
    assert(index < aux_elements); // five values, whatever the case's two sections hold
    return at(section_of(case_index, .aux), index);
}

/// Test helper: the `index`th f32 of the `case_index`th case's output section.
fn output_at(case_index: usize, index: usize) f32 {
    assert(index < cases[case_index].output_elements);
    return at(section_of(case_index, .output), index);
}

/// Which of the three sections of one case.
const Section = enum { input, aux, output };

/// Test helper: the `which` section of the `case_index`th case, as the bytes the file holds.
fn section_of(case_index: usize, which: Section) []const u8 {
    assert(case_index < case_count);
    const input = cases[case_index].input_elements * 4;
    const first = cases[case_index].first_byte + 16 + switch (which) {
        .input => @as(usize, 0),
        .aux => input,
        .output => input + aux_elements * 4,
    };
    const len = switch (which) {
        .input => input,
        .aux => aux_elements * 4,
        .output => cases[case_index].output_elements * 4,
    };
    assert(first + len <= hc_mix_bin.len); // the section lies inside the file
    return hc_mix_bin[first .. first + len];
}

/// Test helper: the f32 order of the bits, so a difference in ulps is a difference in order.
fn ulp_order(bits: u32) i32 {
    const signed: i32 = @bitCast(bits);
    if (signed >= 0) return signed;
    return std.math.minInt(i32) - signed;
}

/// Test helper: how far apart two f32 values are, in ulps.
fn ulp_difference(made: f32, golden: f32) u32 {
    assert(std.math.isFinite(made) and std.math.isFinite(golden)); // a NaN has no ulp distance
    const made_order = ulp_order(@bitCast(made));
    const golden_order = ulp_order(@bitCast(golden));
    const apart: i64 = @as(i64, made_order) - @as(i64, golden_order);
    assert(apart <= 2 * @as(i64, std.math.maxInt(i32))); // two orders cannot overflow i64
    if (apart < 0) return @intCast(-apart);
    return @intCast(apart);
}

/// How far one re-derived section is from the bytes the file holds for it.
const Report = struct {
    differing_elements: u32,
    worst_ulp: u32,
    worst_index: u32,
};

/// Test helper: does `difference` fit the bound this file names? It is the one predicate every
/// re-derived element of this module is judged by, so the tests name it rather than the constant.
fn within_ulp_bound(difference: u32) bool {
    assert(hc_ulp_max > 0); // a bound of none would judge nothing
    return difference <= hc_ulp_max;
}

/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
/// section `golden` holds, and how many of the elements differ at all.
fn worst_ulp_difference(made: []const f32, golden: []const u8) Report {
    assert(made.len * 4 == golden.len);
    assert(made.len > 0); // an empty pair of sections would report a worst that never happened
    var report: Report = .{ .differing_elements = 0, .worst_ulp = 0, .worst_index = 0 };
    for (made, 0..) |value, index| {
        const apart = ulp_difference(value, at(golden, index));
        if (apart != 0) report.differing_elements += 1;
        if (apart > report.worst_ulp) {
            report.worst_ulp = apart;
            report.worst_index = @intCast(index);
        }
        assert(report.worst_index < made.len); // the report names an element of the section
    }
    return report;
}

/// Test helper: how many of the `made.len` values differ, in bits, from the `golden.len` bytes
/// beside them. This is the count that separates two orders of summation, where a ulp bound
/// inside the recorded noise would not.
fn bits_differing(made: []const f32, golden: []const u8) u32 {
    assert(made.len * 4 == golden.len);
    assert(made.len > 0);
    var count: u32 = 0;
    for (made, 0..) |value, index| {
        const bits = std.mem.readInt(u32, golden[index * 4 ..][0..4], .little);
        if (@as(u32, @bitCast(value)) != bits) {
            count += 1;
        }
    }
    return count;
}

/// One case's shape, as its aux section records it.
const Shape = struct {
    streams: usize, // the aux section's first value
    width: usize, // its second
    rank: usize, // its third
    epsilon: f32, // its fourth, the RMSNorm epsilon
    inject: bool, // its fifth: does this case have an inject and a combine at all
};

/// Test helper: the `case_index`th case's aux section, read as the five values of its shape.
fn shape_of(case_index: usize) Shape {
    const shape = Shape{
        .streams = @intFromFloat(aux_at(case_index, 0)),
        .width = @intFromFloat(aux_at(case_index, 1)),
        .rank = @intFromFloat(aux_at(case_index, 2)),
        .epsilon = aux_at(case_index, 3),
        .inject = aux_at(case_index, 4) != 0,
    };
    assert(shape.streams == streams and shape.width == width); // the shape the offsets assume
    assert(shape.rank == rank);
    assert(shape.epsilon > 0 and shape.epsilon < 1); // an epsilon of the RMSNorm's usual size
    return shape;
}

/// Test helper: the reciprocal rms scale of one stream of `case_index`, a sum over that stream's
/// own `width` squares and nothing else -- the grouping under test.
fn rms_scale(case_index: usize, stream: usize) f32 {
    assert(stream < streams);
    var sum: f32 = 0;
    for (0..width) |element| {
        const value = input_at(case_index, stream * width + element);
        sum += value * value;
    }
    const mean = sum / @as(f32, @floatFromInt(width));
    assert(mean > 0); // the drawn stream is not all zeros, so the scale is finite
    return 1.0 / @sqrt(mean + shape_of(case_index).epsilon);
}

/// Test helper: the grouped norm of one element of one stream, scaled by the recorded gamma row.
fn derive_xn(case_index: usize, stream: usize, element: usize, scale: f32) f32 {
    assert(stream < streams and element < width);
    const gamma = input_at(case_index, gamma_at + stream * width + element);
    assert(std.math.isFinite(gamma)); // the row is the model's own weights, not a drawn NaN
    return (input_at(case_index, stream * width + element) * scale) * gamma;
}

/// Test helper: the case's `silu` step, `x / (1 + exp(-x))` of the down-projection's result divided
/// by the stream count -- `ggml_scale(lo, 1/hc)` then `ggml_silu` in the graph.
fn derive_silu(case_index: usize, index: usize) f32 {
    assert(index < rank); // one entry per rank element, not per stream element
    const scaled = output_at(case_index, lo_at + index) / @as(f32, @floatFromInt(streams));
    return scaled / (1.0 + @exp(-scaled));
}

/// Test helper: the mixed stream of one element, in the order `build_hc_mix` adds the four streams:
/// stream 0 first, then 1, 2 and 3, with the division by the stream count once at the end.
fn derive_mixed(case_index: usize, element: usize, scales: [streams]f32) f32 {
    assert(element < width);
    var total: f32 = 0;
    for (0..streams) |stream| {
        const gated = derive_xn(case_index, stream, element, scales[stream]) *
            sigmoid(output_at(case_index, gate_at + stream * width + element));
        total += gated; // stream by stream, the order the graph's four `ggml_add` nodes give
    }
    assert(std.math.isFinite(total));
    return total / @as(f32, @floatFromInt(streams));
}

/// Test helper: the combine of one element of one stream: the residual, plus the block output
/// scaled by that stream's `2 * sigmoid(inject / streams)`.
fn derive_combine(case_index: usize, stream: usize, element: usize) f32 {
    assert(stream < streams and element < width);
    assert(cases[case_index].output_elements == mix_output_elements); // only the mix case combines
    const weight = 2.0 * sigmoid(
        output_at(case_index, inject_at + stream) / @as(f32, @floatFromInt(streams)),
    );
    const block = input_at(case_index, block_at + element);
    return input_at(case_index, residual_at + stream * width + element) + block * weight;
}

/// Test helper: `1 / (1 + exp(-x))`, the gate of the non-fused path.
fn sigmoid(x: f32) f32 {
    assert(std.math.isFinite(x)); // a gate the record holds is never an infinity
    return 1.0 / (1.0 + @exp(-x));
}

/// Test helper: the four rms scales of one case, one per stream.
fn scales_of(case_index: usize) [streams]f32 {
    var scales: [streams]f32 = undefined;
    for (0..streams) |stream| {
        scales[stream] = rms_scale(case_index, stream);
        assert(std.math.isFinite(scales[stream]) and scales[stream] > 0);
    }
    return scales;
}

test "the second framing's sixth kind walks two cases that cover the file exactly" {
    var walk = try sample.OpCases.init(hc_mix_bin, hc_op_id);
    for (cases) |expect_case| {
        const found = try walk.next() orelse return error.TestUnexpectedResult;
        try expectEqual(hc_op_id, found.op_id);
        try expectEqual(@as(u32, @intCast(expect_case.input_elements)), found.element_count);
        try expectEqual(@as(u32, @intCast(aux_elements)), found.aux_count);
        try expectEqual(@as(u32, @intCast(expect_case.output_elements)), found.output_count);
        assert(found.input.len == expect_case.input_elements * 4);
        assert(found.aux.len == aux_elements * 4);
        assert(found.output.len == expect_case.output_elements * 4);
        const first = expect_case.first_byte + 16;
        assert(first == found.input.ptr - hc_mix_bin.ptr);
        const aux_first = first + found.input.len;
        assert(aux_first == found.aux.ptr - hc_mix_bin.ptr);
        const out_first = aux_first + found.aux.len;
        assert(out_first == found.output.ptr - hc_mix_bin.ptr);
        assert(first < aux_first and aux_first < out_first); // the three sections do not overlap
    }
    assert(try walk.next() == null); // the two cases cover the file, so the walk is done
    // A file cut inside a case is refused rather than read short: one byte off the end of the
    // second case reads only the first, and one byte off its input section refuses without
    // reading a case at all.
    try expectError(error.TruncatedOpCase, walk_all(hc_mix_bin[0 .. file_bytes - 1], 1));
    const cut_input = hc_mix_bin[mix_case_bytes..][0 .. 16 + head_input_elements * 4 - 1];
    try expectError(error.TruncatedOpCase, walk_all(cut_input, 0));
    // The empty file holds no case: the refusal comes from `init`, not from a short read.
    try expectError(error.TruncatedOpCase, sample.OpCases.init(&.{}, hc_op_id));
}

/// Test helper: `sample.OpCases` over `bytes`, refusing without reading a case, after reading
/// `read` whole ones. A walk that read a case and then refused is a different refusal, so the
/// count is part of what the caller pins.
fn walk_all(bytes: []const u8, read: u32) !void {
    assert(bytes.len >= 16); // long enough to hold a header at all
    var counter: u32 = 0;
    var walker = try sample.OpCases.init(bytes, hc_op_id);
    while (try walker.next() != null) : (counter += 1) {}
    try expectEqual(read, counter);
}

test "a doubled file and a header of another kind are refused at both entry points" {
    const doubled: [file_bytes * 2]u8 = hc_mix_bin.* ++ hc_mix_bin.*;
    assert(doubled.len == file_bytes * 2);
    // Four cases of this kind is one above the walk's own limit, so the walk refuses rather than
    // reads the third: `read` is how many whole cases it handed out before refusing.
    try expectError(error.OpCaseCountTooLarge, walk_all(&doubled, sample.op_case_count_max));
    // A header cut in half: `init` takes the twelve bytes it can see and hands the refusal to
    // `next`, which is the read.
    var short = try sample.OpCases.init(hc_mix_bin[0..15], hc_op_id);
    try expectError(error.TruncatedOpCase, short.next()); // the refusal is the read, not `init`
    // The id of another case kind is refused by the same compare at both entry points -- the single
    // read and the walk, which stores its `expected` and hands it to that read -- before any count
    // of the sections is measured (sample.zig:354).
    try expectError(error.UnknownOp, sample.read_op_case(hc_mix_bin, sample.op_id_mrope));
    var other = try sample.OpCases.init(hc_mix_bin, sample.op_id_mrope);
    try expectError(error.UnknownOp, other.next());
}

test "the two cases' bytes carry the checksums the run measured" {
    try expectEqual(file_checksum, sample.checksum(hc_mix_bin));
    var walk = try sample.OpCases.init(hc_mix_bin, hc_op_id);
    for (cases) |expect_case| {
        const found = try walk.next() orelse return error.TestUnexpectedResult;
        try expectEqual(expect_case.input_checksum, sample.checksum(found.input));
        try expectEqual(expect_case.aux_checksum, sample.checksum(found.aux));
        try expectEqual(expect_case.output_checksum, sample.checksum(found.output));
    }
    assert(try walk.next() == null);
}

test "the aux sections name both shapes and only case 0 has an inject" {
    const mix = shape_of(0);
    const head = shape_of(1);
    try expectEqual(streams, mix.streams);
    try expectEqual(width, mix.width);
    try expectEqual(rank, mix.rank);
    try expect(mix.inject); // the attn mix projects an inject and the combine uses it
    try expect(!head.inject); // the final mixer has no inject and nothing to add to
    // The two epsilons are the model's one epsilon, and the fifth value is the only one of the
    // five that differs: the same shape twice would make the cases indistinguishable by aux.
    try expectEqual(mix.epsilon, head.epsilon);
    assert(aux_at(0, 4) != aux_at(1, 4)); // 1.0 and 0.0, the flag the two cases differ by
}

test "the normed streams are the grouped rms norm times the recorded gamma row" {
    for (0..case_count) |case_index| {
        var made: [dim]f32 = @splat(unwritten);
        const scales = scales_of(case_index);
        for (0..streams) |stream| {
            for (0..width) |element| {
                const slot = stream * width + element;
                made[slot] = derive_xn(case_index, stream, element, scales[stream]);
            }
        }
        const report = worst_ulp_difference(&made, section_of(case_index, .output)[0 .. dim * 4]);
        try expect(within_ulp_bound(report.worst_ulp));
        try expectEqual(measured_ulp[case_index][0], report.worst_ulp);
        assert(made[0] != made[width]); // stream 0 and stream 1 are not the same row
        assert(made[dim - 1] != made[width - 1]); // nor is the last element of either
    }
    // The bound is the worst of the measurements above, not a slack above them: a bound moved by
    // one ulp would let a step one rounding worse pass unnoticed.
    assert(measured_ulp[1][2] == hc_ulp_max);
    assert(measured_combine_ulp < hc_ulp_max); // the mixed stream sets the bound, not the combine
}

test "the gamma row is the model's norm row and is not a row of ones" {
    for (0..case_count) |case_index| {
        var not_one: u32 = 0;
        for (0..dim) |index| {
            if (input_at(case_index, gamma_at + index) != 1.0) not_one += 1;
        }
        // The converter folds each gamma to `1 + w`, so a row of ones would make the scale step a
        // no-op and the recorded norm a plain rms norm. `measured_gamma_not_one` is the count this
        // run reads off the generated row, and the same count is in the README.
        try expectEqual(gamma_not_one, not_one);
        try expect(not_one > 0);
    }
    assert(input_at(0, gamma_at) != input_at(1, gamma_at)); // the two cases read different rows
}

test "the recorded silu is the silu of the down-projection's result divided by the streams" {
    for (0..case_count) |case_index| {
        var made: [rank]f32 = @splat(unwritten);
        for (0..rank) |index| made[index] = derive_silu(case_index, index);
        const golden = section_of(case_index, .output)[silu_at * 4 ..][0 .. rank * 4];
        const report = worst_ulp_difference(&made, golden);
        try expect(within_ulp_bound(report.worst_ulp));
        try expectEqual(measured_ulp[case_index][1], report.worst_ulp);
        // The scaled input is not the raw one: silu of `lo` itself is a different row, so the
        // division by the stream count is a step the bytes pin, not a rounding.
        var raw: [rank]f32 = @splat(unwritten);
        for (0..rank) |index| {
            const x = output_at(case_index, lo_at + index);
            raw[index] = x / (1.0 + @exp(-x));
        }
        try expectEqual(silu_step_differing, bits_differing(&raw, golden));
    }
}

test "the mixed stream is the gated mean of the four streams in the graph's own order" {
    for (0..case_count) |case_index| {
        const scales = scales_of(case_index);
        var made: [width]f32 = @splat(unwritten);
        for (0..width) |element| made[element] = derive_mixed(case_index, element, scales);
        const golden = section_of(case_index, .output)[mixed_at * 4 ..][0 .. width * 4];
        const report = worst_ulp_difference(&made, golden);
        try expect(within_ulp_bound(report.worst_ulp));
        try expectEqual(measured_ulp[case_index][2], report.worst_ulp);
        // The graph sums streams 0..3 and divides once at the end; dividing each stream first is a
        // different sum, and the count of elements it moves pins that order in the bytes.
        var divided: [width]f32 = @splat(unwritten);
        for (0..width) |element| {
            divided[element] = derive_mixed_divided_first(case_index, element, scales);
        }
        try expectEqual(divided_first_differing[case_index], bits_differing(&divided, golden));
    }
}

/// Test helper: the same mean as `derive_mixed` with the division by the stream count applied to
/// each stream instead of once to the sum. The graph does not do this; the test above pins that.
fn derive_mixed_divided_first(case_index: usize, element: usize, scales: [streams]f32) f32 {
    assert(element < width);
    var total: f32 = 0;
    for (0..streams) |stream| {
        const gated = derive_xn(case_index, stream, element, scales[stream]) *
            sigmoid(output_at(case_index, gate_at + stream * width + element));
        total += gated / @as(f32, @floatFromInt(streams));
    }
    assert(std.math.isFinite(total));
    return total;
}

test "the final mixer's case has no inject row and no combined streams" {
    const head = try sample.read_op_case(hc_mix_bin[mix_case_bytes..], hc_op_id);
    try expectEqual(@as(u32, @intCast(head_output_elements)), head.case.output_count);
    assert(head.case.output.len == head_output_elements * 4);
    // The mixed stream is the last thing in the section: nothing after it, so a case that recorded
    // a combine row would have a longer section than this.
    assert(mixed_at + width == head.case.output.len / 4);
    assert(inject_at == head_output_elements); // the mixed stream ends the section: no room
    // for the four inject values, let alone the combined streams that follow them in case 0.
    assert(head.case.input.len == head_input_elements * 4); // and no block or residual row either
    assert(residual_at > head_input_elements); // the residual the mix case adds is absent here
}

test "the combined streams add the scaled block output to each residual stream" {
    var made: [dim]f32 = @splat(unwritten);
    for (0..streams) |stream| {
        for (0..width) |element| {
            made[stream * width + element] = derive_combine(0, stream, element);
        }
    }
    const golden = section_of(0, .output)[combine_at * 4 ..][0 .. dim * 4];
    const report = worst_ulp_difference(&made, golden);
    try expect(within_ulp_bound(report.worst_ulp));
    try expectEqual(measured_combine_ulp, report.worst_ulp);
    // The weight is `2 * sigmoid(inject/4)` per stream, not `sigmoid(2*inject)/4` and not the same
    // weight for all four streams: each of those reads a different row of the output section.
    var halved: [dim]f32 = @splat(unwritten);
    for (0..streams) |stream| {
        const weight = sigmoid(
            2.0 * output_at(0, inject_at + stream) / @as(f32, @floatFromInt(streams)),
        );
        for (0..width) |element| {
            halved[stream * width + element] = input_at(0, residual_at + stream * width + element) +
                input_at(0, block_at + element) * weight;
        }
    }
    try expectEqual(combine_weight_differing, bits_differing(&halved, golden));
    // one weight per stream: the inject row is not one value four times over
    assert(output_at(0, inject_at) != output_at(0, inject_at + streams - 1));
}

test "every recorded value of both cases is finite and inside the ranges the README records" {
    var finite: u32 = 0;
    for (cases, 0..) |item, case_index| {
        for ([_]Section{ .input, .aux, .output }) |which| {
            const section = section_of(case_index, which);
            for (0..section.len / 4) |index| {
                const value = at(section, index);
                assert(std.math.isFinite(value)); // no NaN and no infinity anywhere in the file
                finite += 1;
                assert(finite <= item.last_byte - item.first_byte); // one value per four bytes
            }
        }
    }
    try expectEqual(@as(u32, @intCast((file_bytes - 32) / 4)), finite);
    // Over the 20 480 gates both cases record, the smallest is -13.440826 and the largest
    // 23.037706, and this f32 `1/(1+@exp(-g))` returns exactly 1.0 from g = 16.650892 up -- 21 of
    // the gates do -- and never 0.0. So 20 459 of them scale their stream by a factor strictly
    // between 0 and 1 and the rest keep it whole; none of the 20 480 drives it to zero.
    var strict: u32 = 0;
    for (0..case_count) |case_index| {
        for (0..dim) |index| {
            const gate = sigmoid(output_at(case_index, gate_at + index));
            if (gate > 0 and gate < 1) strict += 1;
        }
    }
    try expectEqual(@as(u32, 20_459), strict);
}

test "the README's hyper-connection section states the counts, the order and the cost" {
    const needles = [_][]const u8{
        "## Hyper-connections (the second framing's sixth case kind)",
        "qwen4exp.hyper_connection.count",
        "qwen4exp.hyper_connection.low_rank",
        "blk.0.hc_attn_down.weight",
        "output_hc_down.weight",
        "the nine .bin files this run writes cost 2 837 244 bytes in all",
        "((gated[0*2560 + e] + gated[1*2560 + e]) + gated[2*2560 + e]) + gated[3*2560 + e]",
        "residual + block*w",
        "hc_mix_test.zig",
    };
    for (needles) |needle| {
        if (std.mem.indexOf(u8, ops_readme, needle) == null) {
            std.debug.print("missing README needle: {s}\n", .{needle});
            return error.TestUnexpectedResult;
        }
    }
    // The hyper-connection section comes after the dense-attention section, the program before it
    // in `run.sh`'s second-framing loop.
    const attn = std.mem.indexOf(
        u8,
        ops_readme,
        "## Dense attention (the second framing's fifth case kind)",
    ) orelse return error.TestUnexpectedResult;
    const hc = std.mem.indexOf(
        u8,
        ops_readme,
        "## Hyper-connections (the second framing's sixth case kind)",
    ) orelse return error.TestUnexpectedResult;
    assert(attn < hc);
    assert(std.mem.indexOf(u8, ops_readme, "unknown") == null); // every tensor name resolved
}

/// FNV-1a of the whole file, read off the generated bytes.
const file_checksum: u64 = 10_085_436_427_191_572_662;
/// Gammas of the recorded norm rows that are not exactly 1.0, read off the generated row and
/// stated in the README's section for both cases. Units: elements.
const gamma_not_one: u32 = 10_240;
```

## Appendix C: the five modified files, each as a `git apply -p1` diff

Each block is the whole patch for its file, produced by `diff -u --label a/<path> --label b/<path> <base>/<path> <new>/<path>`; the `+N −N` of §3 comes from `git diff --no-index --numstat` over the same two files. Apply C.1-C.5 with `git apply -p1` (or `patch -p1`) after the two new files exist.

### Appendix C.1: build.zig, +1 −0 (10 lines)

```diff
--- a/build.zig
+++ b/build.zig
@@ -86,6 +86,7 @@
         .{ .root = "tests/golden/conv1d_test.zig", .takes_ops = true },
         .{ .root = "tests/golden/gdn_step_test.zig", .takes_ops = true },
         .{ .root = "tests/golden/dense_attn_test.zig", .takes_ops = true },
+        .{ .root = "tests/golden/hc_mix_test.zig", .takes_ops = false },
     };
     for (golden_modules) |module| {
         const golden_tests = b.addTest(.{
```

### Appendix C.2: tests/golden/gen/run.sh, +15 −12 (81 lines)

```diff
--- a/tests/golden/gen/run.sh
+++ b/tests/golden/gen/run.sh
@@ -49,7 +49,7 @@
 zig cc "${cflags[@]}" "$root/tests/golden/gen/dequant.c" "$build"/*.o \
 	-o "$build/dequant" -lm -lc++ -Wl,--gc-sections
 
-# The eight generators of tests/golden/gen/ run ggml's own op
+# The nine generators of tests/golden/gen/ run ggml's own op
 # implementations through `ggml_graph_compute`, which lives in ggml-cpu/ggml-cpu.c, where
 # `dequant.c` needs only the dequantizers of ggml-quants.c. `-D_GNU_SOURCE` for the
 # thread-affinity calls of ggml-cpu.c, and
@@ -68,13 +68,13 @@
 	ggml-cpu/ops.cpp ggml-cpu/amx/amx.cpp ggml-cpu/amx/mmq.cpp ggml-backend.cpp ggml-opt.cpp; do
 	zig c++ "${cpu_cflags[@]}" -c "$ggml/src/$source" -o "$build/cpu/${source//[\/.]/_}.o"
 done
-# One generator per op of tests/golden/, eight programs. They share `ops_common.h` - the shards, the
+# One generator per op of tests/golden/, nine programs. They share `ops_common.h` - the shards, the
 # metadata, the rng, the ggml run and the README block - and each is one translation unit of it, so
-# the flags and the objects above are the only thing that decides the bytes it writes. The eight are
+# the flags and the objects above are the only thing that decides the bytes it writes. The nine are
 # built with the same command; only the source name and the output name change.
 # -UNDEBUG: the generators' assertions are checks on the values they write, so they have to be live
 # when they run.
-ops_gen=( rms_norm matvec swiglu mrope router conv1d gdn_step dense_attn )
+ops_gen=( rms_norm matvec swiglu mrope router conv1d gdn_step dense_attn hc_mix )
 for op in "${ops_gen[@]}"; do
 	zig cc "${cpu_cflags[@]}" -UNDEBUG "$root/tests/golden/gen/$op.c" "$build"/*.o "$build/cpu"/*.o \
 		-o "$build/$op" -lm -lc++ -Wl,--gc-sections
@@ -129,7 +129,8 @@
 # Golden op outputs
 
 One file per reference op of milestone M2: `rms_norm.bin`, `matvec.bin`, `swiglu.bin`,
-`mrope.bin`, `router.bin`, `conv1d.bin`, `gdn_step.bin` and `dense_attn.bin`, the outputs that the
+`mrope.bin`, `router.bin`, `conv1d.bin`, `gdn_step.bin`, `dense_attn.bin` and `hc_mix.bin`, the
+outputs that the
 ops of M2, which
 will live in
 `src/ops/`, are measured against. Every f32 value in them is what ggml made: `ggml_rms_norm` and
@@ -138,7 +139,9 @@
 `ggml_div`, for the conv `ggml_transpose`, `ggml_concat`, `ggml_ssm_conv`, `ggml_view_3d` and `ggml_cont`,
 for the recurrent step `ggml_scale`, `ggml_permute`, `ggml_exp`, `ggml_sub` and `ggml_sum_rows`,
 and for the dense attention `ggml_mul_mat`, `ggml_soft_max_ext`, `ggml_transpose`, `ggml_sigmoid`
-and `ggml_mul`,
+and `ggml_mul`, and for the hyper-connections `ggml_rms_norm`, `ggml_mul`, `ggml_mul_mat`,
+`ggml_scale`, `ggml_silu`, `ggml_sigmoid`, `ggml_view_2d`, `ggml_cont`, `ggml_repeat_4d` and
+`ggml_add`,
 each built as a ggml graph and computed by `ggml_graph_plan` and `ggml_graph_compute` on one
 thread, which run ggml's own CPU implementations (`ggml_graph_compute` of `ggml-cpu/ggml-cpu.c`
 reaching the op kernels of `ggml-cpu/ops.cpp`). Generated by `tests/golden/gen/run.sh`, which
@@ -194,10 +197,10 @@
 
 | field | width | meaning |
 | --- | --- | --- |
-| `op_id` | `u32` | the kind of case; `0` is mRoPE, `1` is the MoE router, `2` is the causal conv1d, `3` is the DeltaNet recurrent step and `4` is the dense gated attention of one query token, the five kinds this framing holds |
-| `element_count` | `u32` | elements of the operand the op reads first: dims per head x heads x tokens of a rope case, the logits of a router case, the window values of a conv case, the three operands and the starting state of a step case, the query, output gate, key and value tensors of a dense attention case |
-| `aux_count` | `u32` | the values of the second operand: `int32_t` values a rope or router case holds - four positions per token, or the expert ids it kept - the f32 kernel rows of a conv case, taps x channels, the two gate arrays of a step case, or the four counts and the mask row of one query token of a dense attention case |
-| `output_count` | `u32` | elements ggml wrote; a rope case writes its operand's shape, a router case the `k` experts it kept, a conv case one value per channel, a step case its output and its state after the step, a dense attention case its gated head, one vector per query head |
+| `op_id` | `u32` | the kind of case; `0` is mRoPE, `1` is the MoE router, `2` is the causal conv1d, `3` is the DeltaNet recurrent step, `4` is the dense gated attention of one query token and `5` is the hyper-connection mix and combine of one token, the six kinds this framing holds |
+| `element_count` | `u32` | elements of the operand the op reads first: dims per head x heads x tokens of a rope case, the logits of a router case, the window values of a conv case, the three operands and the starting state of a step case, the query, output gate, key and value tensors of a dense attention case, or the four streams, the norm gamma row and - for the mix case - the block output and the residual streams of a hyper-connection case |
+| `aux_count` | `u32` | the values of the second operand: `int32_t` values a rope or router case holds - four positions per token, or the expert ids it kept - the f32 kernel rows of a conv case, taps x channels, the two gate arrays of a step case, the four counts and the mask row of one query token of a dense attention case, or the five shape values of a hyper-connection case |
+| `output_count` | `u32` | elements ggml wrote; a rope case writes its operand's shape, a router case the `k` experts it kept, a conv case one value per channel, a step case its output and its state after the step, a dense attention case its gated head, one vector per query head, and a hyper-connection case its normed streams, the two projection results, their `silu`, the mixed vector and - for the mix case - the inject row and the combined streams |
 
 `op_id` is read as a case kind rather than a ggml type: a rope or conv case's operand type is
 always `f32` and its shape is a triple, not the pair the framing above declares.
@@ -211,14 +214,14 @@
 } > "$out_ops/README.md"
 # The generators run in the order the README reads: the three case-framing programs write the rows
 # of its Cases table, the matvec program run a second time with `--accuracy` writes the metadata
-# block and the Matvec accuracy table that its own five formats are about, and the five second-
+# block and the Matvec accuracy table that its own five formats are about, and the six second-
 # framing programs write their own sections. Each program writes its own .bin; the second matvec run
 # recomputes its five cases from the same streams and writes the same bytes again.
 for op in rms_norm matvec swiglu; do
 	"$build/$op" "$out_ops" "${model_shards[@]}" >> "$out_ops/README.md"
 done
 "$build/matvec" --accuracy "$out_ops" "${model_shards[@]}" >> "$out_ops/README.md"
-for op in mrope router conv1d gdn_step dense_attn; do
+for op in mrope router conv1d gdn_step dense_attn hc_mix; do
 	"$build/$op" "$out_ops" "${model_shards[@]}" >> "$out_ops/README.md"
 done
 
```

### Appendix C.3: tests/golden/sample.zig, +12 −6 (43 lines)

```diff
--- a/tests/golden/sample.zig
+++ b/tests/golden/sample.zig
@@ -6,10 +6,10 @@
 //! price. The first framing for op files is a case of `tests/golden/ops/`: a 16-byte header of
 //! four `u32` that declares a format, a vector width, a row count and an output length, and every
 //! section length follows from those four, so an op file stores no length the reader has to trust
-//! either. The second framing for op files covers the five case kinds of `tests/golden/ops/`: the
+//! either. The second framing for op files covers the six case kinds of `tests/golden/ops/`: the
 //! rope case of `mrope.bin`, the MoE router case of `router.bin`, the causal conv1d case of
-//! `conv1d.bin`, the recurrent-step case of `gdn_step.bin` and the dense gated attention case of
-//! `dense_attn.bin`. Its header declares the three
+//! `conv1d.bin`, the recurrent-step case of `gdn_step.bin`, the dense gated attention case of
+//! `dense_attn.bin` and the hyper-connection case of `hc_mix.bin`. Its header declares the three
 //! section counts of its own, because the length of
 //! the second operand follows from no row of the first, and what the op writes follows from the op
 //! rather than from a row count. Every walk ends only when what it reads
@@ -275,17 +275,23 @@
 /// The case id the rope golden declares and its reader asks for. Units: none. Its first header
 /// field is an op id rather than a tensor format: a rope case's rotated operand is always f32, so
 /// the format would name nothing, and its other operand is a length no row of the first has. The
-/// second framing holds five case kinds: the rope file declares 0, the MoE router golden of
+/// second framing holds six case kinds: the rope file declares 0, the MoE router golden of
 /// `router_test.zig` declares 1, the causal conv1d golden of `conv1d_test.zig` declares 2, the
 /// recurrent-step golden of `gdn_step_test.zig` declares 3 and the dense gated attention golden of
-/// `dense_attn_test.zig` declares 4. The first four of those ids are constants of those test files;
-/// the fifth is `op_id_dense_attn` below, the one id this file names.
+/// `dense_attn_test.zig` declares 4 and the hyper-connection golden of `hc_mix_test.zig` declares
+/// 5. The first five of those ids are constants of those test files; the one id this file names is
+/// `op_id_hc_mix` below.
 pub const op_id_mrope: u32 = 0;
 /// The fifth kind of case this framing holds: the dense gated attention of the qwen4exp model for
 /// one query token, whose three cases are `tests/golden/ops/dense_attn.bin`. Units: none. Its
 /// second operand is the four counts and the mask row of one query token, a length no row of its
 /// first operand has -- every row there is one head of 256 values.
 pub const op_id_dense_attn: u32 = 4;
+/// The sixth kind of case this framing holds: the hyper-connection mix and combine of the qwen4exp
+/// model for one token, whose two cases are `tests/golden/ops/hc_mix.bin`. Units: none. Its input
+/// section holds the four streams and the gamma row, and for the mix case the block output and the
+/// residual streams the combine adds to -- lengths no row of any earlier case has.
+pub const op_id_hc_mix: u32 = 5;
 /// Most elements one case of this framing may declare for the operand the op reads. Units:
 /// elements. The recurrent-step case of `gdn_step.bin` sits exactly at the bound and prices
 /// itself: 2 key heads x 128 of `q` and as many of `k`, 6 value heads x 128 of `v` and 6 states
```

### Appendix C.4: tests/golden/ops_test.zig, +31 -14 (114 lines)

```diff
--- a/tests/golden/ops_test.zig
+++ b/tests/golden/ops_test.zig
@@ -1,6 +1,6 @@
 //! The golden CPU ops of `tests/golden/ops/`, one file per reference op of milestone M2, read
 //! through the case framing of `sample.zig`: what each case declares, what its three sections
-//! cost, and the byte ranges the generated file gives them. The eight op generators of
+//! cost, and the byte ranges the generated file gives them. The nine op generators of
 //! `tests/golden/gen/` build each case as a one-thread ggml graph and write ggml's answer, so
 //! these tests pin the framing and the bytes
 //! rather than re-deriving the arithmetic: one FNV-1a per file and one per output section say
@@ -44,6 +44,11 @@
 /// the fifth case kind of the second framing; it enters the byte budget below and nowhere else in
 /// this module.
 const dense_attn_bin: []const u8 = @embedFile("ops/dense_attn.bin");
+
+/// The hyper-connection mix and combine golden of `tests/golden/hc_mix_test.zig`, the ninth op
+/// file and the sixth case kind of the second framing; it enters the byte budget below and nowhere
+/// else in this module.
+const hc_mix_bin: []const u8 = @embedFile("ops/hc_mix.bin");
 const files = compare.files; // one table row per case of each of them
 const rms_norm_cases = compare.rms_norm_cases;
 const matvec_cases = compare.matvec_cases;
@@ -56,8 +61,8 @@
 /// the thirteen quant files hold a budget of their own in `framing_test.zig`, and both are
 /// exclusive. The three files of the case framing measure 268 272 bytes, the rope
 /// file of the second framing adds 213 152, the router file 4 288, the conv file 9 248, the
-/// recurrent-step file 1 589 376 and the dense-attention file 307 380, so a wider case or another
-/// format still fits.
+/// recurrent-step file 1 589 376, the dense-attention file 307 380 and the hyper-connection file
+/// 445 528, so a wider case or another format still fits.
 const op_file_bytes_max: u64 = 4_194_304; // four mebibytes, an exclusive bound
 
 comptime {
@@ -78,6 +83,9 @@
     // The dense-attention file: three cases of 24 query heads, the second framing's fifth case
     // kind, measured from the generated file. It is the file at the framing's case-count limit.
     assert(dense_attn_bin.len == 307_380);
+    // The hyper-connection file: the attn mix with its combine and the final mixer, the second
+    // framing's sixth case kind, measured from the generated file.
+    assert(hc_mix_bin.len == 445_528);
     // One table row per case of each file, and the matvec file is the one at the case limit.
     assert(rms_norm_cases.len == 1);
     assert(matvec_cases.len == sample.case_count_max);
@@ -179,21 +187,23 @@
         assert(file.bytes.len > 0); // an empty file would hold no op at all
     }
     // The rope file is not one of the `files` table, which is the case framing's own table; the
-    // fourth, fifth, sixth, seventh and eighth files add 213 152 of rope bytes, 4 288 of router
-    // bytes, 9 248 of conv bytes, 1 589 376 of recurrent-step bytes and 307 380 of dense-attention
-    // bytes to the 268 272 of case framing, 2 391 716 in all.
+    // fourth, fifth, sixth, seventh, eighth and ninth files add 213 152 of rope bytes, 4 288 of
+    // router bytes, 9 248 of conv bytes, 1 589 376 of recurrent-step bytes, 307 380 of
+    // dense-attention bytes and 445 528 of hyper-connection bytes to the 268 272 of case framing,
+    // 2 837 244 in all.
     total += mrope_bin.len;
     total += router_bin.len;
     total += conv1d_bin.len;
     total += gdn_step_bin.len;
     total += dense_attn_bin.len;
+    total += hc_mix_bin.len;
     // The whole sum, not just that it fits: a file left out of the sum would move it, so the sum
     // covers every file of `tests/golden/ops/` the budget above is about.
-    try std.testing.expectEqual(@as(u64, 2_391_716), total);
+    try std.testing.expectEqual(@as(u64, 2_837_244), total);
     // And the generated document records that same total for that same set, so a golden file added
     // to the directory without the README, or a README moved without the sum, fails here.
-    try std.testing.expect(std.mem.indexOf(u8, ops_readme, "cost 2 391 716 bytes in all") != null);
-    assert(fits_budget(total)); // the eight files together, against the budget that holds them
+    try std.testing.expect(std.mem.indexOf(u8, ops_readme, "cost 2 837 244 bytes in all") != null);
+    assert(fits_budget(total)); // the nine files together, against the budget that holds them
     // The budget on both sides of its own bound. 4 MiB is 4096 x 1024 = 4 194 304 bytes and the
     // budget is exclusive, so 4 194 303 bytes of goldens fit and 4 194 304 do not: a budget
     // constant moved by one byte would let through a golden set the limit of the task refuses,
@@ -568,7 +578,8 @@
         "conv1d.bin", // the conv file the run wrote
         "gdn_step.bin", // the recurrent-step file the run wrote
         "dense_attn.bin", // the dense-attention file the run wrote
-        "Dense attention", // the heading of that file's own README section
+        "hc_mix.bin", // the hyper-connection file the run wrote
+        "Hyper-connections", // the heading of that file's own README section
         "qwen4exp.ssm.conv_kernel", // the width the conv cases declare
         "0x4C6165644F664C65", // the seed of the input generator
         "Strata commit:", // which ggml made these bytes
@@ -576,9 +587,9 @@
     for (named) |name| {
         try std.testing.expect(std.mem.indexOf(u8, ops_readme, name) != null);
     }
-    // The order `run.sh` appends the eight programs' nine stdouts in is a fact about these bytes:
+    // The order `run.sh` appends the nine programs' ten stdouts in is a fact about these bytes:
     // the Cases rows the three case-framing programs print, then the metadata and accuracy block
-    // the second matvec run prints, then the sections the five second-framing programs print. A
+    // the second matvec run prints, then the sections the six second-framing programs print. A
     // program moved along either of those loops, or that second matvec run moved among them, fails
     // one of the asserts below.
     const swiglu_row = std.mem.indexOf(u8, ops_readme, "| swiglu.bin | swiglu |") orelse
@@ -597,10 +608,16 @@
         ops_readme,
         "## Dense attention (the second framing's fifth case kind)",
     ) orelse return error.TestUnexpectedResult; // the fifth second-framing section
+    const hc_section = std.mem.indexOf(
+        u8,
+        ops_readme,
+        "## Hyper-connections (the second framing's sixth case kind)",
+    ) orelse return error.TestUnexpectedResult; // the sixth second-framing section
     assert(swiglu_row < accuracy and accuracy < rope_section); // the order the file reads
-    // Each section follows the one the program before it appended, and the dense-attention section
-    // of the last program in that loop comes after the recurrent-step section.
+    // Each section follows the one the program before it appended, and the hyper-connection section
+    // of the last program in that loop comes after the dense-attention section.
     assert(rope_section < step_section and step_section < attn_section);
+    assert(attn_section < hc_section);
     // The generator's own fallback for a name it could not read: its absence is what makes the
     // lines above a fact about this model rather than a placeholder the run left in.
     try std.testing.expectEqual(@as(u32, 0), count(ops_readme, "unknown"));
```

### Appendix C.5: tests/golden/gen/gdn_step.c, +2 -2 (14 lines)

```diff
--- a/tests/golden/gen/gdn_step.c
+++ b/tests/golden/gen/gdn_step.c
@@ -391,9 +391,9 @@
            "the step in f32 and count the ulp difference per element against the bound they name.\n",
            step_head_size);
     printf("\nOne case costs 16 + %u + %u + %u bytes, so the file costs %u bytes for its %u cases,\n"
-           "and the eight .bin files this run writes cost %s in all.\n",
+           "and the nine .bin files this run writes cost %s in all.\n",
            step_input_elements * 4u, step_aux_elements * 4u, step_output_elements * 4u,
-           (unsigned) step_case_bytes, step_case_count, "2 391 716 bytes");
+           (unsigned) step_case_bytes, step_case_count, "2 837 244 bytes");
     printf("\nrng stream | starting state | input section bytes | output section bytes | o + state ulp\n");
     printf("--- | --- | --- | --- | ---\n");
 }
```

## Appendix D: the artifacts the run writes, and the README lines the tests quote

All of it is command output from the scratch tree that holds Appendices A, B and C.1-C.5, pasted verbatim.

```text
9248 tests/golden/ops/conv1d.bin
307380 tests/golden/ops/dense_attn.bin
1589376 tests/golden/ops/gdn_step.bin
445528 tests/golden/ops/hc_mix.bin
229840 tests/golden/ops/matvec.bin
213152 tests/golden/ops/mrope.bin
30736 tests/golden/ops/rms_norm.bin
4288 tests/golden/ops/router.bin
7696 tests/golden/ops/swiglu.bin
42884 tests/golden/ops/README.md
sum of the nine .bin files: 2837244
9b80d3e42637bb3ac4d5eecf34489add5032b0e3a79845249cfff8f188a8ba24  tests/golden/ops/hc_mix.bin
d0cd458409a4a9f29a6c2052e5bffae07395cae74e20f2ce446b2bddef221dbe  tests/golden/ops/README.md
342:and the nine .bin files this run writes cost 2 837 244 bytes in all.
562:case 1, so the file costs 445528 bytes for its 2 cases, and the nine .bin files this run
```
