PLAN
## T-079: mRoPE reference op

## 1. Goal

Port `ggml_rope_multi` in `GGML_ROPE_TYPE_IMROPE` mode into `src/ops/rope.zig`, and measure it
value by value against both cases of `tests/golden/ops/mrope.bin`. 70 of the 26 624 output values
of the two cases come back different from ggml's (64 of the query case, 6 of the key case), every
one of them an element of one of three `theta` chains, and the smallest ULP bound that covers the
worst of them is 128 - a measured number, not a guess.

## 2. Assumptions

- The op is one token wide. `mrope.bin` holds one operand of four tokens, but ggml rebuilds its
  `theta` cache per token (`ggml-cpu/ops.cpp:6183-6197` re-enters the cache loop at `i3 == i1` of
  the third dimension), so the port rotates one token's operand per call and the caller - the
  `model` area, later - loops over tokens. `x.len / head_elements` is that call's head count, 24
  for the query case and 2 for the key case.
- The nine rope parameters arrive as a struct argument. `src/ops/` sits below `model`
  (`fitness/analyzer/src/layers.zig`), so nothing here reads GGUF metadata; the values are the
  ones `tests/golden/ops/README.md` records for `qwen4exp` under "mRoPE".
- Only the `ext_factor == 0` case is implemented. YaRN's extrapolation branch
  (`ggml-cpu/ops.cpp:5964-5970`, `ggml_rope_yarn_corr_dims` at `ggml.c:4473`) is refused by an
  assert, because this model's `qwen4exp.rope.yarn.enabled` is false and no golden case sets
  `ext_factor` nonzero. The task lists the nine parameters, not YaRN's arithmetic.
- `n_offs` is 0. `ggml_rope_multi`'s parameter defaults to 0 at `ggml.c:4313` and only
  `ggml_rope_set_offset` moves it, which no caller of this model uses, so the rotated span starts
  at dimension 0 of a head. The port takes no `n_offs` argument.
- The two cases of `mrope.bin` are read through the second op framing of `tests/golden/sample.zig`
  (`OpCases`, `op_id_mrope`), which is what `tests/golden/mrope_test.zig` already does for the
  framing pins. A new test file is added rather than growing `mrope_test.zig`, the way
  `swiglu_test.zig` measures the case whose framing `ops_test.zig` pins.
- `out` and `x` may not alias: the op fills `out` from `x` (ggml's fill loop,
  `ops.cpp:6221-6233`) and then rotates in place, which is how it may read a pair's other element
  after one was written. Stated in the doc comment and pinned by the unit tests' separate buffers.
- Zig 0.17 has no `@pow` and no `@fma` builtin (probed: `error: invalid builtin function: '@pow'`,
  `'@fma'`). The power comes from `std.math.pow(f32, ...)`, which answers the same bits as the
  generator's `powf` (`3f1ab32b` for both at this model's exponent), and the products stay plain:
  `tests/golden/gen/run.sh` compiles ggml with `-mno-fma -ffp-contract=off`, so no golden byte was
  made by a fused multiply-add.

## 3. Files

| file | new or modified | what it is for | lines |
| --- | --- | --- | --- |
| `src/ops/rope.zig` | new | the op: `Parameters`, `mrope`, `rotate_pair`, four unit tests | 290 (Appendix A, whole file) |
| `tests/golden/rope_test.zig` | new | both cases of `mrope.bin` through `OpCases`, one token per call, compared with the output section | 252 (Appendix B, whole file) |
| `src/ops.zig` | modified | re-export `mrope` and `MropeParameters`; name the new file in the area's test block | `+4`, `-0` (Appendix C) |
| `build.zig` | modified | a `rope_tests` test module rooted at `tests/golden/rope_test.zig`, importing `ops` | `+15`, `-0` (Appendix C) |

`git diff --numstat -- build.zig src/ops.zig` in the scratch tree at the plan's state prints:

```
15	0	build.zig
4	0	src/ops.zig
```

No other file changes. `tests/golden/ops/mrope.bin`, `tests/golden/mrope_test.zig`,
`tests/golden/sample.zig`, `tests/golden/compare.zig` and `tests/golden/gen/ops.c` stay as they
are at the task base; the golden is read, never regenerated.

## 4. Design

### 4.1 `src/ops/rope.zig`

```zig
pub const Parameters = struct {
    n_rot: u32, // dimensions of a head that turn: `qwen4exp.rope.dimension_count`
    sections: [4]u32, // pairs each of the four position ids claims
    freq_base: f32, // `qwen4exp.rope.freq_base`
    freq_scale: f32, // ggml's `freq_scale`, 1 for this model
    ext_factor: f32, // the YaRN extrapolation strength; only its 0 is implemented
    attn_factor: f32, // YaRN's scale on cos and sin, the `mscale` of `rope_yarn`
    beta_fast: f32, // YaRN's ramp bounds: read only by an extrapolated call
    beta_slow: f32,
    n_ctx_orig: u32, // the trained context: read only by an extrapolated call
};

pub fn mrope(
    out: []f32,
    x: []const f32,
    head_elements: u32,
    positions: [4]i32,
    params: Parameters,
) void
```

Nine parameters, the same nine `ggml_rope_multi` takes (`ggml/src/ggml.c:4336`) and
`tests/golden/ops/README.md` records; `sections` counts *pairs*, which is why the model's
`11, 11, 10, 0` add up to `n_rot / 2` and not to `n_rot`. The op returns `void`: every input the
asserts refuse is a shape the caller can only get wrong by a bug, in the style of
`src/ops/rms_norm.zig`, and no error of `rms_norm.zig`'s three applies to a pair of `f32` slices.

The algorithm, one pair at a time, is the two loops of `ggml_compute_forward_rope_f32` with the
cache of `ggml_mrope_cache_init` folded in:

| step | ggml source | this port |
| --- | --- | --- |
| `theta_scale = powf(freq_base, -2.0f/n_dims)` | `ops.cpp:6143` | `std.math.pow(f32, params.freq_base, -2.0 / @as(f32, @floatFromInt(params.n_rot)))` |
| four `theta`, one per section, each starting at its section's position id | `ops.cpp:5996-5999` | `var theta = [4]f32{ @floatFromInt(positions[0]), .. }` |
| section of a pair: `sector % 3 == 1` then `2` then `0`, each capped by `sector < 3 * sect_dims[s]`, else the fourth | `ops.cpp:6027-6036` | the `if` chain over `sector % 3` with `claims[1]`, `claims[2]`, `claims[0]` |
| cycle of `sect_dims` places | `ops.cpp:6008` `sector = (i0 / 2) % sect_dims` | `sector += 1; if (sector == pairs) sector = 0;` |
| `theta[j] *= theta_scale` once per pair | `ops.cpp:6054-6057` | `for (0..4) |index| theta[index] *= theta_scale;` |
| `theta_interp = freq_scale * theta`, `mscale` | `ops.cpp:5962`, `5971-5972` | `params.freq_scale * chosen`, `@cos(angle) * mscale` |
| `dst[0] = x0*cos_theta - x1*sin_theta`, `dst[n_offset] = x0*sin_theta + x1*cos_theta` | `ops.cpp:6076-6077` | the two `out` assignments, `n_offset = n_rot / 2` |
| the fill of the dimensions past `n_rot` | `ops.cpp:6221-6233` | `@memcpy(out, x)` before the loops |
| one pair against every head | `ops.cpp:6063-6080` `rotate_pairs` | `rotate_pair(out, x, head_elements, pair, half, cos_theta, sin_theta)` |

Constants and limits: `pairs` is `sections` summed as `u64`, `half` is `params.n_rot / 2` as
`u64`, `claims` is `sections` widened to `[4]u64`, `mscale` is `params.attn_factor` (the pass
through `rope_yarn` of the refused branch, `ops.cpp:5970`), and the three test fixtures in the
product file use `head_elements` 256 and 16 with `n_rot` 64 and 8.

The ten assertions of `mrope`, in order, each with the input that makes it fire:

| assert | fires for |
| --- | --- |
| `out.len == x.len` | an output slice shorter or longer than the operand |
| `x.len > 0` | an empty operand |
| `head_elements > 0` | a head of no dimensions |
| `@as(u64, x.len) % @as(u64, head_elements) == 0` | 512 values under a head width of 256 |
| `params.n_rot >= 2` | a rotation with one dimension to turn |
| `params.n_rot % 2 == 0` | an odd `n_rot`, ggml's own `GGML_ASSERT` (`ops.cpp:6127`) |
| `params.n_rot <= head_elements` | a rotation wider than the head that holds it |
| `pairs <= @as(u64, params.n_rot) / 2` | sections claiming more pairs than there are, ggml's `sect_dims` bound (`ops.cpp:6000`) |
| `sections[0] != 0 or sections[1] != 0 or sections[2] != 0` | four sections that claim no pair, ggml's refusal (`ops.cpp:6153`) |
| `params.ext_factor == 0.0` | a YaRN-extrapolated call, which this port does not implement |

Invariants: every element of `out` is written (the `@memcpy` then the pair writes); an element at
or past dimension `n_rot` of a head keeps the bits of `x`; the `theta` of section `s` at pair `d`
is `positions[s] * theta_scale ** d` *as a running product*, never as a power computed at `d`,
because that is the order ggml rounds in and the difference reaches the bytes.

`comptime { _ = &mrope; }` is not needed: `src/ops.zig` re-exports `mrope` and names
`ops/rope.zig` in its test block, so the file is referenced from the product tree the moment
Appendix C lands, and `rotate_pair` is referenced by `mrope` itself.

`rotate_pair` exists to keep `mrope` under the 70-line gate: with the head loop inline the
function measures 74 lines and the `function-length` gate fails (measured in the scratch tree),
and at this split `mrope` measures 65 lines, `rotate_pair` 19, `compare_case` 40 and
`worst_ulp_difference` 23.

### 4.2 `tests/golden/rope_test.zig`

Constants, all of them read off the generated file or the README, none of them `limit + 1`:

| name | value | where it comes from |
| --- | --- | --- |
| `head_elements` | 256 | README "mRoPE": elements per head |
| `query_heads` | 24 | README: `qwen4exp.attention.query_head_count` |
| `key_heads` | 2 | README: `qwen4exp.attention.key_head_count` |
| `token_count` | 4 | README: tokens per case |
| `token_elements_max` | `256 * 24` = 6 144 | the wider case's one-token operand |
| `model` | the nine parameters, `n_rot` 64, sections `.{ 11, 11, 10, 0 }`, base `10_000_000.0`, scale 1, ext 0, attn 1, betas 32 and 1, ctx 262 144 | README "mRoPE" |
| `mrope_ulp_max` | 128 | measured worst of the two cases, see §8 |
| `moved_pairs` | `(1 << 3) \| (1 << 18) \| (1 << 24)` | the three pairs whose `@sin` moves |

Helpers, each pinned once by a test of its own or by the case test's equality asserts:
`token_positions(aux, token) [4]i32`, `ulp_order(bits: u32) i32`,
`ulp_difference(made: f32, golden: f32) u32`, `within_ulp_bound(difference: u32) bool`,
`Report = struct { differing_elements: u32, worst_ulp: u32, worst_index: u32, moved: u32 }`,
`worst_ulp_difference(made: []const f32, output: []const u8) Report`,
`try_report(report: *Report, index: usize, apart: u32, half: u32) void` and
`compare_case(case: sample.OpCase, heads: u32) !Report`. The four ulp helpers `ulp_order`, `ulp_difference`, `within_ulp_bound`
and `worst_ulp_difference` are `tests/golden/swiglu_test.zig`'s, copied with the bound and the
report's fields changed: every comparison of this file goes
through `ulp_difference` and `try_report`, and `try_report` asserts `within_ulp_bound(apart)` for
every element, so a neutered comparison helper shows up as a failed `expectError`-style pin in the
third test rather than as a silent pass.

`compare_case` splits the case's operand into `token_count` operands of
`case.element_count / token_count` values, calls `ops.mrope` once per token with that token's four
position ids, gathers the token outputs into one array, and reports the worst ulp distance, the
number of differing elements, the index of the worst element in the case, and the bit mask of the
pair numbers the differing elements belong to. Its own asserts: `made.len * 4 == output.len` in
the report helper, `channel < model.n_rot` for a differing element, and that the whole-case count
equals the sum over the four token calls.

### 4.3 Position order

`case.aux` is 16 `i32` values: `GGML_MROPE_SECTIONS` (4) ids per token, written dimension-major by
the generator (`tests/golden/gen/ops.c:138-143`) as `0, 1, 4096, 131071` three times and `0, 0, 0,
0` once. The id of dimension `d` of token `t` is at `d * token_count + t`. That is pinned as
literals by the second test of Appendix B, because the *golden cannot pin it*: all three claimed
dimensions of this case carry the same position per token, so a reader that mixed dimensions 0, 1
and 2 up would still match every byte. Only the unit tests' fixture positions `.{ 0, 3, 7, 11 }`
separate the four.

## 5. Template

- `src/ops/rms_norm.zig` - the shape of an op file: `Parameters`-free one-function op, container
  scope `assert`s, `/// Test helper:` consts, `test` blocks in the product file, and the
  "model-derived value arrives as an argument" comment style. `mrope` differs by taking a
  `Parameters` struct (nine values, too many for one line of arguments).
- `tests/golden/swiglu_test.zig` - the whole ULP comparison: `ulp_order`, `ulp_difference`,
  `within_ulp_bound`, `UlpReport`, `worst_ulp_difference`, the bound constant with its measured
  justification, and the test that pins the helper's own arithmetic. Appendix B is that structure
  with the second framing's case reader and the pair mask added.
- `tests/golden/mrope_test.zig` - how `@embedFile("ops/mrope.bin")` and
  `sample.OpCases.init(bytes, sample.op_id_mrope)` are used, and what that file already pins
  (framing, byte ranges, checksums), which is what Appendix B does not repeat.
- `build.zig:121-130` (`swiglu_tests`) - the test module to copy: `addTest` with
  `root_source_file` under `tests/golden/`, `addImport("ops", ops_module)`,
  `addImport("quant", ops_module)`, then `test_step.dependOn`. Appendix C is the exact hunk.

## 6. Steps

1. Create `src/ops/rope.zig` with Appendix A's bytes.
   Check: `wc -l src/ops/rope.zig` prints `290`; `zig fmt --check src/ops/rope.zig` is silent.
2. Add the four lines of Appendix C to `src/ops.zig`: the `rope_module` import, the two
   re-exports, and `_ = @import("ops/rope.zig");` in the area's test block.
   Check: `git diff --numstat -- src/ops.zig` prints `4	0	src/ops.zig`.
3. Create `tests/golden/rope_test.zig` with Appendix B's bytes.
   Check: `wc -l tests/golden/rope_test.zig` prints `252`; `zig fmt --check` is silent.
4. Add the fifteen lines of Appendix C to `build.zig`, after the `router_tests` module and before
   the `conv1d_tests` one - the place the hunk's own context lines show.
   Check: `git diff --numstat -- build.zig` prints `15	0	build.zig`.
5. `zig build; echo $?` prints `0`.
6. `zig build test; echo $?` prints `0`. The `expected 1, found 2` block with the `a`/`b` table and
   the four `usage:` lines is `src/gguf/fuzz.zig:1514`'s own pinned check writing to stderr at the
   task base too; read the exit code, not that block.
   Check: `zig build test --summary all 2>&1 | grep -E 'steps'` prints `23/23 steps succeeded`.
7. `fitness/run.sh . "$TMPDIR/fit"` and compare the table with §8's block.
   Check: every gate passes, and `tests` rises by 7 over the base table.

## 7. Tests

Four `test` declarations in `src/ops/rope.zig`, three in `tests/golden/rope_test.zig`.

### 7.1 `a token whose four position ids are all zero comes back exactly as it went in`

Declared in `src/ops/rope.zig`. 512 values, two heads of 256, the model's parameters,
positions `.{ 0, 0, 0, 0 }`: asserts every one of the 512 output values equals its input bit for
bit, with `out` prefilled with `unwritten`, a quiet NaN no arithmetic of this op produces. This
is the task's required identity case; it also fails if `@memcpy` is dropped (the rotated span is
64 of 256, so 384 of the 512 values would stay NaN) and if `cos 0` or `sin 0` were computed the
other way round.

### 7.2 `the sections hand their pairs to the four positions in ggml's interleave`

Declared in `src/ops/rope.zig`. This is the task's required IMROPE case. `head_elements` 16
with `n_rot` 8, so the partner offset is `n_rot / 2` = 4 and not `head_elements / 2` = 8;
`sections` `.{ 1, 1, 1, 0 }` make a cycle of three pairs; positions `.{ 0, 3, 7, 11 }` are four
different numbers, which nothing else in the suite has. Pair 0 (place 0, position 0) and pair 3
(place 0 again, after the cycle wrapped) are asserted to be the identity, and pairs 1 and 2 are
asserted equal to the same arithmetic the test computes with `positions[1]` of 3 and
`positions[2]` of 7 stepped once and twice. The wrap and both caps each have an input that
reaches them: without the wrap, pair 3 sits at place 3, past what `sections[0]` of one pair
claims, and turns by position 11; without the caps, place 3 reads `positions[0]`. Dimensions
8..15 are asserted to be copies of the input, so a rotation that ran past `n_rot` fails here.

### 7.3 `a pair none of the sections claims turns by the fourth position id`

Declared in `src/ops/rope.zig`. `sections` `.{ 1, 0, 1, 0 }` and positions `.{ 0, 3, 7, 11 }`:
the cycle is two pairs long, place 1 is `sector % 3 == 1` with `claims[1]` of 0, so the pair
falls to `positions[3]` of 11 and turns by it stepped once and thrice, and place 0 of the
wrapped cycle is the identity again. No case of `mrope.bin` reaches this arm - the model's
sections claim all 32 pairs, and its fourth position id is 0 for every token - so this is the
only input in the suite that reads `theta[3]`.

### 7.4 `the 192 dimensions past the rotation of a head pass through, the 64 inside it do not`

Declared in `src/ops/rope.zig`. 16 values, `head_elements` 16, `n_rot` 8, positions `.{ 1, 3,
7, 11 }`: dimensions 8..15 are asserted equal to the input while 0..7 are asserted different
from it, so the copy loop is pinned against the rotation and not the other way round.

### 7.5 `both cases of mrope.bin rotate to within three sines of ulp of what ggml wrote`

Declared in `tests/golden/rope_test.zig`. Per case, in order: `case.element_count` equals
`head_elements * heads * token_count` with `heads` 24 then 2 (24 576 and 2 048);
`case.aux_count` equals 16; `case.output_count` equals `case.element_count`; `token_bytes *
token_count == case.input.len`; then the report is compared with the measured literals -
`differing_elements` 64 then 6, `worst_ulp` 128 then 2, `worst_index` 20 504 then 1 330 - and
`report.moved` with `moved_pairs`, the mask of pairs 3, 18 and 24. After the walk: `walked == 2`
and `mrope_ulp_max == worst_of_both`, which pins the bound at exactly the worst element measured
and not one ulp looser.

### 7.6 `the positions of both cases are the four blocks of four ids the generator wrote`

Declared in `tests/golden/rope_test.zig`. All 16 ids of both cases compared with the literals
`0, 1, 4096, 131071` three times and `0, 0, 0, 0`, read through `token_positions`, so a reader
that took the ids token-major instead of dimension-major fails here even though every byte of
§7.5 would still match.

### 7.7 `the ulp distance counts f32 steps, and the bound sits between 128 and 129 of them`

Declared in `tests/golden/rope_test.zig`. `ulp_difference` measured at 0, 1, 128 and 129 steps
from 1.0; `within_ulp_bound` true at 128 and false at 129; `ulp_difference(0.0, -0.0) == 1`;
`ulp_difference(-1.0, 1.0) == 2_130_706_433`; and the NaN of `compare.unwritten` outside the
bound, which is what makes an unwritten output element a difference and not a pass.

## 8. Fitness risks

- **`assertion-density` (>= 2.0)**: `mrope` carries ten asserts over a 65-line body, which is
  above the mean; the test file's helpers carry the `within_ulp_bound` and shape asserts. No
  assert restates a comparison two lines above it, and none compares a constant with its own value.
- **`no-vacuous-asserts`**: the ten asserts of `mrope` are each on a caller-supplied value
  (`out.len`, `x.len`, `head_elements`, `n_rot`, `sections`, `ext_factor`); the test file's asserts
  are on fixture shapes (`made.len * 4 == output.len`, `channel < model.n_rot`,
  `aux.len == 64`) that every plant of a wrong slice length reaches. §7.4 exists to give the
  `n_rot`-vs-`head_elements` assert an input that reaches it.
- **`fn-lines` (<= 70)**: measured on the scratch tree, `fn_lines_max` is 65, `mrope` is those 65
  lines and the next longest new function is `compare_case` at 40. With `rotate_pair` inlined the
  analyzer reports `src/ops/rope.zig:53 mrope() is 74 lines` and the gate fails, which is why the
  split is in the design rather than left to the implementer.
- **`line-length` (<= 100)**: `zig fmt` rewraps nothing, so every line of Appendices A, B and C
  was checked with `awk 'length($0)>100'`, which prints nothing for the four changed files; their
  own maxima are 98 (`src/ops/rope.zig`), 100 (`tests/golden/rope_test.zig`), 100 (`build.zig`,
  already at the task base) and 98 (`src/ops.zig`). `line_length_max` stays 100.
- **`tests` (never shrink)**: 7 declarations are added, none removed: the scratch run measures 342
  against the base table's 335.
- **`referenced-files` / `registered-files`**: `src/ops/rope.zig` is named in `src/ops.zig`'s test
  block and re-exported there; `tests/golden/rope_test.zig` is rooted in the new `rope_tests`
  module. Zig roots a file in one module only, so the new module imports `ops` (which reaches
  `quant` itself) and maps the name `quant` to `ops_module`, exactly as `swiglu_tests` does.
- **`layering`**: the new file imports `std` only; `src/ops.zig`'s existing `gguf` imports stay,
  and nothing in `src/ops/` names `model`.
- **`mutation`**: the pair mask, the exact `differing_elements` counts, the two `worst_ulp` and
  `worst_index` literals, `mrope_ulp_max` compared for equality with the measured worst, and the
  128/129 pair in §7.7 put both sides on every bound the change introduces (`half`, the three
  `3 * claims[k]` caps, `sector == pairs`, `channel < model.n_rot`, `n_rot`, the copy of the
  unrotated span). The `guard-swap` between the `sector % 3` arms and the `!=`/`>` weakenings of
  the caps are reached by §7.2's four distinct fixture positions; the `limit` mutant on
  `mrope_ulp_max` is reached by §7.7 and §7.5's equality.
- **`fuzz-coverage`**: `fuzz_edges` is Zig's own edge count and moves with the warmth of the fuzz
  corpus, so it is not predicted below; the scratch run measured 879 against the base's 843, and no
  fuzz step of `build.zig` changes, so nothing in this plan points at it.
- **`real-model-inspect`, `golden-byte` mutants**: no golden file changes, and the op test reads
  only embedded bytes, so a flipped byte of `mrope.bin` moves the counts, the worst index or the
  mask asserted in §7.5.

```fitness-prediction
{"loc": 18232, "tests": 342, "fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.02, "asserts": 412, "files": 46, "functions": 257, "vacuous_asserts": 0, "layer_violations": 0, "usize_count": 0, "todo_count": 0, "history_refs": 0, "unreferenced_files": 0, "unregistered_files": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1}
```

## 9. Out of scope

- No change to `tests/golden/ops/mrope.bin`, `tests/golden/gen/ops.c`, `tests/golden/gen/run.sh`,
  `tests/golden/mrope_test.zig`, `tests/golden/sample.zig`, `tests/golden/compare.zig` or
  `tests/golden/ops/README.md`. The golden is regenerated by nobody; `run.sh` needs the 83.6 GB
  model and is not part of any gate.
- No YaRN extrapolation, no `n_offs`, no `freq_scale != 1` arithmetic beyond the one multiply, no
  `ggml_rope_yarn_corr_dims` port, no Neox-style rotation, no `mrope` variant for a vision grid.
  `ext_factor != 0` stays an assert.
- No caller: nothing in `src/model/`, `src/cli/` or `src/main.zig` may call `mrope`, build a
  `Parameters`, or read the `qwen4exp.rope.*` GGUF keys. That is the later model-area task.
- No rope kernel cache, no per-head parallelism, no `std.Thread`, no allocation in the op, and no
  SIMD: the op is scalar f32, and the `@memcpy` of the copy loop stays.
- No new area, no new file under `src/` besides `src/ops/rope.zig`, no change to
  `fitness/manifest.json`, and no mutation run over the whole tree: `fitness/run.sh` already runs
  the pass the round needs, and the implementer runs only the pass of their prompt.
- No `todo` marker, no `T-0NN` or history reference in any comment, no test that reads the model.

## Appendix A: `src/ops/rope.zig` (290 lines)

```zig
//! mRoPE: the rotation one attention layer gives the query and the key of one token, the
//! fourth reference op of the forward pass and the port of `ggml_rope_multi` in
//! `GGML_ROPE_TYPE_IMROPE` mode. Only the first `n_rot` dimensions of a head turn, and which of a
//! token's four position ids a dimension turns by is decided by the interleaved sections of
//! `ggml_mrope_cache_init`; the dimensions past `n_rot` come back exactly as they went in.
//! The arithmetic is ggml's value for value - a pair's `theta` is its running product, and the
//! pair is combined in ggml's order - so the two cases of `tests/golden/ops/mrope.bin` are
//! reproduced and not approximated. The nine parameters arrive as an argument: this area sits
//! below `model`, so
//! the metadata keys that hold them are the caller's to read, exactly as the epsilon of
//! `rms_norm.zig` is.

const std = @import("std");
const assert = std.debug.assert;

/// The nine parameters of one rope call: the nine `ggml_rope_multi` is given
/// (`ggml/src/ggml.c:4336`) and `tests/golden/ops/README.md` records for this model under
/// "mRoPE". `sections` are the mRoPE dimension sections, the `qwen4exp.rope.dimension_sections`
/// array of the model's own call (`src/models/qwen4exp.cpp:31`); the model's are `11, 11, 10, 0`,
/// and they count *pairs*, which is why they add up to `n_rot / 2` and not to `n_rot`.
pub const Parameters = struct {
    n_rot: u32, // dimensions of a head that turn: `qwen4exp.rope.dimension_count`
    sections: [4]u32, // pairs each of the four position ids claims
    freq_base: f32, // `qwen4exp.rope.freq_base`
    freq_scale: f32, // ggml's `freq_scale`, 1 for this model
    ext_factor: f32, // the YaRN extrapolation strength; only its 0 is implemented
    attn_factor: f32, // YaRN's scale on cos and sin, the `mscale` of `rope_yarn`
    beta_fast: f32, // YaRN's ramp bounds: read only by an extrapolated call
    beta_slow: f32,
    n_ctx_orig: u32, // the trained context: read only by an extrapolated call
};

/// The interleaved rotation of one token. `x` holds `x.len / head_elements` heads of
/// `head_elements` dimensions each - the query heads of one attention layer, or its key
/// one token at a time, because ggml rebuilds its `theta` cache per token (`ops.cpp:6183-6197`) -
/// and the result goes to `out`, one value per element of `x`, every one of them written.
/// `positions` are that token's four mRoPE position ids, one per section.
///
/// Pair `d` of a head is the dimension pair `(d, d + n_rot / 2)`, and it turns by the `theta` of
/// the position its section claims: in the IMROPE interleave of `ggml_mrope_cache_init`
/// (`ggml-cpu/ops.cpp:6027-6036`) the pair at place `sector` of the cycle takes `positions[1]`
/// when `sector % 3 == 1` and its section still has pairs to claim, `positions[2]` when
/// `sector % 3 == 2`, `positions[0]` when `sector % 3 == 0`, and `positions[3]` - the extra
/// vision id - when no section claims it. The cycle is `sections` summed pairs long, which for
/// this model is exactly `n_rot / 2`, so every pair of the rotation is claimed and `positions[3]`
/// is used by none of them. A dimension at or past `n_rot` is copied: ggml's fill loop after
/// `rotate_pairs` (`ops.cpp:6221-6233`).
///
/// `out` and `x` are different buffers: `out` is filled from `x` and then rotated, which is what
/// lets the rotation read a dimension of a pair after the other one was written. The rotation
/// `ggml_rope_multi` here performs has `n_offs` of 0 (`ggml.c:4313`, and only
/// `ggml_rope_set_offset` moves it), so the rotated span starts at dimension 0 of a head.
pub fn mrope(
    out: []f32,
    x: []const f32,
    head_elements: u32,
    positions: [4]i32,
    params: Parameters,
) void {
    assert(out.len == x.len); // one output value per input dimension, no more and no fewer
    assert(x.len > 0); // an operand with no dimension has no head to rotate
    assert(head_elements > 0); // the width that divides the operand and prices a head
    assert(@as(u64, x.len) % @as(u64, head_elements) == 0); // whole heads, no partial row
    assert(params.n_rot >= 2); // a rotation turns a pair, never one dimension alone
    assert(params.n_rot % 2 == 0); // ggml's own `n_dims % 2 == 0` (`ops.cpp:6127`)
    assert(params.n_rot <= head_elements); // and it stays inside a head: the rest is copied
    const pairs: u64 = @as(u64, params.sections[0]) + @as(u64, params.sections[1]) +
        @as(u64, params.sections[2]) + @as(u64, params.sections[3]);
    assert(pairs <= @as(u64, params.n_rot) / 2); // `sect_dims`, `ops.cpp:6000`
    assert(params.sections[0] != 0 or params.sections[1] != 0 or params.sections[2] != 0);
    // ggml's own refusal of four sections that claim no pair of the rotation (`ops.cpp:6153`).
    assert(params.ext_factor == 0.0); // `rope_yarn`'s YaRN branch, `ops.cpp:5964-5970`

    @memcpy(out, x); // ggml's fill loop: a dimension comes through unless the rotation writes it

    // `theta_scale` of the kernel (`ops.cpp:6143`), and `mscale`, which is the `attn_factor`
    // passed straight through `rope_yarn` because the branch that scales it is the one refused.
    const exponent: f32 = -2.0 / @as(f32, @floatFromInt(params.n_rot));
    const theta_scale: f32 = std.math.pow(f32, params.freq_base, exponent);
    const mscale: f32 = params.attn_factor;
    const half: u64 = @as(u64, params.n_rot) / 2; // the partner offset, `ops.cpp:6212`
    const claims = [4]u64{
        @intCast(params.sections[0]),
        @intCast(params.sections[1]),
        @intCast(params.sections[2]),
        @intCast(params.sections[3]),
    };
    // The four `theta` of `ggml_mrope_cache_init` (`ops.cpp:5996-5999, 6054-6057`): each
    // starts at its section's position id and is multiplied by `theta_scale` once per pair, so
    // pair `pair` turns by `position * theta_scale ** pair` as the product reaches it, not as a
    // power computed at that pair: the two differ in their rounding.
    var theta = [4]f32{
        @floatFromInt(positions[0]),
        @floatFromInt(positions[1]),
        @floatFromInt(positions[2]),
        @floatFromInt(positions[3]),
    };
    var sector: u64 = 0; // the place in the cycle, `(i0 / 2) % sect_dims` at `ops.cpp:6008`
    var pair: u64 = 0;
    while (pair < half) : (pair += 1) {
        const chosen: f32 = if (sector % 3 == 1 and sector < 3 * claims[1])
            theta[1]
        else if (sector % 3 == 2 and sector < 3 * claims[2])
            theta[2]
        else if (sector % 3 == 0 and sector < 3 * claims[0])
            theta[0]
        else
            theta[3]; // the pair no `sections` entry claims: the extra vision id
        const angle: f32 = params.freq_scale * chosen; // `theta_interp`, `ops.cpp:5962`
        const cos_theta: f32 = @cos(angle) * mscale; // `ops.cpp:5971`
        const sin_theta: f32 = @sin(angle) * mscale; // `ops.cpp:5972`
        rotate_pair(out, x, head_elements, pair, half, cos_theta, sin_theta);
        sector += 1;
        if (sector == pairs) sector = 0; // the cycle is `sections` summed pairs long
        for (0..4) |index| theta[index] *= theta_scale; // `ops.cpp:6054-6057`
    }
}

/// ggml's `rotate_pairs` (`ops.cpp:6063-6080`) for one pair of one token: the one cosine and the
/// one sine of that pair applied to the same two dimensions of every head of the operand, which
/// is the kernel reading its per-token `cache` once per head (`ops.cpp:6183-6212`). The two
/// products are ggml's, in ggml's order and unfused, as the generator compiled them.
fn rotate_pair(
    out: []f32,
    x: []const f32,
    head_elements: u32,
    pair: u64,
    half: u64,
    cos_theta: f32,
    sin_theta: f32,
) void {
    var head: u64 = 0;
    while (head < @as(u64, out.len)) : (head += @as(u64, head_elements)) {
        const low: u64 = head + pair; // `src[0]`, `ops.cpp:6073`
        const high: u64 = low + half; // `src[n_offset]`, the partner at `n_dims / 2`
        const x0: f32 = x[low];
        const x1: f32 = x[high];
        out[low] = x0 * cos_theta - x1 * sin_theta; // `ops.cpp:6076`
        out[high] = x0 * sin_theta + x1 * cos_theta; // `ops.cpp:6077`
    }
}

/// What no call of `mrope` writes for the fixtures below: every one of their inputs is finite and
/// the op only multiplies, adds, and takes a sine and a cosine of a finite angle, so a float
/// whose bits are all ones, a quiet NaN, marks an output slot the op left unwritten.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the nine parameters of this model, the nine `tests/golden/ops/README.md` records
/// under "mRoPE" for `qwen4exp`.
const model = Parameters{
    .n_rot = 64,
    .sections = .{ 11, 11, 10, 0 },
    .freq_base = 10_000_000.0,
    .freq_scale = 1.0,
    .ext_factor = 0.0,
    .attn_factor = 1.0,
    .beta_fast = 32.0,
    .beta_slow = 1.0,
    .n_ctx_orig = 262_144,
};

test "a token whose four position ids are all zero comes back exactly as it went in" {
    const x: [512]f32 = blk: {
        var row: [512]f32 = undefined;
        for (0..512) |index| row[index] = @as(f32, @floatFromInt(index)) * 0.125 - 32.0;
        break :blk row;
    };
    var out: [512]f32 = @splat(unwritten);
    mrope(&out, &x, 256, .{ 0, 0, 0, 0 }, model);
    // Every angle is `1.0 * 0.0`, so `cos` is 1 and `sin` is 0, and each pair is combined as
    // `x0 * 1 - x1 * 0` and `x0 * 0 + x1 * 1`, both exact in f32. All 512 values of the two heads
    // come back with the bits they had, the 64 rotated dimensions of each head included. The
    // first token of both cases of `mrope.bin` is this token, and `mrope_test.zig` says of that
    // case that its first block "is the identity on the operand's values".
    for (out, x) |made, given| try std.testing.expectEqual(made, given);
}

test "the sections hand their pairs to the four positions in ggml's interleave" {
    // Eight dimensions of one head rotate, in four pairs, and `sections` of one pair each claims
    // three of them. The cycle is `1 + 1 + 1 + 0 == 3` pairs long, so the fourth pair starts it
    // again at the first section. `head_elements` of 16 is deliberately not `n_rot`, so the pair
    // partner's offset of 4 is `n_rot / 2` and not `head_elements / 2`.
    const params = Parameters{
        .n_rot = 8,
        .sections = .{ 1, 1, 1, 0 },
        .freq_base = 10_000_000.0,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 1.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = 262_144,
    };
    const positions = [4]i32{ 0, 3, 7, 11 }; // section 3 claims no pair, so 11 is never used
    const x: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [16]f32 = @splat(unwritten);
    mrope(&out, &x, 16, positions, params);
    // Place `sector` of the cycle of three: pair 0 takes `positions[0]` of 0, pair 1
    // `positions[1]` of 3, pair 2 `positions[2]` of 7, and pair 3 - after the cycle wrapped at
    // three pairs - `positions[0]` of 0 again. Had the cycle been `n_rot / 2` pairs instead, pair
    // 3 would sit at place 3, past what `sections[0]` of one pair claims, and would turn by
    // `positions[3]` of 11; had the caps been missing, place 3 would still read `positions[0]`.
    for ([_]u32{ 0, 3 }, [_]u32{ 4, 7 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]); // cos 0 is 1 and sin 0 is 0 exactly
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    // The two pairs that turn, expected from the position the section named and the running
    // product that position is stepped by: `theta_scale` of `ops.cpp:6143`, multiplied once per
    // earlier pair, as `ops.cpp:6054-6057` steps all four thetas.
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 8.0);
    const one: f32 = 3.0 * scale; // pair 1, section 1's position of 3, stepped once
    const two: f32 = (7.0 * scale) * scale; // pair 2, section 2's position of 7, stepped twice
    for ([_]f32{ one, two }, [_]u32{ 1, 2 }, [_]u32{ 5, 6 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle);
        const sin_theta: f32 = @sin(angle);
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    // Nothing outside the rotated span of the head was touched: dimensions 8..15.
    for (8..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "a pair none of the sections claims turns by the fourth position id" {
    // Sections of 1, 0, 1 and 0 pairs claim a cycle of two: place 0 turns by `positions[0]` of 0,
    // and place 1 - `sector % 3 == 1`, but section 1 claims no pair - falls to `positions[3]` of
    // 11, the extra id a vision batch carries and a text batch leaves at 0. The model's own
    // sections `11, 11, 10, 0` claim all 32 pairs of its rotation, so no case of `mrope.bin`
    // reaches this arm, nor does the fixture above, whose cycle of three is all claimed.
    const params = Parameters{
        .n_rot = 8,
        .sections = .{ 1, 0, 1, 0 },
        .freq_base = 10_000_000.0,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 1.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = 262_144,
    };
    const x: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [16]f32 = @splat(unwritten);
    mrope(&out, &x, 16, .{ 0, 3, 7, 11 }, params);
    // Places 0 and 2 of the cycle - pairs 0 and 2, after the cycle wrapped - take position 0 and
    // are the identity. Had the cycle not wrapped at two pairs, pair 2 would sit at place 2, take
    // `positions[2]` of 7, and turn.
    for ([_]u32{ 0, 2 }, [_]u32{ 4, 6 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]);
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    // Pairs 1 and 3 take position 11, stepped once and three times: dropping the cap that section
    // 1 claims no pair would send pair 1 to position 3 instead, and this arithmetic would not
    // match it.
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 8.0);
    const once: f32 = 11.0 * scale;
    const thrice: f32 = ((11.0 * scale) * scale) * scale;
    for ([_]f32{ once, thrice }, [_]u32{ 1, 3 }, [_]u32{ 5, 7 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle);
        const sin_theta: f32 = @sin(angle);
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    for (8..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "the 192 dimensions past the rotation of a head pass through, the 64 inside it do not" {
    const x: [512]f32 = blk: {
        var row: [512]f32 = undefined;
        for (0..512) |index| row[index] = @as(f32, @floatFromInt(index)) * 0.0625 - 16.0;
        break :blk row;
    };
    var out: [512]f32 = @splat(unwritten);
    mrope(&out, &x, 256, .{ 4_096, 1, 4_096, 131_071 }, model);
    var kept: u32 = 0; // dimensions whose bits came back unchanged
    for (out, 0..) |made, index| {
        const dimension: u32 = @intCast(index % 256); // the stride is `head_elements` alone
        if (made == x[index]) {
            kept += 1;
        } else {
            // Only the first `n_rot` dimensions of a head turn: 64 of each of the two heads, the
            // rotated span of the model's rope call. Every one of them moves here, because its
            // angle is a theta of the position ids 4 096 and 1, none an exact multiple of a half
            // turn.
            try std.testing.expect(dimension < model.n_rot);
        }
    }
    // 192 dimensions per head past the rotation, of two heads, all kept: 384. The loop above
    // refuses a changed dimension outside the rotated span, so this count is the pass-through
    // claim and not a restatement of it.
    try std.testing.expectEqual(@as(u32, 384), kept);
}
```

## Appendix B: `tests/golden/rope_test.zig` (252 lines)

```zig
//! The mRoPE golden: the two cases of `tests/golden/ops/mrope.bin`, each of them one attention
//! layer's query or key operand of four tokens, cut into one-token operands and handed to
//! `src/ops/rope.zig` token by token, then compared value by value with the output section ggml
//! wrote. The framing of those cases, their byte ranges and the checksums of the generated file are
//! pinned in `mrope_test.zig`; the reader is the second op framing of `sample.zig`,
//! and `compare.zig` gives the value no op can produce. Nothing here reads the model.
//!
//! ggml wrote its bytes under `zig cc -O2 -mno-fma -ffp-contract=off` (`tests/golden/gen/run.sh`),
//! so its rotation is the plain C pair of products `rotate_pairs` names (`ggml-cpu/ops.cpp:6076-7`)
//! and its `powf`, `cosf` and `sinf` came from the C library that build linked. The port here takes
//! the same three calls from Zig: `std.math.pow` answers the same bits as `powf` at the one
//! exponent of this golden (`freq_base` raised to `-2.0 / n_rot`), `@cos` the same bits as
//! `cosf` at every one of the 96 thetas the two cases reach, and `@sin` the same bits at 93 of
//! them. At the other three - the 3rd pair of the chain that starts at position 1, the 18th of
//! the chain at 4096 and the 24th at 131071, each a token's first mRoPE dimension - `@sin` is 1
//! ulp off, and that is the whole difference between this op and its golden: 70 of the 26 624
//! output values, every one an element of one of those three pairs. The bound below is the
//! smallest that covers the worst.

const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig"); // the case reader of the second op framing, and its limits
const compare = @import("compare.zig"); // `unwritten`, the f32 no op here can produce
const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`

const rope_bytes = @embedFile("ops/mrope.bin");

// The widths of the two cases that `tests/golden/ops/README.md` records: 256 elements per head, the
// 24 query heads and 2 key heads of `qwen4exp`, and 4 tokens.
const head_elements: u32 = 256;
const query_heads: u32 = 24;
const key_heads: u32 = 2;
const token_count: u32 = 4;

/// The widest one-token operand of the two cases: 256 x 24 values. Units: f32 elements. Both cases
/// split into operands of this many values or fewer, and the two buffers below are sized by it.
const token_elements_max: u32 = head_elements * query_heads; // 6 144

// The nine parameters of the model's rope call, the values the README's mRoPE section records for
// `qwen4exp`: `n_rot` 64 of the 256 elements of a head, sections 11, 11, 10 and 0 pairs, the theta
// base 10 000 000, no scaling of theta, no YaRN extrapolation, an attention factor of 1, the two
// YaRN ramps at 32 and 1, and the trained context 262 144. They are written out here rather than
// read from GGUF metadata, which is what the `model` area will hand them to the op from.
const model = ops.MropeParameters{
    .n_rot = 64,
    .sections = .{ 11, 11, 10, 0 },
    .freq_base = 10_000_000.0,
    .freq_scale = 1.0,
    .ext_factor = 0.0,
    .attn_factor = 1.0,
    .beta_fast = 32.0,
    .beta_slow = 1.0,
    .n_ctx_orig = 262_144,
};

/// The largest difference this op is allowed against its golden cases, in f32 ulps per element.
/// It is the measured worst of the two cases, not a round number: the query case reaches 128 ulps
/// at element 20 504 - head 8, channel 24, one element of the 24th pair of the chain that starts
/// at position 131 071 - and the key case 2 ulps at element 1 330. Every one of the 70 differences
/// is one element of one of the three pairs whose `@sin` answers 1 ulp away from the generator's
/// `sinf`, carried through the two products of `rotate_pairs` (`ggml-cpu/ops.cpp:6076-6077`); the
/// header of this file names those three thetas. The test below compares the worst it measures
/// with this constant, so the bound moves only when a measured difference does.
const mrope_ulp_max: u32 = 128;

/// The three pairs of a head whose sine moves, as a bit mask over pair numbers: 3, 18 and 24. Every
/// differing element of either case is an element of one of them, and no element of any other pair
/// differs, which is what makes the 70 differences a property of three `@sin` calls rather than of
/// the rotation itself.
const moved_pairs: u32 = (@as(u32, 1) << 3) | (@as(u32, 1) << 18) | (@as(u32, 1) << 24);

const unwritten = compare.unwritten;

/// Test helper: the position ids of one token, read out of the case's second operand. That operand
/// is `GGML_MROPE_SECTIONS` (4) ids per token in the order the generator wrote them - the first
/// dimension's four tokens, then the second's, then the third's, then the fourth's - so the id of a
/// dimension of a token sits at `dimension * token_count + token` (`ops.c:138-143`).
fn token_positions(aux: []const u8, token: u32) [4]i32 {
    assert(aux.len == token_count * 4 * @as(u32, @sizeOf(i32))); // four ids of four tokens
    var ids: [4]i32 = undefined;
    for (0..4) |dimension| {
        const at = (dimension * token_count + token) * @as(u32, @sizeOf(i32));
        ids[dimension] = std.mem.readInt(i32, aux[at..][0..4], .little);
    }
    return ids;
}

fn ulp_order(bits: u32) i32 {
    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
    return @bitCast(flipped);
}

/// Test helper: how many f32 steps two values sit apart on the bit line. A NaN - an output slot the
/// op left unwritten - sits four billion steps from any finite value, so it is never inside a bound
/// of a few hundred.
fn ulp_difference(made: f32, golden: f32) u32 {
    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
        @as(i64, ulp_order(@bitCast(golden)));
    return @intCast(if (apart < 0) -apart else apart);
}

/// Test helper: whether one element's ulp difference sits inside the bound above.
fn within_ulp_bound(difference: u32) bool {
    return difference <= mrope_ulp_max;
}

/// What one comparison of an op's output against a golden output section reports.
const Report = struct {
    differing_elements: u32,
    worst_ulp: u32,
    worst_index: u32,
    moved: u32,
};

/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
/// values `output` holds, element by element, with the count of the elements that differ and
/// the bit mask of the pair numbers they belong to. A differing element outside the rotated span
/// of its head is a bug in this op, not a difference of sines: everything from element `n_rot`
/// of a head to the end of that head is a copy of the input.
fn worst_ulp_difference(made: []const f32, output: []const u8) Report {
    assert(made.len * sample.f32_bytes_per_element == output.len);
    var report: Report = .{ .differing_elements = 0, .worst_ulp = 0, .worst_index = 0, .moved = 0 };
    const half: u32 = model.n_rot / 2;
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
        const apart = ulp_difference(value, @bitCast(golden_bits));
        try_report(&report, @intCast(index), apart, half);
        if (apart > report.worst_ulp) {
            report.worst_ulp = apart;
            report.worst_index = @intCast(index);
        }
    }
    if (report.worst_ulp > mrope_ulp_max) {
        std.debug.print("mrope output[{d}] is {x:0>8}, {d} ulps from the golden\n", .{
            report.worst_index,
            @as(u32, @bitCast(made[@intCast(report.worst_index)])),
            report.worst_ulp,
        });
    }
    return report;
}

/// Test helper: what one differing element adds to a report. Every comparison of this file routes
/// through `ulp_difference` and this function, so a bound that no element reaches is caught by the
/// mask and the count, not only by the worst value.
fn try_report(report: *Report, index: u32, apart: u32, half: u32) void {
    assert(within_ulp_bound(apart));
    if (apart == 0) return;
    report.differing_elements += 1;
    const channel: u32 = index % head_elements;
    assert(channel < model.n_rot); // an element past the rotated span is a copy, never a difference
    const pair: u32 = if (channel < half) channel else channel - half;
    report.moved |= @as(u32, 1) << @as(u5, @intCast(pair));
}

/// Test helper: one case of the file, every token of it rotated on its own, and the whole operand
/// gathered into one comparison against the case's output section.
fn compare_case(case: sample.OpCase, heads: u32) !Report {
    const elements = head_elements * heads * token_count;
    try std.testing.expectEqual(elements, case.element_count); // the README's widths
    try std.testing.expectEqual(@as(u32, token_count) * 4, case.aux_count); // four ids, four tokens
    try std.testing.expectEqual(case.element_count, case.output_count); // it writes its shape
    const per_token: u32 = case.element_count / token_count;
    try std.testing.expect(per_token <= token_elements_max);
    const token_bytes: u32 = per_token * @as(u32, @sizeOf(f32));
    // The operand section splits into whole tokens at exactly this size.
    try std.testing.expect(token_bytes * token_count == case.input.len);
    var x: [token_elements_max]f32 = undefined;
    var made: [token_elements_max]f32 = @splat(unwritten);
    var whole: [token_elements_max * token_count]f32 = @splat(unwritten);
    var report: Report = .{ .differing_elements = 0, .worst_ulp = 0, .worst_index = 0, .moved = 0 };
    var token: u32 = 0;
    while (token < token_count) : (token += 1) {
        const from = token * token_bytes;
        compare.f32_values(case.input[from..][0..token_bytes], x[0..per_token]);
        const ids = token_positions(case.aux, token);
        ops.mrope(made[0..per_token], x[0..per_token], head_elements, ids, model);
        for (made[0..per_token], 0..) |value, index| {
            whole[token * per_token + index] = value;
        }
        const one = worst_ulp_difference(made[0..per_token], case.output[from..][0..token_bytes]);
        report.differing_elements += one.differing_elements;
        report.moved |= one.moved;
        if (one.worst_ulp > report.worst_ulp) {
            report.worst_ulp = one.worst_ulp;
            // The index in the case as a whole, which is where the two pinned values below point.
            report.worst_index = token * @as(u32, @intCast(per_token)) + one.worst_index;
        }
    }
    // The gathered operand is the same values the per-token comparisons saw, so an element the op
    // left unwritten shows up in the whole-case count too.
    assert(report.differing_elements == worst_ulp_difference(
        whole[0..@intCast(case.element_count)],
        case.output,
    ).differing_elements);
    return report;
}

test "both cases of mrope.bin rotate to within three sines of ulp of what ggml wrote" {
    var cases = try sample.OpCases.init(rope_bytes, sample.op_id_mrope);
    const heads = [_]u32{ query_heads, key_heads };
    const differing = [_]u32{ 64, 6 };
    const worst_ulp = [_]u32{ 128, 2 };
    const worst_index = [_]u32{ 20_504, 1_330 };
    var walked: u32 = 0;
    var worst_of_both: u32 = 0;
    while (try cases.next()) |case| : (walked += 1) {
        const report = try compare_case(case, heads[walked]);
        try std.testing.expectEqual(differing[walked], report.differing_elements);
        try std.testing.expectEqual(worst_ulp[walked], report.worst_ulp);
        try std.testing.expectEqual(worst_index[walked], report.worst_index);
        // The bound is the worst of the two cases exactly, so it is neither looser than the
        // measurement nor tighter than the worst element.
        if (report.worst_ulp > worst_of_both) worst_of_both = report.worst_ulp;
        try std.testing.expectEqual(moved_pairs, report.moved);
    }
    try std.testing.expectEqual(@as(u32, 2), walked); // two cases, the query and the key
    try std.testing.expectEqual(mrope_ulp_max, worst_of_both);
}

test "the positions of both cases are the four blocks of four ids the generator wrote" {
    var cases = try sample.OpCases.init(rope_bytes, sample.op_id_mrope);
    const ids = [_]i32{ 0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 0, 0, 0 };
    while (try cases.next()) |case| {
        try std.testing.expectEqual(@as(u32, 16), case.aux_count);
        for (0..4) |token| {
            const got = token_positions(case.aux, @intCast(token));
            for (0..4) |dimension| {
                try std.testing.expectEqual(ids[dimension * 4 + token], got[dimension]);
            }
        }
    }
}

test "the ulp distance counts f32 steps, and the bound sits between 128 and 129 of them" {
    const one: f32 = 1.0; // bits 0x3f80_0000, the ulp of this binade is 2^-23
    try std.testing.expectEqual(@as(u32, 0), ulp_difference(one, one));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, @bitCast(@as(u32, 0x3F80_0001))));
    const up_128: f32 = @bitCast(@as(u32, 0x3F80_0080));
    const up_129: f32 = @bitCast(@as(u32, 0x3F80_0081));
    try std.testing.expectEqual(@as(u32, 128), ulp_difference(one, up_128));
    try std.testing.expectEqual(@as(u32, 129), ulp_difference(one, up_129));
    try std.testing.expect(within_ulp_bound(128));
    try std.testing.expect(!within_ulp_bound(129));
    // The two orders of 1.0 sit 1 apart across zero, and an unwritten slot (a NaN) or a wrong
    // exponent is billions of steps away, so an unwritten output element is never inside the bound.
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    try std.testing.expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
    const nan: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // what an unwritten slot holds
    try std.testing.expect(!within_ulp_bound(ulp_difference(nan, one)));
}
```

## Appendix C: the `build.zig` and `src/ops.zig` hunks (49 lines)

Both are `git diff -U3` output against the task base `0be18f0`, taken from the scratch tree
at the state of Appendices A and B, so `git apply` takes it as it stands and its context lines
are the task base's own. The `build.zig` hunk adds the fifteen lines of step 4; the
`src/ops.zig` hunk adds the four of step 2: the module import, the two re-exports, and the new
file named in the area's test block. The new test module goes between the `router_tests`
module and the `conv1d_tests` one, where the hunk's context puts it. The name `rope_tests` is
free: the existing `mrope_tests` module at `build.zig:149` roots the framing test
`tests/golden/mrope_test.zig`, a different file in a different module.
```diff
diff --git a/build.zig b/build.zig
index 281faee..427e6e8 100644
--- a/build.zig
+++ b/build.zig
@@ -168,6 +168,21 @@ pub fn build(b: *std.Build) void {
     router_tests.root_module.addImport("quant", quant_module);
     test_step.dependOn(&b.addRunArtifact(router_tests).step);
 
+    // The rope golden of `tests/golden/ops/mrope.bin`, read through the second op framing of
+    // `tests/golden/sample.zig` and handed to `src/ops/rope.zig`; it is rooted here and nowhere
+    // else, and it takes the name `quant` from the ops area root because `sample.zig` imports it
+    // and the ops module already roots every file the quant module roots.
+    const rope_tests = b.addTest(.{
+        .root_module = b.createModule(.{
+            .root_source_file = b.path("tests/golden/rope_test.zig"),
+            .target = target,
+            .optimize = optimize,
+        }),
+    });
+    rope_tests.root_module.addImport("ops", ops_module);
+    rope_tests.root_module.addImport("quant", ops_module);
+    test_step.dependOn(&b.addRunArtifact(rope_tests).step);
+
     const conv1d_tests = b.addTest(.{
         .root_module = b.createModule(.{
             .root_source_file = b.path("tests/golden/conv1d_test.zig"),
diff --git a/src/ops.zig b/src/ops.zig
index 5ac1411..d55a3fd 100644
--- a/src/ops.zig
+++ b/src/ops.zig
@@ -23,14 +23,18 @@ pub const from_u32 = tensor_type_module.from_u32;
 const rms_norm_module = @import("ops/rms_norm.zig");
 const swiglu_module = @import("ops/swiglu.zig");
 const matvec_module = @import("ops/matvec.zig");
+const rope_module = @import("ops/rope.zig");
 
 pub const rms_norm = rms_norm_module.rms_norm;
 pub const swiglu = swiglu_module.swiglu;
 
 pub const matvec = matvec_module.matvec;
+pub const mrope = rope_module.mrope;
+pub const MropeParameters = rope_module.Parameters;
 
 test {
     _ = @import("ops/rms_norm.zig");
     _ = @import("ops/swiglu.zig");
     _ = @import("ops/matvec.zig");
+    _ = @import("ops/rope.zig");
 }
```
