PLAN
## T-056: RMSNorm, the first reference op

## 1. Goal

Place the `ops` area (`src/ops.zig`, `src/ops/rms_norm.zig`) and implement RMSNorm-times-weight so
that it reproduces `tests/golden/ops/rms_norm.bin` **bit for bit**, with ggml's accumulator type and
ggml's order of operations.

A scratch copy of the task base with this plan applied passes every gate in `fitness/manifest.json`,
including `no-surviving-mutants` over the changed lines, and the RMSNorm golden compares equal with
0 differing values out of 2 560 (measured, §8).

## 2. Assumptions

The task text is `task.md`, quoted below. Things this plan decides that it does not say:

1. **"both RMSNorm cases of `tests/golden/ops/`" means every case of `tests/golden/ops/rms_norm.bin`,
   which holds one case today.** Measured in the task base: `grep -n "rms_norm_cases" -A 12
   tests/golden/ops_test.zig` shows one table row, and its `comptime` block states
   `assert(rms_norm_cases.len == 1);`; `tests/golden/ops/README.md`'s case table lists one RMSNorm
   case (`blk.0.hc_attn_norm.weight`, 2 560 elements, 1 row, `ggml_rms_norm` then `ggml_mul`). The
   new test walks `Cases.next()` to the end of the file and asserts that the number of cases it
   handed out equals `rms_norm_cases.len`, so a second RMSNorm case in that file is checked by the
   same test with no edit. No golden file, `ops.c` or README changes in this task (that would be
   T-059's kind of work). `task.md` says "`tests/golden/ops_test.zig` (or the file T-050 created
   for its framing test) checks the op": that file is `tests/golden/ops_test.zig`, unchanged by
   T-050's follow-ups, so this plan extends it.
2. **The area root re-exports the op's name.** `tests/golden/ops_test.zig` is a test module rooted
   outside `src/`, and Zig cannot name `src/ops/rms_norm.zig` from it by path; `src/quant.zig`
   exists for exactly this reason and re-exports names (§5). So `src/ops.zig` does
   `pub const rms_norm = rms_norm_module.rms_norm;` and the test writes
   `const rms_norm = @import("ops").rms_norm;`. `build.zig` gets one new module and one
   `addImport` on `ops_tests`.
3. **One row per call.** The four slices are one row: `out.len == x.len == weight.len`. Multi-row
   strides are not part of the signature and are not implemented.
4. **`out` and `x` are distinct buffers.** The op reads `x` twice (sum, then scale), so aliasing
   would work by accident; the doc comment does not promise it and no test does it.
5. **Accumulator type: `f64`, the type `ggml_float` names.** Measured in the reference:
   `ggml/src/ggml-cpu/vec.h:15` is `typedef double ggml_float;`. Each *square* stays f32 — ggml
   writes `(ggml_float)(x[i00] * x[i00])`, the multiply in f32, the add in `double` — so the port
   is `sum_squares += @as(f64, value * value);`. `mean` is rounded back to f32 once, as ggml's
   `float mean` does, and `scale` is f32.
6. **No error set.** `rms_norm` returns `void`; every shape and epsilon check is an `assert`, as
   `task.md` asks ("Assert the shapes ... and that `epsilon` is positive and finite"). A caller
   that violates one gets a panic, not an error; `model` (T-062+) is responsible for passing a
   well-formed row.
7. **`epsilon`'s value is the caller's.** The golden's epsilon is the f32 the README records
   (9.99999997e-07, bits `0x358637bd`, measured), and the test file names it as a constant. `ops`
   does not read metadata and does not import `model` (layer order
   `fitness/analyzer/src/layers.zig:27`: `gguf, quant, ops, model, cli, main`).

## 3. Files

Five files, all measured against the task base with `git diff --numstat HEAD~1` in the scratch copy:
`205` lines added, `1` removed. `104` of the added lines are in `src/`: `35` are `//!`/`///`/`//`
comment lines (`24` above the op, `11` in the area root) and `36` are the three `test` blocks from
line 49 of `src/ops/rms_norm.zig` to its end, so `33` lines are the op itself. No other file
changes; nothing under `tests/golden/ops/`, `tests/golden/gen/` or `fitness/` moves.

| File | Change | Lines (+/-) | Purpose |
| --- | --- | --- | --- |
| `src/ops.zig` | new | 20 / 0 | area root: re-exports `rms_norm`, and its `test` block names every file of `src/ops/` so the area's tests run (Appendix A) |
| `src/ops/rms_norm.zig` | new | 84 / 0 | the op and its four unit tests (Appendix B) |
| `src/main.zig` | modify | 1 / 0 | `test { _ = @import("ops.zig"); }`, the pattern its block already uses for the other area roots (Appendix C) |
| `build.zig` | modify | 12 / 0 | `ops_module` rooted at `src/ops.zig`, added to the `ops_tests` test module (Appendix C) |
| `tests/golden/ops_test.zig` | modify | 88 / 1 | the doc-comment sentence that says the file now runs an op, the `@import("ops")` line, two `/// Test helper` readers, and the golden comparison test (Appendix C) |

`src/ops/rms_norm.zig`'s 84 lines are 48 lines of op and 36 lines of tests: `zig build test` steps run
`src/ops/rms_norm.zig`'s tests through `src/ops.zig` and `src/main.zig`, and the golden test through
`ops_tests`.

## 4. Design

### 4.1 `src/ops/rms_norm.zig` — the op

```zig
pub fn rms_norm(out: []f32, x: []const f32, weight: []const f32, epsilon: f32) void
```

Exactly the signature of `task.md`. Nothing else in the file is public except the three `test`
blocks; no new type, no constant, no allocation, no recursion.

Body, in this order and no other (Appendix B holds the text, with its comments):

1. `assert(out.len == x.len);`
2. `assert(weight.len == x.len);`
3. `assert(x.len > 0);`
4. `assert(epsilon > 0.0);`
5. `assert(std.math.isFinite(epsilon));`
6. `var sum_squares: f64 = 0.0;` then `for (x) |value| sum_squares += @as(f64, value * value);`
7. `const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(x.len)));`
8. `const scale: f32 = 1.0 / @sqrt(mean + epsilon);`
9. `assert(scale > 0.0);`
10. `for (x, weight, 0..) |value, weight_value, index| { out[index] = (value * scale) * weight_value; }`

Assertion map — what each one pins, and why it can fire:

| # | Assert | Fires on | Why it is not a restatement |
| --- | --- | --- | --- |
| 1 | `out.len == x.len` | a caller handing a short output | the lengths come from three independent slices, none is derived from another |
| 2 | `weight.len == x.len` | a weight vector of another width | the op reads `weight[index]` for every `index < x.len` |
| 3 | `x.len > 0` | an empty row | step 7 divides by `x.len`; with 0 elements the quotient is `sum/0 = inf` and the row is silently zeroed |
| 4 | `epsilon > 0.0` | `0.0` or a negative epsilon | step 8 takes `1/sqrt(mean + epsilon)`; with `epsilon == 0` and an all-zero row that is `1/0` |
| 5 | `std.math.isFinite(epsilon)` | `inf`, `nan` | step 8's scale goes to 0 or NaN; assert 4 alone lets `inf` through |
| 9 | `scale > 0.0` | a row whose squares overflow f32 to `inf` | ggml's own postcondition: a zero scale means an infinity came in, and every output would then be NaN |

Asserts 1-5 are *preconditions*: no test in this plan trips them, because a Zig `assert` failure is
a panic the test binary cannot catch. They are the documented contract; §7 says what the tests do
reach. Assert 9 is a postcondition and is reachable (`x = {@as(f32, 1.0e30)}` gives
`sum_squares = inf`, `mean = inf`, `scale = 0.0`) — the plan does not add a test for it, because the
row that trips it is not a row the model has and `task.md`'s unit-test list does not ask for it.

Naming and integer types: `sum_squares` is `f64`; `x.len` is converted with `@floatFromInt` at the
division, so no integer counter exists and `usize_count` stays 0 (the `for` range's index is
implicit). `weight_value` names the weight of one element; no abbreviation.

Constants: none in this file beyond the test fixture values in §7. `epsilon` is a parameter, per
`task.md`.

### 4.2 `src/ops.zig` — the area root (Appendix A)

`const rms_norm_module = @import("ops/rms_norm.zig");` + `pub const rms_norm =
rms_norm_module.rms_norm;` + `test { _ = @import("ops/rms_norm.zig"); }`. The `test` block is the
registration the `registered-files` gate looks for; the re-export is the name `ops_tests` imports
(§2, assumption 2). It re-declares no type and no table.

### 4.3 `tests/golden/ops_test.zig` — the golden comparison (Appendix C)

Two new constants, one `comptime`-level f32 each, and two helpers documented `/// Test helper:`
(which is how `fitness/analyzer/src/mutants.zig` recognizes an excluded body), plus one test:

```zig
const rms_norm_epsilon: f32 = 9.99999997e-07;
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

fn f32_values(bytes: []const u8, values: []f32) void
fn count_differences(made: []const f32, output: []const u8) u32

test "the RMSNorm op reproduces the output of its golden case bit for bit"
```

- `rms_norm_epsilon` is the f32 the README records for
  `qwen4exp.attention.layer_norm_rms_epsilon`; measured `0x358637bd`, the same f32 as `1.0e-6`.
  A case header carries no epsilon, so the test hands the op the value `ops.c` handed ggml.
- `unwritten` is a quiet NaN that no finite-input call of the op can produce, and the output buffer
  starts as `@splat(unwritten)`: an element the op failed to write is counted as a difference
  instead of agreeing with an expected zero by luck.
- `f32_values` reads four bytes at a time through `std.mem.readInt` from a `*const [4]u8` window, so
  the embedded file's alignment is not assumed; its `assert(bytes.len == values.len *
  sample.f32_bytes_per_element)` bounds the read.
- `count_differences` compares **bits**, not values: `@as(u32, @bitCast(value)) != golden_bits`. A
  `!=` on f32 would let a NaN-vs-NaN pair and a `-0.0`/`+0.0` pair pass. Its
  `assert(made.len * sample.f32_bytes_per_element == output.len)` bounds its own read, and it prints
  the first four differences with the value's index.
- The test's byte map comes from the walk's own counts, the same arithmetic the framing test at
  `tests/golden/ops_test.zig:221` uses (it pins `one.tensor_type` against the table's `kind` at
  line 234): `weight_start = position + sample.case_header_bytes`,
  `vector_start = weight_start + one.tensor_bytes`, `output_start = vector_start + one.vector_bytes`,
  and `position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes + one.output_bytes`
  at the end of each case. For this case all three sections are f32 and cost `2560 * 4 = 10_240`
  bytes each, with `sample.case_header_bytes = 16`, so the case ends at `16 + 3 * 10_240 = 30_736`,
  the file's length, which the test asserts (`file.file_bytes` is the table's `30_736`).
- Operand `a` is the **weight** and operand `b` the vector being normalized, the order `ops.c`
  writes them in; the three buffers are `[sample.case_vector_elements_max]f32`, the limit the
  reader itself enforces with `TooManyElements`.

## 5. Template

- **Area root:** `src/quant.zig` — copy its shape exactly: a doc comment saying it is the module
  root for test modules outside `src/` *and* the area root, `pub const` re-exports of names, and a
  closing `test { _ = @import("..."); }` block. `src/model.zig` is the second example (it re-exports
  nothing; `ops` re-exports one name because a test needs it). `src/ops.zig` is Appendix A.
- **A golden comparison over f32 values:** `tests/golden/dequantize_test.zig`'s `compare_sample` and
  `check_file` — a `/// Test helper` that counts mismatches and prints the first few, a caller that
  walks a golden file and calls `expectEqual(0, mismatches)`. `count_differences` is that shape, with
  f32 values instead of decoded ones.
- **A ggml port:** `src/quant/iq2_s.zig`'s header comment cites `ggml-quants.c` by function name;
  `rms_norm.zig` cites `ggml_compute_forward_rms_norm_f32` and the `ggml_mul`/`ggml_vec_mul_f32`
  pair the same way (the porting note is in Appendix B).
- **The walk itself:** `tests/golden/ops_test.zig:221` `every case is framed as its op and shaped as
  its header says` — the `position`/`consumed` byte map the new test copies.

No sketch is needed: Appendices A, B and C are the measured files.

## 6. Steps

Each Check is a command run in the scratch copy with the change applied; its output below is that
run's output, not an estimate. Where a check reads a count, the command is `git diff --numstat
HEAD~1` in the scratch repository, whose base is the task base `630fdc4`.

1. Create `src/ops/rms_norm.zig` as Appendix B, whole. Do not retype it: paste the appendix.
   Check: `grep -c "^test \|^pub fn \|^const \|^//! \|^/// " src/ops/rms_norm.zig` → `31`;
   `wc -l < src/ops/rms_norm.zig` → `84`.
2. Create `src/ops.zig` as Appendix A.
   Check: `wc -l < src/ops.zig` → `20`;
   `grep -n "pub const rms_norm" src/ops.zig` → `16:pub const rms_norm = rms_norm_module.rms_norm;`.
3. Add `_ = @import("ops.zig");` to `src/main.zig`'s `test` block, in the alphabetical place between
   `model.zig` and `quant.zig`.
   Check: `tail -n 7 src/main.zig`.
4. Wire `build.zig` as Appendix C: the `ops_module` block goes immediately before the existing
   `// The CPU op goldens of tests/golden/ops/ ...` comment, and the one new `addImport` goes with
   the existing one on `ops_tests`.
   Check: `grep -n "ops_module" build.zig` → lines 82 and 97.
5. `zig build` and `zig build test`. Both must pass before touching the golden test; the op's own
   unit tests already run through `src/main.zig`.
   Check: `printf '%s\n' $?` after each → `0`, `0`.
6. Edit `tests/golden/ops_test.zig` as Appendix C: the doc-comment sentence, the import line, and
   the appended block at the end of the file.
   Check: `wc -l < tests/golden/ops_test.zig` → `686`; the file had 599 lines.
7. Run the op against the golden.
   Check: `zig build test 2>&1 | grep -c "output\["` → `0`. The helper prints one `output[i]` line
   per differing value, so 0 such lines means the 2 560 values matched bit for bit. The line
   `failed command: ... --listen=-` in that output is not a failure: the binary writes to stderr and
   still exits 0, so read `printf '%s\n' $?` too.
8. `zig fmt src build.zig` and then the whole gate set.
   Check: `awk '{ if (length($0)>m) m=length($0) } END { print m }' $(find src tests -name '*.zig')`
   → `100`, which is the gate's bound, and no new file may be the widest line: in the scratch copy
   the 100-column line is the pre-existing `src/cli/dequantize.zig:26`.
9. `fitness/run.sh "$PWD" "$TMPDIR/final"` with `FITNESS_MUTATION_BASE` set to the task base by the
   round; do not start a whole-tree mutation pass by hand.
   Check: the table's `no-surviving-mutants` row reads `pass`, and `line-length` reads `pass`.

## 7. Tests

Four `test` declarations are added: three in `src/ops/rms_norm.zig`, one in
`tests/golden/ops_test.zig`. `tests` moves from 252 to 257 (the fifth is `src/ops.zig`'s
registration block, which is a declaration and asserts nothing — it is the registration the
`registered-files` gate requires, not a test of behaviour).

Every expected number below was printed by running the code of Appendix B against
`tests/golden/ops/rms_norm.bin` and against the fixtures, in the scratch copy.

1. `test "a row of zeros normalizes to zeros and never to NaN"` — `x` = four zeros, `weight` =
   `1.0, 2.0, 3.0, 4.0`, `epsilon = 1.0e-6`, `out` prefilled with `unwritten`. Asserts all four
   output bit patterns equal `0x0000_0000`. The mean is 0, so the scale is `1/sqrt(0 + 1e-6)` =
   `999.99994` (bits `0x4479_ffff`) and each output is `(0 * scale) * w`, a **positive** zero: the assertion is on bits, so a `-0.0`
   (`0x8000_0000`) fails too. This is the only test in the suite that pins `epsilon` reaching the
   scale: measured, the golden case cannot tell `mean + epsilon` from `mean` (0 of 2 560 values
   differ) nor `epsilon` from `epsilon` one f32 ulp up (0 of 2 560 differ), because
   `epsilon / mean = 3e-12` there. Dropping `epsilon` from `mean + epsilon` makes the scale `inf`
   and every output of this row NaN, which fails all four assertions.
2. `test "one element: its own magnitude is the divisor"` — `x = {2.0}`, `weight = {3.0}`,
   `epsilon = 1.0e-6`. Asserts `out[0]`'s bits equal `0x403f_fffe`. Measured: the scale is
   `1/sqrt(4 + 1e-6) = 0.49999994` in f32 (bits `0x3eff_fffe`) and `(2 * scale) * 3 = 2.9999995`,
   two f32 steps under `3.0`. It also pins the weight multiply: with `weight = 1.0` the answer would
   be `0x3f7f_ffff`, and the `*` in step 10 dropping its right operand gives the same, so the
   `3.0` here is what makes that mutant die.
3. `test "a sum of squares past what f32 holds exactly keeps its mean"` — 2 560 elements of exactly
   `1000.0`, `weight` all `1.0`, `epsilon = 1.0e-6`, `out` prefilled with `unwritten`. Asserts every
   one of the 2 560 outputs equals `0x3f80_0000` exactly. The true sum of squares is
   `2560 * 1_000_000 = 2_560_000_000`, the mean is exactly `1_000_000`, the scale is `0.001`
   (`0x3a83_126f`), and `1000 * scale * 1` rounds to `1.0`. Measured with the accumulator widened to
   `f32` — the porting mistake this test exists for — the running sum ends at `2_559_905_000`
   (`0x4f18_950d`), the mean at `999962.9`, the scale at `0.0010000186`, and **all 2 560** elements
   at `1.0000186` (`0x3f80_009c`). The same test also
   pins that every element was written: 2 560 assertions over a buffer that starts as a NaN.
4. `test "the RMSNorm op reproduces the output of its golden case bit for bit"` — the case of
   `tests/golden/ops/rms_norm.bin`: 2 560 elements, `blk.0.hc_attn_norm.weight` as operand `a` and
   the synthetic vector around `1e3` as operand `b`. Asserts `count_differences(...) == 0` (measured:
   0 of 2 560), that the walk handed out `rms_norm_cases.len` cases (1 today), and that the byte map
   lands on `file.file_bytes` = 30 736. It pins the order of the two multiplies: measured, writing
   `(x[i] * weight[i]) * scale` instead moves **919** of the 2 560 values, and the f32 accumulator
   moves all 2 560. The output the op writes also carries checksum `0x69d3_cda7_f73a_effc`, the
   table's `output_checksum` for the case. What this test cannot pin is `epsilon`: re-running the
   case with `9.99999997e-06` (bits `0x3727c5ac`), `2.5e-6` (`0x3627c5ac`), `1.0e-4` (`0x38d1b717`)
   or the golden epsilon one f32 ulp up (`0x358637be`) leaves **0 of 2 560** values differing,
   because `epsilon / mean` is `3e-12` for that row; test 1 is what pins it.
   Negative space: `sample.Cases.init(file.bytes, file.kind)` is given the table's `.f32` as its
   expected type, and `tests/golden/sample.zig:191` answers `error.TypeMismatch` for a case whose
   declared id is anything else, so a file whose RMSNorm case declared another format fails at
   `init`, before one byte is read as f32. That is also the point of the doc comment's "so
   `Cases.init` refuses the file unless every case is f32". The sections are read through the walk's
   own `tensor_bytes`/`vector_bytes`/`output_bytes`, never through hardcoded offsets.
5. The five preconditions and postcondition of §4.1 are not tested: an `assert` failure is a panic,
   and `zig build test` has no way to observe one. The negative space the tests do cover is
   `epsilon` reaching the scale (test 1), `weight` reaching every element (tests 2, 3, 4), the
   accumulator width (test 3, and the golden), and the multiply order (the golden). A row that trips
   `x.len > 0` or `epsilon > 0` panics by contract; `model` never constructs one, and no test does
   either.

Mutation, measured on the scratch copy with the task base as the base
(`fitness/mutate.sh "$scratch" "$TMPDIR/m" HEAD~1`, 7 s): 11 mutants generated, 2 invalid because
they do not compile, **9 planted and 9 killed**, `mutants_survived = 0`, `mutants_equivalent = 0`,
`mutation_score = 1`. All 11 sit on the four arithmetic lines of the op (Appendix B lines 30, 31, 32
and 36); no assert line is mutated. Which §7 input kills which weakening:

| Mutant (the text the analyzer prints) | Killed by |
| --- | --- |
| `sum_squares += @as(f64, value / value)` | the golden case (a different mean scales all 2 560 values) |
| `sum_squares += @as(f64, value)` | the golden case, and test 3 (the row of 1 000.0 would give a mean of 1 000, not 1 000 000) |
| `sum_squares * @as(f64, @floatFromInt(x.len))` | the golden case, and test 3 |
| `1.0 * @sqrt(mean + epsilon)` | the golden case |
| `1.0 / @sqrt(mean - epsilon)` | **test 1 only**: with the zero row `mean - epsilon` is negative, `@sqrt` gives NaN, `assert(scale > 0.0)` fails and the test binary panics |
| `1.0 / @sqrt(mean)` (epsilon dropped) | **test 1 only**: the zero row's scale becomes `inf` (`0x7f80_0000`) and every output becomes NaN (`0xffc0_0000`); measured, this mutant changes 0 of the golden's 2 560 values |
| `(value / scale) * weight_value` | the golden case, test 2, test 3 |
| `(value) * weight_value` (scale dropped) | the golden case, test 2, test 3 |
| `(value * scale) / weight_value` | the golden case, test 2 (the `3.0` weight), test 3 |
| `out[index] = ...` deleted | the `unwritten` NaN prefill of tests 1 and 3, and the golden case |

## 8. Fitness risks

- `referenced-files` / `registered-files`: a new `src/ops/rms_norm.zig` that only `src/ops.zig`
  names would be unreferenced if `src/ops.zig` were not named by `src/main.zig`'s test block. Steps
  2-4 close both, and the scratch run reports `unreferenced_files = 0`, `unregistered_files = 0`.
- `layering`: `ops` is already in `fitness/analyzer/src/layers.zig`'s `layers` list between `quant`
  and `model`; `src/ops/rms_norm.zig` imports only `std`, and the test module's `@import("ops")` is
  build wiring that the layering check ignores. Scratch run: `layer_violations = 0`,
  `unlisted_areas = 0`.
- `no-vacuous-asserts` (gate, `no_increase` off 0 since T-023): the six asserts of §4.1 are all
  comparisons of values the code reads, and the two helper asserts bound a read. Scratch run:
  `vacuous_asserts = 0`.
- `line-length` (`<= 100`): three of the appended lines came out at 101 and 102 columns on the first
  try and were re-wrapped before this plan was written. Scratch run: `line_length_max = 100`, and the
  100-column line is the pre-existing `src/cli/dequantize.zig:26`, so nothing new sits at the bound.
- `assertion-density` (`>= 2`): the new `rms_norm` has 6 asserts over its 15 counted body lines; the
  tree moves from 2.125874125874126 to 2.136986301369863 (`asserts` 306 → 314, `density_functions`
  143 → 146). No restatement was written to reach it.
- `tests-never-shrink`: 252 → 257.
- `mutation` (gate `no-surviving-mutants`, on the changed lines only): the new product lines are the
  whole of `rms_norm`'s body, and the helpers in `ops_test.zig` are documented `/// Test helper:`,
  which `fitness/analyzer/src/mutants.zig` excludes. Measured: `mutation_ok = 1`,
  `mutants_survived = 0`, `mutants_equivalent = 0`.
- `fuzz`, `fuzz-coverage`: untouched — `fuzz_tests` stays 5. `fuzz_edges` is Zig's own edge count and
  moved by itself across runs of the same tree in this session, so it is not predicted below.
- `function-length`: `rms_norm` is 15 body lines; the tree's `fn_lines_max` stays 48.
- `explicit-int-sizes`: no `usize` token is written anywhere in the change (`usize_count` stays 0).
- `real-model-inspect`, `allocation-*`: nothing in the change allocates or opens a file.

Measured on the scratch copy after the change (`fitness/run.sh` over the whole tree, gates all
green):

```fitness-prediction
{
  "build_ok": 1,
  "test_ok": 1,
  "fmt_ok": 1,
  "fn_lines_max": 48,
  "line_length_max": 100,
  "assert_density": 2.136986301369863,
  "asserts": 314,
  "vacuous_asserts": 0,
  "tests": 257,
  "usize_count": 0,
  "loc": 13483,
  "files": 35,
  "functions": 178,
  "layer_violations": 0,
  "unreferenced_files": 0,
  "unregistered_files": 0,
  "history_refs": 0,
  "todo_count": 0,
  "allocation_sites": 3,
  "alloc_untested_files": 0,
  "fuzz_tests": 5,
  "fuzz_ok": 1,
  "mutation_ok": 1,
  "mutants_survived": 0,
  "mutants_equivalent": 0
}
```

## 9. Out of scope

- **No new golden data.** `tests/golden/ops/rms_norm.bin`, the other files under
  `tests/golden/ops/`, `tests/golden/README.md` there, and `tests/golden/gen/ops.c` / `run.sh` do not
  change; T-059 adds new op goldens. If a second RMSNorm case is wanted, it is that task's.
- **No tolerance.** `task.md`'s acceptance says a mismatch is a porting difference to find. The port
  in Appendix B matches 0 of 2 560 differing values as measured; do not add an ULP or epsilon bound,
  and do not ask `NEEDS_GUIDANCE` for one.
- **No other op.** SwiGLU is T-057 and quantized matvec is T-058: do not add `src/ops/swiglu.zig` or
  `src/ops/matvec.zig`, do not re-export their names, and do not compare the `matvec.bin` or
  `swiglu.bin` cases against any op. The existing framing tests for those two files stay as they are.
- **No error set, no `!void`, no allocation, no scratch buffer, no batching, no multi-row stride, no
  in-place aliasing support.** The signature is the one in `task.md`.
- **No `model` import** from anywhere under `src/ops/`, and no reading of the model's epsilon inside
  the op; `model` does not exist in this area yet.
- **No change to `fitness/`, `docs/`, `BACKLOG.md`, `AGENTS.md`, or the factory run directory** other
  than the implementer's own `round-N/implementer.md`.
- **No whole-tree mutation run.** The round runs the pass over the changed lines with the task base;
  do not run `fitness/mutate.sh .` by hand.

## Appendix A — `src/ops.zig` (new file, whole)

Paste these 1088 bytes as the whole file; `wc -l < src/ops.zig` of the result is `20`.

```zig
//! The module root at `src/` for a test module that lives outside this directory. Zig resolves a
//! module's relative `@import` inside the directory of that module's root file, so a test rooted
//! in `tests/golden/` cannot name `src/ops/rms_norm.zig` as a path; it imports this root instead.
//! Only names are re-exported here: `main.zig` names this root in its test block, and the product
//! reaches an op by path from the file that calls it; nothing re-declares a type or a table.
//! It is
//! also the area root of `src/ops/`: the block at the end names every file of the area, so a
//! file no other file imports still reaches the build and its tests run. The area sits above
//! `quant`
//! and below `model`, the order `fitness/analyzer/src/layers.zig` lists: an op knows the slices
//! its caller hands it and nothing of the model that calls it, so a value the model reads out of
//! the GGUF metadata arrives as an argument.

const rms_norm_module = @import("ops/rms_norm.zig");

pub const rms_norm = rms_norm_module.rms_norm;

test {
    _ = @import("ops/rms_norm.zig");
}
```


## Appendix B — `src/ops/rms_norm.zig` (new file, whole)

Paste these 5193 bytes as the whole file; `wc -l < src/ops/rms_norm.zig` of the result is `84`. Every
number in its comments and tests is what the scratch copy printed, and §7 names the input that pins
each one.

```zig
//! RMSNorm: one input vector rescaled to unit root-mean-square and then multiplied element by
//! element by a weight vector, the first reference op of the forward pass. The arithmetic is
//! ggml's value for value, so the op agrees with `tests/golden/ops/rms_norm.bin` bit for bit
//! rather than within a tolerance: the sum of squares runs through the same wider accumulator
//! ggml uses, the scale is formed the same way, and each output element multiplies in the same
//! order. The epsilon arrives as an argument: this area sits below `model`, so the metadata field
//! that holds the model's epsilon is its caller's to read.

const std = @import("std");
const assert = std.debug.assert;

/// `x` normalized to unit root-mean-square and scaled element by element by `weight`, written to
/// `out`: one row of the op a transformer block applies to its activations. Ported from
/// `ggml_compute_forward_rms_norm_f32` of `ggml-cpu/ops.cpp:3924`, the ggml these goldens were
/// built from (`tests/golden/gen/run.sh:12` names the checkout): the sum of squares accumulates
/// in `ggml_float`, which `ggml-cpu/vec.h:15` defines as `double`, each square being f32 alone
/// before it is added (`sum += (ggml_float)(x[i00] * x[i00]);` at ops.cpp:3959); the mean is that
/// sum divided by the element count, rounded to f32 once (ops.cpp:3963); the scale is
/// `1.0f/sqrtf(mean + eps)` (ops.cpp:3964), and ggml asserts `scale > 0.0f` there too. The weight
/// multiply follows: ggml's fused form of the two steps writes
/// `y[i00] = x[i00] * scale * w[i00];` at ops.cpp:3977, and its unfused form scales the row and
/// then reaches `ggml_vec_mul_f32` of
/// `vec.h:127`, `z[i] = x[i]*y[i]`. Either way element `i` of the result is
/// `(x[i] * scale) * weight[i]`, the input times the scale first and that product times the
/// weight; swapping the two multiplies moves 919 of the 2 560 values of the golden case.
pub fn rms_norm(out: []f32, x: []const f32, weight: []const f32, epsilon: f32) void {
    assert(out.len == x.len); // one output value per input element, no more and no fewer
    assert(weight.len == x.len); // and every input element has a weight of its own
    assert(x.len > 0); // an empty row has no mean: its 0.0 sum over a count of 0.0 is NaN
    assert(epsilon > 0.0); // with a zero epsilon the scale of an all-zero row is 1/0 = inf
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales a whole row down to zero

    var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
    for (x) |value| sum_squares += @as(f64, value * value);
    const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(x.len)));
    const scale: f32 = 1.0 / @sqrt(mean + epsilon);
    assert(scale > 0.0); // ggml's own postcondition: a zero scale means an infinity came in

    for (x, weight, 0..) |value, weight_value, index| {
        out[index] = (value * scale) * weight_value;
    }
}

/// What no call of `rms_norm` writes for the fixtures below: every one of their inputs is finite
/// and the op only multiplies, adds and divides, so a float whose bits are all ones, a quiet NaN,
/// marks an output slot the op left unwritten.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

test "a row of zeros normalizes to zeros and never to NaN" {
    const zeros = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const weights = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var out: [4]f32 = @splat(unwritten);
    rms_norm(&out, &zeros, &weights, 1.0e-6);
    // The row's mean is 0, so the scale is 1/sqrt(0 + 1e-6) = 999.99994 and every output is
    // (0 * scale) * w, a positive zero. Take the epsilon out of that scale and the scale is
    // 1/sqrt(0) = inf, (0 * inf) is NaN, and all four assertions below fail.
    for (out) |value| {
        try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(value)));
    }
}

test "one element: its own magnitude is the divisor" {
    var out: [1]f32 = @splat(unwritten);
    rms_norm(&out, &[_]f32{2.0}, &[_]f32{3.0}, 1.0e-6);
    // The sum of squares is 4, the mean is 4, the scale is 1/sqrt(4 + 1e-6) = 0.49999994 in f32,
    // and the output is (2 * scale) * 3 = 2.9999995, two f32 steps below 3.0 because the epsilon
    // keeps the row from being divided by its own magnitude exactly.
    try std.testing.expectEqual(@as(u32, 0x403f_fffe), @as(u32, @bitCast(out[0])));
}

test "a sum of squares past what f32 holds exactly keeps its mean" {
    const elements = 2_560; // the golden row's width, `hidden_size` of gen/ops.c:59
    const x: [elements]f32 = @splat(1000.0);
    const weight: [elements]f32 = @splat(1.0);
    var out: [elements]f32 = @splat(unwritten);
    rms_norm(&out, &x, &weight, 1.0e-6);
    // The row's true sum of squares is 2560 * 1 000 000 = 2 560 000 000, so its mean is exactly
    // 1 000 000, its scale 1/1000, and every element comes out exactly 1.0. An f32 accumulator
    // cannot hold every partial sum of this row: it ends at 2 559 905 000, a mean of 999 962.9,
    // and all 2560 elements at 1.0000186, bits 0x3f80_009c.
    for (out) |value| {
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(value)));
    }
}
```

## Appendix C — the wiring and the golden test (three diffs, whole)

These are the `git diff HEAD~2` outputs of the scratch copy whose base tree is the task base
`630fdc4` (verified: `git rev-parse HEAD^{tree}` of the task base and of that scratch base are both
`3fa9e3bf2c98c358e13bcb088098882f52c85657`). Paste each hunk as it stands; the line numbers in the
`@@` lines are the base file's, and `src/main.zig` has 27 lines and `build.zig` 88 in the base.
Measured counts: `build.zig` 12 added / 0 removed (diff file 30 lines), `src/main.zig` 1 / 0 (11
lines), `tests/golden/ops_test.zig` 88 / 1 (diff file 110 lines). `wc -l < tests/golden/ops_test.zig`
after the change is `686`, and the block appended after its last base line runs from line 604 to the
end of the file: 83 lines.

### C.1 `build.zig` (30 diff lines)

```diff
diff --git a/build.zig b/build.zig
index 702d16e..4e9a4c5 100644
--- a/build.zig
+++ b/build.zig
@@ -74,6 +74,17 @@ pub fn build(b: *std.Build) void {
     dequantize_tests.root_module.addImport("quant", quant_module);
     test_step.dependOn(&b.addRunArtifact(dequantize_tests).step);
 
+    // The ops of `src/ops/`, handed to the module that reads the CPU op goldens: the RMSNorm case
+    // of `tests/golden/ops/rms_norm.bin` holds its two input vectors as f32 operands, and the test
+    // runs `src/ops/rms_norm.zig` on them. It comes in as `src/ops.zig`, the area root that
+    // re-exports the op's name, for the same reason `quant_module` does: a second module rooted at
+    // `src/ops/rms_norm.zig` would put one file in two modules.
+    const ops_module = b.createModule(.{
+        .root_source_file = b.path("src/ops.zig"),
+        .target = target,
+        .optimize = optimize,
+    });
+
     // The CPU op goldens of `tests/golden/ops/`, one file per reference op of milestone M2, read
     // by the case framing of `tests/golden/sample.zig` and priced by the same size table.
     const ops_tests = b.addTest(.{
@@ -83,6 +94,7 @@ pub fn build(b: *std.Build) void {
             .optimize = optimize,
         }),
     });
+    ops_tests.root_module.addImport("ops", ops_module);
     ops_tests.root_module.addImport("quant", quant_module);
     test_step.dependOn(&b.addRunArtifact(ops_tests).step);
 }
```

### C.2 `src/main.zig` (11 diff lines)

```diff
diff --git a/src/main.zig b/src/main.zig
index 310bfa2..5337d61 100644
--- a/src/main.zig
+++ b/src/main.zig
@@ -23,5 +23,6 @@ test {
     _ = @import("cli.zig");
     _ = @import("gguf.zig");
     _ = @import("model.zig");
+    _ = @import("ops.zig");
     _ = @import("quant.zig");
 }
```

### C.3 `tests/golden/ops_test.zig` (110 diff lines)

The first hunk is the doc-comment sentence §4.3 describes (1 line removed, 5 added) and the new
`@import("ops")` line; the second hunk is the 83-line block appended after the last line of the
base file. `sample.Cases`, `sample.case_header_bytes`, `sample.f32_bytes_per_element` and
`sample.case_vector_elements_max` all already exist in `tests/golden/sample.zig`; the new test
reads the case through them and hardcodes no offset.

```diff
diff --git a/tests/golden/ops_test.zig b/tests/golden/ops_test.zig
index 0ca00e1..5cf7374 100644
--- a/tests/golden/ops_test.zig
+++ b/tests/golden/ops_test.zig
@@ -5,13 +5,17 @@
 //! rather than re-deriving the arithmetic: one FNV-1a per file and one per output section say
 //! which bytes ggml made, and a matvec case holds ggml's row beside the exact row so the two can
 //! be told apart. The bytes come from `@embedFile`, so nothing here opens a file or reads the
-//! model.
+//! model. `rms_norm.bin` is the one op file whose op has a file in `src/ops/` so far, so the test
+//! at the end of this file hands that case's two f32 operands to `src/ops/rms_norm.zig` and counts
+//! every value it writes that differs from the golden's, bit for bit; `matvec.bin` and `swiglu.bin`
+//! are the goldens of the two ops that `src/ops/` does not have yet.
 
 const std = @import("std");
 const assert = std.debug.assert;
 const quant = @import("quant"); // `build.zig` points this at `src/quant.zig`
 const TensorType = quant.TensorType;
 const sample = @import("sample.zig"); // the case reader and the walk over a file
+const rms_norm = @import("ops").rms_norm; // `build.zig` points this at `src/ops.zig`
 
 const rms_norm_bin = @embedFile("ops/rms_norm.bin");
 const matvec_bin = @embedFile("ops/matvec.bin");
@@ -597,3 +601,86 @@ test "the README names the tensors, the metadata and the ggml build the run reco
     try std.testing.expectEqual(@as(u32, 0), count(ops_readme, "unknown"));
     try std.testing.expectEqual(@as(u32, 0), count(ops_readme, "not found"));
 }
+
+// The epsilon the RMSNorm golden was computed with: `README.md` records it as the f32 the model's
+// metadata holds under `qwen4exp.attention.layer_norm_rms_epsilon`, written 9.99999997e-07, which
+// is the f32 0x3586_37bd. An op case's header carries no epsilon of its own, so the op is handed
+// the value `ops.c` handed ggml, and the golden's output is what that value produced.
+const rms_norm_epsilon: f32 = 9.99999997e-07;
+
+// What no op writes for these cases: a float whose bits are all ones is a quiet NaN, every operand
+// of every case here is finite, and so an output slot that an op left unwritten keeps it and the
+// comparison below counts it as a difference.
+const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
+
+/// Test helper: the `values.len` little-endian f32 values of `bytes`, read into `values` in place.
+/// Four bytes per value, taken through `readInt` from a fixed-size window, so the alignment of the
+/// embedded file's bytes is nothing the read has to assume.
+fn f32_values(bytes: []const u8, values: []f32) void {
+    assert(bytes.len == values.len * sample.f32_bytes_per_element);
+    for (values, 0..) |*value, index| {
+        const at = index * sample.f32_bytes_per_element;
+        value.* = @bitCast(std.mem.readInt(u32, bytes[at..][0..4], .little));
+    }
+}
+
+/// Test helper: how many of `made` differ in their bits from the f32 values held by `output`. The
+/// first four differences are printed with the index of the value, which is how a porting
+/// difference gets found rather than only counted.
+fn count_differences(made: []const f32, output: []const u8) u32 {
+    assert(made.len * sample.f32_bytes_per_element == output.len);
+    var different: u32 = 0;
+    for (made, 0..) |value, index| {
+        const at = index * sample.f32_bytes_per_element;
+        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
+        if (@as(u32, @bitCast(value)) != golden_bits) {
+            if (different < 4) {
+                std.debug.print("output[{d}] is {x:0>8}, the golden holds {x:0>8}\n", .{
+                    index, @as(u32, @bitCast(value)), golden_bits,
+                });
+            }
+            different += 1;
+        }
+    }
+    return different;
+}
+
+test "the RMSNorm op reproduces the output of its golden case bit for bit" {
+    // `rms_norm.bin`, the first of the three: its one case names f32, so `Cases.init` refuses the
+    // file unless every case is f32, and its element count is inside the limit that makes the three
+    // buffers below long enough for whatever the header declares.
+    const file = files[0];
+    var weight: [sample.case_vector_elements_max]f32 = undefined;
+    var vector: [sample.case_vector_elements_max]f32 = undefined;
+    var made: [sample.case_vector_elements_max]f32 = @splat(unwritten);
+    var position: u64 = 0;
+    var walked: u32 = 0;
+    var walk = try sample.Cases.init(file.bytes, file.kind);
+    while (try walk.next()) |one| {
+        // The weight vector is operand `a` and the vector being normalized operand `b`, the order
+        // `ops.c` writes them in. All three sections are f32, so each costs 4 bytes per element.
+        const weight_start: u64 = position + sample.case_header_bytes;
+        const vector_start: u64 = weight_start + one.tensor_bytes;
+        const output_start: u64 = vector_start + one.vector_bytes;
+        f32_values(file.bytes[weight_start..][0..one.tensor_bytes], weight[0..one.vector_elements]);
+        f32_values(file.bytes[vector_start..][0..one.vector_bytes], vector[0..one.vector_elements]);
+        rms_norm(
+            made[0..one.vector_elements],
+            vector[0..one.vector_elements],
+            weight[0..one.vector_elements],
+            rms_norm_epsilon,
+        );
+        try std.testing.expectEqual(@as(u32, 0), count_differences(
+            made[0..one.vector_elements],
+            file.bytes[output_start..][0..one.output_bytes],
+        ));
+        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
+            one.output_bytes;
+        position += consumed;
+        walked += 1;
+    }
+    // Every RMSNorm case of the file ran: the walk stopped exactly where the table says the file
+    // ends, and it handed out one case per table row.
+    try std.testing.expectEqual(@as(u32, rms_norm_cases.len), walked);
+    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
+}
```
