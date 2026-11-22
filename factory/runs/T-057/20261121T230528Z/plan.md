PLAN
## T-057: SwiGLU reference op

Task text: `factory/runs/T-057/20261121T230528Z/task.md`, base commit `0575aa5` ("factory: start
T-057"). Every number below was measured in this session on a copy of that base at
`$TMPDIR/scratch`, with the plan's own code applied to it; the measurements are labelled where they
come from.

## 1. Goal

Add `src/ops/swiglu.zig` with `pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void`,
computing `silu(gate) * up` element by element, ported from and citing ggml's
`ggml_vec_swiglu_f32` / `ggml_silu_f32`, and compare its output against the SwiGLU golden case of
`tests/golden/ops/swiglu.bin` within a pinned per-element ULP bound of at most 4, because Zig's
`@exp` need not round like the `expf` that made the golden bytes.

## 2. Assumptions

1. **"both SwiGLU golden cases" means "every SwiGLU golden case the tree has", and the tree has
   one.** Measured: `tests/golden/ops/swiglu.bin` is 7 696 bytes and holds one case
   (`type_id = 0` F32, `vector_elements = 640`, `row_count = 1`, `output_values = 640`); the
   generator asserts `case_count == 7` — "one RMSNorm case, five matvec cases, one SwiGLU case"
   (`tests/golden/gen/ops.c:416`), and `tests/golden/ops_test.zig` pins `swiglu_cases.len == 1` in
   its `comptime` block. The new test therefore walks **all** cases of the file with
   `sample.Cases`, so it covers one today and every case a regeneration adds, and the pinned bound
   applies per element of each. This is not a reason to stop: the plan is the same for one case or
   two.
2. **`@exp` stays; ggml's `ggml_v_expf` polynomial is not ported.** Measured on the case: with
   `silu(x) = x / (1.0 + @exp(-x))` in Zig `Debug` (what `zig build test` compiles), 12 of the 640
   output values differ from ggml's and the worst sits **3 ULPs** away (element 585), so the bound
   of 4 holds with a ULP to spare and the task's fallback ("port ggml's `exp` approximation") does
   not apply. ULP histogram of the 640 elements, from the probe:
   ````
   ULP 0: 628   ULP 1: 8   ULP 2: 3   ULP 3: 1
   ````
   (628 + 8 + 3 + 1 = 640, the case's full output length: every element is in the histogram, so none
   is more than 3 ULPs away.)
3. **Operand order.** In the case, operand `a` is the gate vector and operand `b` the up vector —
   `tests/golden/ops/README.md:29-30` ("for SwiGLU the gate vector" is operand a, "the up vector of
   SwiGLU" is operand b), matching `graph_swiglu` → `ggml_swiglu_split(ctx, a, b)`
   (`tests/golden/gen/ops.c:352`). `swiglu(out, gate, up)` is called in that order.
4. **Both sections are f32** and cost 4 bytes per element, so `one.tensor_bytes == one.vector_bytes
   == one.vector_elements * 4` and the gate and up slices handed to the op have equal length.
5. **`row_count` is 1 and the case is one row.** The op is per-element and takes no row count, so
   nothing in it depends on `row_count`; the walk hands over the case's element count.
6. **No caller yet.** Nothing in `src/model/` or `src/cli/` calls `swiglu`; the area root's
   registration line and the golden test are its anchors, so every line of the new file is
   compiled (see §6 step 4).
7. **`build.zig` does not change.** The `ops` test module already points at `src/ops.zig`, and that
   root re-exports `swiglu`, exactly as it re-exports `rms_norm` (no module-graph conflict: the new
   file is reached only through the root, never by a second `addImport`).

## 3. Files

| Path | Change | Purpose |
|---|---|---|
| `src/ops/swiglu.zig` | new, 87 lines | the op, its porting citations, and 5 unit tests. Whole file in Appendix A. |
| `src/ops.zig` | modify, 20 → 23 lines | re-export `swiglu`, register the file in the area root's test block. Whole file in Appendix B. |
| `tests/golden/ops_test.zig` | modify, 686 → 833 lines | fix the file's doc comment (it currently says SwiGLU has no op yet), import `swiglu`, add the bound constant, the ULP helpers and 2 tests. New text in Appendix C. |

Nothing else changes: no `build.zig`, no `build.zig.zon`, no golden `.bin`, no generator, no
`src/model/`, no `src/quant/`. `git diff --numstat` against the base for the two modified files is
`3 0 src/ops.zig` and `151 4 tests/golden/ops_test.zig`, and `src/ops/swiglu.zig` is a new
untracked file of 87 lines (measured on `$TMPDIR/scratch`).

## 4. Design

### 4.1 `src/ops/swiglu.zig`

```zig
pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void
```

* Guards (both are preconditions, both are `assert`, and both compare **dynamic slices**, so the
  vacuous-assert checker's "length fixed by the type" shape does not apply):
  * `assert(out.len == gate.len);` — one output value per gate.
  * `assert(up.len == gate.len);` — one up value per gate.
  There is deliberately no `assert(gate.len > 0)`: `rms_norm` needs a non-empty row because its
  mean divides by the count, and this op has no such division, so an empty row is legal. §7.5 is
  the test that keeps that guard from being copied over.
* Body (one statement, the whole port):
  ```zig
  for (gate, up, 0..) |gate_value, up_value, index| {
      out[index] = (gate_value / (1.0 + @exp(-gate_value))) * up_value;
  }
  ```
  Order of operations, and it is not free to move: ggml's scalar tail is
  `y[i] = ggml_silu_f32(x[i]) * g[i]` (`ggml-cpu/vec.cpp:421`) and
  `ggml_silu_f32(x)` is `x/(1.0f + expf(-x))` (`ggml-cpu/vec.h:1046`), so the silu is taken first
  and the up value multiplied in after. Measured alternative: `(gate * up) / (1.0 + @exp(-gate))`
  differs from the golden on **13** elements instead of 12 (worst still 3), so the ported order is
  also the closer one.
* Postcondition, pinned by tests rather than by an assert the op cannot compute: every element of
  `out` is written and no element past `out.len` is touched. The unit tests prefill `out` with a
  bit pattern no product can produce (§4.3) so an unwritten slot is visible, and §7.5 checks the
  element next to a zero-length slice.
* Ranges, stated so the unit tests can pin them (all measured, §7.1-§7.3):
  * `gate > 0` large: `exp(-gate) == 0` and `silu(gate) == gate`, so the element is `gate * up`
    with no error beyond that product. `gate = 88.0` already gives `exp(-88) = 6.05e-39`, which
    `1.0 +` swallows.
  * `gate < 0` large: `exp(-gate)` overflows to `inf` (measured: `@exp(1000.0)` is `inf`,
    `@exp(88.0)` is `1.6516363e38`, still finite), `gate / inf` is `-0.0`, and the result keeps the
    sign of `up`. No NaN at either end, for any finite gate.
  * `gate == 0`: `silu(0) = 0 / (1 + 1) = 0`, signed like the gate.
  * No guard is needed for infinities or NaNs in the operands, and none is written: the case's
    operands are finite (`ops.c` draws them around ±1e3; measured ranges gate
    `[-997.6427, 998.40485]`, up `[-997.4235, 998.23096]`, golden output `[-906130.75, 814250.44]`),
    and the existing test `test "the two matvec output halves differ, and every output value is
    finite"` already asserts that of every output value of every op file.

### 4.2 The bound and the ULP metric (`tests/golden/ops_test.zig`)

* `const swiglu_ulp_max: u32 = 4;` — units: f32 ULPs per element. Named, read by
  `within_ulp_bound` and by the print guard in `worst_ulp_difference`, so it is not inert. The
  comment above it states the measured 12 / 3 / 585.
* `fn ulp_order(bits: u32) i32` — the bits of one f32 as a key that grows with the value: a
  negative float keeps its sign bit and has its 31 magnitude bits inverted
  (`bits ^ 0x7FFF_FFFF`), and the result is read as `i32`. Ordered, so the distance between keys is
  a count of representable f32 values: `ulp_order(+0.0) == 0`, `ulp_order(-0.0) == -1`,
  `ulp_order(+max) == 2_139_095_039`, `ulp_order(-max) == -2_139_095_040`.
* `fn ulp_difference(made: f32, golden: f32) u32` — `|ulp_order(made) - ulp_order(golden)|`, the
  subtraction done in `i64`. Both keys are `i32`, so the distance always fits `u32` and the
  `@intCast` cannot panic. A quiet NaN carries a key over two billion away from any finite value,
  which is what makes an unwritten slot fail the bound instead of passing it.
* `fn within_ulp_bound(difference: u32) bool { return difference <= swiglu_ulp_max; }` — inclusive
  bound, and it is the predicate §7.4 puts on both sides of the bound (4 in, 5 out).
* `const UlpReport = struct { worst_ulp: u32, worst_index: u32, differing_elements: u32 };`
* `fn worst_ulp_difference(made: []const f32, output: []const u8) UlpReport` —
  `assert(made.len * sample.f32_bytes_per_element == output.len);` (the fixture-side guard copied
  from `count_differences`, which makes a section handed to the comparison in the wrong length a
  refusal), then one pass over `made`, reading the golden value 4 bytes at a time through
  `std.mem.readInt(u32, output[at..][0..4], .little)`. When `worst_ulp > swiglu_ulp_max` it prints
  the worst element's index, both bit patterns and the difference — the acceptance criterion's
  failure message. Measured output of that print, from the scratch copy with the bound lowered to 2
  so the path fires:
  ````
  swiglu output[585] is 2fb6258c, 3 ulps from the golden 2fb6258f
  ````

### 4.3 The "unwritten" sentinel in the new unit tests

`const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));` — the quiet-NaN pattern, which no product
of `silu(gate) * up` over finite operands produces. Every `out` buffer in §7.1-§7.5 is
`@splat(unwritten)` first, so a result element the op leaves alone is a difference rather than an
accidental agreement with an expected zero. Same idiom as `tests/golden/ops_test.zig`'s existing
`unwritten`; the golden test's own buffer keeps the one it already has.

## 5. Template

`tests/golden/ops_test.zig:test "the RMSNorm op reproduces the output of its golden case bit for
bit"` — copy its whole shape: `files[N]`, three `[sample.case_vector_elements_max]f32` buffers,
`f32_values` into the two operand buffers, the op call, the comparison helper, then the two closing
pins `walked == <cases>.len` and `position == file.file_bytes`. Its `count_differences` helper is
the template for `worst_ulp_difference` (same `assert` on the two lengths, same "print the first
few so a porting difference gets found rather than only counted").
`src/ops/rms_norm.zig` is the template for the op file: doc comment naming the ggml file and
function it is ported from, the exact porting notes, `pub fn` with two slice-length asserts, then
unit tests. Its `assert(x.len > 0)` is the one line **not** to copy (§4.1).

## 6. Steps

1. Create `src/ops/swiglu.zig` as Appendix A, byte for byte.
   Check: `zig fmt --check src/ops/swiglu.zig` prints nothing; `awk 'length > 98 {print FILENAME":"NR}' src/ops/swiglu.zig` prints nothing.
2. Replace `src/ops.zig` with Appendix B (three added lines: the module import, the `pub const`,
   the registration line inside the existing `test` block).
   Check: `zig fmt --check src/ops.zig` prints nothing; `grep -c 'ops/swiglu.zig' src/ops.zig` prints `2`.
3. In `tests/golden/ops_test.zig`: replace the doc-comment sentence quoted in Appendix C.1 with its
   replacement, add the `swiglu` import line (Appendix C.2), and append Appendix C.3 to the end of
   the file.
   Check: `zig fmt --check tests/golden/ops_test.zig` prints nothing;
   `awk 'length > 100 {print FILENAME":"NR}' tests/golden/ops_test.zig` prints nothing.
4. `zig build` and `zig build test` both exit 0. The new file is compiled because `src/ops.zig`
   imports it in its test block and `src/main.zig` names that root — no `_ = &swiglu;` anchor is
   needed, and the golden test calls the op for real.
   Check: `zig build test >"$TMPDIR/t.log" 2>&1; echo $?` prints `0` (read the exit code: the main
   test binary prints `usage: app inspect …` to stderr and `failed command: … --listen=-` while
   still exiting 0).
5. Confirm the bound is still the measured one, and that no other op's test changed:
   Check: `grep -c 'swiglu output\[' "$TMPDIR/t.log"` prints `0` — the failure print path must stay
   silent while the bound holds.
6. `fitness/run.sh . "$TMPDIR/after"` with `FITNESS_MUTATION_BASE=0575aa5` exits 0, and its
   Mutation section lists every planted mutant as killed (§8 names the expected counts).
7. No golden `.bin` and no `tests/golden/gen/` file is touched:
   Check: `git status --porcelain tests/golden` lists only `tests/golden/ops_test.zig`.

## 7. Tests

Five unit tests in `src/ops/swiglu.zig` (Appendix A) and two in `tests/golden/ops_test.zig`
(Appendix C.3). Every expected bit pattern below was printed by running the appendix's code in
`$TMPDIR/scratch`; §7.1-§7.4 are the task's four unit-test requirements.


### 7.1 `test "a large positive gate makes silu the identity, so the up value is scaled by the gate"` —
   gates `1000.0, 88.0, 20.0`, ups `2.0, 1.0, 0.5`; asserts the written bits are `0x44fa_0000`
   (2000.0), `0x42b0_0000` (88.0) and `0x4120_0000` (10.0). Pins `silu(x) → x` and, because with
   `@exp(gate_value)` in place of `@exp(-gate_value)` `exp(1000)` is `inf` and the first element
   would be `+0.0`, it is also the test that kills a sign flip of the exponent. `88.0` is the case
   where `exp(-gate)` is subnormal (`6.05e-39`) and `1.0 +` swallows it, so the identity holds
   exactly, not approximately.

### 7.2 `test "a large negative gate gives a signed zero, and a moderate one a tiny negative"` — gates
   `-1000.0, -1000.0, -88.0`, ups `5.0, -5.0, 1.0`; asserts `0x8000_0000` (`-0.0`),
   `0x0000_0000` (`+0.0`, the sign of `up` flips it) and `0x8335_4ddc` (`-5.328e-37`, the point
   where `exp(88) = 1.6516363e38` is still finite so the quotient is a tiny negative, not zero).
   Three bit patterns pin "never NaN" exactly: none of them is a NaN, and a NaN result cannot equal
   any of them.

### 7.3 `test "gate 0 takes the denominator to 2 and the result to a signed zero"` — gates
   `0.0, -0.0, 0.0`, ups `3.0, 3.0, -3.0`; asserts `0x0000_0000`, `0x8000_0000`, `0x8000_0000`.
   This is the input that pins the `1.0 +` of `1.0 + @exp(-gate)`: with `1.0 -` the denominator is
   `1 - 1 = 0`, and the measured value of `gate / 0.0f` at runtime is `0xffc0_0000` — a NaN, in both
   `Debug` and `-OReleaseFast` — which is not `0x0000_0000`, so the test fails. (The same expression
   with comptime-known operands does not compile at all: `error: division by zero here causes illegal
   behavior`. Do not put it in a `comptime` block.)

### 7.4 `test "a gate of 1 and a gate of -1 are the two halves of silu, to the last bit"` — gates
   `1.0, -1.0`, ups `1.0, 1.0`; asserts `0x3f3b_26a8` (0.7310586) and `0xbe89_b2b1`
   (-0.26894143). A moderate gate is what separates the division from the multiply: with `/` → `*`
   the two elements become `0x3faf_16ac` (1.3678794) and `0xc06d_f854` (-3.7182817), neither of them
   the expected bit pattern. Both `up` values here are `1.0`, so this test does **not** separate
   `* up_value` from `/ up_value` — §7.1's `up = 2.0` does, where the ported expression gives
   `0x44fa_0000` (2000.0) and that rewrite gives `0x43fa_0000` (500.0).

### 7.5 `test "an empty row is legal, and the op writes nothing around it"` — `swiglu(out[0..0], &.{},
   &.{})` where `out` is a one-element buffer holding `unwritten`, then the element's bits are
   asserted still `0xFFFF_FFFF`. The negative space of §4.1's guard set: it is the input that
   distinguishes "the three lengths are equal" from rms_norm's "equal and non-empty", which is the
   guard an implementer is most likely to copy in from the neighbouring file, and it fails with a
   panic if they do. It also pins that the loop writes nothing when there is nothing to write.
   Mismatched lengths themselves are the two `assert`s of §4.1: a Zig assert failure is a panic, and
   Zig 0.17's `std.testing` has no way to observe one (measured: `grep -rn "expectFatalError"
   /usr/lib/zig/std/testing.zig /usr/lib/zig/std/testing/` prints nothing), so no test can trip
   those two asserts and none pretends to.

### 7.6 `test "the ulp distance counts f32 steps, and the bound sits between 4 and 5 of them"` —
   `ulp_difference` of `1.0` against `@bitCast(0x3f80_0001/4/5)` is `1`, `4` and `5`; of `0.0`
   against `-0.0` is `1` (so the bound deliberately tolerates a difference in the sign of a zero,
   and says so); of `-1.0` against `1.0` is `2_130_706_433`; of the `unwritten` NaN against `0.0`
   is `2_147_483_648`, i.e. an unwritten slot is never inside the bound. Then the bound itself on
   both sides: `assert(within_ulp_bound(4))` and `assert(!within_ulp_bound(5))`. The literals are
   absolute, not `swiglu_ulp_max` and `swiglu_ulp_max + 1`, because a bound moved from 4 to 5 must
   be caught by these two lines and a relative pair would move with it.

### 7.7 `test "the SwiGLU op reproduces the output of its golden case within the pinned ulp bound"` —
   walks every case of `files[2]` (`swiglu.bin`) with `sample.Cases`, feeds operand `a` as `gate`
   and `operand b` as `up`, calls `swiglu`, and asserts:
   * `assert(within_ulp_bound(report.worst_ulp))` — every element of the case is within 4 ULPs, not
     on average.
   * `expectEqual(@as(u32, 3), report.worst_ulp)` and `expectEqual(@as(u32, 12),
     report.differing_elements)` — the measured 3 and 12. They pin that the tolerance is doing real
     work (this test is not bit-equality under another name, unlike the RMSNorm one, and if a future
     `@exp` matched `expf` bit for bit, this line says the bound can be retired) and they pin the
     comparison helper itself: a helper that compared the wrong bytes would not report 12 and 3.
   * `expectEqual(@as(u32, swiglu_cases.len), walked)` and `expectEqual(@as(u64,
     file.file_bytes), position)` — the walk saw one case and ended at byte 7 696, so the test
     cannot pass on a truncated read of the file.
   The existing framing tests already pin the byte ranges of this file (16 + 2 560 + 2 560 + 2 560
   = 7 696) and its output checksum, so the three section offsets this test computes
   (`gate_start = position + 16`, `up_start = gate_start + 2 560`, `output_start = up_start +
   2 560`) are pinned by two owners, and a gate/up swap is caught here: `silu(up) * gate` differs
   from `silu(gate) * up` by far more than 4 ULPs on most of the 640 elements.

Mutation: the tool plants on the changed `src/` and `tests/` lines outside test blocks, `comptime`
blocks and `/// Test helper` bodies — that is the op's body in `src/ops/swiglu.zig` (the whole file
counts: it is new and untracked) and the non-helper lines of `worst_ulp_difference`. Measured on the
scratch copy with the base `0575aa5`: 6 mutants generated, 2 did not compile and counted for
nothing, **4 planted, 4 killed, 0 survived, 0 equivalent** (`$TMPDIR/after.json`, key `mutation`).
The arithmetic rewrites of the ported expression are the ones that decide this op, and their outputs
are measured above: `/`→`*` gives `0x3faf_16ac` (§7.4), `+`→`-` gives a NaN at `gate = 0` (§7.3),
`*`→`/` gives `0x43fa_0000` against `0x44fa_0000` (§7.1), and all three move the golden case far
past 4 ULPs (§7.7). The unary minus of `-gate_value` is not a binary operator and I did not observe
it planted; §7.1 pins it anyway, because with `@exp(gate_value)` the first element is `+0.0` instead
of `2000.0`. No hand-run mutation pass is part of these steps.

## 8. Fitness risks

* **`no-vacuous-asserts` (gate, baseline 0 measured, 0 after the change measured).** §4.1's two asserts compare three dynamic
  slice lengths — the shape `rms_norm` already ships. The helper's assert relates a slice length to
  a byte length, which is the existing `count_differences` assert, and it fires when a section is
  handed over in the wrong length. Nothing asserts a constant against itself, and the unit tests
  use `expectEqual` on bit patterns rather than restated asserts.
* **`assertion-density` (gate, `>= 2`; baseline 2.136986 = 312/146 measured, after 2.114094 =
  315/149 measured).** Three functions newly qualify at `density_lines_min = 5`: `swiglu` (8 lines,
  2 asserts), `worst_ulp_difference` (25 lines, 1 assert) and `ulp_difference` (5 lines, 0 asserts),
  while `ulp_order` (4 lines) and `within_ulp_bound` (3 lines) stay under the line minimum. The
  product function carries exactly the 2 asserts §4.1 names. The drop is that arithmetic, not a
  missing assert, and the fix is not a filler assert in `ulp_difference` — TigerStyle's 2.0 is an
  average, and a restatement is what `no-vacuous-asserts` and the evaluator both hunt.
* **`line_length_max` (gate 100, baseline 100 measured from six pre-existing lines of
  `ops_test.zig`, 100 after the change measured).** Every new line is kept ≤ 98 by hand (`zig fmt`
  wraps nothing); the pre-existing 99/100-column lines are left alone, so the maximum does not rise.
* **`fn_lines_max` (gate 70, baseline 48 measured, 48 after the change measured).** The longest new
  function is `worst_ulp_difference` at 25 lines; `swiglu` is 8 lines.
* **`size` (`loc`, tracked): 13483 → 13721 measured.** +87 (the new op file) +3 (`src/ops.zig`) +148
  (`tests/golden/ops_test.zig`).
* **`tests` (gate `no_decrease`): 257 → 264 measured.** +7 declarations, 5 in `src/ops/swiglu.zig`
  and 2 in `tests/golden/ops_test.zig`. No test is deleted.
* **`registered-files` / `referenced-files`.** A new file under `src/ops/` must be named in the
  area root's test block (step 2) — that is the gate that failed T-018-style omissions. The root
  already reaches `main.zig`'s test block, so no other wiring changes.
* **`layering`.** `src/ops/swiglu.zig` imports only `std`; the ops area stays below `model`.
* **`usize_count` (advisory, `no_increase`, baseline 0 measured, 0 after measured).** No `usize`
  token appears in the new code: indices are `u32` and `@intCast` widens them where a slice demands
  it. The one place that needs it is the byte offset into the golden section,
  `const at: u64 = @as(u64, report.worst_index) * sample.f32_bytes_per_element;` — writing it as
  `report.worst_index * sample.f32_bytes_per_element` is a compile error, `expected type 'u32',
  found 'u64'`, because `sample.f32_bytes_per_element` is `u64` (measured).
* **`no-surviving-mutants` (gate).** The four planted mutants are killed as follows: `/`→`*` by
  §7.4 (`1.0 × (1 + e⁻¹)` is not `0.7310586`) and by §7.7's bound; `+`→`-` by §7.3 (`0/0` is a NaN)
  and by the golden case's moderate gates, where `1 - e⁻ᵍᵃᵗᵉ` is far from `1 + e⁻ᵍᵃᵗᵉ`; `*`→`/` by
  §7.1 (2000.0 versus 500.0) and by §7.7; the statement-delete by the `unwritten` prefill of every
  buffer (§4.3) — an unwritten slot is a NaN, and §7.6 measures a NaN as 2 147 483 648 ULPs from
  `0.0`, over the bound. The ULP helpers in the test file are documented `/// Test helper:`, which
  `fitness/analyzer/src/mutants.zig` excludes, exactly as `count_differences` is excluded today;
  `within_ulp_bound`'s bound is pinned absolutely instead (§7.6).
* **`inspect_real_ok` (1) and `fuzz_ok` (1) measured unchanged after the change; `fuzz_edges`
  637 → 638.** No CLI path, no fuzz test and no model read changed, and Zig's random-fuzzer edge
  count moves by a handful on its own, so it is tracked in this prose and left out of the prediction
  block below.

```fitness-prediction
{"loc": 13721, "files": 36, "functions": 183, "tests": 264, "fn_lines_max": 48, "line_length_max": 100, "asserts": 317, "assert_density": 2.1140939597315436, "density_functions": 149, "usize_count": 0, "todo_count": 0, "vacuous_asserts": 0, "unregistered_files": 0, "unreferenced_files": 0, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "allocation_sites": 3, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "inspect_real_ok": 1, "fuzz_ok": 1, "mutation_ok": 1, "mutants_planted": 4, "mutants_killed": 4, "mutants_survived": 0, "mutants_equivalent": 0, "mutation_score": 1}
```

## 9. Out of scope

* Do **not** port ggml's `ggml_v_expf` / `ggml_v_silu` polynomial, do not add `src/ops/exp.zig`, do
  not switch `@exp` to `std.math.exp`. Measured 3 ULPs worst; the task's fallback applies only
  above 4.
* Do not touch `tests/golden/ops/swiglu.bin`, `tests/golden/ops/README.md`, `tests/golden/gen/`,
  `build.zig`, `build.zig.zon`, `src/main.zig`, `src/model/`, `src/cli/` or any other golden. No
  regeneration of goldens, no second SwiGLU case, no change to `tests/golden/sample.zig`.
* Do not add a caller (`model/` wiring, a CLI subcommand, a `bench/` entry), do not add SIMD or
  block-wise processing, do not add an error set to `swiglu` (the guards are asserts, and the op
  cannot fail on finite operands), do not make the op generic over the element type.
* Do not change the RMSNorm op, its test, or `count_differences`; the doc-comment edit is the one
  line of `ops_test.zig`'s existing text that changes (Appendix C.1).
* No whole-tree mutation run, and no report file beyond the implementer's own `round-N/
  implementer.md`. If a mutant survives, fix the test that misses it rather than claiming an
  equivalent in `tests/equivalent_mutants.jsonl` — none of the four is equivalent.

## Appendix A: `src/ops/swiglu.zig` (87 lines, whole file)

The bytes below are the file as written in `/home/erik/.local/state/factory/tmp/planner-T-057-20261121T230528Z/scratch/src/ops/swiglu.zig`, where every number in
§4 and §7 was measured. `wc -l` on it prints `87`.

````zig
//! SwiGLU: `silu(gate) * up` one element at a time, the gated linear unit a feed-forward block
//! applies to its activations, and the second reference op of the forward pass. The two operands
//! are the two halves a `GGML_OP_SWIGLU` node splits its input into, and they are the same length
//! as the output row: it is `src/model/` that decides which activations the gate half and the up
//! half are, exactly as `src/model/` decides the epsilon `src/ops/rms_norm.zig` is handed.
//!
//! Ported from `ggml_vec_swiglu_f32` of `ggml-cpu/vec.cpp:417` through `ggml_silu_f32` of
//! `ggml-cpu/vec.h:1046`, the two functions `ggml_compute_forward_swiglu_f32` of
//! `ggml-cpu/ops.cpp:3178` runs on the case of `tests/golden/ops/swiglu.bin` (`ggml_swiglu` and
//! `ggml_swiglu_split` are in `ggml.h:1446` and `ggml.c:1639`; the graph walks
//! `ggml_compute_forward_glu` with `GGML_OP_SWIGLU`, `ggml.c:3577`). Its scalar tail writes
//! `y[i] = ggml_silu_f32(x[i]) * g[i]` (`vec.cpp:421`) and `ggml_silu_f32(x)` is
//! `x/(1.0f + expf(-x))` (`vec.h:1046`), so one element is `gate[i] / (1.0 + exp(-gate[i])) *
//! up[i]`: the silu first, the up value multiplied in after. That is the order this file keeps.
//!
//! The `exp` here is Zig's `@exp`, not the `expf` the golden was computed with, and the two need
//! not round alike; `tests/golden/ops/swiglu.bin` is therefore compared within a bound on the
//! ulp difference per element rather than bit for bit. The vectorized `ggml_v_silu`
//! (`ggml-cpu/vec.h:1309`), which the `__SSE2__` branch of `ggml_vec_silu_f32` (`vec.h:1381`)
//! takes on this machine for all but the last `n % 4` elements, is the same four operations in
//! the same order with the polynomial `ggml_v_expf` (`vec.h:1278`) in place of `expf`, so the
//! generated golden is an exact-`expf` case wherever ggml's tail runs and an approximated-`exp`
//! case in the vectorized part. The measured bound in `tests/golden/ops_test.zig` covers both.

const std = @import("std");
const assert = std.debug.assert;

/// `silu(gate) * up` element by element into `out`: one row of the gated linear unit. Every
/// element of `out` is written, and `gate` and `up` are read over exactly that many elements.
///
/// An element whose gate is a large negative number takes `exp(-gate)` to `inf`, and
/// `gate / inf` is a signed zero rather than a NaN: `silu` tends to `-0` from below, and the
/// result keeps the sign of `up`. A large positive gate takes `exp(-gate)` to `0` and `silu` to
/// the gate itself, so the result is `gate * up` with no rounding error beyond that product.
/// Neither end of the range needs a guard, and no input of any case produces a NaN or an infinity
/// while the operands are finite.
pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void {
    assert(out.len == gate.len); // one output value per gate, no more and no fewer
    assert(up.len == gate.len); // and every gate has an up value to be gated by

    for (gate, up, 0..) |gate_value, up_value, index| {
        out[index] = (gate_value / (1.0 + @exp(-gate_value))) * up_value;
    }
}

// `unwritten` is a bit pattern no product of `silu(gate) * up` can produce: the quiet-NaN pattern
// 0xffff_ffff, which no f32 multiplication yields and no finite operand pair reaches. Every
// buffer below is filled with it first, so a result element the op leaves alone is visible in the
// expected-value comparisons rather than agreeing with an expected zero by luck.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

test "a large positive gate makes silu the identity, so the up value is scaled by the gate" {
    var out: [3]f32 = @splat(unwritten);
    swiglu(&out, &[_]f32{ 1000.0, 88.0, 20.0 }, &[_]f32{ 2.0, 1.0, 0.5 });
    try std.testing.expectEqual(@as(u32, 0x44fa_0000), @as(u32, @bitCast(out[0]))); // 2000.0
    try std.testing.expectEqual(@as(u32, 0x42b0_0000), @as(u32, @bitCast(out[1]))); // 88.0
    try std.testing.expectEqual(@as(u32, 0x4120_0000), @as(u32, @bitCast(out[2]))); // 10.0
}

test "a large negative gate gives a signed zero, and a moderate one a tiny negative" {
    var out: [3]f32 = @splat(unwritten);
    swiglu(&out, &[_]f32{ -1000.0, -1000.0, -88.0 }, &[_]f32{ 5.0, -5.0, 1.0 });
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[0]))); // -0.0
    try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1]))); // +0.0
    try std.testing.expectEqual(@as(u32, 0x8335_4ddc), @as(u32, @bitCast(out[2]))); // -5.33e-37
}

test "gate 0 takes the denominator to 2 and the result to a signed zero" {
    var out: [3]f32 = @splat(unwritten);
    swiglu(&out, &[_]f32{ 0.0, -0.0, 0.0 }, &[_]f32{ 3.0, 3.0, -3.0 });
    try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[0]))); // 0/2 * 3
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[1]))); // -0/2 * 3
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[2]))); // 0/2 * -3
}

test "a gate of 1 and a gate of -1 are the two halves of silu, to the last bit" {
    var out: [2]f32 = @splat(unwritten);
    swiglu(&out, &[_]f32{ 1.0, -1.0 }, &[_]f32{ 1.0, 1.0 });
    try std.testing.expectEqual(@as(u32, 0x3f3b_26a8), @as(u32, @bitCast(out[0]))); // 0.7310586
    try std.testing.expectEqual(@as(u32, 0xbe89_b2b1), @as(u32, @bitCast(out[1]))); // -0.26894143
}

test "an empty row is legal, and the op writes nothing around it" {
    var out: [1]f32 = @splat(unwritten);
    swiglu(out[0..0], &.{}, &.{});
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(out[0])));
}
````

## Appendix B: `src/ops.zig` (23 lines, whole file)

The base file is 20 lines; the three added lines are the `swiglu_module` import, the `pub const
swiglu`, and the registration line inside the existing `test` block. The bytes are as written in
`/home/erik/.local/state/factory/tmp/planner-T-057-20261121T230528Z/scratch/src/ops.zig`; `wc -l` prints `23`.

````zig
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
const swiglu_module = @import("ops/swiglu.zig");

pub const rms_norm = rms_norm_module.rms_norm;
pub const swiglu = swiglu_module.swiglu;

test {
    _ = @import("ops/rms_norm.zig");
    _ = @import("ops/swiglu.zig");
}
````

## Appendix C: `tests/golden/ops_test.zig` (686 -> 833 lines)

Three edits to one existing file. Nothing else in it changes: the case tables, the framing tests, the
checksums and the RMSNorm test stay as they are.

### C.1 the file doc comment, base lines 8-11 become 6 lines

Base (`tests/golden/ops_test.zig:8-11`, the sentence that says SwiGLU has no op yet):

````zig
//! model. `rms_norm.bin` is the one op file whose op has a file in `src/ops/` so far, so the test
//! at the end of this file hands that case's two f32 operands to `src/ops/rms_norm.zig` and counts
//! every value it writes that differs from the golden's, bit for bit; `matvec.bin` and `swiglu.bin`
//! are the goldens of the two ops that `src/ops/` does not have yet.
````

Replace those four lines with these six (measured in `/home/erik/.local/state/factory/tmp/planner-T-057-20261121T230528Z/scratch`, new lines 8-13):

````zig
//! model. `rms_norm.bin` and `swiglu.bin` are the two op files whose op has a file in `src/ops/`,
//! so the two tests at the end of this file hand each case's two f32 operands to
//! `src/ops/rms_norm.zig` and `src/ops/swiglu.zig` and count the values that differ from the
//! golden's: RMSNorm's bit for bit, and SwiGLU's within a bound on the ulp difference per
//! element, because Zig's `@exp` need not round like the `expf` that made those bytes.
//! `matvec.bin` is the golden of the one op that `src/ops/` does not have yet.
````

### C.2 one import line, new line 21

After `const rms_norm = @import("ops").rms_norm; // ...` (new line 20) add:

````zig
const swiglu = @import("ops").swiglu; // the same root, the second op of the area
````

### C.3 the block appended to the end of the file, new lines 690-833

After the closing `}` of `test "the RMSNorm op reproduces the output of its golden case bit for
bit"` (base line 686, new line 689) one blank line and then these 143 lines, byte for byte, taken
from `/home/erik/.local/state/factory/tmp/planner-T-057-20261121T230528Z/scratch/tests/golden/ops_test.zig:691-833`. `wc -l` on that range prints `143`, and the
file ends at line 833.

````zig
// The largest difference this op is allowed against its golden case, in f32 ulps per element. The
// golden's `exp` is the C `expf` of the ggml build `tests/golden/ops/README.md` records, and this
// op takes `@exp`, so the case cannot be pinned bit for bit the way the RMSNorm case is. Measured
// with `src/ops/swiglu.zig` on the one case of `swiglu.bin`: 12 of its 640 output values differ,
// the worst of them by 3 ulps at element 585, so the bound leaves one ulp of room and is not a
// bound this port happens to sit at.
const swiglu_ulp_max: u32 = 4;

/// Test helper: the bits of one f32 as an ordered key that grows with the value: a negative float
/// keeps its sign bit and has its 31 magnitude bits inverted, which sorts -max below -1.0 below
/// -0.0, and the whole is read as `i32`, where the most negative float is the most negative key
/// and +max the most positive. The distance between two keys is the number of representable f32
/// values between them, one for -0.0 and +0.0.
fn ulp_order(bits: u32) i32 {
    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
    return @bitCast(flipped);
}

/// Test helper: how many f32 steps `made` sits from `golden`. Every key is an `i32`, so the
/// distance fits a `u32`. A quiet NaN carries the key of a huge negative, which puts it over two
/// billion steps from any finite value: an output slot the op left unwritten is never inside the
/// bound.
fn ulp_difference(made: f32, golden: f32) u32 {
    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
        @as(i64, ulp_order(@bitCast(golden)));
    return @intCast(if (apart < 0) -apart else apart);
}

/// Test helper: whether one element's ulp difference sits inside the bound above. The bound is a
/// tolerance a ported `exp` could retire, so the predicate that applies it is what a test can put
/// on both sides of the bound.
fn within_ulp_bound(difference: u32) bool {
    return difference <= swiglu_ulp_max;
}

/// What one comparison of an op's output against a golden output section reports: the largest ulp
/// difference over its elements, the index of the element that reached it, and how many elements
/// differ at all.
const UlpReport = struct {
    worst_ulp: u32,
    worst_index: u32,
    differing_elements: u32,
};

/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
/// values `output` holds, element by element. When the worst is past the bound, that element's
/// index, its difference and both bit patterns are printed, which is how a porting
/// difference gets found rather than only counted.
fn worst_ulp_difference(made: []const f32, output: []const u8) UlpReport {
    assert(made.len * sample.f32_bytes_per_element == output.len);
    var report: UlpReport = .{ .worst_ulp = 0, .worst_index = 0, .differing_elements = 0 };
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
        const apart = ulp_difference(value, @bitCast(golden_bits));
        if (apart != 0) report.differing_elements += 1;
        if (apart > report.worst_ulp) {
            report.worst_ulp = apart;
            report.worst_index = @intCast(index);
        }
    }
    if (report.worst_ulp > swiglu_ulp_max) {
        const at: u64 = @as(u64, report.worst_index) * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[@intCast(at)..][0..4], .little);
        std.debug.print("swiglu output[{d}] is {x:0>8}, {d} ulps from the golden {x:0>8}\n", .{
            report.worst_index,
            @as(u32, @bitCast(made[@intCast(report.worst_index)])),
            report.worst_ulp,
            golden_bits,
        });
    }
    return report;
}

test "the ulp distance counts f32 steps, and the bound sits between 4 and 5 of them" {
    // Steps away from 1.0, whose bits are 0x3f80_0000 and whose ulp is 2^-23: the distance is a
    // count of representable values, so the value four steps up is 4 away and five steps up is 5.
    const one: f32 = 1.0;
    const one_up: f32 = @bitCast(@as(u32, 0x3f80_0001));
    const one_up_four: f32 = @bitCast(@as(u32, 0x3f80_0004));
    const one_up_five: f32 = @bitCast(@as(u32, 0x3f80_0005));
    try std.testing.expectEqual(@as(u32, 0), ulp_difference(one, one));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, one_up));
    try std.testing.expectEqual(@as(u32, 4), ulp_difference(one, one_up_four));
    try std.testing.expectEqual(@as(u32, 5), ulp_difference(one, one_up_five));
    // The sign of a zero costs one step, and one step of the sign bit is what the bound therefore
    // tolerates between -0.0 and +0.0; the two ends of the f32 range are 4.2 billion steps apart,
    // which is why an unwritten slot (a NaN) or a wrong exponent is never inside the bound.
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    try std.testing.expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
    const nan: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // what an unwritten slot holds
    try std.testing.expectEqual(@as(u32, 2_147_483_648), ulp_difference(nan, 0.0));
    // The bound on both sides of itself: the largest difference the case is allowed is inside it,
    // and one ulp more is not. A bound constant moved by one ulp would let a worse port through,
    // and nothing else in this file reads the constant.
    assert(within_ulp_bound(4)); // four ulps is the bound itself, and it fits
    assert(!within_ulp_bound(5)); // and five is past it
}

test "the SwiGLU op reproduces the output of its golden case within the pinned ulp bound" {
    // `swiglu.bin`, the third of the three files: its one case names f32, so all three of its
    // sections cost 4 bytes per element, and the gate and up vectors are each as long as the
    // output row - the shape `swiglu` asserts of its three slices.
    const file = files[2];
    var gate: [sample.case_vector_elements_max]f32 = undefined;
    var up: [sample.case_vector_elements_max]f32 = undefined;
    var made: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        // The gate vector is operand `a` and the up vector operand `b`, the order `ops.c` writes
        // the two halves in, and both are `one.vector_elements` long.
        const gate_start: u64 = position + sample.case_header_bytes;
        const up_start: u64 = gate_start + one.tensor_bytes;
        const output_start: u64 = up_start + one.vector_bytes;
        f32_values(file.bytes[gate_start..][0..one.tensor_bytes], gate[0..one.vector_elements]);
        f32_values(file.bytes[up_start..][0..one.vector_bytes], up[0..one.vector_elements]);
        swiglu(
            made[0..one.vector_elements],
            gate[0..one.vector_elements],
            up[0..one.vector_elements],
        );
        const report = worst_ulp_difference(
            made[0..one.vector_elements],
            file.bytes[output_start..][0..one.output_bytes],
        );
        // Every element of the case, not an average over it: the worst element of the 640 sits 3
        // ulps from ggml's value, at element 585, and 12 of the 640 differ at all. Those two
        // numbers are what this port reaches with `@exp`; the bound of 4 is what the task pins.
        assert(within_ulp_bound(report.worst_ulp));
        try std.testing.expectEqual(@as(u32, 3), report.worst_ulp);
        try std.testing.expectEqual(@as(u32, 12), report.differing_elements);
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    // Every SwiGLU case of the file ran: the walk stopped exactly where the table says the file
    // ends, and it handed out one case per table row.
    try std.testing.expectEqual(@as(u32, swiglu_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}
````
