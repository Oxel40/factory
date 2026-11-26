PLAN
## T-094: Explicit integer sizes in the golden test files

## 1. Goal

Give every integer in the three golden test files an explicit width, so that
`fitness/manifest.json`'s `explicit-int-sizes` gate measures `usize_count` 0 instead of 183, without
moving one byte of golden data, one expected number, or one test declaration.

## 2. Assumptions

- The width comes from the *unit* the identifier's own comment states, matching the conventions
  already in `tests/golden/sample.zig` and `tests/golden/compare.zig`: a count of elements, values,
  heads, rows, streams or cases, and an offset measured in values, is `u32`; a quantity measured in
  **bytes** is `u64`. Byte totals here are at most 1 589 376, so `u64` is a convention choice, not a
  range necessity — the task asks for the width that "matches the value's range", and every byte
  quantity in these files is a file position that `compare.zig` already types `u64`
  (`first_byte`, `last_byte`, `tensor_bytes`).
- A `for` range capture is `usize` in Zig whatever the range's bound type is, so the captures cannot
  be parameters of the files' helpers once those take `u32`. Two spellings are used and both appear
  in the appendices: a renamed `u32` local at the top of a loop body
  (`for (0..rows) |r| { const row: u32 = @intCast(r); ... }`) when the body uses the index more than
  once, and an inline `@intCast(expression)` at a call when it is used once. Shadowing the capture
  (`const index: u32 = @intCast(index);`) is not used anywhere.
- A literal compared with a slice's `.len` (a `usize`) is written `@as(u64, N)`, never `@as(u32, N)`:
  the literal's width then says "byte length of a slice", not "a count of values". Two sites.
- `usize` sites outside these three files: none exist. Measured at the task base,
  `grep -rn '\busize\b' src tests build.zig` reports matches only in
  `tests/golden/dense_attn_test.zig` (85), `tests/golden/gdn_step_test.zig` (44) and
  `tests/golden/hc_mix_test.zig` (54) — 183, the metric's value. So the task's fallback of listing
  std-forced survivors is not needed: the measured conversion leaves 0 in all three files.
- The 24 `@as(usize, N)` literals in `dense_attn_test.zig` and the one in each of the other two
  files become `@as(u32, N)` (22 of them in `dense_attn_test.zig` are the two `.len` comparisons of
  the next bullet).

## 3. Files

Nothing else in the repository changes. The base is the task's base commit; `wc -l` before is that
commit's copy, `wc -l` after is the measured scratch tree with all three appendices applied.

| path | purpose | Appendix | diff lines | `git diff --numstat` | `wc -l` before → after |
|---|---|---|---|---|---|
| `tests/golden/dense_attn_test.zig` | the dense-attention golden harness: 22 container-scope counts, 5 `Case` fields and 16 helper signatures go from `usize` to an explicit width | A | 689 | +152 −128 | 997 → 1021 |
| `tests/golden/gdn_step_test.zig` | the gated-delta-net golden harness: 15 counts, 2 `Case` fields, 12 helper signatures | B | 393 | +91 −69 | 681 → 703 |
| `tests/golden/hc_mix_test.zig` | the hyper-connection golden harness: 18 counts, 4 `Case` fields, 17 helper signatures | C | 420 | +91 −73 | 809 → 827 |

Unchanged and not to be touched: `tests/golden/sample.zig`, `tests/golden/compare.zig`,
`tests/golden/ops_table.zig`, every `tests/golden/*.bin`, `tests/golden/gen/`, everything under
`src/`, `build.zig`, `build.zig.zon`, `bench/`, `docs/`, `fitness/`.

## 4. Design

No new function, no changed behaviour, no changed value. Every edit is a type annotation, a cast at
a type boundary, or a loop-capture rename.

### 4.1 The width rule

| unit the name and its comment state | width | examples in these files |
|---|---|---|
| elements, values, heads, rows, columns, streams, cases, section offsets measured in values, ulp distances | `u32` | `head_elements`, `element_count`, `state_block_elements`, `mix_input_elements`, `q_at`, `silu_at`, `walked`, `n_kv`, `visible`, `hidden_rows`, `Shape.streams/width/rank` |
| bytes: a case's size, a file's size, a case's first and last byte in the file | `u64` | `dense_attn_test.zig: case_bytes`; `gdn_step_test.zig: case_bytes`; `hc_mix_test.zig: mix_case_bytes, head_case_bytes, file_bytes`; all three `Case.first_byte`, `Case.last_byte` |
| a literal compared with a slice `.len` | `u64` | `@as(u64, 0)` for `walk.rest.len`; `@as(u64, 1024)` for `input_part(1, k_at, head_elements).len` |

Overflow invariant, checked by arithmetic and by the tests: the widest u32 count is gdn's
`input_elements = 99 584` and the widest u32 product is its `case_bytes` initializer's inner
`(input_elements + aux_elements + output_elements) * 4 = 794 672`; dense's is
`26 627 * 4 = 106 508` and hc's is `56 965 * 4 = 227 860`. All are below 4 294 967 295, so no u32
expression in these three files wraps, and each byte total is widened into a `u64` constant by the
declaration. `element * 4` stays `u32` everywhere it is written.

### 4.2 Signatures after the change (exactly what Appendix A/B/C produces)

`tests/golden/dense_attn_test.zig` (`: ` marks a parameter or return that changed width):

```
fn at(section: []const u8, index: u32) f32                                  // : usize
fn input_at(case_index: u32, index: u32) f32                               // both usize
fn aux_at(case_index: u32, index: u32) f32
fn output_at(case_index: u32, index: u32) f32
fn input_part(case_index: u32, start: u32, count: u32) []const u8
fn aux_section(case_index: u32) []const u8
fn output_section(case_index: u32) []const u8
fn case_n_kv(case_index: u32) u32                                          // return usize
fn rederive_head(case_index: u32, head: u32, kv_of: u32, core: []f32, weights: []f32) void
fn kv_of_head(head: u32) u32
fn mirrored_head(head: u32) u32
fn rederive_case(case_index: u32, kv_of: fn (u32) u32, made: []f32) void   // the fn type too
fn case_operands(case_index: u32, q: []f32, gate: []f32, k: []f32, v: []f32, mask: []f32) u32
const Case = struct { first_byte: u64, last_byte: u64, n_kv: u32, query_pos: u32, hidden_rows: u32 }
const parts = [_]struct { start: u32, count: u32 }{ ... }                  // the disagreement test
```

`tests/golden/gdn_step_test.zig`:

```
fn at(section: []const u8, index: u32) f32
fn input_at(case_index: u32, index: u32) f32
fn aux_at(case_index: u32, index: u32) f32
fn output_at(case_index: u32, index: u32) f32
fn rederive_head(case_index: u32, head: u32, key_of: u32, made: []f32, state: []f32) void
fn rederive_case(case_index: u32, key_of: fn (u32) u32, made: []f32) void
fn key_head_recorded(head: u32) u32
fn output_section(case_index: u32) []const u8
fn bits_differing(case_index: u32, first: u32, values: []const f32) u32
const Case = struct { first_byte: u64, last_byte: u64, ... }               // checksums stay u64
```

`tests/golden/hc_mix_test.zig`:

```
fn at(section: []const u8, index: u32) f32
fn input_at(case_index: u32, index: u32) f32
fn aux_at(case_index: u32, index: u32) f32
fn output_at(case_index: u32, index: u32) f32
fn section_of(case_index: u32, which: Section) []const u8
fn shape_of(case_index: u32) Shape
fn rms_scale(case_index: u32, stream: u32) f32
fn derive_xn(case_index: u32, stream: u32, element: u32, scale: f32) f32
fn derive_silu(case_index: u32, index: u32) f32
fn derive_mixed(case_index: u32, element: u32, scales: [streams]f32) f32
fn derive_mixed_divided_first(case_index: u32, element: u32, scales: [streams]f32) f32
fn derive_combine(case_index: u32, stream: u32, element: u32) f32
fn scales_of(case_index: u32) [streams]f32
const Shape = struct { streams: u32, width: u32, rank: u32 }
const Case = struct { first_byte: u64, last_byte: u64, input_elements: u32, output_elements: u32, ... }
```

`walk_all(bytes, read)`, `header_bytes(...)`, `case_header(...)`, `operands_into(...)`,
`bits_apart`, `exact_values`, `f32_values`, `check_stage`, `sigmoid`, `bits_differing` in
`dense_attn`/`hc_mix` already had explicit widths at the base and keep them.

### 4.3 Casts, and why each is there

`@intCast` count per file: `dense_attn_test.zig` 12 → 46, `gdn_step_test.zig` 3 → 26,
`tests/golden/hc_mix_test.zig` 10 → 30. Every added cast has exactly one of these reasons, and no
other reason is allowed:

1. a `for` capture (`usize`) passed to a `u32` helper parameter — e.g.
   `for (0..value_heads) |h| { const head: u32 = @intCast(h); rederive_head(case_index, head, ...) }`;
2. a `usize` capture added to a `u32` constant in one expression — `input_at(0, @intCast(k_at + element))`;
3. a `usize` used to index a *slice* whose bounds come from a `u32` count — the files' `[_]f32`
   buffers take any integer type, so this reason appears only inside `section_of`/`input_part`-style
   helpers, where the appendices cast the byte offset once and index the slice.

Inert casts are **deleted**, not kept: 8 sites read `@as(u32, @intCast(x))` where `x` is already a
`u32` constant after the change (5 in `dense_attn_test.zig`, 3 in `gdn_step_test.zig`) and become
plain `x`; `try expectEqual(@as(u64, case_bytes - 16), sections);` becomes
`try expectEqual(case_bytes - 16, sections);` because both sides are now `u64`. No `@intCast` wraps a
value the fixture cannot hold: the largest operand of any cast is a byte offset bounded by
`hc_mix_bin.len = 445_528`, `gdn_step_bin.len = 1 589_376` and one dense case's `102_460` bytes, all
far inside `u32`, so no cast can panic under Zig's safety checks.

Two casts are hoisted into named locals so the line stays within 100 columns, with the value
identical to the one the base computed per element:

```zig
        const v_base: u32 = @intCast(v_at + (kv * rows + row) * head_elements);
        const k_base: u32 = @intCast(k_at + (kv * rows + row) * head_elements);
```

Every new comment in the appendices states why a cast is there ("the readers of this file take a u32
case index", "the counts below are element counts"). No comment names a task id or a previous round
(`no-history-comments` gate).

### 4.4 Assertions

No assertion is added, removed or weakened: the measured `asserts` metric is 536 at the base and 536
after, `density_functions` 247 and `assert_density` 2.080971659919029 both unchanged, and
`vacuous_asserts` stays 0. The preconditions the files already hold stay:

- each file's `comptime` block still prices its own layout (`assert(file_bytes == 445_528)`,
  `assert(case_bytes * cases.len == gdn_step_bin.len)`, `assert(hc_mix_bin.len == file_bytes)`) —
  these are the postconditions that catch a width change that moved a value;
- the `@as(u32, N)` literals compared with counts (`@as(u32, 19456)`, `@as(u32, 99_584)`,
  `@as(u32, 6144)`) keep their digits: they are expected *values*, and §7 item 2 pins that they did
  not move;
- the empty-input and truncation refusals still answer with the same error value (§7 item 4).

## 5. Template

`tests/golden/conv1d_test.zig` — the only golden harness with `usize_count` 0 at the base — is the
shape to copy: `u64` for byte totals, `u32` for element counts and section offsets, helpers taking
`u32` parameters (`fn conv_dot(window: []const f32, taps: u64, ...)`'s siblings at
`conv1d_test.zig:70` onward), and a `const` local `@intCast` where a loop capture meets a typed
parameter. Its `[_]u64{...}` and `const window_values: u64` lines are the pattern Appendix C's
`streams`/`width`/`rank` lines follow (at `u32`, per §4.1).

## 6. Steps

Capture the base stamp first, since step 7 names it: `base=$(git rev-parse --short HEAD)`. The build
is red between steps 1 and 3 — the three files call each other's helpers through `sample.zig` types,
and a `u32` helper called with a `usize` capture does not compile — so do not run `zig build test`
as a gate before step 5.

1. Apply Appendix A: `git apply` of the diff fence under Appendix A.
   Check: `wc -l tests/golden/dense_attn_test.zig` → `1021`
2. Apply Appendix B. Check: `wc -l tests/golden/gdn_step_test.zig` → `703`
3. Apply Appendix C. Check: `wc -l tests/golden/hc_mix_test.zig` → `827`
4. `grep -rn '\busize\b' tests/ src/ build.zig bench/ 2>/dev/null` → no output at all.
   Check: `grep -c '\busize\b' tests/golden/dense_attn_test.zig tests/golden/gdn_step_test.zig tests/golden/hc_mix_test.zig` → `:0` on each.
5. `zig fmt --check tests/golden/dense_attn_test.zig tests/golden/gdn_step_test.zig tests/golden/hc_mix_test.zig`
   → no output; `awk 'length>100 {print FILENAME":"FNR}' tests/golden/*.zig` → no output.
6. `zig build test --summary all` → `Build Summary: 27/27 steps succeeded; 53/53 tests passed`.
7. `FITNESS_MUTATION_BASE=$base timeout 900 bash fitness/run.sh . "$TMPDIR/fit"` → exit 0, and the
   table's `explicit-int-sizes` row reads `usize_count | 0`, `tests-never-shrink` reads `tests | 439`,
   `size` reads `loc | 23334`; the Mutation line reads `4 of 4 mutants killed (lines changed since
   \`$base\`)` with `13 did not compile`.
8. `git status --porcelain` lists exactly the three paths of §3 and nothing else;
   `git diff --stat -- '*.bin' 'tests/golden/gen'` → empty.

No mutation pass beyond step 7: in particular no `fitness/mutate.sh` run over whole files or over all
of `src/` — the round runs its own pass, and a whole-tree pass is the stall the watchdog kills.

## 7. Tests

No test is added, renamed, split or deleted; `tests` stays 439 (measured before and after) and
`zig build fuzz` still holds 6 fuzz tests. The regression net is the existing suite, and each of
these is what pins this change:

1. **All 439 declarations still pass unchanged** — `zig build test --summary all` prints
   `27/27 steps succeeded; 53/53 tests passed`. Any expected number that moved (an ulp worst case, a
   checksum, a differing-value count) fails its test, because none of those literals is edited here.
2. **The golden bytes did not move**: `git diff --stat -- 'tests/golden/*.bin' 'tests/golden/gen'`
   prints nothing, and the harnesses' own checksum reads still match — gdn's `file_checksum`
   `1_611_768_748_236_928_866` against `compare.progress`'s report, hc's per-case
   `input_checksum`/`aux_checksum`/`output_checksum`, dense's per-case `input_checksum` and the
   FNV-1a `readme_worst_ulp = 3984`. A width change that altered arithmetic would break them.
3. **Every changed container-scope constant is pinned by its file's `comptime` block**, which is why
   the mutation pass reports 13 of its 17 generated mutants as "did not compile": hc's
   `assert(mix_case_bytes == 268_852)`, `assert(head_case_bytes == 176_676)`,
   `assert(file_bytes == 445_528)`; gdn's `assert(case_bytes * cases.len == gdn_step_bin.len)`;
   dense's `assert(cases[i].last_byte - cases[i].first_byte == case_bytes)` family. The 4 mutants that
   do compile are all killed (measured on the scratch tree: `mutants_planted 4, killed 4, survived 0,
   equivalent 0`).
4. **The negative space keeps its exact error values**, unchanged by the new types: gdn's
   `try expectError(error.TruncatedOpCase, walk_all(gdn_step_bin[0 .. case_bytes * 2 - 1], 1))` with
   `case_bytes` now `u64`; hc's `walk_all(hc_mix_bin[0 .. file_bytes - 1], 1)` and the
   `hc_mix_bin[mix_case_bytes..][0 .. 16 + head_input_elements * 4 - 1]` cut; the gdn header-bound
   tests whose literals stay `99_584`, `99_585`, `99_072`, `99_073`, `512`, `513` — the bound is the
   *same number*, only the constant's width changed, so the accepted/rejected split is untouched.
   The empty-section case (`header_bytes(gdn_op_id, 0, 0, 0)`) and the drained-walker case
   (`cut.walked == 2`, `@as(u32, 2)`) keep their own expected errors and counts.
5. **Both entry points of a changed reader still refuse**: `sample.OpCases.init` and `walk.next()`
   are reached with an empty buffer and with a one-byte-short buffer by the existing tests in each of
   the three files; no `@intCast` may turn one of those refusals into a panic — a panic shows up as a
   crashed test step, not as the expected error, so item 4 fails if a cast were out of range.
6. **The loop-capture renames did not change which index is read**: `dense_attn_test.zig`'s
   `mirrored_worst_index = 4_416`, `shifted_gate_worst_index = 1_921`, `padded_worst_index = 6_010`
   and `padded_differing_values = 5_127` are the positions the tests assert; an off-by-one in a
   renamed local moves one of those four numbers and fails.
7. **Line and function gates after the casts**: `awk 'length>100 {print FILENAME":"FNR}'
   tests/golden/*.zig` prints nothing (§8 names the three sites the scratch conversion produced),
   and `fn_lines_max` stays 65.
8. `tests/equivalent_mutants.jsonl` is not created or edited: there is no survivor to claim.

## 8. Fitness risks

- **explicit-int-sizes** (`usize_count`, `no_increase`, fixed): 183 → 0. This is the gate the task
  exists for.
- **line-length** (≤ 100, fixed): the mechanical part lengthens call sites, and the scratch
  conversion measured three offenders — `dense_attn_test.zig:516` at 108 columns, `:620` at 104, and
  `hc_mix_test.zig:504` at 101. The appendices fix them: the two single-statement `for` bodies become
  braced blocks, and the redundant cast in `ulp_difference(value, output_at(1, index))` is dropped
  (that `index` is already `u32`). Measured `line_length_max` after: 100, which is a line the base
  already had.
- **function-length** (≤ 70): adding `@intCast` locals lengthens the longest helper. Measured
  `fn_lines_max` after: 65, same as the base.
- **assertion-density** (≥ 2) and **no-vacuous-asserts**: adding an assert to "prove" a width is the
  trap — every such assert would restate the declaration and be vacuous. Measured: `asserts` 536 →
  536, `assert_density` 2.080971659919029 in both runs, `vacuous_asserts` 0 → 0.
- **tests-never-shrink**: 439 → 439; no `test` declaration, no `comptime` block edited.
- **mutation-score / no-surviving-mutants**: measured 4 planted, 4 killed, 0 survivors, 0 equivalent
  claims needed. §7 item 3 explains the 13 that do not compile.
- **loc** (track): 23270 → 23334 (+64, the `@intCast` locals and their comments).
- **fuzz / fuzz-coverage**: `fuzz_ok` 1 in both runs. `fuzz_edges` measured 822 at the base and 845
  in the converted scratch tree; it tracks the Zig corpus cache and is not gated, so it is left out
  of the prediction below.
- **layering, referenced-files, registered-files, import-cycles, todo-markers, handled-errors,
  bounded-loops, no-recursion, allocation-sites, allocation-failure-tests**: untouched by a change
  inside three test files; measured identical before and after (all 0, `allocation_sites` 3).
- **build/tests/format**: `build_ok`, `test_ok`, `fmt_ok` all 1 in the converted scratch tree.

```fitness-prediction
{"usize_count": 0, "tests": 439, "loc": 23334, "asserts": 536, "functions": 322, "density_functions": 247, "assert_density": 2.080971659919029, "line_length_max": 100, "fn_lines_max": 65, "vacuous_asserts": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "swallowed_errors": 0, "unbounded_loops": 0, "recursive_fns": 0, "parse_errors": 0, "history_refs": 0, "todo_count": 0, "layer_violations": 0, "import_cycles": 0, "unreferenced_files": 0, "unregistered_files": 0, "allocation_sites": 3, "alloc_untested_files": 0, "dependencies": 0, "unlisted_areas": 0, "fuzz_tests": 6, "fuzz_ok": 1, "mutants_planted": 4, "mutants_killed": 4, "mutants_survived": 0, "mutants_equivalent": 0, "mutation_ok": 1}
```

## 9. Out of scope

- No file outside the three of §3. In particular **do not** touch `tests/golden/sample.zig`,
  `tests/golden/compare.zig`, `tests/golden/ops_table.zig`, `tests/golden/conv1d_test.zig`,
  `tests/golden/matvec_test.zig`, `tests/golden/mrope_test.zig`, `tests/golden/framing_test.zig`,
  `tests/golden/rope_test.zig`, `tests/golden/swiglu_test.zig`, `tests/golden/rms_norm_test.zig`,
  any `tests/golden/*.bin`, `tests/golden/ops/README.md`, `tests/golden/gen/`, anything in `src/`,
  `build.zig`, `bench/`, `docs/`, `fitness/`.
- No `usize` survivor with a "the std API forces it" comment: the measured conversion needs none, so
  §7 item 4 of the acceptance is the `usize_count == 0` branch, not the list branch.
- No new `test` declaration, no renamed or re-indented test name, no added assertion, no deleted
  assertion, no `@intCast` added to satisfy a compiler complaint that a local rename fixes.
- No value edit: not one numeric literal, checksum, ulp bound, index constant, expected error or
  comment number changes. `@as(usize, 19456)` becoming `@as(u32, 19456)` keeps the digits.
- No reflow of untouched comment text (`zig fmt` re-wraps nothing, and the appendices are already
  `zig fmt` clean) and no comment naming a task id or a previous round.
- No mutation run of your own beyond §6 step 7, and no whole-tree pass: `fitness/mutate.sh` over all
  of `src/` or with whole-file arguments is not part of this task.
- No `tests/equivalent_mutants.jsonl` edit, and no report file other than your own `round-N/*.md`.

## Appendix A: `tests/golden/dense_attn_test.zig` — the whole diff, apply with `git apply` (689 lines)

The base file is 997 lines and holds 85 `usize`; after this fence it is 1021 lines and holds 0. Every `+` line is a type annotation, an `@intCast` at a type boundary, a renamed loop capture, or its comment; no numeric literal differs from its `-` partner.

```diff
diff --git a/tests/golden/dense_attn_test.zig b/tests/golden/dense_attn_test.zig
index 8446ed8..b0030fd 100644
--- a/tests/golden/dense_attn_test.zig
+++ b/tests/golden/dense_attn_test.zig
@@ -38,48 +38,48 @@ const ops_readme: []const u8 = @embedFile("ops/README.md");
 /// header field each to `4`, so neither can move without the build failing.
 const attn_op_id: u32 = sample.op_id_dense_attn;
 /// Query heads the file records, `qwen4exp.attention.head_count`. Units: heads.
-const head_count: usize = 24;
+const head_count: u32 = 24;
 /// KV heads the file records, `qwen4exp.attention.head_count_kv`. Units: heads.
-const kv_head_count: usize = 2;
+const kv_head_count: u32 = 2;
 /// Elements of one head, both `qwen4exp.attention.key_length` and `value_length`. Units: elements.
-const head_elements: usize = 256;
+const head_elements: u32 = 256;
 /// Query heads per KV head, the group size the graph's broadcast gives. Units: heads.
-const ratio: usize = head_count / kv_head_count; // 12
+const ratio: u32 = head_count / kv_head_count; // 12
 /// Key rows the file records, the longest case's context. Units: rows.
-const rows: usize = 7;
+const rows: u32 = 7;
 /// Count scalars of the aux section: head count, KV head count, `n_kv`, `query_pos`. Units: values.
-const scalar_count: usize = 4;
+const scalar_count: u32 = 4;
 /// Values of the aux section: the four counts and one mask value per recorded key row. Units:
 /// values.
-const aux_values: usize = scalar_count + rows; // 11
+const aux_values: u32 = scalar_count + rows; // 11
 /// Values of `Q`: one head per query head. Units: values.
-const q_values: usize = head_count * head_elements; // 6 144
+const q_values: u32 = head_count * head_elements; // 6 144
 /// Values of the output gate, the same shape as `Q`. Units: values.
-const gate_values: usize = head_count * head_elements; // 6 144
+const gate_values: u32 = head_count * head_elements; // 6 144
 /// Values of `K`, and the same of `V`: one head per KV head per recorded row. Units: values.
-const kv_values: usize = kv_head_count * rows * head_elements; // 3 584
+const kv_values: u32 = kv_head_count * rows * head_elements; // 3 584
 /// Values of the input section: Q, the gate, K and V. Units: values.
-const element_count: usize = q_values + gate_values + 2 * kv_values; // 19 456
+const element_count: u32 = q_values + gate_values + 2 * kv_values; // 19 456
 /// Values of the output section: the gated core, one vector per query head. Units: values.
-const output_values: usize = head_count * head_elements; // 6 144
+const output_values: u32 = head_count * head_elements; // 6 144
 /// Cases the file holds, exactly at `sample.op_case_count_max`: the widest walk the framing allows.
-const case_count: usize = 3;
+const case_count: u32 = 3;
 /// Bytes of one case: the header and the three sections. Units: bytes.
-const case_bytes: usize = 16 + (element_count + aux_values + output_values) * 4; // 102 460
+const case_bytes: u64 = 16 + (element_count + aux_values + output_values) * 4; // 102 460
 /// Input element offset of `Q`. Units: elements.
-const q_at: usize = 0;
+const q_at: u32 = 0;
 /// Input element offset of the output gate. Units: elements.
-const gate_at: usize = q_values; // 6 144
+const gate_at: u32 = q_values; // 6 144
 /// Input element offset of `K`. Units: elements.
-const k_at: usize = q_values + gate_values; // 12 288
+const k_at: u32 = q_values + gate_values; // 12 288
 /// Input element offset of `V`. Units: elements.
-const v_at: usize = k_at + kv_values; // 15 872
+const v_at: u32 = k_at + kv_values; // 15 872
 /// Aux offset of `n_kv`, the rows a case reads. Units: values.
-const n_kv_at: usize = 2;
+const n_kv_at: u32 = 2;
 /// Aux offset of `query_pos`. Units: values.
-const query_pos_at: usize = 3;
+const query_pos_at: u32 = 3;
 /// Aux offset of the first mask value. Units: values.
-const mask_at: usize = scalar_count; // 4
+const mask_at: u32 = scalar_count; // 4
 /// The `kq_scale` of `qwen4exp.cpp:838`, `1.0f / sqrtf(256)`. Units: none. Exact in f32: 256 is a
 /// power of two and its square root is 16.
 const kq_scale: f32 = 0.0625;
@@ -141,11 +141,11 @@ const readme_worst_ulp: u32 = 3984;
 
 /// One case of the file, measured from the generated bytes.
 const Case = struct {
-    first_byte: usize,
-    last_byte: usize,
-    n_kv: usize,
-    query_pos: usize,
-    hidden_rows: usize,
+    first_byte: u64,
+    last_byte: u64,
+    n_kv: u32,
+    query_pos: u32,
+    hidden_rows: u32,
 };
 
 /// The three cases in file order: one key at position 0, seven keys at position 6, and seven keys
@@ -204,26 +204,26 @@ comptime {
 }
 
 /// Test helper: the `index`th f32 of `section`, little-endian like every section of this framing.
-fn at(section: []const u8, index: usize) f32 {
+fn at(section: []const u8, index: u32) f32 {
     assert(section.len % 4 == 0); // a section of this framing holds whole f32 values
     assert(index * 4 + 4 <= section.len);
     return @bitCast(std.mem.readInt(u32, section[index * 4 ..][0..4], .little));
 }
 
 /// Test helper: the `index`th f32 of the `case_index`th case's input section.
-fn input_at(case_index: usize, index: usize) f32 {
+fn input_at(case_index: u32, index: u32) f32 {
     assert(index < element_count); // the input section, not the aux section next to it
     return at(attn_bin[cases[case_index].first_byte + 16 ..], index);
 }
 
 /// Test helper: the `index`th f32 of the `case_index`th case's aux section, the four counts first.
-fn aux_at(case_index: usize, index: usize) f32 {
+fn aux_at(case_index: u32, index: u32) f32 {
     assert(index < aux_values); // the aux section, not the output section next to it
     return at(attn_bin[cases[case_index].first_byte + 16 + element_count * 4 ..], index);
 }
 
 /// Test helper: the `index`th f32 of the `case_index`th case's output section.
-fn output_at(case_index: usize, index: usize) f32 {
+fn output_at(case_index: u32, index: u32) f32 {
     assert(index < output_values); // the output section, the last of the case
     const first = cases[case_index].first_byte + 16 + (element_count + aux_values) * 4;
     return at(attn_bin[first..], index);
@@ -231,31 +231,31 @@ fn output_at(case_index: usize, index: usize) f32 {
 
 /// Test helper: the `count` f32 values of the `case_index`th case's input section from `start`, as
 /// the bytes the file holds. One call names one whole operand of the byte map.
-fn input_part(case_index: usize, start: usize, count: usize) []const u8 {
+fn input_part(case_index: u32, start: u32, count: u32) []const u8 {
     assert(start + count <= element_count); // inside the input section, not past its end
     const first = cases[case_index].first_byte + 16 + start * 4;
     return attn_bin[first .. first + count * 4];
 }
 
 /// Test helper: the aux section of the `case_index`th case, as the bytes the file holds.
-fn aux_section(case_index: usize) []const u8 {
+fn aux_section(case_index: u32) []const u8 {
     const first = cases[case_index].first_byte + 16 + element_count * 4;
     assert(first + aux_values * 4 <= attn_bin.len); // the section lies inside the file
     return attn_bin[first .. first + aux_values * 4];
 }
 
 /// Test helper: the output section of the `case_index`th case, as the bytes the file holds.
-fn output_section(case_index: usize) []const u8 {
+fn output_section(case_index: u32) []const u8 {
     const first = cases[case_index].first_byte + 16 + (element_count + aux_values) * 4;
     assert(first + output_values * 4 <= attn_bin.len); // the section lies inside the file
     return attn_bin[first .. first + output_values * 4];
 }
 
 /// Test helper: the `n_kv` a case declares, read from its own aux section. Units: rows.
-fn case_n_kv(case_index: usize) usize {
+fn case_n_kv(case_index: u32) u32 {
     const declared: f32 = aux_at(case_index, n_kv_at);
     assert(declared >= 1 and declared <= @as(f32, @floatFromInt(rows))); // a case reads whole rows
-    const n: usize = @intFromFloat(declared);
+    const n: u32 = @intFromFloat(declared);
     assert(@as(f32, @floatFromInt(n)) == declared); // the count is held exactly
     return n;
 }
@@ -278,9 +278,9 @@ fn exact_values(report: compare.Report, made: []const f32) u32 {
 /// at the one `float` conversion of `:5682-5683`. `core` holds the 256 values and `weights` the
 /// `rows` weights, those past the case's `n_kv` left at zero.
 fn rederive_head(
-    case_index: usize,
-    head: usize,
-    kv_of: usize,
+    case_index: u32,
+    head: u32,
+    kv_of: u32,
     core: []f32,
     weights: []f32,
 ) void {
@@ -293,9 +293,11 @@ fn rederive_head(
     const k_start = k_at + kv_of * rows * head_elements;
     const v_start = v_at + kv_of * rows * head_elements;
     var score: [rows]f32 = undefined;
-    for (0..n_kv) |row| {
+    for (0..n_kv) |r| {
+        const row: u32 = @intCast(r); // the readers of this file take a u32 element index
         var total: f32 = 0;
-        for (0..head_elements) |element| {
+        for (0..head_elements) |e| {
+            const element: u32 = @intCast(e);
             total += input_at(case_index, q_start + element) *
                 input_at(case_index, k_start + row * head_elements + element);
         }
@@ -315,9 +317,11 @@ fn rederive_head(
     assert(sum > 0.0); // the row whose score is the maximum contributes 1.0, so the sum is never 0
     const reciprocal: f32 = @floatCast(1.0 / sum); // the one conversion of ops.cpp:5682-5683
     for (0..n_kv) |row| weights[row] *= reciprocal;
-    for (0..head_elements) |element| {
+    for (0..head_elements) |e| {
+        const element: u32 = @intCast(e); // the readers of this file take a u32 element index
         var total: f32 = 0;
-        for (0..n_kv) |row| {
+        for (0..n_kv) |r| {
+            const row: u32 = @intCast(r);
             total += weights[row] * input_at(case_index, v_start + row * head_elements + element);
         }
         core[element] = total;
@@ -325,14 +329,14 @@ fn rederive_head(
 }
 
 /// Test helper: the KV head of a query head, the mapping the graph is claimed to build.
-fn kv_of_head(head: usize) usize {
+fn kv_of_head(head: u32) u32 {
     assert(head < head_count);
     return head / ratio;
 }
 
 /// Test helper: the KV head mirrored across the group boundary, the wrong mapping the head test
 /// re-derives with. Units: heads.
-fn mirrored_head(head: usize) usize {
+fn mirrored_head(head: u32) u32 {
     assert(head < head_count);
     return kv_head_count - 1 - kv_of_head(head);
 }
@@ -340,13 +344,15 @@ fn mirrored_head(head: usize) usize {
 /// Test helper: the whole op of one case, gated, re-derived in f32. `made` is written in the file's
 /// own element order, head `h` at `h * 256`. The gate step is `qwen4exp.cpp:849-852`:
 /// `out = core * (1 / (1 + expf(-gate)))`.
-fn rederive_case(case_index: usize, kv_of: fn (usize) usize, made: []f32) void {
+fn rederive_case(case_index: u32, kv_of: fn (u32) u32, made: []f32) void {
     assert(made.len == output_values);
     var core: [head_elements]f32 = undefined;
     var weights: [rows]f32 = undefined;
-    for (0..head_count) |head| {
+    for (0..head_count) |h| {
+        const head: u32 = @intCast(h); // the readers of this file take a u32 head index
         rederive_head(case_index, head, kv_of(head), &core, &weights);
-        for (0..head_elements) |element| {
+        for (0..head_elements) |e| {
+            const element: u32 = @intCast(e);
             const index = head * head_elements + element;
             const gate = input_at(case_index, gate_at + index);
             made[index] = core[element] * (1.0 / (1.0 + @exp(-gate)));
@@ -356,18 +362,18 @@ fn rederive_case(case_index: usize, kv_of: fn (usize) usize, made: []f32) void {
 
 test "the dense attention file is three cases of the second framing's fifth kind" {
     var walk = try sample.OpCases.init(attn_bin, attn_op_id);
-    var seen: usize = 0;
+    var seen: u32 = 0;
     while (try walk.next()) |got| : (seen += 1) {
         try expectEqual(attn_op_id, got.op_id);
-        try expectEqual(@as(u32, @intCast(element_count)), got.element_count);
-        try expectEqual(@as(u32, @intCast(aux_values)), got.aux_count);
-        try expectEqual(@as(u32, @intCast(output_values)), got.output_count);
+        try expectEqual(element_count, got.element_count);
+        try expectEqual(aux_values, got.aux_count);
+        try expectEqual(output_values, got.output_count);
         // The three sections tile the case, and the case tiles its slot in the file.
         try expectEqual(@as(u64, element_count) * 4, got.input_bytes);
         try expectEqual(@as(u64, aux_values) * 4, got.aux_bytes);
         try expectEqual(@as(u64, output_values) * 4, got.output_bytes);
         const sections = got.input_bytes + got.aux_bytes + got.output_bytes;
-        try expectEqual(@as(u64, case_bytes - 16), sections);
+        try expectEqual(case_bytes - 16, sections);
         try expectEqualSlices(u8, input_part(seen, 0, element_count), got.input);
         try expectEqualSlices(u8, aux_section(seen), got.aux);
         const declared: f32 = @bitCast(
@@ -377,7 +383,7 @@ test "the dense attention file is three cases of the second framing's fifth kind
         try expectEqualSlices(u8, output_section(seen), got.output);
     }
     try expectEqual(case_count, seen);
-    try expectEqual(@as(usize, 0), walk.rest.len); // the three cases cover the file exactly
+    try expectEqual(@as(u64, 0), walk.rest.len); // the three cases cover the file exactly
 }
 
 /// Test helper: one case header of this framing. The counts are the file's own unless the caller
@@ -423,7 +429,7 @@ test "a header that is not this kind, that is empty, or that is past a limit is
     var cut = try sample.OpCases.init(attn_bin[0 .. attn_bin.len - 1], attn_op_id);
     for (0..2) |_| _ = try cut.next();
     try expectError(error.TruncatedOpCase, cut.next());
-    try expectEqual(@as(usize, 2), cut.walked);
+    try expectEqual(@as(u32, 2), cut.walked);
     // Three cases plus a fourth whole one: the walk hands out three and refuses the fourth by its
     // own count limit, before reading that header. Junk after the third reaches the same refusal.
     var four: [case_bytes * 4]u8 = undefined;
@@ -444,13 +450,13 @@ test "a header that is not this kind, that is empty, or that is past a limit is
 }
 
 test "the byte map puts Q, the gate, K and V at the offsets the README records" {
-    try expectEqual(@as(usize, 0), q_at);
-    try expectEqual(@as(usize, 6144), gate_at);
-    try expectEqual(@as(usize, 12288), k_at);
-    try expectEqual(@as(usize, 15872), v_at);
-    try expectEqual(@as(usize, 19456), element_count);
-    try expectEqual(@as(usize, 11), aux_values);
-    try expectEqual(@as(usize, 6144), output_values);
+    try expectEqual(@as(u32, 0), q_at);
+    try expectEqual(@as(u32, 6144), gate_at);
+    try expectEqual(@as(u32, 12288), k_at);
+    try expectEqual(@as(u32, 15872), v_at);
+    try expectEqual(@as(u32, 19456), element_count);
+    try expectEqual(@as(u32, 11), aux_values);
+    try expectEqual(@as(u32, 6144), output_values);
     // Q of head 23 ends where the gate begins, the gate ends where K begins, and V of KV head 1 row
     // 6 ends where the input section does, so no offset below is off by a head or a row.
     try expectEqual(
@@ -475,7 +481,7 @@ test "the byte map puts Q, the gate, K and V at the offsets the README records"
         input_part(1, k_at + 1 * rows * head_elements, head_elements).ptr,
         input_part(1, k_at, head_elements).ptr + rows * head_elements * 4,
     );
-    try expectEqual(@as(usize, 1024), input_part(1, k_at, head_elements).len);
+    try expectEqual(@as(u64, 1024), input_part(1, k_at, head_elements).len);
     // The aux section sits between the input and output sections of every case, and the mask row
     // starts where the four counts end.
     try expectEqual(
@@ -485,7 +491,8 @@ test "the byte map puts Q, the gate, K and V at the offsets the README records"
 }
 
 test "each case declares the heads, the rows and the position it is run at" {
-    for (cases, 0..) |record, index| {
+    for (cases, 0..) |record, i| {
+        const index: u32 = @intCast(i); // the readers of this file take a u32 case index
         try expectEqual(@as(f32, @floatFromInt(head_count)), aux_at(index, 0));
         try expectEqual(@as(f32, @floatFromInt(kv_head_count)), aux_at(index, 1));
         try expectEqual(@as(f32, @floatFromInt(record.n_kv)), aux_at(index, n_kv_at));
@@ -493,9 +500,9 @@ test "each case declares the heads, the rows and the position it is run at" {
         try expectEqual(record.n_kv, case_n_kv(index));
         // The mask of a case is one value per recorded row, whatever the case reads, and this file
         // hides rows rather than offsetting them: a visible row's mask value is exactly 0.
-        var hidden: usize = 0;
+        var hidden: u32 = 0;
         for (0..rows) |row| {
-            const mask = aux_at(index, mask_at + row);
+            const mask = aux_at(index, @intCast(mask_at + row));
             if (mask == 0) continue;
             try expect(std.math.isInf(mask) and mask < 0);
             hidden += 1;
@@ -503,50 +510,55 @@ test "each case declares the heads, the rows and the position it is run at" {
         try expectEqual(record.hidden_rows, hidden);
         // Every recorded operand is finite, and so is everything the op wrote.
         for (0..kv_values) |element| {
-            try expect(std.math.isFinite(input_at(index, k_at + element)));
-            try expect(std.math.isFinite(input_at(index, v_at + element)));
+            try expect(std.math.isFinite(input_at(index, @intCast(k_at + element))));
+            try expect(std.math.isFinite(input_at(index, @intCast(v_at + element))));
+        }
+        for (0..output_values) |element| {
+            try expect(std.math.isFinite(output_at(index, @intCast(element))));
         }
-        for (0..output_values) |element| try expect(std.math.isFinite(output_at(index, element)));
     }
 }
 
 test "the padding rows of the one-key case are zeros and the case names its own n_kv" {
     // Case 0 records seven rows and reads one, declaring that count itself. Rows 1..6 of both KV
     // heads are zeros, and row 0 of both is not, so the zeros are padding and not the operand.
-    try expectEqual(@as(usize, 1), cases[0].n_kv);
+    try expectEqual(@as(u32, 1), cases[0].n_kv);
     try expectEqual(@as(f32, 1), aux_at(0, n_kv_at));
     for (0..kv_head_count) |kv| {
         for (1..rows) |row| {
             const k_row = k_at + (kv * rows + row) * head_elements;
             const v_row = v_at + (kv * rows + row) * head_elements;
             for (0..head_elements) |element| {
-                try expectEqual(@as(f32, 0), input_at(0, k_row + element));
-                try expectEqual(@as(f32, 0), input_at(0, v_row + element));
+                try expectEqual(@as(f32, 0), input_at(0, @intCast(k_row + element)));
+                try expectEqual(@as(f32, 0), input_at(0, @intCast(v_row + element)));
             }
         }
-        try expect(input_at(0, k_at + kv * rows * head_elements) != 0);
-        try expect(input_at(0, v_at + kv * rows * head_elements) != 0);
+        try expect(input_at(0, @intCast(k_at + kv * rows * head_elements)) != 0);
+        try expect(input_at(0, @intCast(v_at + kv * rows * head_elements)) != 0);
     }
     // The seven-row cases draw every recorded row: the zeros belong to the one-key case alone, so a
     // reader cannot take the padding of one case for the shape of all three.
-    for (1..case_count) |index| {
-        for (0..kv_head_count) |kv| {
-            for (1..rows) |row| {
+    for (1..case_count) |i| {
+        const index: u32 = @intCast(i); // the readers of this file take a u32 case index
+        for (0..kv_head_count) |k| {
+            const kv: u32 = @intCast(k);
+            for (1..rows) |r| {
+                const row: u32 = @intCast(r);
                 try expect(input_at(index, k_at + (kv * rows + row) * head_elements) != 0);
             }
         }
     }
-    try expectEqual(@as(usize, 7), case_n_kv(1));
-    try expectEqual(@as(usize, 7), case_n_kv(2));
+    try expectEqual(@as(u32, 7), case_n_kv(1));
+    try expectEqual(@as(u32, 7), case_n_kv(2));
 }
 
 test "a mask of minus infinity removes its rows from the weights" {
     // Case 2 hides rows 4..6 of its seven. Recomputed, those weights are zero and the visible rows
     // keep a positive weight, and the visible weights are a softmax row that sums to 1.
-    try expectEqual(@as(usize, 3), cases[2].hidden_rows);
+    try expectEqual(@as(u32, 3), cases[2].hidden_rows);
     var core: [head_elements]f32 = undefined;
     var weights: [rows]f32 = undefined;
-    for ([_]usize{ 0, 7, 11, 12, 23 }) |head| {
+    for ([_]u32{ 0, 7, 11, 12, 23 }) |head| {
         rederive_head(2, head, kv_of_head(head), &core, &weights);
         var sum: f32 = 0;
         for (0..4) |row| {
@@ -560,9 +572,11 @@ test "a mask of minus infinity removes its rows from the weights" {
     // operand: each of rows 4..6 of both KV heads has a non-zero element.
     for (0..kv_head_count) |kv| for (4..rows) |row| {
         var drawn = false;
+        const v_base: u32 = @intCast(v_at + (kv * rows + row) * head_elements);
+        const k_base: u32 = @intCast(k_at + (kv * rows + row) * head_elements);
         for (0..head_elements) |element| {
-            if (input_at(2, v_at + (kv * rows + row) * head_elements + element) != 0) drawn = true;
-            if (input_at(2, k_at + (kv * rows + row) * head_elements + element) != 0) drawn = true;
+            if (input_at(2, @intCast(v_base + element)) != 0) drawn = true;
+            if (input_at(2, @intCast(k_base + element)) != 0) drawn = true;
         }
         try expect(drawn);
     };
@@ -587,25 +601,27 @@ test "query head h reads kv head h/12, for every element of that head's output"
     try expectEqual(mirrored_worst_ulp, mirrored.worst_ulp); // pinned to this run's measurement
     try expectEqual(mirrored_worst_index, mirrored.worst_index); // and where that worst sits
     // The group boundary sits between heads 11 and 12, and each group is the whole 12 heads.
-    try expectEqual(@as(usize, 0), kv_of_head(0));
-    try expectEqual(@as(usize, 0), kv_of_head(11));
-    try expectEqual(@as(usize, 1), kv_of_head(12));
-    try expectEqual(@as(usize, 1), kv_of_head(23));
+    try expectEqual(@as(u32, 0), kv_of_head(0));
+    try expectEqual(@as(u32, 0), kv_of_head(11));
+    try expectEqual(@as(u32, 1), kv_of_head(12));
+    try expectEqual(@as(u32, 1), kv_of_head(23));
     // Head by head, every one of the 256 values of a head comes from that head's own KV head: an
     // output vector built half from one group and half from the other would fail here and pass the
     // whole-case loop above.
     var head_core: [head_elements]f32 = undefined;
     var weights: [rows]f32 = undefined;
-    for (0..head_count) |head| {
+    for (0..head_count) |h| {
+        const head: u32 = @intCast(h); // the readers of this file take a u32 head index
         rederive_head(1, head, kv_of_head(head), &head_core, &weights);
         var inside: u32 = 0;
-        for (0..head_elements) |element| {
+        for (0..head_elements) |e| {
+            const element: u32 = @intCast(e);
             const index = head * head_elements + element;
             const gate = input_at(1, gate_at + index);
             const value = head_core[element] * (1.0 / (1.0 + @exp(-gate)));
             if (ulp_difference(value, output_at(1, index)) <= dense_attn_ulp_max) inside += 1;
         }
-        try expectEqual(@as(u32, @intCast(head_elements)), inside);
+        try expectEqual(head_elements, inside);
     }
 }
 
@@ -619,15 +635,17 @@ test "the gate is applied elementwise as sigmoid of the gate value" {
     var gated: [output_values]f32 = undefined;
     var shifted: [output_values]f32 = undefined;
     var nonzero_core: u32 = 0;
-    for (0..head_count) |head| {
+    for (0..head_count) |h| {
+        const head: u32 = @intCast(h); // the readers of this file take a u32 head index
         rederive_head(1, head, kv_of_head(head), &core, &weights);
-        for (0..head_elements) |element| {
+        for (0..head_elements) |e| {
+            const element: u32 = @intCast(e);
             const index = head * head_elements + element;
             if (core[element] != 0) nonzero_core += 1;
             const gate = input_at(1, gate_at + index);
             gated[index] = core[element] * (1.0 / (1.0 + @exp(-gate)));
             const neighbour = head * head_elements + (element + 1) % head_elements;
-            const next = input_at(1, gate_at + neighbour);
+            const next = input_at(1, @intCast(gate_at + neighbour));
             shifted[index] = core[element] * (1.0 / (1.0 + @exp(-next)));
         }
     }
@@ -643,17 +661,18 @@ test "the gate is applied elementwise as sigmoid of the gate value" {
     var gate_low: f32 = input_at(1, gate_at);
     var gate_high: f32 = input_at(1, gate_at);
     for (0..gate_values) |index| {
-        gate_low = @min(gate_low, input_at(1, gate_at + index));
-        gate_high = @max(gate_high, input_at(1, gate_at + index));
+        gate_low = @min(gate_low, input_at(1, @intCast(gate_at + index)));
+        gate_high = @max(gate_high, input_at(1, @intCast(gate_at + index)));
     }
     try expect(gate_high - gate_low > 1);
-    try expectEqual(@as(u32, @intCast(output_values)), nonzero_core);
+    try expectEqual(output_values, nonzero_core);
 }
 
 test "the whole case is recomputed within the recorded ulp difference" {
     var made: [output_values]f32 = undefined;
     var measured: [case_count]u32 = .{ 0, 0, 0 };
-    for (0..case_count) |index| {
+    for (0..case_count) |i| {
+        const index: u32 = @intCast(i); // the readers of this file take a u32 case index
         rederive_case(index, kv_of_head, &made);
         const report = worst_ulp_difference(&made, output_section(index));
         measured[index] = report.worst_ulp;
@@ -693,7 +712,7 @@ test "the report names the first element of a tie for the worst distance" {
 test "the file's three cases disagree with each other" {
     for (0..case_count) |a| {
         for (a + 1..case_count) |b| {
-            const parts = [_]struct { start: usize, count: usize }{
+            const parts = [_]struct { start: u32, count: u32 }{
                 .{ .start = q_at, .count = q_values },
                 .{ .start = gate_at, .count = gate_values },
                 .{ .start = k_at, .count = kv_values },
@@ -702,11 +721,11 @@ test "the file's three cases disagree with each other" {
             for (parts) |part| {
                 try expect(!std.mem.eql(
                     u8,
-                    input_part(a, part.start, part.count),
-                    input_part(b, part.start, part.count),
+                    input_part(@intCast(a), part.start, part.count),
+                    input_part(@intCast(b), part.start, part.count),
                 )); // each operand of one case is drawn on a stream of its own
             }
-            try expect(!std.mem.eql(u8, output_section(a), output_section(b)));
+            try expect(!std.mem.eql(u8, output_section(@intCast(a)), output_section(@intCast(b))));
         }
     }
 }
@@ -720,25 +739,25 @@ const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
 /// declares, in the order the op reads them, KV head `kv` at `kv * n_kv + row` -- which is not the
 /// file's order, where every KV head holds all `rows` recorded rows. `mask` holds one value per row
 /// the case reads. The return is that row count, read from the case's own aux section. Units: rows.
-fn case_operands(case_index: usize, q: []f32, gate: []f32, k: []f32, v: []f32, mask: []f32) usize {
+fn case_operands(case_index: u32, q: []f32, gate: []f32, k: []f32, v: []f32, mask: []f32) u32 {
     assert(q.len == q_values and gate.len == gate_values); // the two full sections of the case
     assert(k.len == kv_values and v.len == kv_values); // a buffer for every recorded row
     assert(mask.len == rows); // one mask value per recorded row, as the file holds them
     const n_kv = case_n_kv(case_index);
     assert(kv_head_count * n_kv * head_elements <= k.len); // the rows the op reads fit the buffer
-    for (0..q_values) |element| q[element] = input_at(case_index, q_at + element);
-    for (0..gate_values) |element| gate[element] = input_at(case_index, gate_at + element);
+    for (0..q_values) |column| q[column] = input_at(case_index, @intCast(q_at + column));
+    for (0..gate_values) |column| gate[column] = input_at(case_index, @intCast(gate_at + column));
     for (0..kv_head_count) |kv| {
         for (0..n_kv) |row| {
             const from = (kv * rows + row) * head_elements; // the file's row of this KV head
             const to = (kv * n_kv + row) * head_elements; // and the op's row of that KV head
             for (0..head_elements) |element| {
-                k[to + element] = input_at(case_index, k_at + from + element);
-                v[to + element] = input_at(case_index, v_at + from + element);
+                k[to + element] = input_at(case_index, @intCast(k_at + from + element));
+                v[to + element] = input_at(case_index, @intCast(v_at + from + element));
             }
         }
     }
-    for (0..n_kv) |row| mask[row] = aux_at(case_index, mask_at + row);
+    for (0..n_kv) |row| mask[row] = aux_at(case_index, @intCast(mask_at + row));
     return n_kv;
 }
 
@@ -765,7 +784,8 @@ test "the area's attention answers each case at the worst that case measures" {
     var scores: [rows]f32 = undefined; // the caller's scratch, wider than any case needs
     var out: [output_values]f32 = undefined;
     var made: [output_values]f32 = undefined;
-    for (0..case_count) |index| {
+    for (0..case_count) |i| {
+        const index: u32 = @intCast(i); // the readers of this file take a u32 case index
         @memset(&out, unwritten); // a slot the op leaves unwritten stays a NaN no core value is
         const n_kv = case_operands(index, &q, &gate, &k, &v, &mask);
         const held = kv_head_count * n_kv * head_elements; // K and V values the case declares
@@ -778,7 +798,7 @@ test "the area's attention answers each case at the worst that case measures" {
             mask[0..n_kv],
             scores[0..rows],
             kq_scale,
-            @intCast(head_elements),
+            head_elements,
         );
         for (out) |value| try expect(std.math.isFinite(value)); // every output slot was written
         rederive_case(index, kv_of_head, &made); // the arithmetic this file already validates
@@ -813,21 +833,25 @@ test "the op reads its group's KV head and nothing behind a mask of minus infini
     var kept: [kv_values]f32 = undefined; // one KV head's worth, to exchange the two with
     const n_kv = case_operands(1, &q, &gate, &k, &v, &mask);
     const held = kv_head_count * n_kv * head_elements; // 3 584 values: this case reads every row
-    try expectEqual(@as(usize, kv_values), held); // so the exchange below moves whole KV heads
+    try expectEqual(kv_values, held); // so the exchange below moves whole KV heads
     @memcpy(&kept, &k);
-    for (0..head_elements) |element| {
-        for (0..n_kv) |row| {
-            const zero: usize = (0 * n_kv + row) * head_elements + element; // KV head 0's cell
-            const one: usize = (1 * n_kv + row) * head_elements + element; // and KV head 1's
+    for (0..head_elements) |column| {
+        const element: u32 = @intCast(column); // the two cells below hold element counts
+        for (0..n_kv) |r| {
+            const row: u32 = @intCast(r);
+            const zero: u32 = (0 * n_kv + row) * head_elements + element; // KV head 0's cell
+            const one: u32 = (1 * n_kv + row) * head_elements + element; // and KV head 1's
             k[one] = kept[zero];
             k[zero] = kept[one];
         }
     }
     @memcpy(&kept, &v);
-    for (0..head_elements) |element| {
-        for (0..n_kv) |row| {
-            const zero: usize = (0 * n_kv + row) * head_elements + element;
-            const one: usize = (1 * n_kv + row) * head_elements + element;
+    for (0..head_elements) |column| {
+        const element: u32 = @intCast(column); // the two cells below hold element counts
+        for (0..n_kv) |r| {
+            const row: u32 = @intCast(r);
+            const zero: u32 = (0 * n_kv + row) * head_elements + element;
+            const one: u32 = (1 * n_kv + row) * head_elements + element;
             v[one] = kept[zero];
             v[zero] = kept[one];
         }
@@ -841,7 +865,7 @@ test "the op reads its group's KV head and nothing behind a mask of minus infini
         mask[0..n_kv],
         scores[0..rows],
         kq_scale,
-        @intCast(head_elements),
+        head_elements,
     );
     const swapped = worst_ulp_difference(&out, output_section(1));
     try expectEqual(mirrored_worst_ulp, swapped.worst_ulp); // the mirror this file measures
@@ -857,8 +881,8 @@ test "the op reads its group's KV head and nothing behind a mask of minus infini
     var v_short: [kv_values]f32 = undefined;
     var mask_short: [rows]f32 = undefined;
     const n_kv2 = case_operands(2, &q, &gate, &k, &v, &mask);
-    try expectEqual(@as(usize, 7), n_kv2);
-    var visible: usize = 0; // the rows of case 2 that no mask hides
+    try expectEqual(@as(u32, 7), n_kv2);
+    var visible: u32 = 0; // the rows of case 2 that no mask hides
     for (0..n_kv2) |row| {
         if (mask[row] != 0) continue;
         for (0..kv_head_count) |kv| {
@@ -872,7 +896,7 @@ test "the op reads its group's KV head and nothing behind a mask of minus infini
         mask_short[visible] = mask[row];
         visible += 1;
     }
-    try expectEqual(@as(usize, 4), visible); // the file hides three of this case's seven
+    try expectEqual(@as(u32, 4), visible); // the file hides three of this case's seven
     for (0..kv_head_count) |kv| for (4..n_kv2) |row| {
         try expect(v[(kv * n_kv2 + row) * head_elements] != 0); // drawn values, not empty rows
     };
@@ -885,7 +909,7 @@ test "the op reads its group's KV head and nothing behind a mask of minus infini
         mask[0..n_kv2],
         scores[0..rows],
         kq_scale,
-        @intCast(head_elements),
+        head_elements,
     );
     @memcpy(&full, &out); // the seven-row answer, the case as recorded
     try attention(
@@ -897,7 +921,7 @@ test "the op reads its group's KV head and nothing behind a mask of minus infini
         mask_short[0..visible],
         scores[0..rows],
         kq_scale,
-        @intCast(head_elements),
+        head_elements,
     );
     try expectEqual(@as(u32, 0), bits_apart(&full, &dropped)); // the hidden rows moved no bit
     const hidden = worst_ulp_difference(&dropped, output_section(2));
@@ -919,7 +943,7 @@ test "the op reads the rows a case declares and not the padding the file records
     var scores: [rows]f32 = undefined;
     var out: [output_values]f32 = undefined;
     const n_kv = case_operands(0, &q, &gate, &k, &v, &mask);
-    try expectEqual(@as(usize, 1), n_kv); // the count the case declares for itself
+    try expectEqual(@as(u32, 1), n_kv); // the count the case declares for itself
     const held = kv_head_count * n_kv * head_elements; // 512 values: one row of each KV head
     try attention(
         out[0..],
@@ -930,7 +954,7 @@ test "the op reads the rows a case declares and not the padding the file records
         mask[0..n_kv],
         scores[0..rows],
         kq_scale,
-        @intCast(head_elements),
+        head_elements,
     );
     const declared = worst_ulp_difference(&out, output_section(0));
     try expectEqual(case_worst_ulp[0], declared.worst_ulp); // the declared count reproduces case 0
@@ -941,8 +965,8 @@ test "the op reads the rows a case declares and not the padding the file records
     // recorded rows -- rows 1..6 of both KV heads, the zeros this case pads with -- copy straight
     // into the buffers `case_operands` filled with the one row the case declares.
     for (0..kv_values) |element| {
-        k[element] = input_at(0, k_at + element);
-        v[element] = input_at(0, v_at + element);
+        k[element] = input_at(0, @intCast(k_at + element));
+        v[element] = input_at(0, @intCast(v_at + element));
     }
     try attention(
         out[0..],
@@ -953,7 +977,7 @@ test "the op reads the rows a case declares and not the padding the file records
         mask[0..rows],
         scores[0..rows],
         kq_scale,
-        @intCast(head_elements),
+        head_elements,
     );
     const padded = worst_ulp_difference(&out, output_section(0));
     try expectEqual(padded_differing_values, padded.differing_elements); // this measurement
```

## Appendix B: `tests/golden/gdn_step_test.zig` — the whole diff, apply with `git apply` (393 lines)

The base file is 681 lines and holds 44 `usize`; after this fence it is 703 lines and holds 0. The three header-bound tests keep their literals (`99_584`, `99_585`, `99_072`, `99_073`, `512`, `513`) untouched.

```diff
diff --git a/tests/golden/gdn_step_test.zig b/tests/golden/gdn_step_test.zig
index 12e88e1..bffd8e1 100644
--- a/tests/golden/gdn_step_test.zig
+++ b/tests/golden/gdn_step_test.zig
@@ -30,31 +30,31 @@ const ops_readme: []const u8 = @embedFile("ops/README.md");
 /// Units: none.
 const gdn_op_id: u32 = ops_table.op_id_of("gdn_step.bin");
 /// Elements of one head, `qwen4exp.ssm.state_size`. Units: elements.
-const head_size: usize = 128;
+const head_size: u32 = 128;
 /// Key heads the file records, the smallest count with a neighbour pair. Units: heads.
-const key_heads: usize = 2;
+const key_heads: u32 = 2;
 /// Value heads the file records, three per key head. Units: heads.
-const value_heads: usize = 6;
+const value_heads: u32 = 6;
 /// Elements of one key-head operand: `q`, and `k`. Units: elements.
-const key_elements: usize = key_heads * head_size; // 256
+const key_elements: u32 = key_heads * head_size; // 256
 /// Elements of `v`. Units: elements.
-const v_elements: usize = value_heads * head_size; // 768
+const v_elements: u32 = value_heads * head_size; // 768
 /// Elements of one value head's state block. Units: elements.
-const state_block_elements: usize = head_size * head_size; // 16 384
+const state_block_elements: u32 = head_size * head_size; // 16 384
 /// Elements of both state sections. Units: elements.
-const state_elements: usize = value_heads * state_block_elements; // 98 304
+const state_elements: u32 = value_heads * state_block_elements; // 98 304
 /// Elements of the input section: q, k, v and the starting state. Units: elements.
-const input_elements: usize = 2 * key_elements + v_elements + state_elements; // 99 584
+const input_elements: u32 = 2 * key_elements + v_elements + state_elements; // 99 584
 /// Values of the aux section: g then beta. Units: values.
-const aux_elements: usize = 2 * value_heads; // 12
+const aux_elements: u32 = 2 * value_heads; // 12
 /// Values of the output section: o and the state after the step. Units: values.
-const output_elements: usize = v_elements + state_elements; // 99 072
+const output_elements: u32 = v_elements + state_elements; // 99 072
 /// Input element offset of the starting state. Units: elements.
-const state_at: usize = 2 * key_elements + v_elements; // 1280
+const state_at: u32 = 2 * key_elements + v_elements; // 1280
 /// Output element offset of the state after the step. Units: elements.
-const state_out_at: usize = v_elements; // 768
+const state_out_at: u32 = v_elements; // 768
 /// Bytes of one case: the header and the three sections. Units: bytes.
-const case_bytes: usize = 16 + (input_elements + aux_elements + output_elements) * 4; // 794 688
+const case_bytes: u64 = 16 + (input_elements + aux_elements + output_elements) * 4; // 794 688
 /// The step scale of delta-net-base.cpp:319, `1/sqrt(head_size)`. Units: none.
 const step_scale: f32 = 0.08838834764831845;
 /// Widest f32 difference the re-derived step may have from the recorded one. Units: ulps. It is
@@ -70,8 +70,8 @@ const file_checksum: u64 = 1_611_768_748_236_928_866;
 
 /// One case of the file, measured from the generated bytes.
 const Case = struct {
-    first_byte: usize,
-    last_byte: usize,
+    first_byte: u64,
+    last_byte: u64,
     input_checksum: u64,
     aux_checksum: u64,
     output_checksum: u64,
@@ -126,26 +126,26 @@ comptime {
 }
 
 /// Test helper: the `index`th f32 of `section`, little-endian like every section of this framing.
-fn at(section: []const u8, index: usize) f32 {
+fn at(section: []const u8, index: u32) f32 {
     assert(section.len % 4 == 0); // a section of this framing holds whole f32 values
     assert(index * 4 + 4 <= section.len);
     return @bitCast(std.mem.readInt(u32, section[index * 4 ..][0..4], .little));
 }
 
 /// Test helper: the `index`th f32 of the `case_index`th case's input section.
-fn input_at(case_index: usize, index: usize) f32 {
+fn input_at(case_index: u32, index: u32) f32 {
     assert(index < input_elements); // the input section, not the aux section next to it
     return at(gdn_step_bin[cases[case_index].first_byte + 16 ..], index);
 }
 
 /// Test helper: the `index`th f32 of the `case_index`th case's aux section, `g` first.
-fn aux_at(case_index: usize, index: usize) f32 {
+fn aux_at(case_index: u32, index: u32) f32 {
     assert(index < aux_elements); // the aux section, not the output section next to it
     return at(gdn_step_bin[cases[case_index].first_byte + 16 + input_elements * 4 ..], index);
 }
 
 /// Test helper: the `index`th value of the `case_index`th case's output section.
-fn output_at(case_index: usize, index: usize) f32 {
+fn output_at(case_index: u32, index: u32) f32 {
     assert(index < output_elements);
     return at(output_section(case_index), index);
 }
@@ -154,9 +154,9 @@ fn output_at(case_index: usize, index: usize) f32 {
 /// `key_of` says which recorded key head the value head reads, which is the mapping under test;
 /// `o_out` and `state_out` are written in the file's own element order.
 fn rederive_head(
-    case_index: usize,
-    head: usize,
-    key_of: usize,
+    case_index: u32,
+    head: u32,
+    key_of: u32,
     o_out: []f32,
     state_out: []f32,
 ) void {
@@ -176,9 +176,11 @@ fn rederive_head(
     // tensor, and `ggml_sum_rows` adds dimension 0 in that order with dst at element
     // `column + head_size*head` (ggml/src/ggml-cpu/ops.cpp:1479-1488), so `column` indexes
     // dimension 1 and `row` dimension 0 of the state.
-    for (0..head_size) |column| {
+    for (0..head_size) |c| {
+        const column: u32 = @intCast(c); // the readers above take a u32 element index
         var total: f32 = 0;
-        for (0..head_size) |row| {
+        for (0..head_size) |r| {
+            const row: u32 = @intCast(r);
             const decayed = input_at(case_index, state_base + row + column * head_size) * decay;
             total += decayed * input_at(case_index, k_base + row);
         }
@@ -186,9 +188,11 @@ fn rederive_head(
     }
     // `add(s, mul(repeat(k), transpose(d)))` of :358-361, then `sum_rows(mul(s, q))` of :365-366
     // with `q` already scaled by `step_scale` at :319-321.
-    for (0..head_size) |column| {
+    for (0..head_size) |c| {
+        const column: u32 = @intCast(c); // the readers above take a u32 element index
         var total: f32 = 0;
-        for (0..head_size) |row| {
+        for (0..head_size) |r| {
+            const row: u32 = @intCast(r);
             const decayed = input_at(case_index, state_base + row + column * head_size) * decay;
             const cell = decayed + input_at(case_index, k_base + row) * sums[column];
             state_out[row + column * head_size] = cell;
@@ -200,11 +204,12 @@ fn rederive_head(
 
 /// Test helper: one case's whole output section, `o` and the state after the step, in the file's
 /// own element order. `made` is written in place; its length is the framing's output count.
-fn rederive_case(case_index: usize, key_of: fn (usize) usize, made: []f32) void {
+fn rederive_case(case_index: u32, key_of: fn (u32) u32, made: []f32) void {
     assert(made.len == output_elements);
     assert(key_of(0) < key_heads and key_of(value_heads - 1) < key_heads); // a recorded head
     var state_out: [state_block_elements]f32 = undefined;
-    for (0..value_heads) |head| {
+    for (0..value_heads) |h| {
+        const head: u32 = @intCast(h); // the readers above take a u32 head index
         var o_out: [head_size]f32 = undefined;
         rederive_head(case_index, head, key_of(head), &o_out, &state_out);
         const state_first = v_elements + head * state_block_elements;
@@ -215,13 +220,13 @@ fn rederive_case(case_index: usize, key_of: fn (usize) usize, made: []f32) void
 
 /// Test helper: the two key-head selectors the mapping test compares: the one the file records,
 /// and the one that swaps each pair of neighbours.
-fn key_head_recorded(head: usize) usize {
+fn key_head_recorded(head: u32) u32 {
     assert(head < value_heads); // a recorded value head of this file
     return head % key_heads;
 }
 
 /// Test helper: the output section of the `case_index`th case, as the bytes the file holds.
-fn output_section(case_index: usize) []const u8 {
+fn output_section(case_index: u32) []const u8 {
     const first = cases[case_index].first_byte + 16 + (input_elements + aux_elements) * 4;
     assert(first + output_elements * 4 <= gdn_step_bin.len); // the section lies inside the file
     return gdn_step_bin[first .. first + output_elements * 4];
@@ -232,9 +237,9 @@ test "the second framing's fourth kind walks two cases that cover the file exact
     for (0..cases.len) |index| {
         const found = try walk.next() orelse return error.TestUnexpectedResult;
         try expectEqual(gdn_op_id, found.op_id);
-        try expectEqual(@as(u32, @intCast(input_elements)), found.element_count);
-        try expectEqual(@as(u32, @intCast(aux_elements)), found.aux_count);
-        try expectEqual(@as(u32, @intCast(output_elements)), found.output_count);
+        try expectEqual(input_elements, found.element_count);
+        try expectEqual(aux_elements, found.aux_count);
+        try expectEqual(output_elements, found.output_count);
         try expectEqual(@as(u64, input_elements * 4), found.input_bytes);
         try expectEqual(@as(u64, aux_elements * 4), found.aux_bytes);
         try expectEqual(@as(u64, output_elements * 4), found.output_bytes);
@@ -291,24 +296,30 @@ test "the two cases' bytes carry the checksums the run measured" {
 test "case 0's starting state is all zeros and case 1's is drawn" {
     // The operand that makes the state update move: a step that left its state alone would copy
     // zeros into the output section and pass on nothing.
-    for (0..value_heads) |head| {
-        var non_zero: usize = 0;
-        for (0..state_block_elements) |element| {
+    for (0..value_heads) |h| {
+        const head: u32 = @intCast(h); // the readers of this file take a u32 element index
+        var non_zero: u32 = 0;
+        for (0..state_block_elements) |column| {
+            const element: u32 = @intCast(column);
             if (input_at(0, state_at + head * state_block_elements + element) != 0) non_zero += 1;
         }
-        try expectEqual(@as(usize, 0), non_zero);
+        try expectEqual(@as(u32, 0), non_zero);
     }
-    for (0..value_heads) |head| {
-        var non_zero: usize = 0;
-        for (0..state_block_elements) |element| {
+    for (0..value_heads) |h| {
+        const head: u32 = @intCast(h); // the readers of this file take a u32 element index
+        var non_zero: u32 = 0;
+        for (0..state_block_elements) |column| {
+            const element: u32 = @intCast(column);
             if (input_at(1, state_at + head * state_block_elements + element) != 0) non_zero += 1;
         }
         assert(non_zero > state_block_elements / 2); // a drawn block is not all zeros
     }
     // And the state after the step of the zero case is not zeros either: the step wrote something.
-    for (0..value_heads) |head| {
-        var non_zero: usize = 0;
-        for (0..state_block_elements) |element| {
+    for (0..value_heads) |h| {
+        const head: u32 = @intCast(h); // the readers of this file take a u32 element index
+        var non_zero: u32 = 0;
+        for (0..state_block_elements) |column| {
+            const element: u32 = @intCast(column);
             const made = output_at(0, state_out_at + head * state_block_elements + element);
             if (made != 0) non_zero += 1;
         }
@@ -319,13 +330,13 @@ test "case 0's starting state is all zeros and case 1's is drawn" {
 test "the recorded q and k heads are unit length and v's are not" {
     // `build_gdn_l2_norm` leaves a vector of length 1, and nothing else in the input section is
     // normalised: the two operands it was applied to are distinguishable from `v` by their length.
-    for ([_]usize{ 0, 1 }) |case_index| {
-        for ([_]usize{ 0, 1 }) |head| {
-            for ([_]usize{ 0, 1 }) |which| {
+    for ([_]u32{ 0, 1 }) |case_index| {
+        for ([_]u32{ 0, 1 }) |head| {
+            for ([_]u32{ 0, 1 }) |which| {
                 const base = which * key_elements + head * head_size;
                 var sum: f32 = 0;
                 for (0..head_size) |element| {
-                    const value = input_at(case_index, base + element);
+                    const value = input_at(case_index, @intCast(base + element));
                     sum += value * value;
                 }
                 assert(@abs(sum - 1) <= 0.000015); // 1.0 within 2^-16, the L2 norm's own slack
@@ -333,7 +344,7 @@ test "the recorded q and k heads are unit length and v's are not" {
         }
         var v_sum: f32 = 0;
         for (0..head_size) |element| {
-            const value = input_at(case_index, 2 * key_elements + element);
+            const value = input_at(case_index, @intCast(2 * key_elements + element));
             v_sum += value * value;
         }
         assert(v_sum > 100); // `v` is drawn in (-8, 8), never normalised
@@ -341,8 +352,9 @@ test "the recorded q and k heads are unit length and v's are not" {
 }
 
 test "both gates lie in the ranges the README records" {
-    for ([_]usize{ 0, 1 }) |case_index| {
-        for (0..value_heads) |head| {
+    for ([_]u32{ 0, 1 }) |case_index| {
+        for (0..value_heads) |h| {
+            const head: u32 = @intCast(h); // the readers of this file take a u32 head index
             assert(value_heads + head < aux_elements); // beta's offset stays inside the aux section
             const gate = aux_at(case_index, head);
             const beta = aux_at(case_index, value_heads + head);
@@ -367,7 +379,8 @@ test "the step re-derived in f32 matches the recorded o and state within gdn_ulp
     const measured_differing = [_]u32{ 645, 20_918 };
     var made: [output_elements]f32 = undefined;
     var measured_worst: u32 = 0;
-    for (0..cases.len) |case_index| {
+    for (0..cases.len) |i| {
+        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
         rederive_case(case_index, key_head_recorded, &made);
         const report = worst_ulp_difference(&made, output_section(case_index));
         if (report.worst_ulp > measured_worst) measured_worst = report.worst_ulp;
@@ -394,13 +407,14 @@ test "the step re-derived in f32 matches the recorded o and state within gdn_ulp
 test "value head h reads recorded key head h mod 2, and a swapped pair moves the output" {
     // The mapping the file's own bytes show, as a table of literals: value heads 1, 3 and 5 read
     // recorded key head 1 and heads 0, 2 and 4 read key head 0.
-    const key_head_of = [_]usize{ 0, 1, 0, 1, 0, 1 };
+    const key_head_of = [_]u32{ 0, 1, 0, 1, 0, 1 };
     assert(key_head_of.len == value_heads); // the table covers every recorded value head
     for (0..value_heads) |head| {
-        try expectEqual(key_head_of[head], key_head_recorded(head));
+        try expectEqual(key_head_of[head], key_head_recorded(@intCast(head)));
     }
-    for ([_]usize{ 0, 1 }) |case_index| {
-        for (0..value_heads) |head| {
+    for ([_]u32{ 0, 1 }) |case_index| {
+        for (0..value_heads) |h| {
+            const head: u32 = @intCast(h); // the helpers of this file take a u32 head index
             var kept: [head_size]f32 = undefined;
             var swapped: [head_size]f32 = undefined;
             var state_kept: [state_block_elements]f32 = undefined;
@@ -408,7 +422,8 @@ test "value head h reads recorded key head h mod 2, and a swapped pair moves the
             rederive_head(case_index, head, key_head_of[head], &kept, &state_kept);
             rederive_head(case_index, head, (head + 1) % key_heads, &swapped, &state_swapped);
             var worst: u32 = 0;
-            for (0..head_size) |column| {
+            for (0..head_size) |c| {
+                const column: u32 = @intCast(c); // the readers of this file take a u32 index
                 const golden = output_at(case_index, head * head_size + column);
                 worst = @max(worst, ulp_difference(kept[column], golden));
             }
@@ -422,7 +437,8 @@ test "value head h reads recorded key head h mod 2, and a swapped pair moves the
             // answer the recorded head's state for either key head.
             var state_worst: u32 = 0;
             var state_swap_apart: u32 = 0;
-            for (0..state_block_elements) |element| {
+            for (0..state_block_elements) |e| {
+                const element: u32 = @intCast(e); // the readers of this file take a u32 index
                 const golden = output_at(case_index, state_out_at + head * state_block_elements +
                     element);
                 state_worst = @max(state_worst, ulp_difference(state_kept[element], golden));
@@ -564,7 +580,7 @@ const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
 /// `v_elements`, `g` and `beta` of `value_heads` each, and `state` of `state_elements`, the
 /// starting state the input section holds.
 fn operands_into(
-    case_index: usize,
+    case_index: u32,
     q: []f32,
     k: []f32,
     v: []f32,
@@ -576,17 +592,21 @@ fn operands_into(
     assert(v.len == v_elements); // `v` follows them
     assert(g.len == value_heads and beta.len == value_heads); // the aux section's two gates
     assert(state.len == state_elements); // and the starting state after `v`
-    for (0..key_elements) |index| {
+    for (0..key_elements) |i| {
+        const index: u32 = @intCast(i); // the readers of this file take a u32 element index
         q[index] = input_at(case_index, index);
         k[index] = input_at(case_index, key_elements + index);
     }
-    for (0..v_elements) |index| {
+    for (0..v_elements) |i| {
+        const index: u32 = @intCast(i);
         v[index] = input_at(case_index, 2 * key_elements + index);
     }
-    for (0..state_elements) |index| {
+    for (0..state_elements) |i| {
+        const index: u32 = @intCast(i);
         state[index] = input_at(case_index, state_at + index);
     }
-    for (0..value_heads) |head| {
+    for (0..value_heads) |h| {
+        const head: u32 = @intCast(h); // the aux section's two gates, one per value head
         g[head] = aux_at(case_index, head); // `g` first in the aux section, then `beta`
         beta[head] = aux_at(case_index, value_heads + head);
     }
@@ -594,11 +614,11 @@ fn operands_into(
 
 /// Test helper: how many of the `values.len` f32 values `values` hold differ, in bits, from the
 /// `values.len` values the `case_index`th case's output section holds from element `first` on.
-fn bits_differing(case_index: usize, first: usize, values: []const f32) u32 {
+fn bits_differing(case_index: u32, first: u32, values: []const f32) u32 {
     assert(first + values.len <= output_elements); // inside that case's output section
     var apart: u32 = 0;
     for (values, 0..) |value, index| {
-        const golden: u32 = @bitCast(output_at(case_index, first + index));
+        const golden: u32 = @bitCast(output_at(case_index, @intCast(first + index)));
         if (golden != @as(u32, @bitCast(value))) apart += 1;
     }
     return apart;
@@ -612,7 +632,8 @@ test "the op of src/ops writes both cases' o and state bit for bit" {
     var beta: [value_heads]f32 = undefined;
     var state: [state_elements]f32 = undefined;
     var out: [v_elements]f32 = undefined;
-    for (0..cases.len) |case_index| {
+    for (0..cases.len) |i| {
+        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
         operands_into(case_index, &q, &k, &v, &g, &beta, &state);
         // The fixture the fold is judged on: the two recorded key vectors of each operand differ,
         // so a step that read the other one cannot answer the same thing.
@@ -642,7 +663,7 @@ test "the op of src/ops writes both cases' o and state bit for bit" {
                     changed += 1;
                 }
             }
-            try expectEqual(@as(u32, state_elements), changed); // every cell decayed
+            try expectEqual(state_elements, changed); // every cell decayed
         }
     }
 }
@@ -655,7 +676,8 @@ test "the op reads its value head's own key head, and the swapped pair moves eve
     var beta: [value_heads]f32 = undefined;
     var state: [state_elements]f32 = undefined;
     var out: [v_elements]f32 = undefined;
-    for (0..cases.len) |case_index| {
+    for (0..cases.len) |i| {
+        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
         operands_into(case_index, &q, &k, &v, &g, &beta, &state);
         // The same two key vectors, in the other order: the op derives `key_heads` from `q.len`,
         // so a swapped pair arrives as an operand of the same shape and value head `h` reaches
@@ -675,7 +697,7 @@ test "the op reads its value head's own key head, and the swapped pair moves eve
         try ops.recurrent_step(out[0..], state[0..], &q, &k, &v, &g, &beta, head_size);
         // Every output value of both cases moves, and so does every cell of both state sections:
         // the fold is not a detail the answer rounds away.
-        try expectEqual(@as(u32, v_elements), bits_differing(case_index, 0, &out));
-        try expectEqual(@as(u32, state_elements), bits_differing(case_index, state_out_at, &state));
+        try expectEqual(v_elements, bits_differing(case_index, 0, &out));
+        try expectEqual(state_elements, bits_differing(case_index, state_out_at, &state));
     }
 }
```

## Appendix C: `tests/golden/hc_mix_test.zig` — the whole diff, apply with `git apply` (420 lines)

The base file is 809 lines and holds 54 `usize`; after this fence it is 827 lines and holds 0. `streams`, `width` and `rank` stay `u32` array lengths, so `[streams]f32` in the derive helpers is unchanged.

```diff
diff --git a/tests/golden/hc_mix_test.zig b/tests/golden/hc_mix_test.zig
index 2d69930..2d884b3 100644
--- a/tests/golden/hc_mix_test.zig
+++ b/tests/golden/hc_mix_test.zig
@@ -31,45 +31,45 @@ const ops_readme: []const u8 = @embedFile("ops/README.md");
 /// The case kind this file is named for, the sixth of the second framing. Units: none.
 const hc_op_id: u32 = sample.op_id_hc_mix;
 /// Hyper-connection streams of each case, `qwen4exp.hyper_connection.count`. Units: streams.
-const streams: usize = 4;
+const streams: u32 = 4;
 /// Width of one stream, `embedding_length`. Units: elements.
-const width: usize = 2560;
+const width: u32 = 2560;
 /// Elements of all four streams, `hc_dim` of `build_hc_mix`. Units: elements.
-const dim: usize = streams * width; // 10 240
+const dim: u32 = streams * width; // 10 240
 /// Rank of the two projections, `qwen4exp.hyper_connection.low_rank`. Units: elements.
-const rank: usize = 320;
+const rank: u32 = 320;
 /// Values of one case's aux section. Units: values.
-const aux_elements: usize = 5;
+const aux_elements: u32 = 5;
 /// Cases of the file, `sample.op_case_count`. Units: cases.
-const case_count: usize = 2;
+const case_count: u32 = 2;
 
 /// Input element offsets: the streams, then the gamma row, then case 0's block output and the
 /// residual streams the combine adds to. Units: elements.
-const gamma_at: usize = dim; // 10 240
-const block_at: usize = 2 * dim; // 20 480
-const residual_at: usize = 2 * dim + width; // 23 040
+const gamma_at: u32 = dim; // 10 240
+const block_at: u32 = 2 * dim; // 20 480
+const residual_at: u32 = 2 * dim + width; // 23 040
 /// Elements of each case's input section; case 1 stops after the gamma row. Units: elements.
-const mix_input_elements: usize = residual_at + dim; // 33 280
-const head_input_elements: usize = 2 * dim; // 20 480
+const mix_input_elements: u32 = residual_at + dim; // 33 280
+const head_input_elements: u32 = 2 * dim; // 20 480
 
 /// Output element offsets: the normed streams, the down-projection's result `lo`, the
 /// up-projection's result (the gate), the `silu` of `lo/4`, the mixed stream, and case 0's inject
 /// row and combined streams. Units: elements.
-const lo_at: usize = dim; // 10 240
-const gate_at: usize = dim + rank; // 10 560
-const silu_at: usize = gate_at + dim; // 20 800
-const mixed_at: usize = silu_at + rank; // 21 120
-const inject_at: usize = mixed_at + width; // 23 680
-const combine_at: usize = inject_at + streams; // 23 684
+const lo_at: u32 = dim; // 10 240
+const gate_at: u32 = dim + rank; // 10 560
+const silu_at: u32 = gate_at + dim; // 20 800
+const mixed_at: u32 = silu_at + rank; // 21 120
+const inject_at: u32 = mixed_at + width; // 23 680
+const combine_at: u32 = inject_at + streams; // 23 684
 /// Elements of each case's output section. Units: elements.
-const head_output_elements: usize = mixed_at + width; // 23 680
-const mix_output_elements: usize = combine_at + dim; // 33 924
+const head_output_elements: u32 = mixed_at + width; // 23 680
+const mix_output_elements: u32 = combine_at + dim; // 33 924
 
 /// Bytes of each case: its header and its three sections. Units: bytes.
-const mix_case_bytes: usize = 16 + (mix_input_elements + aux_elements + mix_output_elements) * 4;
-const head_case_bytes: usize = 16 + (head_input_elements + aux_elements + head_output_elements) * 4;
+const mix_case_bytes: u64 = 16 + (mix_input_elements + aux_elements + mix_output_elements) * 4;
+const head_case_bytes: u64 = 16 + (head_input_elements + aux_elements + head_output_elements) * 4;
 /// Bytes of the whole file. Units: bytes.
-const file_bytes: usize = mix_case_bytes + head_case_bytes;
+const file_bytes: u64 = mix_case_bytes + head_case_bytes;
 
 /// Widest f32 difference the re-derived steps may have from the recorded ones. Units: ulps. It is
 /// the worst the two cases measure, and it is reached in the mixed stream: there four gated values
@@ -101,10 +101,10 @@ const combine_weight_differing: u32 = 10_240;
 
 /// One case of the file, measured from the generated bytes.
 const Case = struct {
-    first_byte: usize,
-    last_byte: usize,
-    input_elements: usize,
-    output_elements: usize,
+    first_byte: u64,
+    last_byte: u64,
+    input_elements: u32,
+    output_elements: u32,
     input_checksum: u64,
     aux_checksum: u64,
     output_checksum: u64,
@@ -180,7 +180,7 @@ comptime {
 }
 
 /// Test helper: the `index`th f32 of `section`, little-endian like every section of this framing.
-fn at(section: []const u8, index: usize) f32 {
+fn at(section: []const u8, index: u32) f32 {
     assert(section.len % 4 == 0); // a section of this framing holds whole f32 values
     assert(index * 4 + 4 <= section.len);
     return @bitCast(std.mem.readInt(u32, section[index * 4 ..][0..4], .little));
@@ -193,23 +193,23 @@ fn at(section: []const u8, index: usize) f32 {
 /// copy below is the input that would notice a section read at the wrong width.
 fn f32_values(bytes: []const u8, values: []f32) void {
     assert(bytes.len == values.len * 4); // one f32 per four bytes, and no tail between sections
-    for (values, 0..) |*value, index| value.* = at(bytes, index);
+    for (values, 0..) |*value, index| value.* = at(bytes, @intCast(index));
 }
 
 /// Test helper: the `index`th f32 of the `case_index`th case's input section.
-fn input_at(case_index: usize, index: usize) f32 {
+fn input_at(case_index: u32, index: u32) f32 {
     assert(index < cases[case_index].input_elements); // that case's input, not its aux section
     return at(section_of(case_index, .input), index);
 }
 
 /// Test helper: the `index`th f32 of the `case_index`th case's aux section.
-fn aux_at(case_index: usize, index: usize) f32 {
+fn aux_at(case_index: u32, index: u32) f32 {
     assert(index < aux_elements); // five values, whatever the case's two sections hold
     return at(section_of(case_index, .aux), index);
 }
 
 /// Test helper: the `index`th f32 of the `case_index`th case's output section.
-fn output_at(case_index: usize, index: usize) f32 {
+fn output_at(case_index: u32, index: u32) f32 {
     assert(index < cases[case_index].output_elements);
     return at(section_of(case_index, .output), index);
 }
@@ -218,11 +218,11 @@ fn output_at(case_index: usize, index: usize) f32 {
 const Section = enum { input, aux, output };
 
 /// Test helper: the `which` section of the `case_index`th case, as the bytes the file holds.
-fn section_of(case_index: usize, which: Section) []const u8 {
+fn section_of(case_index: u32, which: Section) []const u8 {
     assert(case_index < case_count);
     const input = cases[case_index].input_elements * 4;
     const first = cases[case_index].first_byte + 16 + switch (which) {
-        .input => @as(usize, 0),
+        .input => @as(u32, 0),
         .aux => input,
         .output => input + aux_elements * 4,
     };
@@ -253,15 +253,15 @@ fn bits_differing(made: []const f32, golden: []const u8) u32 {
 
 /// One case's shape, as its aux section records it.
 const Shape = struct {
-    streams: usize, // the aux section's first value
-    width: usize, // its second
-    rank: usize, // its third
+    streams: u32, // the aux section's first value
+    width: u32, // its second
+    rank: u32, // its third
     epsilon: f32, // its fourth, the RMSNorm epsilon
     inject: bool, // its fifth: does this case have an inject and a combine at all
 };
 
 /// Test helper: the `case_index`th case's aux section, read as the five values of its shape.
-fn shape_of(case_index: usize) Shape {
+fn shape_of(case_index: u32) Shape {
     const shape = Shape{
         .streams = @intFromFloat(aux_at(case_index, 0)),
         .width = @intFromFloat(aux_at(case_index, 1)),
@@ -277,10 +277,11 @@ fn shape_of(case_index: usize) Shape {
 
 /// Test helper: the reciprocal rms scale of one stream of `case_index`, a sum over that stream's
 /// own `width` squares and nothing else -- the grouping under test.
-fn rms_scale(case_index: usize, stream: usize) f32 {
+fn rms_scale(case_index: u32, stream: u32) f32 {
     assert(stream < streams);
     var sum: f32 = 0;
-    for (0..width) |element| {
+    for (0..width) |column| {
+        const element: u32 = @intCast(column); // the helpers below take a u32 element index
         const value = input_at(case_index, stream * width + element);
         sum += value * value;
     }
@@ -290,7 +291,7 @@ fn rms_scale(case_index: usize, stream: usize) f32 {
 }
 
 /// Test helper: the grouped norm of one element of one stream, scaled by the recorded gamma row.
-fn derive_xn(case_index: usize, stream: usize, element: usize, scale: f32) f32 {
+fn derive_xn(case_index: u32, stream: u32, element: u32, scale: f32) f32 {
     assert(stream < streams and element < width);
     const gamma = input_at(case_index, gamma_at + stream * width + element);
     assert(std.math.isFinite(gamma)); // the row is the model's own weights, not a drawn NaN
@@ -299,7 +300,7 @@ fn derive_xn(case_index: usize, stream: usize, element: usize, scale: f32) f32 {
 
 /// Test helper: the case's `silu` step, `x / (1 + exp(-x))` of the down-projection's result divided
 /// by the stream count -- `ggml_scale(lo, 1/hc)` then `ggml_silu` in the graph.
-fn derive_silu(case_index: usize, index: usize) f32 {
+fn derive_silu(case_index: u32, index: u32) f32 {
     assert(index < rank); // one entry per rank element, not per stream element
     const scaled = output_at(case_index, lo_at + index) / @as(f32, @floatFromInt(streams));
     return scaled / (1.0 + @exp(-scaled));
@@ -307,10 +308,11 @@ fn derive_silu(case_index: usize, index: usize) f32 {
 
 /// Test helper: the mixed stream of one element, in the order `build_hc_mix` adds the four streams:
 /// stream 0 first, then 1, 2 and 3, with the division by the stream count once at the end.
-fn derive_mixed(case_index: usize, element: usize, scales: [streams]f32) f32 {
+fn derive_mixed(case_index: u32, element: u32, scales: [streams]f32) f32 {
     assert(element < width);
     var total: f32 = 0;
-    for (0..streams) |stream| {
+    for (0..streams) |s| {
+        const stream: u32 = @intCast(s); // the helpers below take a u32 stream index
         const gated = derive_xn(case_index, stream, element, scales[stream]) *
             sigmoid(output_at(case_index, gate_at + stream * width + element));
         total += gated; // stream by stream, the order the graph's four `ggml_add` nodes give
@@ -321,7 +323,7 @@ fn derive_mixed(case_index: usize, element: usize, scales: [streams]f32) f32 {
 
 /// Test helper: the combine of one element of one stream: the residual, plus the block output
 /// scaled by that stream's `2 * sigmoid(inject / streams)`.
-fn derive_combine(case_index: usize, stream: usize, element: usize) f32 {
+fn derive_combine(case_index: u32, stream: u32, element: u32) f32 {
     assert(stream < streams and element < width);
     assert(cases[case_index].output_elements == mix_output_elements); // only the mix case combines
     const weight = 2.0 * sigmoid(
@@ -338,10 +340,10 @@ fn sigmoid(x: f32) f32 {
 }
 
 /// Test helper: the four rms scales of one case, one per stream.
-fn scales_of(case_index: usize) [streams]f32 {
+fn scales_of(case_index: u32) [streams]f32 {
     var scales: [streams]f32 = undefined;
     for (0..streams) |stream| {
-        scales[stream] = rms_scale(case_index, stream);
+        scales[stream] = rms_scale(case_index, @intCast(stream));
         assert(std.math.isFinite(scales[stream]) and scales[stream] > 0);
     }
     return scales;
@@ -433,11 +435,14 @@ test "the aux sections name both shapes and only case 0 has an inject" {
 }
 
 test "the normed streams are the grouped rms norm times the recorded gamma row" {
-    for (0..case_count) |case_index| {
+    for (0..case_count) |i| {
+        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
         var made: [dim]f32 = @splat(unwritten);
         const scales = scales_of(case_index);
-        for (0..streams) |stream| {
-            for (0..width) |element| {
+        for (0..streams) |s| {
+            const stream: u32 = @intCast(s);
+            for (0..width) |column| {
+                const element: u32 = @intCast(column);
                 const slot = stream * width + element;
                 made[slot] = derive_xn(case_index, stream, element, scales[stream]);
             }
@@ -455,9 +460,11 @@ test "the normed streams are the grouped rms norm times the recorded gamma row"
 }
 
 test "the gamma row is the model's norm row and is not a row of ones" {
-    for (0..case_count) |case_index| {
+    for (0..case_count) |i| {
+        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
         var not_one: u32 = 0;
-        for (0..dim) |index| {
+        for (0..dim) |column| {
+            const index: u32 = @intCast(column);
             if (input_at(case_index, gamma_at + index) != 1.0) not_one += 1;
         }
         // The converter folds each gamma to `1 + w`, so a row of ones would make the scale step a
@@ -470,9 +477,10 @@ test "the gamma row is the model's norm row and is not a row of ones" {
 }
 
 test "the recorded silu is the silu of the down-projection's result divided by the streams" {
-    for (0..case_count) |case_index| {
+    for (0..case_count) |i| {
+        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
         var made: [rank]f32 = @splat(unwritten);
-        for (0..rank) |index| made[index] = derive_silu(case_index, index);
+        for (0..rank) |index| made[index] = derive_silu(case_index, @intCast(index));
         const golden = section_of(case_index, .output)[silu_at * 4 ..][0 .. rank * 4];
         const report = worst_ulp_difference(&made, golden);
         try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
@@ -481,7 +489,7 @@ test "the recorded silu is the silu of the down-projection's result divided by t
         // division by the stream count is a step the bytes pin, not a rounding.
         var raw: [rank]f32 = @splat(unwritten);
         for (0..rank) |index| {
-            const x = output_at(case_index, lo_at + index);
+            const x = output_at(case_index, @intCast(lo_at + index));
             raw[index] = x / (1.0 + @exp(-x));
         }
         try expectEqual(silu_step_differing, bits_differing(&raw, golden));
@@ -489,10 +497,13 @@ test "the recorded silu is the silu of the down-projection's result divided by t
 }
 
 test "the mixed stream is the gated mean of the four streams in the graph's own order" {
-    for (0..case_count) |case_index| {
+    for (0..case_count) |i| {
+        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
         const scales = scales_of(case_index);
         var made: [width]f32 = @splat(unwritten);
-        for (0..width) |element| made[element] = derive_mixed(case_index, element, scales);
+        for (0..width) |element| {
+            made[element] = derive_mixed(case_index, @intCast(element), scales);
+        }
         const golden = section_of(case_index, .output)[mixed_at * 4 ..][0 .. width * 4];
         const report = worst_ulp_difference(&made, golden);
         try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
@@ -501,7 +512,7 @@ test "the mixed stream is the gated mean of the four streams in the graph's own
         // different sum, and the count of elements it moves pins that order in the bytes.
         var divided: [width]f32 = @splat(unwritten);
         for (0..width) |element| {
-            divided[element] = derive_mixed_divided_first(case_index, element, scales);
+            divided[element] = derive_mixed_divided_first(case_index, @intCast(element), scales);
         }
         try expectEqual(divided_first_differing[case_index], bits_differing(&divided, golden));
     }
@@ -509,10 +520,11 @@ test "the mixed stream is the gated mean of the four streams in the graph's own
 
 /// Test helper: the same mean as `derive_mixed` with the division by the stream count applied to
 /// each stream instead of once to the sum. The graph does not do this; the test above pins that.
-fn derive_mixed_divided_first(case_index: usize, element: usize, scales: [streams]f32) f32 {
+fn derive_mixed_divided_first(case_index: u32, element: u32, scales: [streams]f32) f32 {
     assert(element < width);
     var total: f32 = 0;
-    for (0..streams) |stream| {
+    for (0..streams) |s| {
+        const stream: u32 = @intCast(s); // the helpers below take a u32 stream index
         const gated = derive_xn(case_index, stream, element, scales[stream]) *
             sigmoid(output_at(case_index, gate_at + stream * width + element));
         total += gated / @as(f32, @floatFromInt(streams));
@@ -536,8 +548,10 @@ test "the final mixer's case has no inject row and no combined streams" {
 
 test "the combined streams add the scaled block output to each residual stream" {
     var made: [dim]f32 = @splat(unwritten);
-    for (0..streams) |stream| {
-        for (0..width) |element| {
+    for (0..streams) |s| {
+        const stream: u32 = @intCast(s); // the helpers of this file take a u32 stream index
+        for (0..width) |column| {
+            const element: u32 = @intCast(column);
             made[stream * width + element] = derive_combine(0, stream, element);
         }
     }
@@ -548,11 +562,13 @@ test "the combined streams add the scaled block output to each residual stream"
     // The weight is `2 * sigmoid(inject/4)` per stream, not `sigmoid(2*inject/4)` and not the same
     // weight for all four streams: each of those reads a different row of the output section.
     var halved: [dim]f32 = @splat(unwritten);
-    for (0..streams) |stream| {
+    for (0..streams) |s| {
+        const stream: u32 = @intCast(s);
         const weight = sigmoid(
             2.0 * output_at(0, inject_at + stream) / @as(f32, @floatFromInt(streams)),
         );
-        for (0..width) |element| {
+        for (0..width) |column| {
+            const element: u32 = @intCast(column);
             halved[stream * width + element] = input_at(0, residual_at + stream * width + element) +
                 input_at(0, block_at + element) * weight;
         }
@@ -566,9 +582,9 @@ test "every recorded value of both cases is finite and inside the ranges the REA
     var finite: u32 = 0;
     for (cases, 0..) |item, case_index| {
         for ([_]Section{ .input, .aux, .output }) |which| {
-            const section = section_of(case_index, which);
+            const section = section_of(@intCast(case_index), which);
             for (0..section.len / 4) |index| {
-                const value = at(section, index);
+                const value = at(section, @intCast(index));
                 assert(std.math.isFinite(value)); // no NaN and no infinity anywhere in the file
                 finite += 1;
                 assert(finite <= item.last_byte - item.first_byte); // one value per four bytes
@@ -584,7 +600,7 @@ test "every recorded value of both cases is finite and inside the ranges the REA
     var strict: u32 = 0;
     for (0..case_count) |case_index| {
         for (0..dim) |index| {
-            const gate = sigmoid(output_at(case_index, gate_at + index));
+            const gate = sigmoid(output_at(@intCast(case_index), @intCast(gate_at + index)));
             if (gate > 0 and gate < 1) strict += 1;
         }
     }
@@ -676,11 +692,12 @@ fn check_stage(stage: u32, case_index: u32, made: []const f32, golden: []const u
 }
 
 test "the four ops of src/ops/hyper.zig reproduce every recorded stage of both cases" {
-    for (0..case_count) |case_index| {
+    for (0..case_count) |i| {
+        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
         const in = section_of(case_index, .input);
         const out = section_of(case_index, .output);
         const shape = shape_of(case_index);
-        const hc: u32 = @intCast(shape.streams); // the op takes the count the case records
+        const hc: u32 = shape.streams; // the op takes the count the case records
         var streams_in: [dim]f32 = @splat(unwritten); // the four drawn streams
         var gamma: [dim]f32 = @splat(unwritten); // the folded `1 + w` norm row
         var lo: [rank]f32 = @splat(unwritten); // the down-projection's recorded result
@@ -695,13 +712,13 @@ test "the four ops of src/ops/hyper.zig reproduce every recorded stage of both c
         // boundaries of the ops.
         var xn: [dim]f32 = @splat(unwritten); // the product's normed streams
         try ops.grouped_norm(xn[0..], streams_in[0..], gamma[0..], shape.epsilon, hc);
-        try check_stage(0, @intCast(case_index), xn[0..], out[0 .. dim * 4]);
+        try check_stage(0, case_index, xn[0..], out[0 .. dim * 4]);
         var act: [rank]f32 = @splat(unwritten); // the product's activated low-rank row
         try ops.low_rank_activation(act[0..], lo[0..], hc);
-        try check_stage(1, @intCast(case_index), act[0..], out[silu_at * 4 ..][0 .. rank * 4]);
+        try check_stage(1, case_index, act[0..], out[silu_at * 4 ..][0 .. rank * 4]);
         var mixed: [width]f32 = @splat(unwritten); // the product's mixed stream
         try ops.gate_and_mean(mixed[0..], xn[0..], gate[0..], hc);
-        try check_stage(2, @intCast(case_index), mixed[0..], out[mixed_at * 4 ..][0 .. width * 4]);
+        try check_stage(2, case_index, mixed[0..], out[mixed_at * 4 ..][0 .. width * 4]);
         if (case_index == 1) {
             // The final mixer records no inject row and no combined streams, so there is no stage 3
             // to compare: `shape_of` is what says so, and the section ends at the mixed stream.
@@ -718,7 +735,7 @@ test "the four ops of src/ops/hyper.zig reproduce every recorded stage of both c
         var combined: [dim]f32 = @splat(unwritten); // the product's combined streams
         try ops.combine(combined[0..], residual[0..], block[0..], inject[0..], hc);
         const combine_golden = out[combine_at * 4 ..][0 .. dim * 4]; // the recorded combine
-        try check_stage(3, @intCast(case_index), combined[0..], combine_golden);
+        try check_stage(3, case_index, combined[0..], combine_golden);
     }
 }
 
@@ -759,7 +776,8 @@ test "an all-zero inject makes the product combine a plain residual add" {
 }
 
 test "four equal recorded streams mix to that stream gated" {
-    for (0..case_count) |case_index| {
+    for (0..case_count) |i| {
+        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
         const out = section_of(case_index, .output);
         var streams_in: [dim]f32 = @splat(unwritten); // the four drawn streams
         var gamma: [dim]f32 = @splat(unwritten); // the folded `1 + w` norm row
```
