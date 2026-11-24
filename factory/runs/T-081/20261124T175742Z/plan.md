PLAN
## T-081: DeltaNet causal conv1d reference op

The sixth M2 reference op. Plan for T-081; every number below was measured in this session on a
scratch copy of the task base (`$TMPDIR/work`, four files changed), not estimated.

## 1. Goal

Add `src/ops/conv1d.zig`: one token of the DeltaNet causal depthwise conv1d, every channel of one
head at once — each channel dots its `taps`-wide window (its `taps - 1` state columns, oldest first,
then the new token) with its own kernel row, writes one `f32` output, and leaves in place the state
the next token reads (window columns 1 to `taps - 1`). Then run both cases of
`tests/golden/ops/conv1d.bin` through that op and compare its 128 outputs and its 384 state words
with the recorded bytes bit for bit.

## 2. Assumptions

- The kernel width is an argument (`taps: u32`) capped by a named maximum
  `pub const kernel_taps_max: u32 = 16` (units: taps per channel). The model's 4 is a metadata value
  (`qwen4exp.ssm.conv_kernel`, `src/models/qwen4exp.cpp:33` reads it into `ssm_d_conv`), and the
  `ops` area sits below `model`, so it arrives as an argument — the same shape `src/ops/rope.zig`
  uses for its own model parameters. 16 leaves room for the largest conv kernel in the family the
  README records (4) without being unbounded.
- Only the width is an error (`error.KernelWidthInvalid`, the op's whole inferred error set). The
  task says the length agreement is *asserted*: a wrong length is a programmer bug in the caller
  that assembled the slices, not input the op can price. So `state`, `token`, `kernel` and `out`
  lengths are checked with `assert`, and a width of `0` is refused *before* `taps - 1` is taken, so
  the u32 subtraction cannot underflow.
- One flat buffer per role, the layout the golden record and `ggml_ssm_conv` use: `state` is
  `channels * (taps - 1)` f32 values, channel fastest, oldest column first; `kernel` is
  `channels * taps` f32, channel fastest with that channel's taps fastest (`blk.0.ssm_conv1d.weight`
  has ne `{4, 10240}`, so ne[0] is the tap count); `token` and `out` are `channels` f32 each. The
  state is updated in place — the buffer the caller hands in is the buffer the next token reads,
  which is what `build_conv_state_at` (`src/models/qwen4exp.cpp:1169-1179`) copies for the next step.
- The sum is `f32`, in tap order `0 .. taps - 1`, no wider accumulator and no fused dot:
  `float sumf = 0.0f` at `ggml/src/ggml-cpu/ops.cpp:9744`, one `sumf += s[i0 + i1*ncs] * c[i0 +
  i1*nc]` per tap at :9748, `x[i1] = sumf` at :9750, and the comment at :9743 says ggml keeps that
  loop precisely because `ggml_vec_dot_f32`'s sum is in double precision. Test 3 in §7 pins that
  this file's answer is the f32 one.
- No activation: `ggml_ssm_conv` writes none and the model applies `ggml_silu` three lines later
  (`src/models/qwen4exp.cpp:923`). The op does not reach `silu`.
- The golden test module gets the `ops` module, and its name `quant` is served by the *ops* area
  root (because `sample.zig` and `compare.zig` `@import("quant")` and Zig roots one file in one
  module). `tests/golden/conv1d_test.zig` is currently the only golden op test that never calls the
  product op; acceptance needs the *op's* bytes, so this task wires it like `rope_tests`.
- No model or CLI wiring: `src/model/`, `src/cli/`, `src/main.zig` and `src/models/` stay untouched
  (M2 keeps collecting reference ops; the caller comes later).

## 3. Files

Line counts are `wc -l` before and after; `+n −m` is the output of `git diff --numstat` between the
task base and the scratch tree that produced Appendices A–D.

| file | change | purpose |
| --- | --- | --- |
| `src/ops/conv1d.zig` | new, 0 → 209 lines (`+209 −0`) | the op (`conv1d`, `kernel_taps_max`) and its 5 unit tests. Whole file in Appendix A. |
| `src/ops.zig` | 43 → 46 lines (`+3 −0`) | area root: import `ops/conv1d.zig`, re-export `conv1d`, name the file in the area block. Whole file in Appendix D. |
| `tests/golden/conv1d_test.zig` | 532 → 681 lines (`+150 −1`) | the existing record checks, plus `split`/`recorded`/`unwritten` and 4 tests that hand both cases to `ops.conv1d`. Whole file in Appendix B. |
| `build.zig` | 210 → 216 lines (`+7 −1`) | `conv1d_tests` gains `addImport("ops", ops_module)`, and its `quant` name comes from `ops_module`. Whole file in Appendix C. |

Product code changed: 209 + 3 = 212 lines (`src/ops/conv1d.zig`, `src/ops.zig`); the rest is test
and build wiring. Nothing else in `src/`, `tests/`, `bench/`, `build.zig.zon` changes.

## 4. Design

### 4.1 Constants (`src/ops/conv1d.zig`, container scope)

| name | type and value | units | read by |
| --- | --- | --- | --- |
| `kernel_taps_max` | `pub const … : u32 = 16` | taps per channel | the guard in `conv1d` (Appendix A line 60), and the caller that reads the width out of metadata |
| `unwritten` | `const … : f32 = @bitCast(@as(u32, 0xFFFF_FFFF))` | an f32 quiet NaN | the 5 unit tests only: a prefill no fixture sum can produce |
| `taps_model` | `const … : u32 = 4` | taps per channel, the model's `qwen4exp.ssm.conv_kernel` | the unit tests, so the width they hand the op is named |

`tests/golden/conv1d_test.zig` gains one container constant: `state_values: u64 = 384` (state
columns × channels, 3 × 128), pinned in that file's `comptime` block by
`assert(state_values == channel_count * state_columns);` and in the same block by
`assert(taps == sample.op_aux_count_max / channel_count);` — the second ties the width handed to the
op (4) to the case's own recorded counts (512 kernel values over 128 channels), two sources, and it
is what kills a `state_values` limit mutant: the array then has 385 words and `conv1d`'s own
`state.len == channels * state_columns` assert fires.

### 4.2 The op

```zig
pub fn conv1d(out: []f32, state: []f32, token: []const f32, kernel: []const f32, taps: u32) !void
```

Error set is inferred and is exactly `error{KernelWidthInvalid}`: Appendix A line 189 is an
exhaustive `catch |err| switch (err) { error.KernelWidthInvalid => {} }` on a call to `conv1d`, and
it compiles in the scratch tree, so the inferred set has that one member and no other. Do not write
an explicit `error{KernelWidthInvalid}!void`: the inferred set is what that switch measures.

Derived quantities (Appendix A lines 61-62), all explicitly sized:

- `channels: u64 = @intCast(out.len)` — one output value and one token value per channel.
- `state_columns: u64 = taps - 1` — the columns one channel's state holds; `1` or more, because the
  guard ran first.
- per channel (lines 68-69): `state_base: u64 = channel * state_columns`, `tap_base: u64 = channel *
  @as(u64, taps)`.

Preconditions, checked before any length is derived from `taps`:

- `if (taps == 0 or taps > kernel_taps_max) return error.KernelWidthInvalid;` (line 60). Both sides
  are pinned by name: 16 accepted, 17 refused, 1 accepted, 0 refused (§7 test 4).

Postconditions on the lengths (lines 63-65) — three `assert`s, the agreement the task asks for:

- `assert(@as(u64, token.len) == channels);`
- `assert(@as(u64, state.len) == channels * state_columns);`
- `assert(@as(u64, kernel.len) == channels * taps);`

Invariant during the channel loop: channel `j` reads `state[state_base .. state_base +
state_columns]`, `token[j]` and `kernel[tap_base .. tap_base + taps]`, and writes `out[j]` and only
those `state` words — that is the depthwise property, `s[i0 + i1*ncs] * c[i0 + i1*nc]`
(`ggml/src/ggml-cpu/ops.cpp:9748`) pairs channel `i1` with kernel row `i1` and nothing else. §7
test 5 pins it with a channel whose kernel row and state are all zeros.

The arithmetic (lines 70-75): `var sum: f32 = 0`, then `state[state_base + column] * kernel[tap_base
+ column]` for `column` in `0 .. state_columns`, then `token[channel] * kernel[tap_base +
state_columns]` — the token is tap `taps - 1`, the newest of the window. Tap order and `f32` are the
gate; §7 test 3 separates them from an `f64` accumulator and from the reverse order by one ulp.

The state roll (lines 79-85), the postcondition the task names ("the state the next token reads,
columns 1 to 3"): for each column in `0 .. state_columns`, `next` is `state[state_base + column +
1]` when `column + 1 < state_columns` and `token[channel]` for the last column, then
`state[state_base + column] = next`. Reading forward and writing backwards-one-slot-later means each
value is read before the write that replaces it, so no scratch space is needed; the newest column has
no column after it and takes the token. For the model's 4 taps that is `state[3j] = old[1]`,
`state[3j+1] = old[2]`, `state[3j+2] = token[j]`, which is the window's `4j+1 .. 4j+3` the README
records.

No postcondition `assert` is added inside the loop: an assert that repeats the two lines above it
cannot fail, and the tree's `no-vacuous-asserts` gate fails on a new one. The postconditions of the
roll are pinned where they are observable — §7 tests 1, 2 and 5 read the state words back, and §7
test 7 compares all 384 of them, per case, against the record's bytes.

### 4.3 Golden-test helpers (`tests/golden/conv1d_test.zig`, `/// Test helper:` bodies)

- `fn split(window: []const f32, state: []f32, token: []f32) void` (Appendix B lines 111-124) — three asserts (the window's
  length, the state's, the token's) then the copy: `state[j * 3 + c] = window[j * 4 + c]` for `c` in
  `0..3`, `token[j] = window[j * 4 + 3]`. It states the layout `conv1d` reads, so a band or order
  change in the helper shows up as a failed comparison against the record.
- `fn recorded(number: u64, channel: u64) u32` (Appendix B lines 126-129) — the word of case `number`'s output section for
  `channel`, i.e. `word(section(number, 16 + window_bytes + kernel_bytes, output_bytes), channel)`.
  One line of arithmetic over constants the file already pins; it carries no assert of its own, and
  §7 test 6 is what prices it.
- `const unwritten = compare.unwritten;` — the same prefill `rope_test.zig:72` and
  `moe_router_test.zig:47` alias, reached by the relative `@import("compare.zig")`. Every recorded
  word of both cases is a small finite f32, so an output slot the op left alone keeps this NaN and
  counts as a difference.

`build.zig`: the `conv1d_tests` module gains `addImport("ops", ops_module)` and its `quant` name
switches from `quant_module` to `ops_module` (Appendix C lines 213-214). Do not add `ops` while
keeping `quant_module`: `src/gguf/tensor_type.zig` is re-exported by both area roots, and Zig fails
`file exists in modules 'quant' and 'ops'`. `router_tests` (`build.zig:186-199`) and `rope_tests`
(`build.zig:176-184`) already take the name `quant` from `ops_module` for that reason.

## 5. Template

- `src/ops/swiglu.zig` — the file shape of an op: a `//!` header that cites the ggml lines its
  arithmetic copies, the `pub fn`, then the `// Tests` divider. Its `kernel`-shaped reasoning about
  which ggml variant produced the golden bytes is what §7 test 3 does for the conv sum.
- `src/ops/rope.zig` (`mrope`, lines 53-118) — an op whose sizes come from the caller and are
  asserted inside, and whose header cites `src/models/qwen4exp.cpp:31`; the citation style
  (`src/models/qwen4exp.cpp:920`) is already used there.
- `tests/golden/rope_test.zig` — the golden test that runs the product op: `const ops =
  @import("ops")`, `const unwritten = compare.unwritten` (line 72), a prefill the op must overwrite,
  and a count of the slots that differ from the record. §7 tests 6 and 7 copy that shape with
  bit-exactness instead of ulps, because this conv is a plain float loop.
- `build.zig:176-184` (`rope_tests`) — the wiring to copy verbatim in shape.

Sketch of the two new golden assertions (the full measured code is Appendix B lines 373-392):

```zig
var made: [channel_count]f32 = @splat(unwritten);
try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
var moved: u64 = 0;
for (0..channel_count) |channel| {
    if (recorded(number, channel) != @as(u32, @bitCast(made[channel]))) moved += 1;
}
try std.testing.expectEqual(@as(u64, 0), moved); // 128 channels, every bit equal
```

## 6. Steps

Every `Check:` below was run in the scratch tree that holds Appendices A–D; the number after `→` is
what it printed there.

1. Create `src/ops/conv1d.zig` with exactly the bytes of Appendix A.
   Check: `wc -l src/ops/conv1d.zig` → `209`.
2. Replace `src/ops.zig` with Appendix D (three added lines: the module `@import`, `pub const
   conv1d = conv1d_module.conv1d;`, and `_ = @import("ops/conv1d.zig");` in the area `test` block).
   Check: `wc -l src/ops.zig` → `46`; `grep -c 'ops/conv1d.zig' src/ops.zig` → `2`.
3. Replace `build.zig` with Appendix C (five comment lines above `const conv1d_tests = b.addTest(.{`,
   and `conv1d_tests.root_module.addImport("quant", quant_module);` replaced by the two `ops_module`
   lines).
   Check: `wc -l build.zig` → `216`; `grep -n 'conv1d_tests.root_module.addImport' build.zig` →
   `213:…addImport("ops", ops_module);` and `214:…addImport("quant", ops_module);`.
4. Replace `tests/golden/conv1d_test.zig` with Appendix B (the header sentence, two new `@import`s,
   one new constant, two new `comptime` asserts, three helpers, four tests; nothing the file already
   asserted is removed or reworded beyond that header sentence).
   Check: `wc -l tests/golden/conv1d_test.zig` → `681`;
   `grep -c '^test ' tests/golden/conv1d_test.zig` → `22`.
5. `zig fmt --check src tests build.zig` → exit 0, no output. (Appendices A–D are already `zig fmt`
   clean; if `zig fmt` changes a line, the paste drifted.)
6. `zig build test` → exit 0. Note: this tree's test binaries write to stderr, so the build prints a
   `failed command: … --listen=-` line and `expected 1, found 2` from a `tests/golden/sample.zig`
   case; that pair appears in the task base too and the step still exits 0. Read the exit code, and
   `grep -c '^error:' <log>` for a new failure.
7. `fitness/run.sh . "$TMPDIR/fit"` → `### Fitness: all gates pass`, exit 0. Measured on the scratch
   tree with `FITNESS_FUZZ_LIMIT=20000`; the round runs the default 50K.

## 7. Tests

Nine new `test` declarations: five in `src/ops/conv1d.zig` (lines 95-209 of Appendix A), four in
`tests/golden/conv1d_test.zig` (lines 373-487 of Appendix B). Every literal below is what the scratch
run measured.

1. `the state after two steps holds the last three columns of that channel` — the task's own case.
   One channel's state `1, 2, 3`, two tokens `4` then `5`; the kernel rows of the two channels
   differ (channel 1's is reversed), so a channel that read another channel's row answers something
   else. Step 1: `out[0] == 49` (`1*1 + 2*2 + 3*4 + 4*8`), `out[1] == 26` (`1*8 + 2*4 + 3*2 + 4*1`),
   `state[0] == 2` (the oldest left the window) and `state[2] == 4` (the token took the newest
   column). Step 2: the state is `3, 4, 5` — `state[0] == 3`, `state[1] == 4`, `state[2] == 5` —
   the last three of `1..5`, and channel 1 rolls the same way (`state[3] == 3`, `state[5] == 5`);
   the answers move with the window: `out[0] == 64`, `out[1] == 41`. A state written in the other
   direction, or rolled before the dot, fails the `49`/`26` pair as well as the state words.
2. `a one-hot kernel copies the matching column of the window` — the task's own case. Kernel rows
   `1,0,0,0` and `0,0,0,1` over state `1,2,3` and tokens `4`, `7`: `out[0] == 1` (tap 0 is the
   *oldest* state column) and `out[1] == 7` (tap 3 is that channel's own token — channel 1's, not
   channel 0's). The roll happens even though two columns were never read: `state[0] == 2`,
   `state[2] == 4`, `state[5] == 7`.
3. `the sum is f32 in tap order, not wider and not reversed` — negative space for the accumulator.
   State `1e8, 10, 10` and token `10`, all four taps 1: the f32 running total is `100000024`, bits
   `0x4CBE_BC23`, for both channels. A wider accumulator (`1.0e8 + 10.0 + 10.0 + 10.0` in `f64`,
   narrowed once) is `100000032`, bits `0x4CBE_BC24`, and `wider - out[0] == 8` is one ulp of `1e8`.
   The reverse tap order adds the three 10s first and lands on `0x4CBE_BC24` too, so both mutations
   of the sum are one assert away. (`1e8` is exact in f32 and its ulp there is 8.)
4. `a kernel width outside the named maximum is refused, at both sides` — the width guard, pinned at
   its bounds with literals, never `kernel_taps_max + 1` (a limit mutant moves a literal and its
   guard together). `16` taps is accepted: 15 state columns holding `1..15` plus a token of `4`, all
   taps 1, gives `out[0] == 124` (`1+…+15 = 120`, plus 4) and `wide_state[0] == 2` after the roll.
   `1` tap is accepted: a channel then owns no state column (`var no_columns: [0]f32 = .{}`) and
   `out[0] == 12` (`4 * 3`). `0` and `17` both answer `error.KernelWidthInvalid`, and after those
   two refusals `out[0]` is still `12` — a refusal writes nothing. The width literals 16 and 17 are
   what kill a `limit` mutant of `kernel_taps_max`: at 15 the `16` call fails the guard, at 17 the
   `17` call stops answering the error. The final line is the exhaustive `switch` that pins the
   single-member error set.
5. `a step over no channels writes nothing around them` — the empty-input case, at the entry the
   guard reaches: `out[0..0]` with three empty buffers and `taps_model` returns normally and leaves
   the neighbour word `guard[0]` at the `unwritten` pattern (`0xFFFF_FFFF` read back as u32), so the
   zero-channel step wrote nothing around it. Then the depthwise claim with a channel of nothing:
   rows `1,1,1,1` and `5,5,5,5`, state `1,2,3,0,0,0`, tokens `4,0` → `out[0] == 10` (`1+2+3+4`),
   `out[1] == 0`, and channel 1's own state words stay zero (`state[3] == 0`, `state[5] == 0`).
6. `the op writes every output the two cases record, bit for bit` — both cases of
   `conv1d.bin`: fill the window and kernel sections, `split` them, prefill `made` with
   `compare.unwritten`, call `ops.conv1d(…, @intCast(taps))`, and count the channels whose bits
   differ from `recorded(number, channel)`: `expectEqual(@as(u64, 0), moved)` for each case, 128
   channels each. Case 0 is the all-zero starting state the task's acceptance names, and it is the
   first iteration of the loop.
7. `the state the op leaves is every channel's window without its oldest column` — the in-place
   update, against the record: after the call, all `384` state words of each case equal the window
   words at `4 * j + 1`, `4 * j + 2`, `4 * j + 3` (`expectEqual(@as(u64, state_values), kept)`).
   Then case 0's shape pins the direction of the roll: `head_zero == 128` (its two oldest columns
   still hold the zero bits they came with) and `tail_is_token == 128` (its newest column holds that
   channel's token word and that word is non-zero). A state left where it was fails `tail_is_token`;
   a state shifted the other way (columns 0..2) fails `kept` for case 1.
8. `a state read one column late answers nothing the record holds` — negative space for the band:
   case 1 with each channel's state gathered as columns 1..3 (the token's own column included, the
   oldest dropped) and the token passed as usual. Measured: `0` of 128 channels agree with the
   record. Together with test 7 this pins the band at both edges, so an off-by-one in the state's
   window offset is caught in either direction.
9. `a kernel row read in the other tap order answers nothing the record holds` — negative space for
   the tap order: both cases with every channel's four taps reversed (window and state keep their
   order). Measured: `0` of 128 for each case.

Coverage of every guard the change adds, and the input that separates it from the weakened guard.
These are design arguments, not measured kills: `fitness/mutate.sh` records only the counts (§8),
never which test failed for which mutant, so a survivor in the round is a hole in one of the
sentences below rather than an unmeasured case.

- `taps == 0` — test 4's `0` case; dropping the disjunct panics on `taps - 1` underflow rather than
  returning.
- `taps > kernel_taps_max` — test 4's `16`/`17` pair separates `>` from `>=` and from a moved bound.
- `or` to `and` — test 4's `0` case: the underflow panic fails the test binary.
- guard deleted — test 4's `17` case then reaches the length asserts (`kernel.len != channels * 17`)
  and panics.
- the three length asserts — Appendix B's calls pass lengths the `comptime` block ties to the
  record, so a `state_values` limit mutant makes `conv1d`'s own `state.len == channels *
  state_columns` fire (test 6/7 panic); test 5 is the one input where `channels == 0` and every
  length is 0, which is also what kills a mutant that moved the `state_columns` derivation.
- `column + 1 < state_columns` — test 1 (a state read after the roll) and §7 test 7's `kept`/
  `tail_is_token` counts: `<=` puts the previous column's value in the newest slot instead of the
  token, `+` → `-` underflows at `column == 0`.
- `out[channel] = sum` deleted — the `unwritten` NaN stays and test 6's `moved` becomes 128.
- any operand swap in the dot (`tap_base + column` → `tap_base`, `state_base + column` →
  `state_base + column + 1`) — test 1's weighted rows answer 49/26 only for the exact pairing, and
  tests 8 and 9 pin the same pairing against the record.

## 8. Fitness risks

Baseline measured in this session on the task base (`fitness/run.sh`, `fitness/history.jsonl` last
row T-080 agrees): `tests 357`, `loc 18951`, `assert_density 2.0095238095238095`,
`fn_lines_max 65`, `line_length_max 100`, `usize_count 0`, `files 48`, `functions 269`.

Measured on the scratch tree after Appendices A–D, `fitness/run.sh` printed `### Fitness: all gates
pass` (exit 0), with these values: `files 49`, `functions 272`, `tests 366`, `loc 19313`,
`fn_lines_max 65`, `line_length_max 100`, `asserts 436`, `assert_density 2.018867924528302`,
`density_functions 212`, `usize_count 0`, `allocation_sites 3`, `vacuous_asserts 0`,
`layer_violations 0`, `import_cycles 0`, `unreferenced_files 0`, `unregistered_files 0`,
`fuzz_tests 6`, `fuzz_ok 1`, `inspect_real_ok 1`, `todo_count 0`, `history_refs 0`,
`unbounded_loops 0`, `swallowed_errors 0`, `parse_errors 0`, `recursive_fns 0`, `dependencies 0`,
`build_ok 1`, `test_ok 1`, `fmt_ok 1`. `fuzz_edges` was 817 there against 842 before; it tracks the
corpus in the Zig cache (and the scratch run used `FITNESS_FUZZ_LIMIT=20000`), so it is excluded
from the prediction below.

Risks, in the order a change breaks them:

- `registered-files` / `referenced-files`: `src/ops/conv1d.zig` is imported, re-exported and named
  in `src/ops.zig`'s area block (Appendix D lines 28, 37, 45), and it is reached from `build.zig`
  through the `ops` module the `conv1d_tests` target now imports. A new op file that is only
  `@import`ed at module scope but not named in that block fails the gate; measured 0 and 0.
- `tests-never-shrink`: 357 → 366. Do not delete or merge one of the record's 18 existing tests in
  `conv1d_test.zig` to "make room"; Appendix B keeps all of them.
- `no-vacuous-asserts`: the 3 asserts in `conv1d` are three *different* length relations, and the
  golden file's 2 new `comptime` asserts compare `state_values` and `taps` against quantities from
  other sources (`channel_count * state_columns`, `sample.op_aux_count_max / channel_count`). Measured
  `vacuous_asserts 0`. The trap in this file is a postcondition assert over the state the roll just
  wrote — §4.2 says not to add one.
- `assertion-density` (gate `>= 2`, fixed at 2.0): the new code raises it to 2.0189; do not add
  restated asserts to push it higher.
- `line-length` (gate `<= 100`): the longest line of the new code is exactly 100 columns (Appendix A
  line 19, and Appendix B line 90 in the existing text). Do not reflow Appendix A's `//!` prose or
  the test literals — the tree maximum stays 100.
- `function-length`: `conv1d` is 35 lines with 3 asserts; the tree maximum stays 65
  (`src/ops/rope.zig:mrope`). Splitting the roll into a helper would add a function for no gate.
- `explicit-int-sizes` (`usize_count` `no_increase`): every counter, index and offset in the new code
  is `u64` (or `u32` for `taps`, with `@intCast` at the slice-length boundary), so `usize_count`
  stays 0. An early version of this op used `usize` in 5 places and raised the metric.
- `layering` / `import_cycles`: `src/ops/conv1d.zig` imports only `std`. It takes the width and the
  slices as arguments, so it does not reach `model`, and the area order stays clean.
- The module graph: `conv1d_tests` must take `quant` from `ops_module`, not both modules — Zig
  errors `file exists in modules 'quant' and 'ops'` for `src/gguf/tensor_type.zig`, which both roots
  re-export. Measured: the wiring in Appendix C compiles and runs.
- Golden files: `tests/golden/ops/conv1d.bin` and `tests/golden/ops/README.md` do not change, so the
  mutation pass plants no `golden-byte` mutants here, and `tests/golden/gen/ops.c` stays untouched.
- Mutation pass, measured in this session on a git commit pair of the same four-file diff (base
  commit of the task base, then Appendices A–D committed): `fitness/mutate.sh <tree> out HEAD~1`
  printed `### Mutation: 30 of 30 mutants killed (lines changed since `HEAD~1`)`, `3 did not compile
  and count for nothing; 93 s.`, `No mutant survived.`, exit 0 — `mutants_generated 33`,
  `mutants_invalid 3`, `mutants_planted 30`, `mutants_killed 30`, `mutants_survived 0`,
  `mutants_equivalent 0`. So this diff needs no `tests/equivalent_mutants.jsonl` line, and the
  planted set is the `conv1d` body and container constants of Appendix A, the three added lines of
  Appendix D, `state_values` in Appendix B, and nothing in Appendix C (a `build.zig` line is not a
  `src/` or `tests/` line). It runs in 93 s because the diff is small; the round runs it again with
  the task base as its own base revision.
- `zig build test` noise: the tree already prints `expected 1, found 2` and one
  `failed command: … --listen=-` line at exit 0. Do not "fix" it; it is not this change's, and the
  gate reads the exit code.

```fitness-prediction
{"files": 49, "functions": 272, "tests": 366, "loc": 19313, "fn_lines_max": 65, "line_length_max": 100, "asserts": 436, "assert_density": 2.018867924528302, "density_functions": 212, "recursive_fns": 0, "usize_count": 0, "todo_count": 0, "history_refs": 0, "parse_errors": 0, "unbounded_loops": 0, "swallowed_errors": 0, "allocation_sites": 3, "vacuous_asserts": 0, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "alloc_untested_files": 0, "fuzz_tests": 6, "unreferenced_files": 0, "unregistered_files": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "dependencies": 0, "inspect_real_ok": 1, "mutation_ok": 1, "fuzz_ok": 1, "mutants_planted": 30, "mutants_killed": 30, "mutants_survived": 0, "mutants_equivalent": 0, "mutation_score": 1}
```

## 9. Out of scope

- No golden bytes: `tests/golden/ops/conv1d.bin`, `tests/golden/gen/ops.c` and
  `tests/golden/ops/README.md` stay byte for byte as they are. The record is the measuring
  instrument; the op is what moves to it.
- No model wiring: `src/model/`, `src/models/`, `src/cli/`, `src/main.zig`, and the recurrent-state
  buffers of the DeltaNet layer stay untouched. No `ssm_d_conv` read from GGUF metadata in this task
  — the width is an argument.
- No `silu`, no conv over more than the channels the caller hands, no multi-token step, no batching,
  no allocation, no SIMD: the op steps one token over the channels its slices describe.
- No new `build.zig` test step and no new module: only the two `addImport` lines of Appendix C.
- Do not run a mutation pass over the whole tree; that is the round's job, and it is the 900 s stall.
- `tests/equivalent_mutants.jsonl` is not part of this change.

## Appendix A: `src/ops/conv1d.zig`, the whole file as the scratch tree holds it (209 lines)

Create this file with exactly these bytes. `zig fmt --check` passes on it; the analyzer
reports 210 lines (its own count, one past the last newline), 5 `test` declarations, 100 as its
longest line, and no `usize`.

```zig
//! The causal conv1d of the DeltaNet recurrent path: one token through the depthwise conv that
//! `build_conv_state_at` wraps around `ggml_ssm_conv` (the state built at
//! `src/models/qwen4exp.cpp:1131-1183`, the node created by the call at :920). Every channel keeps
//! its own `taps - 1` columns of past tokens; a step lays the new token's column after them, dots
//! those `taps` values with that channel's kernel row, and leaves the state the next token reads:
//! the window's columns 1 to `taps - 1`, the token's own column last. The conv is depthwise -
//! channel `j` is dotted with kernel row `j` and with no other channel's values,
//! `s[i0 + i1*ncs] * c[i0 + i1*nc]` at `ggml/src/ggml-cpu/ops.cpp:9748` - so one call steps every
//! channel of one head at once, which is the shape of the two cases of
//! `tests/golden/ops/conv1d.bin`. No activation is applied here: the model reaches `ggml_silu`
//! three lines after the conv (`src/models/qwen4exp.cpp:923`), and that is a different op.
//!
//! The sum is `f32`, in tap order 0 to `taps - 1`, exactly as
//! `ggml_compute_forward_ssm_conv_f32` keeps it: `float sumf = 0.0f` at
//! `ggml/src/ggml-cpu/ops.cpp:9744`, one `sumf += s[...] * c[...]` per tap at :9748, and
//! `x[i1] = sumf` at :9750. The line above that loop says why the kernel does not use
//! `ggml_vec_dot_f32`: "its sum is in double precision" (:9743). A wider accumulator is therefore
//! not the arithmetic of the goldens, and neither is the other tap order: both move the sum of the
//! third test's row by one ulp of 1e8, where this file's answer is that row's f32 sum in tap order.

const std = @import("std");
const assert = std.debug.assert;

/// The widest kernel this op accepts. Units: taps per channel. The model's value is 4,
/// `qwen4exp.ssm.conv_kernel`, which `tests/golden/ops/README.md` records and
/// `src/models/qwen4exp.cpp:33` reads into `ssm_d_conv`; it arrives as an argument because this
/// area sits below `model`, so the metadata field that holds it is the caller's to read. The guard
/// in `conv1d` runs before any length is derived from the width, so a metadata value of 4 000 000
/// 000 is refused rather than deciding how many columns one channel's state holds.
pub const kernel_taps_max: u32 = 16;

/// One token of the depthwise causal conv, over every channel at once, with no allocation.
///
/// `state` is the state before the step and, when the call returns, the state the next token
/// reads: `out.len` channels of `taps - 1` columns each, oldest column first, channel fastest, so
/// channel `j` holds its columns at `j * (taps - 1)` through `j * (taps - 1) + taps - 2`. On
/// return those columns are the window's columns 1 to `taps - 1`: every past column moved one slot
/// towards the past, and `token[j]` took the newest slot. That is the tail `ggml_view_3d` and
/// `ggml_cont` of `src/models/qwen4exp.cpp:1167-1179` copy for the next token.
///
/// `token` is the new token's value for every channel, `kernel` the kernel rows of the same
/// channels - `taps` taps per channel in tap order, channel fastest, the layout of
/// `blk.0.ssm_conv1d.weight`, whose ne[0] is the tap count - and `out` receives one f32 value per
/// channel: the dot of that channel's window (its `taps - 1` state columns, then its own token
/// value) with its kernel row. A channel reads nothing outside its own window and its own kernel
/// row, so the op is causal: no value written after this token reaches this output.
///
/// The four lengths have to agree, and they are asserted: one output per channel, one channel per
/// token value, `taps - 1` state columns and `taps` kernel taps per channel. A kernel width outside
/// `1 ... kernel_taps_max` is answered as `KernelWidthInvalid` instead of asserted, because `taps`
/// is a number the caller reads out of metadata: the guard comes first, before `taps - 1` is
/// taken, so a width of 0 cannot underflow it.
pub fn conv1d(
    out: []f32,
    state: []f32,
    token: []const f32,
    kernel: []const f32,
    taps: u32,
) !void {
    if (taps == 0 or taps > kernel_taps_max) return error.KernelWidthInvalid;
    const channels: u64 = @intCast(out.len); // one output value and one token value per channel
    const state_columns: u64 = taps - 1; // the columns one channel's state holds, 1 or more
    assert(@as(u64, token.len) == channels); // every channel of the token is a channel of `out`
    assert(@as(u64, state.len) == channels * state_columns); // `taps - 1` columns for each of them
    assert(@as(u64, kernel.len) == channels * taps); // and `taps` taps for each, that channel's row

    for (0..channels) |channel| {
        const state_base: u64 = channel * state_columns; // the channel's own state columns
        const tap_base: u64 = channel * @as(u64, taps); // and its own row of taps
        var sum: f32 = 0; // ggml's `float sumf = 0.0f` (ggml-cpu/ops.cpp:9744)
        for (0..state_columns) |column| {
            sum += state[state_base + column] * kernel[tap_base + column];
        }
        sum += token[channel] * kernel[tap_base + state_columns]; // the token is the newest tap
        out[channel] = sum; // the f32 sum in tap order (ggml-cpu/ops.cpp:9750)
        // The state the next token reads is the window's columns 1 to `taps - 1`: every column
        // moves one slot towards the past, so working upwards reads each one before the write that
        // replaces it, and the newest slot, which has no column after it, takes the token's value.
        for (0..state_columns) |column| {
            const next: f32 = if (column + 1 < state_columns)
                state[state_base + column + 1]
            else
                token[channel];
            state[state_base + column] = next;
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no sum of the fixtures below can produce: every value they hold is a small integer or
/// 1e8, so a slot still carrying this pattern (a quiet NaN) was never written by the op.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

const taps_model: u32 = 4; // the model's `qwen4exp.ssm.conv_kernel`

test "the state after two steps holds the last three columns of that channel" {
    // One channel's history, oldest first: the state 1, 2, 3 then two tokens, 4 then 5. After the
    // two steps the state holds 3, 4, 5: the last three of 1, 2, 3, 4, 5, the oldest dropped and
    // every survivor one slot older. Channel 1 carries the reversed kernel row, so a channel that
    // read another channel's row would answer something else.
    const kernel: [8]f32 = .{ 1, 2, 4, 8, 8, 4, 2, 1 };
    var state: [6]f32 = .{ 1, 2, 3, 1, 2, 3 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 4, 4 }, &kernel, taps_model);
    // Each tap carries its own weight, so the four sources are named by their products:
    // 1*1 + 2*2 + 3*4 + 4*8 for channel 0, and 1*8 + 2*4 + 3*2 + 4*1 for channel 1.
    try std.testing.expectEqual(@as(f32, 49), out[0]);
    try std.testing.expectEqual(@as(f32, 26), out[1]);
    try std.testing.expectEqual(@as(f32, 2), state[0]); // 1 gone, 2 now the oldest column
    try std.testing.expectEqual(@as(f32, 4), state[2]); // the first token in the newest slot

    try conv1d(out[0..], state[0..], &.{ 5, 5 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(f32, 3), state[0]); // 2 left the window, 3 is the oldest now
    try std.testing.expectEqual(@as(f32, 4), state[1]);
    try std.testing.expectEqual(@as(f32, 5), state[2]); // the second token in the newest slot
    try std.testing.expectEqual(@as(f32, 3), state[3]); // channel 1 rolls the same way
    try std.testing.expectEqual(@as(f32, 5), state[5]);
    // And the answers move with the window: 2*1 + 3*2 + 4*4 + 5*8 for channel 0.
    try std.testing.expectEqual(@as(f32, 64), out[0]);
    try std.testing.expectEqual(@as(f32, 41), out[1]);
}

test "a one-hot kernel copies the matching column of the window" {
    // Channel 0 reads tap 0 and channel 1 tap 3, of a state 1, 2, 3 and tokens 4 and 7. A
    // channel's window is its state's three columns then its own token, so the two copies name the
    // tap order: tap 0 is the oldest state column and tap 3 the token's own column, and no other
    // value of the window reaches the output.
    const kernel: [8]f32 = .{ 1, 0, 0, 0, 0, 0, 0, 1 };
    var state: [6]f32 = .{ 1, 2, 3, 1, 2, 3 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 4, 7 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(f32, 1), out[0]); // tap 0, the oldest state column
    try std.testing.expectEqual(@as(f32, 7), out[1]); // tap 3, this channel's own token
    // The same step rolls the state even though the kernel ignored two of its columns: the roll is
    // not a side effect of the taps that were read.
    try std.testing.expectEqual(@as(f32, 2), state[0]); // channel 0's state after the roll
    try std.testing.expectEqual(@as(f32, 4), state[2]); // its newest column is its token
    try std.testing.expectEqual(@as(f32, 7), state[5]); // channel 1's is its own token, not 4
}

test "the sum is f32 in tap order, not wider and not reversed" {
    // 1e8 has an ulp of 8 there, so the f32 running total absorbs what it can: 1e8 + 10 is
    // 100000008, + 10 is 100000016 (2 of the 8 lost), + 10 is 100000024 (2 more lost). A wider
    // accumulator narrows once, at the end, to 100000032, and the reverse tap order adds the three
    // 10s first and reaches the same 100000032. Both are 8 from this op's answer.
    const kernel: [8]f32 = @splat(1);
    var state: [6]f32 = .{ 1.0e8, 10, 10, 1.0e8, 10, 10 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 10, 10 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(u32, 0x4CBE_BC23), @as(u32, @bitCast(out[0]))); // 100000024
    try std.testing.expectEqual(@as(u32, 0x4CBE_BC23), @as(u32, @bitCast(out[1])));
    const wider: f32 = @floatCast(1.0e8 + 10.0 + 10.0 + 10.0); // f64 all the way, one narrowing
    try std.testing.expectEqual(@as(u32, 0x4CBE_BC24), @as(u32, @bitCast(wider))); // 100000032
    try std.testing.expectEqual(@as(f32, 8), wider - out[0]); // one ulp of 1e8 apart
}

test "a kernel width outside the named maximum is refused, at both sides" {
    var state: [3]f32 = .{ 1, 2, 3 }; // handed to a refusal, so it is never written
    const token: [1]f32 = .{4};
    var out: [1]f32 = @splat(unwritten);
    // The named maximum exactly: 16 taps means 15 state columns holding 1 to 15, and the token's
    // own column, all dotted with ones. 120 is 1 + ... + 15, and the token's value adds 4. Then 17
    // taps is refused, so the bound is the number this file names and not one above it.
    const wide_kernel: [16]f32 = @splat(1);
    var wide_state: [15]f32 = undefined;
    for (0..15) |column| wide_state[column] = @floatFromInt(column + 1);
    try conv1d(out[0..1], wide_state[0..], token[0..1], wide_kernel[0..16], 16);
    try std.testing.expectEqual(@as(f32, 124), out[0]);
    try std.testing.expectEqual(@as(f32, 2), wide_state[0]); // its oldest column left the window

    // One tap is legal: a channel then has no state column at all, and its output is its token
    // times that one tap. It is the low side of the same named width, so it has to answer.
    const one_tap: [1]f32 = .{3};
    var no_columns: [0]f32 = .{}; // a one-tap channel owns no state column at all
    try conv1d(out[0..1], no_columns[0..], token[0..1], one_tap[0..1], 1);
    try std.testing.expectEqual(@as(f32, 12), out[0]); // 4 times 3
    for ([_]u32{ 0, 17 }) |width| {
        try std.testing.expectError(
            error.KernelWidthInvalid,
            conv1d(out[0..1], state[0..3], token[0..1], one_tap[0..1], width),
        );
    }
    try std.testing.expectEqual(@as(f32, 12), out[0]); // a refusal writes no output
    // An exhaustive switch: it compiles because `KernelWidthInvalid` is the only member of the op's
    // inferred error set, which is what the refusals above and the calls above agree on.
    conv1d(out[0..1], state[0..3], token[0..1], &.{ 1, 2, 3, 4 }, 4) catch |err| switch (err) {
        error.KernelWidthInvalid => {},
    };
}

test "a step over no channels writes nothing around them" {
    var guard: [1]f32 = @splat(unwritten);
    var nothing: [0]f32 = .{}; // no channels, so no state, token or kernel values either
    try conv1d(guard[0..0], nothing[0..], nothing[0..], nothing[0..], taps_model);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(guard[0])));
    // Every channel is read against its own kernel row: channel 1 holds nothing but zeros, and its
    // output and its state stay zero while channel 0 keeps what its own row priced.
    const kernel: [8]f32 = .{ 1, 1, 1, 1, 5, 5, 5, 5 };
    var state: [6]f32 = .{ 1, 2, 3, 0, 0, 0 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 4, 0 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(f32, 10), out[0]); // 1 + 2 + 3 + 4
    try std.testing.expectEqual(@as(f32, 0), out[1]); // its row is read, and it multiplies zeros
    try std.testing.expectEqual(@as(f32, 0), state[3]); // its state stays the zeros it came with
    try std.testing.expectEqual(@as(f32, 0), state[5]);
}
```

## Appendix B: `tests/golden/conv1d_test.zig`, the whole file as the scratch tree holds it (681 lines)

Replace the file with exactly these bytes: the base file'"'"'s 532 lines with 149 net lines added (a
header sentence, `@import("compare.zig")` and `@import("ops")`, `state_values`, two `comptime`
asserts, `split`/`recorded`/`unwritten`, and the four tests of §7 items 6-9 at lines 373-487).
Everything the base file asserted is still there: 22 `test` declarations in all.

```zig
//! The golden bytes of one head of the DeltaNet causal conv1d, `ops/conv1d.bin`.
//!
//! The window, the kernel rows and the output of `ggml_ssm_conv` with a kernel of 4 taps, for the
//! first 128 of the model's 10 240 conv channels, the kernel read from the model tensor
//! `blk.0.ssm_conv1d.weight`. A case's input section holds the state before and the new token
//! column, its output section what the conv wrote, and the state after is the window's last three
//! columns of every channel. The dot re-derived here is ggml's f32 loop
//! (ggml/src/ggml-cpu/ops.cpp:9741-9750), so a byte that moved in the generator moves
//! here too, and the last four tests hand the same two cases to `src/ops/conv1d.zig` and
//! compare its 128 outputs and the state it leaves with that record.
const std = @import("std");
const sample = @import("sample.zig");
const compare = @import("compare.zig"); // the unwritten-slot pattern an op output starts at
const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`
const assert = std.debug.assert;

const conv1d_bin: []const u8 = @embedFile("ops/conv1d.bin");
const readme: []const u8 = @embedFile("ops/README.md");

const case_bytes: u64 = 4_624; // one case: 16 + 512 * 4 + 512 * 4 + 128 * 4
const window_bytes: u64 = 2_048; // 512 window values, channel fastest, oldest column first
const kernel_bytes: u64 = 2_048; // 512 kernel values: taps 0..3 of channels 0..127
const output_bytes: u64 = 512; // 128 output values, one per channel
const window_values: u64 = 512;
const channel_count: u64 = 128;
const taps: u64 = 4;
const state_columns: u64 = 3;
const state_values: u64 = 384; // state_columns columns of every one of 128 channels

comptime {
    assert(conv1d_bin.len == 9_248);
    assert(conv1d_bin.len == 2 * case_bytes); // the framing's two cases
    assert(case_bytes == sample.op_header_bytes + window_bytes + kernel_bytes + output_bytes);
    // Each case's three sections tile it, and the two cases tile the file: no gap, no overlap.
    assert(window_bytes == window_values * sample.f32_bytes_per_element);
    assert(kernel_bytes == window_values * sample.f32_bytes_per_element);
    assert(output_bytes == channel_count * sample.f32_bytes_per_element);
    assert(state_values == channel_count * state_columns); // the state the op is handed
    // The taps the op is handed are the ones the case's own counts price: 512 kernel values
    // over 128 channels is 4 per channel, the model's `ssm_d_conv`.
    assert(taps == sample.op_aux_count_max / channel_count);
}

/// Test helper: the little-endian `u32` bits of f32 word `index` of `bytes`.
fn word(bytes: []const u8, index: u64) u32 {
    assert((index + 1) * sample.f32_bytes_per_element <= bytes.len); // the word is in the section
    return std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little);
}

/// Test helper: the f32 that word holds.
fn value(bytes: []const u8, index: u64) f32 {
    return @bitCast(word(bytes, index));
}

/// Test helper: one section of case `number`, its length as the header prices it.
fn section(number: u64, offset: u64, length: u64) []const u8 {
    assert(number * case_bytes + offset + length <= conv1d_bin.len); // the range is in the file
    return conv1d_bin[number * case_bytes + offset ..][0..length];
}

/// Test helper: the four bytes of window element `element + offset` of case 1.
fn bytes_at(element: u64, offset: u64) []const u8 {
    const window: []const u8 = section(1, 16, window_bytes);
    const at = (element + offset) * sample.f32_bytes_per_element;
    assert(at + sample.f32_bytes_per_element <= window.len); // the element is in the section
    return window[at..][0..sample.f32_bytes_per_element];
}

/// Test helper: the words of `bytes` as f32 values, in the file's order.
fn fill(bytes: []const u8, out: []f32) void {
    assert(out.len * 4 == bytes.len); // the values are the bytes, nothing dropped
    for (0..out.len) |i| out[i] = value(bytes, i);
}

/// Test helper: ggml's f32 dot for the token in window `column` of one channel, summing taps 0..3
/// in tap order with `float sumf = 0.0f` (ggml/src/ggml-cpu/ops.cpp:9741-9750). The window is
/// `columns` columns wide and channel fastest, the kernel is `taps` values per channel.
fn conv_dot(
    window: []const f32,
    columns: u64,
    channel: u64,
    column: u64,
    kernel: []const f32,
) f32 {
    assert(column + 1 >= taps); // the conv reads back `taps` columns, so the window starts at 3
    assert((channel + 1) * columns <= window.len); // the channel's columns are in the window
    assert((channel + 1) * taps <= kernel.len); // the channel's taps are in the kernel
    var sum: f32 = 0;
    for (0..taps) |tap| {
        sum += window[channel * columns + (column + 1 - taps) + tap] * kernel[channel * taps + tap];
    }
    return sum;
}

/// Test helper: a case header of the second framing.
fn case_header(op_id: u32, elements: u32, aux: u32, outputs: u32) [16]u8 {
    var head: [16]u8 = undefined;
    std.mem.writeInt(u32, head[0..4], op_id, .little);
    std.mem.writeInt(u32, head[4..8], elements, .little);
    std.mem.writeInt(u32, head[8..12], aux, .little);
    std.mem.writeInt(u32, head[12..16], outputs, .little);
    return head;
}

/// Test helper: walk `bytes` to the end, refusing what the framing refuses.
fn drain(bytes: []const u8) !void {
    var walk = try sample.OpCases.init(bytes, sample.op_id_conv1d);
    while (try walk.next()) |_| {}
}

/// Test helper: the split of a case's window that `src/ops/conv1d.zig` takes: channel `j`'s four
/// words at `4 * j .. 4 * j + 3` go to `state` as its three oldest columns, at `3 * j .. 3 * j + 2`
/// oldest first, and to `token[j]` as its newest.
fn split(window: []const f32, state: []f32, token: []f32) void {
    assert(window.len == window_values); // the record's window: four columns of 128 channels
    assert(@as(u64, state.len) == state_values); // three columns per channel, oldest first
    assert(@as(u64, token.len) == channel_count); // and one new token value per channel
    for (0..channel_count) |channel| {
        for (0..state_columns) |column| {
            state[channel * state_columns + column] = window[channel * taps + column];
        }
        token[channel] = window[channel * taps + state_columns]; // the new token is column 3
    }
}

/// Test helper: the word the output section of case `number` holds for `channel`.
fn recorded(number: u64, channel: u64) u32 {
    return word(section(number, 16 + window_bytes + kernel_bytes, output_bytes), channel);
}

/// An f32 that no sum of these cases can produce: every window, kernel and output value of both
/// cases is a small finite number, so a slot of an op's output still holding it was never written.
const unwritten = compare.unwritten;

const file_checksum: u64 = 13_650_197_201_117_584_110;
const window_checksum = [2]u64{ 16_782_419_956_829_631_402, 8_218_953_438_121_201_527 };
const kernel_checksum: u64 = 6_803_928_865_741_964_098;
const output_checksum = [2]u64{ 5_708_269_636_534_343_588, 9_263_239_116_064_635_126 };

test "the two conv cases are framed as their header says and sit where the byte map says" {
    var walk = try sample.OpCases.init(conv1d_bin, sample.op_id_conv1d);
    for (0..2) |number| {
        const got = (try walk.next()) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(sample.op_id_conv1d, got.op_id);
        try std.testing.expectEqual(@as(u32, 512), got.element_count);
        try std.testing.expectEqual(@as(u32, 512), got.aux_count);
        try std.testing.expectEqual(@as(u32, 128), got.output_count);
        try std.testing.expectEqual(window_bytes, got.input.len);
        try std.testing.expectEqual(kernel_bytes, got.aux.len);
        try std.testing.expectEqual(output_bytes, got.output.len);
        // The walk hands out the case whose bytes the byte map puts at this offset.
        try std.testing.expectEqual(section(number, 16, window_bytes).ptr, got.input.ptr);
        // Each step leaves exactly the cases that have not been read.
        const left: u64 = conv1d_bin.len - (number + 1) * case_bytes;
        try std.testing.expectEqual(left, walk.rest.len);
    }
    try std.testing.expectEqual(@as(?sample.OpCase, null), try walk.next());
    try std.testing.expectEqual(@as(u32, 2), sample.op_case_count);
}

test "the file's bytes are the ones its checksums record" {
    try std.testing.expectEqual(file_checksum, sample.checksum(conv1d_bin));
    for (0..2) |number| {
        const window: []const u8 = section(number, 16, window_bytes);
        const rows: []const u8 = section(number, 16 + window_bytes, kernel_bytes);
        const output: []const u8 = section(number, 16 + window_bytes + kernel_bytes, output_bytes);
        try std.testing.expectEqual(window_checksum[number], sample.checksum(window));
        try std.testing.expectEqual(kernel_checksum, sample.checksum(rows));
        try std.testing.expectEqual(output_checksum[number], sample.checksum(output));
    }
}

test "case 0 starts from a zero state and every channel's token is its window's last column" {
    var stateless: u64 = 0;
    var blank_token: u64 = 0;
    for (0..window_values) |i| {
        if (i % taps < state_columns) {
            if (word(section(0, 16, window_bytes), i) != 0) stateless += 1;
        } else if (word(section(0, 16, window_bytes), i) == 0) blank_token += 1;
    }
    try std.testing.expectEqual(@as(u64, 0), stateless); // 384 state words, all zero bits
    try std.testing.expectEqual(@as(u64, 0), blank_token); // 128 drawn tokens, none zero
    // The window's first and last channel of each case: the state words, then the token word.
    const want = [4][4]u32{
        .{ 0x00000000, 0x00000000, 0x00000000, 0x3f6a331e }, // case 0, channel 0
        .{ 0x00000000, 0x00000000, 0x00000000, 0x3f3d82a8 }, // case 0, channel 127
        .{ 0xbec19669, 0x3f041f6c, 0xbf6ba2b2, 0xbf188d52 }, // case 1, channel 0
        .{ 0xbe59c68c, 0xbf4f5200, 0x3f74e1ad, 0x3ea9f9b7 }, // case 1, channel 127
    };
    for (want, 0..) |words, i| {
        const which: u64 = i / 2;
        const base: u64 = if (i % 2 == 0) 0 else window_values - taps;
        const window = section(which, 16, window_bytes);
        for (0..taps) |tap| try std.testing.expectEqual(words[tap], word(window, base + tap));
    }
}

test "both cases convolve the same kernel rows and they are the model's" {
    const first = section(0, 16 + window_bytes, kernel_bytes);
    const second = section(1, 16 + window_bytes, kernel_bytes);
    try std.testing.expectEqual(kernel_checksum, sample.checksum(first));
    try std.testing.expectEqual(kernel_checksum, sample.checksum(second));
    try std.testing.expectEqualSlices(u8, first, second); // the same 512 kernel values
    var zero: u64 = 0;
    var blank: u64 = 0;
    for (0..window_values) |i| {
        if (word(first, i) & 0x007f_ffff == 0) zero += 1;
        if (word(first, i) == 0) blank += 1;
    }
    // The kernel values are 16-bit shifts of the model's bf16 rows: five of the 512 words are
    // exact powers of two, so their 23 mantissa bits are zero and the other 507 are not. None of
    // the 512 words is a zero value: these channels of the model's kernel have no dead tap.
    try std.testing.expectEqual(@as(u64, 5), zero);
    try std.testing.expectEqual(@as(u64, 0), blank);
    const want = [2][4]u32{
        .{ 0x3b1a0000, 0xbb3c0000, 0xbd300000, 0xbc710000 },
        .{ 0xbc060000, 0xbca50000, 0xbd000000, 0x3ce00000 },
    };
    for (want, 0..) |w, i| {
        const base: u64 = if (i == 0) 0 else window_values - taps;
        for (0..taps) |tap| try std.testing.expectEqual(w[tap], word(first, base + tap));
    }
}

test "the recorded output is the f32 dot of the four window columns that end at the token" {
    var window: [window_values]f32 = undefined;
    var kernel: [window_values]f32 = undefined;
    for (0..2) |number| {
        fill(section(number, 16, window_bytes), &window);
        fill(section(number, 16 + window_bytes, kernel_bytes), &kernel);
        const out = section(number, 16 + window_bytes + kernel_bytes, output_bytes);
        var forward: u64 = 0;
        var backward: u64 = 0;
        for (0..channel_count) |channel| {
            const got_bits: u32 = @bitCast(conv_dot(&window, taps, channel, 3, &kernel));
            if (word(out, channel) == got_bits) {
                forward += 1;
            }
            var reversed: f32 = 0;
            for (0..taps) |tap| {
                reversed += window[channel * taps + 3 - tap] * kernel[channel * taps + tap];
            }
            const back_bits: u32 = @bitCast(reversed);
            if (word(out, channel) == back_bits) backward += 1;
        }
        try std.testing.expectEqual(@as(u64, channel_count), forward); // oldest column first
        try std.testing.expectEqual(@as(u64, 0), backward); // the tap order moves every output
    }
}

test "the zero-state case multiplies its token by the kernel's last tap" {
    const window = section(0, 16, window_bytes);
    const kernel = section(0, 16 + window_bytes, kernel_bytes);
    const out = section(0, 16 + window_bytes + kernel_bytes, output_bytes);
    var last_tap: u64 = 0;
    var first_tap: u64 = 0;
    for (0..channel_count) |channel| {
        const token = value(window, channel * taps + 3);
        const last_bits: u32 = @bitCast(token * value(kernel, channel * taps + 3));
        if (word(out, channel) == last_bits) last_tap += 1;
        const first_bits: u32 = @bitCast(token * value(kernel, channel * taps));
        if (word(out, channel) == first_bits) first_tap += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), last_tap); // the token is column 3 of 0..3
    try std.testing.expectEqual(@as(u64, 0), first_tap); // the other taps multiply zero
}

test "changing a value after the current token leaves the recorded output unchanged" {
    const kernel = section(0, 16 + window_bytes, kernel_bytes);
    const out0 = section(0, 16 + window_bytes + kernel_bytes, output_bytes);
    var window: [window_values]f32 = undefined;
    fill(section(0, 16, window_bytes), &window);
    var kernel_values: [window_values]f32 = undefined;
    fill(kernel, &kernel_values);
    // The same window with one more column per channel after the recorded token's column, filled
    // twice: with the drawn token of case 1, and with 1e30. `columns` is the stride, so channel j
    // reads 5 * j .. 5 * j + 4 and its recorded token stays at 5 * j + 3.
    const columns: u64 = taps + 1;
    var extended: [channel_count * 5]f32 = undefined;
    for (0..channel_count) |channel| {
        for (0..taps) |column| {
            extended[channel * columns + column] = window[channel * taps + column];
        }
    }
    var futures = [2][channel_count]f32{ undefined, undefined };
    for (0..channel_count) |channel| {
        futures[0][channel] = value(section(1, 16, window_bytes), channel * taps + 3);
        futures[1][channel] = 1.0e30;
    }
    for (futures) |future| {
        for (0..channel_count) |channel| extended[channel * columns + taps] = future[channel];
        var same: u64 = 0;
        var next_differs: u64 = 0;
        for (0..channel_count) |channel| {
            // The recorded token is column 3 of the wider window; the future column is 4.
            const held: u32 = @bitCast(conv_dot(&extended, columns, channel, 3, &kernel_values));
            const later: u32 = @bitCast(conv_dot(&extended, columns, channel, 4, &kernel_values));
            if (word(out0, channel) == held) same += 1;
            if (word(out0, channel) != later) next_differs += 1;
        }
        // The recorded output does not move, and the future column is read - by the next token.
        try std.testing.expectEqual(@as(u64, channel_count), same);
        try std.testing.expectEqual(@as(u64, channel_count), next_differs);
    }
    // A column at or before the token does move the output: case 1's state is not zero.
    var drawn: [window_values]f32 = undefined;
    fill(section(1, 16, window_bytes), &drawn);
    var kernel1: [window_values]f32 = undefined;
    fill(section(1, 16 + window_bytes, kernel_bytes), &kernel1);
    const out1 = section(1, 16 + window_bytes + kernel_bytes, output_bytes);
    var dropped: u64 = 0;
    var tokenless: u64 = 0;
    for (0..channel_count) |channel| {
        var sum: f32 = 0;
        for (1..taps) |tap| sum += drawn[channel * taps + tap] * kernel1[channel * taps + tap];
        const part_bits: u32 = @bitCast(sum);
        if (word(out1, channel) != part_bits) dropped += 1;
        var state: f32 = 0;
        for (0..state_columns) |tap| {
            state += drawn[channel * taps + tap] * kernel1[channel * taps + tap];
        }
        const state_bits: u32 = @bitCast(state);
        if (word(out1, channel) != state_bits) tokenless += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), dropped); // the oldest column counts
    try std.testing.expectEqual(@as(u64, channel_count), tokenless); // the token's column too
}

test "the state after is the window's last three columns and not its first three" {
    var window: [window_values]f32 = undefined;
    var kernel: [window_values]f32 = undefined;
    fill(section(1, 16, window_bytes), &window);
    fill(section(1, 16 + window_bytes, kernel_bytes), &kernel);
    // Case 0 starts from the zero state, so its record says where the new token sits: columns 0, 1
    // and 2 hold that state and column 3 holds the token. The three columns that survive for the
    // next token are therefore the last three, and they end with the token.
    const zero_state = section(0, 16, window_bytes);
    var newest_last: u64 = 0;
    for (0..channel_count) |channel| {
        const base = channel * taps;
        const blank = word(zero_state, base) == 0 and word(zero_state, base + 1) == 0 and
            word(zero_state, base + 2) == 0;
        if (blank and word(zero_state, base + 3) != 0) newest_last += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), newest_last);
    // What the next token reads: the last three columns shifted down one slot, plus that token's
    // own value in the slot after them. Reading the first three columns instead moves every
    // channel's output, so the band the record keeps is not a choice nothing can tell apart.
    var tail_moves: u64 = 0;
    var tail_bytes: u64 = 0;
    for (0..channel_count) |channel| {
        const base = channel * taps;
        var next_from_tail: f32 = 0;
        var next_from_head: f32 = 0;
        for (0..state_columns) |column| {
            next_from_tail += window[base + 1 + column] * kernel[base + column];
            next_from_head += window[base + column] * kernel[base + column];
        }
        // The new token's term is the same in both readings, so only the state band differs.
        next_from_tail += 1.0 * kernel[base + 3];
        next_from_head += 1.0 * kernel[base + 3];
        const tail_bits: u32 = @bitCast(next_from_tail);
        const head_bits: u32 = @bitCast(next_from_head);
        if (tail_bits != head_bits) tail_moves += 1;
        // The tail is the bytes at elements 4 * j + 1 .. 4 * j + 3, and for every channel of the
        // case that drew its state they are not the bytes at 4 * j .. 4 * j + 2.
        if (!std.mem.eql(u8, bytes_at(base, 1), bytes_at(base, 0))) tail_bytes += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), tail_moves);
    try std.testing.expectEqual(@as(u64, channel_count), tail_bytes);
}

test "the op writes every output the two cases record, bit for bit" {
    var window: [window_values]f32 = undefined;
    var kernel_values: [window_values]f32 = undefined;
    var state: [state_values]f32 = undefined;
    var token: [channel_count]f32 = undefined;
    for (0..2) |number| {
        fill(section(number, 16, window_bytes), &window);
        fill(section(number, 16 + window_bytes, kernel_bytes), &kernel_values);
        split(&window, &state, &token);
        var made: [channel_count]f32 = @splat(unwritten);
        try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
        // Every one of the 128 slots written: the record holds no word with the unwritten bits, so
        // a slot the op left alone would show up in the count below instead of matching by luck.
        var moved: u64 = 0;
        for (0..channel_count) |channel| {
            if (recorded(number, channel) != @as(u32, @bitCast(made[channel]))) moved += 1;
        }
        try std.testing.expectEqual(@as(u64, 0), moved); // 128 channels, every bit equal
    }
}

test "the state the op leaves is every channel's window without its oldest column" {
    var window: [window_values]f32 = undefined;
    var kernel_values: [window_values]f32 = undefined;
    var state: [state_values]f32 = undefined;
    var token: [channel_count]f32 = undefined;
    var head_zero: u64 = 0; // case 0 only: its state came in as all-zero words
    var tail_is_token: u64 = 0;
    for (0..2) |number| {
        const window_here = section(number, 16, window_bytes);
        fill(window_here, &window);
        fill(section(number, 16 + window_bytes, kernel_bytes), &kernel_values);
        split(&window, &state, &token);
        var made: [channel_count]f32 = @splat(unwritten);
        try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
        // Channel j's three columns hold the words at 4 * j + 1, 4 * j + 2 and 4 * j + 3: each one
        // moved a slot towards the past, and the token took the newest slot.
        var kept: u64 = 0;
        for (0..channel_count) |channel| {
            for (0..state_columns) |column| {
                const left = @as(u32, @bitCast(state[channel * state_columns + column]));
                if (left == word(window_here, channel * taps + 1 + column)) kept += 1;
            }
        }
        try std.testing.expectEqual(@as(u64, state_values), kept); // 384 columns, all of them
        // Case 0 came from the zero state, so the same comparison says which end of the state the
        // token entered: its two oldest columns keep the zero bits they came with and its newest
        // holds the token's own word, which is never zero. A state left where it was, or shifted
        // the other way, fails here.
        if (number == 0) {
            for (0..channel_count) |channel| {
                const oldest = @as(u32, @bitCast(state[channel * state_columns]));
                const middle = @as(u32, @bitCast(state[channel * state_columns + 1]));
                const newest = @as(u32, @bitCast(state[channel * state_columns + 2]));
                if (oldest == 0 and middle == 0) head_zero += 1;
                if (newest == word(window_here, channel * taps + 3) and newest != 0) {
                    tail_is_token += 1;
                }
            }
        }
    }
    try std.testing.expectEqual(@as(u64, channel_count), head_zero);
    try std.testing.expectEqual(@as(u64, channel_count), tail_is_token);
}

test "a state read one column late answers nothing the record holds" {
    // The other reading of the same input section: channel j's state taken as columns 1 to 3, the
    // token's own column included and the oldest column dropped, and the token handed to the op as
    // it is. Every channel then answers a different sum.
    var window: [window_values]f32 = undefined;
    var kernel_values: [window_values]f32 = undefined;
    fill(section(1, 16, window_bytes), &window);
    fill(section(1, 16 + window_bytes, kernel_bytes), &kernel_values);
    var state: [state_values]f32 = undefined;
    var token: [channel_count]f32 = undefined;
    for (0..channel_count) |channel| {
        for (0..state_columns) |column| {
            state[channel * state_columns + column] = window[channel * taps + 1 + column];
        }
        token[channel] = window[channel * taps + 3];
    }
    var made: [channel_count]f32 = @splat(unwritten);
    try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
    var agreed: u64 = 0;
    for (0..channel_count) |channel| {
        if (recorded(1, channel) == @as(u32, @bitCast(made[channel]))) agreed += 1;
    }
    try std.testing.expectEqual(@as(u64, 0), agreed);
}

test "a kernel row read in the other tap order answers nothing the record holds" {
    // Both cases with every channel's four taps reversed: the window keeps its order, so the oldest
    // column is multiplied by what was tap 3 and the token by tap 0.
    var window: [window_values]f32 = undefined;
    var state: [state_values]f32 = undefined;
    var token: [channel_count]f32 = undefined;
    var kernel_values: [window_values]f32 = undefined;
    for (0..2) |number| {
        fill(section(number, 16, window_bytes), &window);
        split(&window, &state, &token);
        const rows = section(number, 16 + window_bytes, kernel_bytes);
        for (0..window_values) |element| {
            const channel: u64 = element / taps;
            const tap: u64 = element % taps;
            kernel_values[channel * taps + tap] = value(rows, channel * taps + (taps - 1 - tap));
        }
        var made: [channel_count]f32 = @splat(unwritten);
        try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
        var agreed: u64 = 0;
        for (0..channel_count) |channel| {
            if (recorded(number, channel) == @as(u32, @bitCast(made[channel]))) agreed += 1;
        }
        try std.testing.expectEqual(@as(u64, 0), agreed);
    }
}

test "a case header shorter than its 16 bytes is refused" {
    for ([_]u64{ 1, 15 }) |length| {
        try std.testing.expectError(
            error.TruncatedOpCase,
            sample.read_op_case(conv1d_bin[0..length], sample.op_id_conv1d),
        );
        try std.testing.expectError(error.TruncatedOpCase, drain(conv1d_bin[0..length]));
    }
}

test "a case that names an op this framing does not define is refused" {
    // Through the single-case reader, whose `expected` parameter names the kind of the file.
    const foreign = case_header(sample.op_id_mrope, 512, 512, 128);
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&foreign, sample.op_id_conv1d),
    );
    const outside = case_header(sample.op_id_conv1d + 1, 512, 512, 128);
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&outside, sample.op_id_conv1d),
    );
    // Through the walk, which names the kind in `init`. Each buffer here holds the whole 4 624
    // bytes its header prices, so the id guard answers and not the length guard that follows it.
    var room: [case_bytes]u8 = undefined;
    @memset(&room, 0x5c); // three sections; no guard reads their bytes
    room[0..16].* = foreign;
    try std.testing.expectError(error.UnknownOp, drain(&room));
    room[0..16].* = outside;
    try std.testing.expectError(error.UnknownOp, drain(&room));
    // The file's own id read with the other byte order is a foreign id too.
    var reversed: [case_bytes]u8 = undefined;
    @memcpy(reversed[0..16], conv1d_bin[0..16]);
    std.mem.writeInt(u32, reversed[0..4], 0x0200_0000, .little); // `2` written far-end first
    assert(conv1d_bin[0] == 2); // the id byte sits at the near end of the field
    assert(reversed[3] == 2); // and at the far end here, which reads as 0x0200_0000
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&reversed, sample.op_id_conv1d),
    );
    try std.testing.expectError(error.UnknownOp, drain(&reversed));
    // The real file, walked as the other op this framing defines: it refuses at its first case.
    var other = try sample.OpCases.init(conv1d_bin, sample.op_id_mrope);
    try std.testing.expectError(error.UnknownOp, other.next());
}

test "the conv id is read as the little-endian number it is" {
    try std.testing.expectEqual(@as(u32, 2), sample.op_id_conv1d);
    const magic = [4]u8{ 0x02, 0x00, 0x00, 0x00 };
    try std.testing.expectEqualSlices(u8, &magic, conv1d_bin[0..4]);
    var head: [16]u8 = undefined;
    @memcpy(&head, conv1d_bin[0..16]);
    std.mem.writeInt(u32, head[0..4], 33_554_432, .little); // the same bytes read big-endian
    try std.testing.expectError(error.UnknownOp, sample.read_op_case(&head, sample.op_id_conv1d));
}

test "a case with an empty section is refused" {
    const blanks = [3][3]u32{ .{ 0, 512, 128 }, .{ 512, 0, 128 }, .{ 512, 512, 0 } };
    for (blanks) |counts| {
        const head = case_header(sample.op_id_conv1d, counts[0], counts[1], counts[2]);
        try std.testing.expectError(
            error.EmptyOpCase,
            sample.read_op_case(&head, sample.op_id_conv1d),
        );
        try std.testing.expectError(error.EmptyOpCase, drain(&head));
    }
}

test "a count over its named maximum is refused before it sizes anything" {
    const over = [3][3]u32{ .{ 24_577, 512, 128 }, .{ 512, 513, 128 }, .{ 512, 512, 24_577 } };
    const refused = error{ TooManyOpElements, TooManyOpAuxValues, TooManyOpOutputValues };
    const errors = [_]refused{
        error.TooManyOpElements,
        error.TooManyOpAuxValues,
        error.TooManyOpOutputValues,
    };
    for (over, 0..) |counts, i| {
        const head = case_header(sample.op_id_conv1d, counts[0], counts[1], counts[2]);
        try std.testing.expectError(
            errors[i],
            sample.read_op_case(&head, sample.op_id_conv1d),
        );
        try std.testing.expectError(errors[i], drain(&head));
    }
}

test "a header that trips two guards answers the guard that comes first" {
    const pairs = [3][4]u32{
        .{ sample.op_id_conv1d, 24_577, 513, 128 },
        .{ sample.op_id_conv1d, 512, 513, 24_577 },
        .{ sample.op_id_conv1d, 24_577, 0, 128 },
    };
    const refused = error{ TooManyOpElements, TooManyOpAuxValues, EmptyOpCase };
    const errors = [_]refused{
        error.TooManyOpElements,
        error.TooManyOpAuxValues,
        error.EmptyOpCase,
    };
    for (pairs, 0..) |fields, i| {
        const head = case_header(fields[0], fields[1], fields[2], fields[3]);
        try std.testing.expectError(
            errors[i],
            sample.read_op_case(&head, sample.op_id_conv1d),
        );
        try std.testing.expectError(errors[i], drain(&head));
    }
}

test "the aux limit prices 512 values and refuses the 513th" {
    var at_limit: [case_bytes]u8 = undefined;
    @memcpy(at_limit[0..16], &case_header(sample.op_id_conv1d, 512, 512, 128));
    @memset(at_limit[16..], 0x5c); // three sections; no guard reads their bytes
    var walk = try sample.OpCases.init(&at_limit, sample.op_id_conv1d);
    const got = (try walk.next()) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 2_048), got.aux.len); // 512 values priced before a slice
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the one case covers the buffer
    // The 513th value, in a 16-byte header: 2 052 bytes this buffer does not hold, so a limit guard
    // below the total length guard would answer `TruncatedOpCase`, and a limit of 513 reads it.
    const one_past = case_header(sample.op_id_conv1d, 512, 513, 128);
    try std.testing.expectError(
        error.TooManyOpAuxValues,
        sample.read_op_case(&one_past, sample.op_id_conv1d),
    );
}

test "a file cut inside a case is refused" {
    // A buffer shorter than the case its own header prices: both entry points refuse it.
    for ([_]u64{ 16, 20, 4_623 }) |length| {
        try std.testing.expectError(
            error.TruncatedOpCase,
            sample.read_op_case(conv1d_bin[0..length], sample.op_id_conv1d),
        );
        try std.testing.expectError(error.TruncatedOpCase, drain(conv1d_bin[0..length]));
    }
    // A whole case followed by a cut one: the single reader answers the case it has and hands back
    // the tail, so it is the walk that refuses the file.
    const got = try sample.read_op_case(conv1d_bin[0..6_000], sample.op_id_conv1d);
    try std.testing.expectEqual(@as(u64, 6_000 - case_bytes), got.rest.len);
    try std.testing.expectError(error.TruncatedOpCase, drain(conv1d_bin[0..6_000]));
    var padded: [conv1d_bin.len + 1]u8 = undefined;
    @memcpy(padded[0..conv1d_bin.len], conv1d_bin);
    padded[conv1d_bin.len] = 0; // one byte no case claims, so the walk refuses it
    try std.testing.expectError(error.TruncatedOpCase, drain(&padded));
}

test "the file holds two cases and a third is refused, not walked" {
    var three: [3 * case_bytes]u8 = undefined;
    @memcpy(three[0..conv1d_bin.len], conv1d_bin);
    @memcpy(three[conv1d_bin.len..], section(0, 0, case_bytes));
    var walk = try sample.OpCases.init(&three, sample.op_id_conv1d);
    var walked: u32 = 0;
    while (try walk.next()) |_| walked += 1;
    try std.testing.expectEqual(@as(u32, 3), walked); // `op_case_count_max` values, and it reads
    var doubled: [2 * conv1d_bin.len]u8 = undefined;
    @memcpy(doubled[0..conv1d_bin.len], conv1d_bin);
    @memcpy(doubled[conv1d_bin.len..], conv1d_bin);
    try std.testing.expectError(error.OpCaseCountTooLarge, drain(&doubled));
}

test "the README names the sources and every parameter the case is built from" {
    const needles = [_][]const u8{
        "conv1d.bin",                                                   "ggml_ssm_conv",
        "build_conv_state_at",                                          "blk.0.ssm_conv1d.weight",
        "qwen4exp.cpp:920",                                             "qwen4exp.ssm.conv_kernel",
        "qwen4exp.ssm.state_size",                                      "qwen4exp.ssm.group_count",
        "qwen4exp.ssm.time_step_rank",                                  "qwen4exp.ssm.inner_size",
        "src/models/qwen4exp.cpp:911",                                  "ggml/src/ggml.c:5666",
        "ggml/src/ggml-cpu/ops.cpp:9741-9750",                          "ggml_silu",
        // The case header this generator writes, as the file's bytes hold it: the first section
        // names the whole 4-column window, not one head's column.
        "element_count, aux_count, output_count} = {2, 512, 512, 128}",
    };
    // The rest of the paragraph's generated numbers: the three section counts the sentence above
    // goes on to state, the window's channel and column counts from the paragraph before it, the
    // state's own columns, and the per-case table row both cases are written with. Each is a
    // separate argument of a generator `printf`, so no tuple of counts ties it to the header.
    const numbers = [_][]const u8{
        "section holds the 512 values of the window ggml read",
        "the second the 512 kernel values of",
        "the third the 128 values ggml wrote",
        "four columns of `128` channels,",
        "the state's `3` columns",
        "| conv1d.bin | ssm_conv | `128` | `4` | `512` | `512` | `f32` |",
    };
    inline for (.{ needles, numbers }) |list| {
        for (list) |needle| {
            if (std.mem.indexOf(u8, readme, needle) == null) {
                std.debug.print("the README does not name {s}\n", .{needle});
                return error.TestUnexpectedResult;
            }
        }
    }
}
```

## Appendix C: `build.zig`, the whole file as the scratch tree holds it (216 lines)

Replace the file with exactly these bytes: 6 net lines added to the base's 210, at lines
201-205 (the comment) and 213-214 (the two `addImport`s that replace one).

```zig
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const exe = b.addExecutable(.{
        .name = "app",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(exe);

    const run_step = b.step("run", "Run the app");
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    run_step.dependOn(&run_cmd.step);

    const tests = b.addTest(.{ .root_module = exe.root_module });
    const test_step = b.step("test", "Run all tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);

    // `zig build fuzz --fuzz=N` runs N generated inputs through every `std.testing.fuzz` test.
    // Its root is `src/gguf.zig`, the GGUF area root, so the step fuzzes the parser's tests and
    // nothing else. `.use_llvm = true` because Zig's own x86 backend emits no coverage counters,
    // and the fuzzer generates nothing without them (it fails with "pcs_len was zero").
    const fuzz_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/gguf.zig"),
            .target = target,
            .optimize = optimize,
        }),
        .use_llvm = true,
    });
    const fuzz_step = b.step("fuzz", "Fuzz the GGUF parser with generated inputs");
    fuzz_step.dependOn(&b.addRunArtifact(fuzz_tests).step);

    // The golden samples of `tests/golden/quant/` are embedded by test modules rooted in
    // `tests/golden/`, which need the size table of the format each sample declares handed to
    // them. It comes in as part of `src/quant.zig`, the area root that re-exports the table's
    // names: `src/quant.zig` imports the table file by path, so a second module rooted there
    // would put one file in two modules and no test that takes both would compile. Both test
    // modules read their samples through the shared `tests/golden/sample.zig`, whose guards name a
    // format with `from_u32` and price its block section with `row_bytes`, both re-exported by
    // this root.
    const quant_module = b.createModule(.{
        .root_source_file = b.path("src/quant.zig"),
        .target = target,
        .optimize = optimize,
    });
    const golden_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/framing_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    golden_tests.root_module.addImport("quant", quant_module);
    test_step.dependOn(&b.addRunArtifact(golden_tests).step);

    // The same samples, read by a test module rooted in `tests/golden/` and handed `src/` as the
    // module root `src/quant.zig`, which is where the dequantizers and the size table meet them.
    const dequantize_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/dequantize_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    dequantize_tests.root_module.addImport("quant", quant_module);
    test_step.dependOn(&b.addRunArtifact(dequantize_tests).step);

    // The ops of `src/ops/`, handed to the module that reads the CPU op goldens: the RMSNorm case
    // of `tests/golden/ops/rms_norm.bin` holds its two input vectors as f32 operands, and the test
    // runs `src/ops/rms_norm.zig` on them. It comes in as `src/ops.zig`, the area root that
    // re-exports the op's name, for the same reason `quant_module` does: a second module rooted at
    // `src/ops/rms_norm.zig` would put one file in two modules.
    const ops_module = b.createModule(.{
        .root_source_file = b.path("src/ops.zig"),
        .target = target,
        .optimize = optimize,
    });

    // What the CPU op goldens of `tests/golden/ops/` *are*: the case tables' byte ranges, the
    // refusals of the case reader `tests/golden/sample.zig` implements, and the bit-for-bit pins
    // of the files and their output sections. `tests/golden/compare.zig` holds the case tables and
    // the comparison helpers, reached by a relative `@import`, and the name `quant` comes from the
    // quant area root for the reason the note above `quant_module` gives.
    const ops_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/ops_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    ops_tests.root_module.addImport("quant", quant_module);
    test_step.dependOn(&b.addRunArtifact(ops_tests).step);

    // The comparison tests, one module per op file of `src/ops/`: each hands the operands of its
    // own golden case to that op and compares what it writes with the bytes ggml wrote, so an op
    // task changes its own test file and at most `tests/golden/compare.zig`. Each of the three
    // takes `ops_module` under both names: `src/ops/matvec.zig` imports `src/quant/dequantize.zig`
    // by path, so the `ops` module already roots every file `quant_module` roots, and Zig keeps one
    // file in one module - while `compare.zig` and `sample.zig`, which all three reach, import the
    // name `quant` to price a case's sections with.
    const rms_norm_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/rms_norm_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    rms_norm_tests.root_module.addImport("ops", ops_module);
    rms_norm_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(rms_norm_tests).step);

    const swiglu_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/swiglu_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    swiglu_tests.root_module.addImport("ops", ops_module);
    swiglu_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(swiglu_tests).step);

    const matvec_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/matvec_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    matvec_tests.root_module.addImport("ops", ops_module);
    matvec_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(matvec_tests).step);

    // The rope golden of `tests/golden/ops/mrope.bin`, read through the second op framing of
    // `sample.zig`: what each case declares, the byte ranges the generated file gives its three
    // sections, the refusals of that framing's reader, and the checksum pins of the file and of one
    // case's three sections. `sample.zig` is reached by a relative `@import` as it is in the
    // modules above, and the name `quant` comes from the quant area root because `sample.zig`
    // imports it.
    const mrope_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/mrope_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    mrope_tests.root_module.addImport("quant", quant_module);
    test_step.dependOn(&b.addRunArtifact(mrope_tests).step);

    // The MoE router golden of `tests/golden/ops/router.bin`, also read through the second op
    // framing of `tests/golden/sample.zig`; it is rooted here and nowhere else.
    const router_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/router_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    router_tests.root_module.addImport("quant", quant_module);
    test_step.dependOn(&b.addRunArtifact(router_tests).step);

    // The rope golden of `tests/golden/ops/mrope.bin`, read through the second op framing of
    // `tests/golden/sample.zig` and handed to `src/ops/rope.zig`; it is rooted here and nowhere
    // else, and it takes the name `quant` from the ops area root because `sample.zig` imports it
    // and the ops module already roots every file the quant module roots.
    const rope_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/rope_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    rope_tests.root_module.addImport("ops", ops_module);
    rope_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(rope_tests).step);

    // The MoE router golden of `tests/golden/ops/router.bin` handed to `src/ops/router.zig`: the
    // ids and the weights of both cases compared with what the op writes. It is rooted here and
    // nowhere else, and it takes the name `quant` from the ops area root because `sample.zig`
    // imports it and the ops module already roots every file the quant module roots.
    const router_gate_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/moe_router_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    router_gate_tests.root_module.addImport("ops", ops_module);
    router_gate_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(router_gate_tests).step);

    // The DeltaNet conv1d golden of `tests/golden/ops/conv1d.bin` handed to
    // `src/ops/conv1d.zig`: the 128 outputs of both cases compared bit for bit with what ggml
    // wrote, and the state the op leaves. It is rooted here and nowhere else, and it takes the
    // name `quant` from the ops area root because `sample.zig` imports it and the ops module
    // already roots every file the quant module roots.
    const conv1d_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/conv1d_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    conv1d_tests.root_module.addImport("ops", ops_module);
    conv1d_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(conv1d_tests).step);
}
```

## Appendix D: `src/ops.zig`, the whole file as the scratch tree holds it (46 lines)

Replace the file with exactly these bytes: 3 lines added, at 28 (the module import), 37 (the
re-export the golden test calls) and 45 (the area registration in the `test` block).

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

const gguf_model = @import("gguf/model_files.zig"); // the tensor pair an op is handed
// The size table prices the rows an op reads.
const tensor_type_module = @import("gguf/tensor_type.zig");

pub const Tensor = gguf_model.Tensor;
pub const TensorType = tensor_type_module.TensorType;
pub const row_bytes = tensor_type_module.row_bytes;
pub const from_u32 = tensor_type_module.from_u32;

const rms_norm_module = @import("ops/rms_norm.zig");
const swiglu_module = @import("ops/swiglu.zig");
const matvec_module = @import("ops/matvec.zig");
const rope_module = @import("ops/rope.zig");
const router_module = @import("ops/router.zig");
const conv1d_module = @import("ops/conv1d.zig");

pub const rms_norm = rms_norm_module.rms_norm;
pub const swiglu = swiglu_module.swiglu;

pub const matvec = matvec_module.matvec;
pub const mrope = rope_module.mrope;
pub const MropeParameters = rope_module.Parameters;
pub const route = router_module.route;
pub const conv1d = conv1d_module.conv1d;

test {
    _ = @import("ops/rms_norm.zig");
    _ = @import("ops/swiglu.zig");
    _ = @import("ops/matvec.zig");
    _ = @import("ops/rope.zig");
    _ = @import("ops/router.zig");
    _ = @import("ops/conv1d.zig");
}
```
