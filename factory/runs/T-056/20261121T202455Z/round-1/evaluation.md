VERDICT: APPROVE

## Plan conformance

Five files, exactly §3's table: `205` added / `1` removed, nothing outside them but the run
journals (`git diff --numstat 630fdc4`).

- `src/ops.zig` is byte-identical to Appendix A (1088 bytes). `src/ops/rms_norm.zig` is
  byte-identical to Appendix B (5193 bytes) except the two ggml line numbers, and the deviation is
  required: in the checkout `tests/golden/gen/run.sh:12` names, `grep -n` prints
  `3960: sum += (ggml_float)(x[i00] * x[i00]);` and `3978: y[i00] = x[i00] * scale * w[i00];`,
  where the plan dictated 3959 and 3977. Every other citation in that comment checks out
  (`3924` the function, `3963` mean, `3964` scale, `3967` ggml's own `assert(scale > 0.0f)`,
  `vec.h:15` `typedef double ggml_float;`, `vec.h:127` `z[i] = x[i]*y[i]`).
- The three modified files reproduce the plan's post-image blob hashes (`4e9a4c5`, `5337d61`,
  `5cf7374`), so Appendix C's hunks were pasted, not retyped. §6's checks all reproduce: `84`,
  `31`, `20`, `16:pub const rms_norm = ...`, `build.zig` 82 and 97, `686`.
- Nothing added beyond the plan: no new op, no error set, no golden data, no `model` import, no
  `tests/equivalent_mutants.jsonl` entry (none was needed — see below).

## Correctness

The op is ggml's arithmetic in the right order: f32 squares, f64 `ggml_float` accumulator, one
rounding to f32 at the mean, f32 `1/sqrtf(mean + eps)`, `(x*scale)*w`. That last order is what the
golden's graph makes — `tests/golden/gen/ops.c:334-335` builds `ggml_mul(ggml_rms_norm(b, eps), a)`
with operand `a` the weight and `b` the vector — and the port reads the sections in that order.
No state between calls, both loops bounded by slices, no allocation.

Measured in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (baseline: `9/9 steps
succeeded; 246/246 tests passed`, exit 0). The round's tool pass planted 9 and killed 9, so the
`no-surviving-mutants` row is informative, not vacuous; I added the five plants it cannot reach
(test-helper bodies, container-scope constants, argument order, an accumulator *type*):

| plant | result |
| --- | --- |
| accumulator narrowed: `sum_squares: f32`, `@as(f32, value * value)`, `@as(f32, @floatFromInt(x.len))` | **killed** — golden `expected 0, found 2560`; unit test 3 `1065353216` vs `1065353372` = `0x3f80_009c`, the bits its comment predicts |
| `rms_norm(made, weight, vector, eps)` — the two same-typed operands swapped (`tests/golden/ops_test.zig:667-672`) | **killed** — `found 2560`; the fixture's two operands differ, so the call's argument order is pinned |
| `.little` → `.big` for the golden read in `count_differences` (`:635`) | **killed** — `found 2560` |
| `.little` → `.big` for the operand reads in `f32_values` (`:623`) | **killed** — the op's `assert(scale > 0.0)` panics; this is also the only input in the suite that reaches that postcondition |
| `(value * scale) * weight_value` → `(value * weight_value) * scale` (`src/ops/rms_norm.zig:40`) | **killed** — `found 919`, which independently confirms the doc comment's "moves 919 of the 2 560 values" |

Facts in the new comments, each checked rather than assumed: `gen/ops.c:59` is
`#define hidden_size 2560u`; `9.99999997e-07` is f32 `0x3586_37bd` and the same f32 as `1.0e-6`;
test 2's "two f32 steps below 3.0" holds (`0x403f_fffe` against `3.0 = 0x4040_0000`).

Assertions: none restates a guard above it. `epsilon > 0.0` and `isFinite(epsilon)` are disjoint
(`inf` passes the first), and `scale > 0.0` is reachable, not a tautology — plant 4 fired it. The
six asserts have no test because Zig 0.17's `std.testing` has no `expectPanics` (nothing in
`/usr/lib/zig/std/testing.zig` observes a panic) and no test in this tree does; the plan's §7.5
claim is true, and the asserts are the documented contract `model` will be checked against.

Tests are not vacuous: the prefill with an unwritable NaN, the bit-wise comparison, the
`walked == rms_norm_cases.len` and `position == file.file_bytes` pairs all bite, and the walk is
correct for a second case (each case rewrites its whole range and only that range is compared).

## Nits (non-blocking)

- `tests/golden/ops_test.zig:609`: the value of `rms_norm_epsilon` is pinned by nothing, and the
  comment above it ("the op is handed the value `ops.c` handed ggml") reads as if the golden
  validated it. Measured in this session's scratch copy: changing the constant to `1.0e-4` —
  100× the recorded epsilon — leaves `246/246 tests passed`, exit 0, because for this row
  `epsilon / mean = 3e-12` (the plan measured the same for four variants). The output is insensitive
  to it, so no op-side test can pin it; the independent source is already in the file. Fix in
  `tests/`: read the epsilon out of the embedded `ops_readme` (`:23`; `README.md:50` records
  `Epsilon: \`9.99999997e-07\``), `std.fmt.parseFloat` it, and
  `expectEqual(@as(u32, @bitCast(rms_norm_epsilon)), @as(u32, @bitCast(recorded)))` — then that
  plant fails. Pre-existing at the base in the sense that the op case header carries no epsilon;
  T-059's format work may make it moot.

## Notes

- The Mutation row of `fitness.md` is sound here (11 generated, 2 invalid, 9 planted, 9 killed, 0
  equivalent), unlike a comment-heavy diff where the gate would carry no information; 0
  `mutants_equivalent` means no claim needed judging, and `tests/equivalent_mutants.jsonl` is
  untouched.
- `line_length_max` is 100 and four of Appendix C's dictated lines sit exactly on the bound
  (`ops_test.zig:10, 650, 665, 666`); the gate is `<= 100`, so this is at the limit, not past it.
- `src/ops.zig`'s doc comment keeps Appendix A's mid-phrase wraps (`//! It is` and
  `` //! `quant` `` each alone on a line). True and harmless — it reads oddly, worth re-flowing
  inside some later change to that file, not worth its own cycle.
- The two helper asserts (`ops_test.zig:620`, `:631`) cannot fire for this file's single f32
  one-row case, since `tensor_bytes` and `vector_bytes` are both `2560 × 4` there; they fire as
  intended if a later op case declares `row_count > 1`, which is why they stay.
- Reading the operand bytes big-endian (plant 4) is what made the op's `assert(scale > 0.0)`
  reachable in the suite. That postcondition is therefore exercised only by an input the op must
  refuse; no fixture with a legitimately overflowing row exists, by the plan's choice.
