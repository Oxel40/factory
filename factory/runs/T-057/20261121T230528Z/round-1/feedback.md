VERDICT: APPROVE

Measured in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with its own cache
directories (never in the read-only worktree). All counts below come from runs in this session.

## Plan conformance

`src/ops/swiglu.zig` (new), `src/ops.zig` (+3: import, `pub const`, the registration line in the
existing `test` block), `tests/golden/ops_test.zig` (+151/−4): the doc-comment sentence, the one
import line, and the appended block — exactly §3's three files. Nothing else moved:
`git status --porcelain` shows no other `src`/`tests` path, `tests/equivalent_mutants.jsonl` is
unchanged (its 6 lines are pre-existing), no `build.zig`, no golden `.bin`, no generator file, no
README. §7.1–§7.7 all exist with the plan's names and inputs; 257 → 264 tests; the two
precondition asserts exist and §4.1's `gate.len > 0` was deliberately not copied (§7.5's empty-row
test is what keeps it out). No scope creep.

The deviations are real and every one I checked is an improvement:

- Appendix A's text was not copied byte for byte; the doc comment's ggml citations were corrected.
  I grepped all of them against `/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src`:
  `ggml_vec_swiglu_f32` vec.cpp:417 ✓, its `#elif defined(__SSE2__)` branch vec.cpp:427 ✓, its
  scalar tail `y[i] = ggml_silu_f32(x[i]) * g[i];` vec.cpp:451 ✓, `ggml_silu_f32` vec.h:1046 and
  `x/(1.0f + expf(-x))` vec.h:1047 ✓, `ggml_v_expf` vec.h:1278 ✓, `ggml_v_silu` vec.h:1309 ✓,
  `ggml_compute_forward_swiglu_f32` ops.cpp:3178 ✓, `ggml_compute_forward_swiglu` ops.cpp:3297 ✓,
  `ggml_compute_forward_glu` ops.cpp:10241 with `case GGML_GLU_OP_SWIGLU:` at ops.cpp:10256 ✓,
  `ggml_swiglu_split` ggml.h:1360 / ggml.c:3061 ✓.
- Deviation 4 (the golden came from the polynomial, not `expf`) is **true, and I proved it both
  ways** with two C probes over `tests/golden/ops/swiglu.bin`: `ggml_v_silu`/`ggml_v_expf`
  (SSE2, `-ffp-contract=off`) reproduces all 640 output words bit for bit (0 differ), while
  `gate[i]/(1.0f + expf(-gate[i])) * up[i]` against glibc `expf` differs on 70 of 640 (worst 116
  ulps). So the shipped comment is right and the task text's premise ("the `expf` that made the
  golden bytes") is false. It also means the plan's fallback (port `ggml_v_expf`) would give
  bit-exact equality — worth knowing, not required at 3 ulps.
- The gate/up mapping is right: `ggml_swiglu_split(ctx, a, b)` → `ggml_glu_impl(ctx, a, b,
  GGML_GLU_OP_SWIGLU, false)`, so `a` is the op's `x` (the gate).

## Correctness

Traced the ULP metric by hand. `ulp_order(0xBF800000)` = `0xC07FFFFF` as `i32` = −1065353217,
against `ulp_order(0x3F800000)` = 1065353216 → 2130706433, the literal the test asserts;
`ulp_order(-0.0)` = −1 vs `ulp_order(+0.0)` = 0 → 1; `ulp_order(0xFFFFFFFF)` = −2147483648 →
2147483648, which fits `u32`, and the `i64` difference can never exceed 4278190079, so the
`@intCast` cannot panic. The comments' numbers are the case's: with the bound lowered to 2 the run
prints `swiglu output[585] is 2fb6258c, 3 ulps from the golden 2fb6258f` — element 585 and 3 ulps,
reproduced here. `expectEqual(@as(u32, 3), …)` and `expectEqual(@as(u32, 12), …)` pass at the
shipped bound in my own green build, and the walk's `position == file.file_bytes` pins the read end
at 7696. Signed-zero and overflow behaviour (§7.1–§7.3) is asserted as bit patterns, not
comparisons, so a NaN cannot pass them. No off-by-one, no unbounded loop, no reachable overflow;
`@intCast(index)` is capped by `case_vector_elements_max`.

`std.testing` really has no way to observe a failed `assert` in Zig 0.17 (`grep -c
expectFatalError /usr/lib/zig/std/testing.zig` → 0), so §7.5's refusal of a length-mismatch test is
correct rather than a gap the implementer skipped; it matches `src/ops/rms_norm.zig:35`.

## Mutation (my own runs this session)

`fitness/mutate.sh . "$TMPDIR/…" 0575aa5` reproduces the round's number: 6 generated, **2 invalid
(did not compile), 4 planted, 4 killed, 0 survived, 0 equivalent**, 4 s. The gate is informative
here, not vacuous — but the two invalids are the op's operand-delete and statement-delete (they
leave `up_value`/`index` as unused captures), so the tool never *ran* a test against a deleted
store. That is why I hand-planted: 12 plants, 10 killed, 2 survived.

Killed: `@exp(gate_value)` (sign of the exponent, three unit tests), gate/up argument swap in the
walk (ABRT, print shows 1230846252 ulps at 356), `.little`→`.big` in `worst_ulp_difference`,
deleting `report.differing_elements += 1` (expectEqual 12), `<=`→`<` in `within_ulp_bound` (§7.6's
`assert(within_ulp_bound(4))`), deleting the `abs` in `ulp_difference` (panic), deleting the sign
branch of `ulp_order`, bound 4→2 and 4→5 (both killed by §7.6's absolute literals), and a partial
write `if (index < 320) out[index] = …` — killed by the `unwritten` prefill through the walk
(`output[337] is ffffffff, 3376859815 ulps`), which is the claim §8 attributed to the
statement-delete mutant. So the tolerance, the metric, the sentinel and every operand of the ported
expression are all pinned by something.

Survived 2, both equivalent for this fixture, neither queued (see Notes): the tie-break weakening
`apart >` → `apart >=`, and `up_start = gate_start + one.vector_bytes`.

## TigerStyle

Named limits, bounded loops, no allocation, explicit int sizes, functions of 8 and 25 lines, ≤ 98
columns by hand (`awk 'length > 98'` clean in the new file), `zig fmt --check` clean. The asserts
are preconditions on dynamic slices and a fixture-side length guard copied from `count_differences`
— none restates a line above it. The unit tests prefill with a value no product can produce, and
the negative space (empty row, ±0 gate, ±1000 gate, both sides of the bound, the NaN distance) is
covered. Comments explain why and describe the code as it is; no history references.

## Nits (non-blocking)

- `tests/golden/ops_test.zig:747` — nothing pins `report.worst_index`, so weakening
  `if (apart > report.worst_ulp)` to `>=` survives (planted in a copy: `zig build test` exits 0),
  even though two comments (lines 695 and 819) state the element as a fact ("3 ulps at element
  585"). Add `try std.testing.expectEqual(@as(u32, 585), report.worst_index);` beside the
  `worst_ulp`/`differing_elements` pins in the SwiGLU walk test: 585 is measured (the bound-lowered
  run prints it), and it kills that plant and pins the index the failure print reports.
- `tests/golden/gen/run.sh:21` and `:40` — the `-mcpu=baseline` the golden build is recorded with no
  longer exists in this toolchain (`printf '\n' | zig c++ -mcpu=baseline -E -dM -` → `zig: error:
  unsupported option '-mcpu=' for target 'x86_64-pc-linux-gnu'`), so line 23's "the baseline CPU"
  and line 40's "`-mcpu=baseline` asks for no SIMD path in the first place" guarantee nothing, and
  `tests/golden/ops/README.md:10`'s "Re-running `run.sh` reproduces these bytes" cannot currently be
  run. Measured at the base: x86-64 defines `__SSE2__` whatever the `-mcpu`, and the golden's 640
  output words are exactly the SSE2 `ggml_v_silu`/`ggml_v_expf` polynomial's (0 differ), so a
  regeneration whose compiler defaults to AVX2/AVX512 would take a different polynomial and move
  every SwiGLU output byte, invalidating this task's 12/3 pins and possibly the bound of 4. Fix in
  `tests/golden/gen/run.sh`: replace the unsupported `-mcpu=baseline` with flags that actually pin
  the SIMD width (e.g. `-mno-avx -mno-avx2 -mno-avx512f -mno-fma`), and state in line 40 that
  x86-64 always takes the `__SSE2__` branch of `ggml_vec_swiglu_f32`.

## Notes

- The `up_start = gate_start + one.tensor_bytes` → `one.vector_bytes` swap survives (planted, exit
  0) and is genuinely equivalent: the framing test at `tests/golden/ops_test.zig:245` pins
  `got.tensor_bytes == 2_560` and the table pins `vector_elements == 640`, so both are 2560 for the
  file's one f32 case. Not queued; the same shape already exists in the base RMSNorm test.
- Plan §8's mechanism for the statement-delete kill ("by the `unwritten` prefill") is wrong for the
  tool's run — that mutant does not compile — but the claim it supports is true, by my partial-write
  plant. Plan §2's "the C `expf` of the ggml build" framing is false; the shipped comments are
  right. Both are plan errors, not code errors.
- `assert(within_ulp_bound(report.worst_ulp))` (line ~820) is strictly weaker than the
  `expectEqual(@as(u32, 3), report.worst_ulp)` on the next line, so it detects nothing extra; it is
  kept as the acceptance criterion's wording, and it is not a restatement of any guard above it.
- Verified the two precondition asserts cannot be tested here (`grep -c expectFatalError
  /usr/lib/zig/std/testing.zig` → 0), so the implementer's Concern about them is a toolchain fact.
- `zig build test` in the worktree would be misleading, so everything above was measured in a copy:
  baseline `zig build test` exit 0 (the `failed command: … --listen=-` line is the known stderr
  noise from a test binary that writes to stderr).
