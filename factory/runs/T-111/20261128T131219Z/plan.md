PLAN
## T-111: Find why `hc_mix_test` fails in ReleaseSafe

Base commit `fcfea30`. Measurements below come from a scratch copy at that commit under
`$TMPDIR/base`; the fix under `$TMPDIR/fix`.

## 1. Goal

Make `tests/golden/hc_mix_test.zig`'s pinned ulp distances mean the same thing in `Debug`,
`ReleaseSafe` and `ReleaseFast`, so `zig build test` passes in all three modes without touching a
single ulp limit.

## 2. Assumptions

- The failing arithmetic is the combine step `residual + block * w`, whose result cancels to
  ~1e-4 of its operands; one rounding change in it moves the answer by thousands of ulps.
- The recorded bytes are unfused by construction: `tests/golden/gen/run.sh:68` compiles the
  reference with `-mno-fma` and `-ffp-contract=off`, so "the arithmetic of ggml's scalar path"
  here means a rounded multiply and then a rounded add, never a fused multiply-add.
- The pinned `measured_*` tables are measurements of *our* arithmetic against the recorded bytes,
  not limits; they keep their `Debug` values. `hc_ulp_max` and every other limit stay as they are.
- Only the functions that produce the pinned numbers get the explicit float mode; the rest of the
  ops area is untouched (see §9).

## 3. Files

- `src/ops/hyper.zig` — the four hyper-connection ops and their two activations: every function
  gets an explicit strict float mode so the multiply-then-add order written in the source is the
  order the back end runs, in every optimize mode. Appendix A.
- `tests/golden/hc_mix_test.zig` — the test's own plain-f32 reference of the same four steps:
  its derive helpers and the re-derivation test get the same explicit strict float mode, so the
  reference the pins were measured with is the reference that runs in `ReleaseSafe` and
  `ReleaseFast`. Appendix B.
- No other file changes: `build.zig`, `build.zig.zon`, `fitness/`, `docs/` and the generated
  `tests/golden/ops/README.md` stay as they are.

## 4. Design

No new declaration, no signature change, no new constant. The change is one statement form, the
one the task names:

```zig
@setFloatMode(.strict); // first statement of the function body
```

Sites (Appendix A and B are the only owner of the text; these names are what the fences hold):

- `src/ops/hyper.zig`: `sigmoid`, `silu`, `grouped_norm`, `low_rank_activation`, `gate_and_mean`,
  `combine`.
- `tests/golden/hc_mix_test.zig`: `derive_norm`, `derive_silu`, `derive_mixed`, `derive_combine`,
  `derive_sums`.

Why this is the whole cause in `ReleaseSafe`: the failing test pins `measured_combine_ulp` at
`measured_combine_ulp = 8_192` and `zig build test -Doptimize=ReleaseSafe` answers
`expected 8192, found 0` — the reference computed the golden value itself, bit for bit, at the
element the pin names (`golden output[8160] bdbf6000 is 8192 ulps from bdbf8000` is the `Debug`
line for the same element). The only way the same source, fed the same bytes, returns the
recorded value exactly in an optimized build and misses it by 8 192 ulps in `Debug` is that the
optimized build changed the arithmetic: it contracted `block * w` and the following `+ residual`
into one fused multiply-add, whose product is not rounded before the add. The reference generator
turns exactly that off (`-mno-fma -ffp-contract=off`), and the op's own header comment in
`src/ops/hyper.zig` promises "no `@mulAdd`". `.strict` is the declaration that keeps that promise
against the optimizer.

Invariants to keep:

- The four `measured_ulp` / `measured_combine_ulp` / `hyper_measured_ulp` tables keep their base
  values in all three modes; that is what the report must show.
- `hc_ulp_max = 20_480` and every other limit are unchanged (§9).

## 5. Template

`src/quant/iq3_xxs.zig` and the other `src/quant/*.zig` headers state the same promise in prose
("no `@mulAdd`, nothing reassociated"); `src/ops/hyper.zig:combine` is the function whose body
already spells the order out. The statement form itself is the one the task names. Nothing to
invent.

## 6. Steps

1. `git rev-parse --short HEAD` → `fcfea30`. Record it; every "before" command runs against it.
2. Apply Appendix A and Appendix B (both are `git apply`-able diffs against `fcfea30`). Nothing
   else.
3. `zig fmt --check src tests` → silent; `zig build test` in `Debug` → `exit=0`. Paste the
   `Build Summary:` line.
4. `ZIG_LOCAL_CACHE_DIR=$TMPDIR/zl-rs zig build test -Doptimize=ReleaseSafe` → `exit=0`. Paste the
   `Build Summary:` line and the six `golden output[...]` lines the test prints.
5. `ZIG_LOCAL_CACHE_DIR=$TMPDIR/zl-rf zig build test -Doptimize=ReleaseFast` → `exit=0`. Same paste.
6. Before/after ulp table for the report: the `golden output[...]` lines and the four pinned
   tables from the base run (already in `$TMPDIR/base-rs.log`, `$TMPDIR/base-rf.log`) beside the
   three mode runs above. The numbers are identical; the only difference is that the two
   optimized modes stop failing.
7. `fitness/run.sh . "$TMPDIR/fit"` → `exit=0`, and paste its table plus the
   `Mutation:` line of `$TMPDIR/fit/fitness.json`.

## 7. Tests

No new test: this task changes when the existing arithmetic happens, and the existing pins are the
assertions. The implementer runs, and reports, the tests that already pin it, in each of the three
modes:

1. `hc_mix_test.test.the combined streams add the scaled block output to each residual stream` —
   asserts `measured_combine_ulp` equals `8_192` and the `hyper_measured_ulp` pair equals
   `{0, 2, 128, 8192}`. This is the test that fails at base in `ReleaseSafe` and `ReleaseFast`.
2. `hc_mix_test.test.grouped_norm matches the recorded bytes for the norm step` — asserts the
   pinned `{16, 2, 17408}` and `{23, 2, 20480}` pair against `hc_ulp_max`.
3. `hc_mix_test.test.low_rank_activation matches the recorded silu of the low rank output` —
   asserts the silu step's pinned distance and differing count.
4. `hc_mix_test.test.the mixed streams match the recorded bytes` — asserts the mixed step's
   pinned distance and differing count.
5. `hc_mix_test.test.every op agrees with what the test itself derives` — asserts the
   `hyper_measured_ulp` tables, the product against the test's own reference: the pair that moves
   if the two sides are optimized differently.
6. `hc_mix_test.test.every recorded value the test reads is finite and inside the strict gates` —
   the negative-space test over the fixture: it holds the limits the fixture is built under, so a
   rewrite of the arithmetic that changed a gate value would show here.
7. `hc_mix_test.test.the README states the largest distance and the ulp limit` — pins the printed
   sentence that carries the ulp numbers, so a limit change cannot slip through the generated
   README.

If any of 2–5 moves off its base value in an optimized mode after the fix, that is a Deviation to
report with the measured number, not a value to re-pin.

## 8. Fitness risks

| gate (from `fitness/manifest.json`) | risk | how the plan avoids it |
| --- | --- | --- |
| `test` / `test_ok` | the two optimized modes fail at base | Appendices A and B make all three modes pass; §6 steps 3-5 |
| `fmt` / `fmt_ok` | a hand-added statement breaks `zig fmt --check` | `@setFloatMode(.strict);` is one line, one indent; §6 step 3 |
| `line_length_max`, `fn_lines_max` | added lines push a function over | each added line is 33 columns; no function's body grows by more than one line |
| `assert_density`, `vacuous_asserts` | a new assert with no independent content | the plan adds no assert |
| `golden_regen_ok` | a needle in the generated README moves | no golden byte, no generator input and no README sentence changes |
| `mutation_ok` | the mutation pass runs on the diff | the diff is statements, not logic; a deleted `@setFloatMode` line is killed by the failing pin in modes the gate builds |

```fitness-prediction
{"line_length_max": 100, "fn_lines_max": 61, "assert_density": 2.35, "asserts": 143, "tests": 30, "loc": 30457, "functions": 690, "fmt_ok": 1, "test_ok": 1, "build_ok": 1}
```

## 9. Out of scope

- Do not change any ulp limit, and do not re-pin any `measured_*` table: not `hc_ulp_max`, not
  `combine_ulp_limit`, not `measured_combine_ulp`, not `hyper_measured_ulp`, not `measured_ulp`.
  If an optimized run lands on a different number, report it as a Deviation and stop.
- Do not touch `src/ops/` outside `hyper.zig`, and do not touch any other `tests/golden/` file.
  The other ops also call `@exp`, and the same mode dependence may be latent there; that is a
  separate backlog task, not this one.
- Do not change `tests/golden/gen/run.sh`, the recorded golden bytes, or
  `tests/golden/ops/README.md`.
- Do not add a `@mulAdd`, an FMA intrinsic, a hand-rolled `expf`, or a new file.
- Do not write `factory/questions/T-111.md`: this plan changes no limit, so the task's stop
  condition does not apply.
