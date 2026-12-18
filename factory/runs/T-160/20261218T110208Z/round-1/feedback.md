VERDICT: APPROVE

## Plan conformance

Diff is `src/ops/matvec.zig`, `src/quant/q8_0.zig`, `src/quant/q8_k.zig` only
(`git diff --name-only c65c8a2` adds just the run journal): no golden file, no `build.zig`, nothing
outside §6/§7. §6 steps 1–7 are all present: the row finiteness scan in both quantizers, the
Q8_0 degenerate branch on the stored f16 scale, the Q8_K reciprocal guard, the clamp in both
quant loops, the `scale == 0` special case and the `!amax` branch gone, `write_input`/`matvec`
propagating (`catch unreachable` gone from both arms), doc comments rewritten, and the stale prose
grepped out. §7's tests are all shipped: 18 new blocks — `grep -c '^test '` gives q8_0 10→18,
q8_k 8→16, matvec 12→14 — matching `tests 837 → 855`.

## Correctness, traced by hand

Q8_0: `scale = amax/127`, stored as f16; the guard zeroes exactly the blocks whose stored bits are
`0x0000` (scale ≤ 2^-25, since `f16(2^-25) == 0` and `f16(2^-24) == 0x0001`, both comptime-asserted
at `src/quant/q8_0.zig:45-47`) or carry the all-ones exponent (scale ≥ 65520 → `+inf`). Past the
guard, `scale > 2^-25`, so `1.0/scale < 2^25` is finite and `|value·reciprocal| ≤ 127·(1+2^-23)`,
which is why the clamp never fires and `@intFromFloat` is total — the plan's bound argument
(plan.md:32, 80) holds arithmetically. Q8_K: `reciprocal = -127/largest` is computed before the
guard, so `largest == 0` (an all-zero block) now divides to ±inf and is zeroed; measured that it
does not trap (the all-zero and 1.4e-45 tests pass in Debug here and in the `tests-releasesafe`
gate). `reciprocal` finite implies `|largest| ≥ 3.73e-37` (normal), and the stored scale
`1/reciprocal = -largest/127 ≤ floatMax/127` is always finite, so the one guard covers both halves.
`out` and `input_row` are untouched on refusal (scan runs over the row before the block loop);
callers all use `try` with inferred error sets (`src/model/{ffn,attention,output_head}.zig`).

Reference numbers re-measured here (numpy f32→f16), not taken from the report: `7.0/127` →
`0x2B0E`; `1e-38/127 = 7.87e-41` → `0x0000`; `1e-6/127 = 7.87e-9` → `0x0000` with reciprocal
`1.27e8`; `2^-25` → 0, `2^-24` → 1; `floatMax/127 = 2.68e36` → `0x7C00`. Q8_K:
`-127/-3e-37 = +inf`, `-127/-4e-37 = 3.175e38` (finite, scale `3.15e-39` = `0x0022_4BD2`),
largest `5.0` → `0xBD21_4285`, `floatMax` → `0xFC01_0204` with sums `-2032`. So the shipped goldens
are right and plan.md:151's `0xCE7F_FFFF` was wrong.

## Plants I ran (this session)

Scratch copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with its own
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`; baseline `zig build test -j4` exit 0 (copy verified
byte-identical to the worktree afterwards). One plant per command, 11–20 s each with the shared cache.

1. `q8_k.zig` guard reverted to the base shape `if (amax == 0.0)` → exit 1, killed.
2. `q8_k.zig` guard's `@memset` deleted, `continue` kept → exit 1, killed.
3. `matvec.zig` `.q8_0` arm `try` → `catch unreachable` → exit 1, killed: the matvec refusal tests
   do reach the quantizer and need the error to propagate.
4. `q8_0.zig` row scan moved inside the block loop → exit 1, killed: the "writes no byte of the
   row" tests have teeth.
5. `q8_0.zig:34` `f16_top_exponent = 31745` (the tool's own `limit` mutant) → `error: 1
   compilation errors`: this is one of the 3 invalid mutants — the new comptime assert rejects it,
   so the constant itself is unmutatable. Fine.
6. `q8_0.zig` clamp deleted in a compile-clean form (`@intFromFloat(@round(value * reciprocal))`) →
   `31/31 steps succeeded; 1007/1007 tests passed`, survived. Expected and harmless: no input can
   tell them apart (the bound above), the clamp is a totality guard, and the tool cannot plant it
   (statement-delete of `const bounded` does not compile), so no equivalent-mutants claim is owed.
7. `q8_0.zig:103` comparison widened to `stored_scale & f16_top_exponent >= 0x6400` — zeroes every
   block whose f16 scale ≥ 1024, i.e. `amax ≥ 130_048` — → `1007/1007 tests passed`, exit 0,
   **survived**. That is the one real gap; see nit 3.

## Gates, gaming, and the mutation pass

The mutation gate is informative here, not vacuous: 17 generated (my own `--mutants` listing over
the same three files reproduces 17), 14 planted, 14 killed, 3 invalid, and the set covers both row
scan guard-deletes, the degenerate-branch statement-delete, the arithmetic/operand mutants on the
clamp and reciprocal, and the matvec arms. No new vacuous assert: `assert(largest_quant ==
quant_max)` pins a derived value against the block's own scale and would fire if the scale came from
somewhere else, and the refusal tests prefill with `0xFF`/`unwritten` and assert the whole buffer.
`assert_density` 2.0065 against the 2.0 floor (base 2.0082) leaves 0.0065 of headroom — a later
round that deletes asserts has almost none. `fuzz_edges` 844 vs 845 is noise: the only fuzz test is
`src/gguf/fuzz.zig`, which never calls a quantizer. The report's worry about an intermittent
test-runner panic did not reproduce in my 8 runs; the fork-and-assert helper it names
(`std/ops/vec_dot_float.zig`) is untouched by this diff. Forward output: the advisory rows in
fitness.md match the report's paste value for value (layer 1 `1.61806121468544e-4`, logits rel_l2
`0.6459219603396198`, `routes: 48 … 3`), and every `track` row equals `previous`, so no real-model
block changed representation.

## Deviations audited — all five grepped

- Deviation 1 grepped at plan.md:151 ("the reference answers scale bits 0xCE7F_FFFF... (measured)"):
  real, and my own measurement of `0xFC01_0204` confirms the correction.
- Deviation 2 (two tests beyond §7) grepped in the plan's `Revised during the build` block: both
  pin one half of a guard apart from the other (the 1e-6 case: finite reciprocal, f16 scale 0; the
  `-3e-37` case: the reciprocal-overflow side). In scope, keep.
- Deviation 3 (fixture shapes) checked: `case * 128` really would run past a 256-element block, and
  `0xBD21_4285` matches the existing second-block row I measured.
- Deviation 4 ("13 new test blocks" → 18): current plan.md:206 already reads 18, so this corrects
  superseded plan text; nothing to audit in the tree.
- Deviation 5 (one base comment edited) is not a deviation at all: plan.md:106 (step 6) orders the
  grep `'needs no branch\|no quant needs the clamp\|scale == 0'` for prose stating the old rule.

Process note for the retro, not an item: the implementer wrote `plan.md` (the `Revised during the
build` block, the §8 numbers, the fitness-prediction fence) and the orchestrator committed it in
`7a4a023`; AGENTS.md does not list `plan.md` among an implementer's writable paths. No product line
is involved.

## Nits (non-blocking)

- `src/quant/q8_0.zig:116` — the comment "ggml's cap on the way to the byte" attributes the cap to
  the cited source, and it is not there: `quantize_row_q8_0_ref` in Strata's `ggml-quants.c` writes
  `y[i].qs[j] = roundf(x0);` with no cap, and only `quantize_row_q8_K_ref` caps
  (`y[i].qs[j] = MIN(127, v)`). Drop the source attribution at q8_0.zig:116 and name it as this
  writer's own cap that keeps `@intFromFloat` total; keep the wording at `src/quant/q8_k.zig:113`,
  where it is true.
- Three fixture comments describe indices the code does not write: `src/quant/q8_0.zig:515`
  `x[case * 15]` puts the non-finite value at 0, 15, 30 while the comment says "the first, a middle
  and the last element of the block" (`block_elements` is 32, so the last is 31) — either write
  `block_elements - 1` for the third case or fix the comment; `src/quant/q8_k.zig:456`
  `case * 100` gives 0, 100, 200 of a 256-element block, not "the last element";
  `src/quant/q8_k.zig:398` "32 blocks' worth of the smallest value f32 holds" — the row is
  `block_elements` = 256 elements, one Q8_K block (32 is the Q8_0 count). Same pass:
  `src/ops/matvec.zig:111` says "a value of `x` that is not a number as `NonFiniteActivation`"; the
  refusal covers ±inf too, so "not a finite number".
- The new Q8_0 guard's upper comparison is pinned on one side only. Plant `stored_scale &
  f16_top_exponent >= 0x6400` at `src/quant/q8_0.zig:103` (zeroes every block whose stored f16 scale
  is ≥ 1024, `amax ≥ 130_048`) and `zig build test` in a fresh copy of `src tests build.zig
  build.zig.zon` prints `Build Summary: 31/31 steps succeeded; 1007/1007 tests passed`, exit 0.
  plan.md:128-129 claims the smallest-subnormal test covers "the overflow comparison at 65504"; no
  shipped test comes near that scale. Add the two neighbours to the overflow test at
  `src/quant/q8_0.zig:479`: `x[0] = 8_321_000.0` (scale `65_519.68` → f16 `0x7BFF` = 65504, the
  largest finite → quantized, quant 127) and `x[0] = 8_321_040.0` (scale `65_520.0` → f16 `0x7C00`
  → the 34 zero bytes). Those straddle the guard exactly: 65520 is the first scale that rounds to
  infinity.
