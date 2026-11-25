VERDICT: APPROVE

Judged over `9e467d468b9f714acbda1ec8af51b504be748441` → working tree for `src`, `tests`, `bench`,
`build.zig`, `build.zig.zon`: `src/ops/hyper.zig` (+429), `src/ops.zig` (+7/-0),
`build.zig` (1 row), `tests/golden/hc_mix_test.zig` (+188). No golden `.bin`, no generated README,
no generator, no `bench/`, no `fitness/` line changed (`git diff --name-only` lists four files).

## Plan conformance

All six steps are present and every §6 check reproduces: `grep -c 'hyper_module' src/ops.zig` = 5,
`grep -c '@import("ops/hyper.zig")' src/ops.zig` = 2, `build.zig:89` ends `.takes_ops = true },`,
`grep -c '' build.zig` = 107. `hyper.zig` is anchored through `src/ops.zig` (pub consts plus the
`comptime { _ = @import("ops/hyper.zig"); }` at `src/ops.zig:58`), so it and its tests are compiled —
my unit-test plants failed as `ops.hyper.test.…`, which is the proof.

Deviations audited against `plan.md` by grepping every cited line: 364, 372, 376, 384, 586, 594,
610, 622, 646, 693, 763, 844, 864-866 all hold the quoted text; `hyper_bound` really is declared at
plan.md:156 and read nowhere in Appendix B (plan.md:260-261 promises a `within_ulp_bound` against
`hyper_bound` that plan.md:844 contradicts), so dropping it avoids dead code and the equality pins in
`check_stage` are strictly stronger. Deviation 5's added `stream_count == 1` call is ordered by
plan.md:240 (item 8), and deviation 6's nine comment lines are ordered by plan.md:271 (item 13) —
neither is scope creep. Every §7 test name is shipped, under §7's name. One report slip: deviation 1
cites `plan.md:586` for the `{3, 4, 3000, 4000}` fixture, which sits at `plan.md:582`.

## Correctness

Traced by hand and by measurement (scratch copy of `src tests build.zig build.zig.zon` under
`$TMPDIR`, Debug, shared `ZIG_LOCAL_CACHE_DIR`; control run exit 0, and the same tree fails when
planted — `22/23 tests passed (1 failed)`).

- Grouped norm is bit-for-bit for the right reason: f32 products widened per product, summed in f64,
  one narrowing to f32 for the mean, `1/sqrt(mean+eps)`, then `(x*scale)*gamma` — the same operations
  as `ggml-cpu/ops.cpp:3957-3964`, whose exact lines the comment cites. `x*(scale*gamma)` instead of
  `(x*scale)*gamma` breaks the stage-0 pin (`expected 0, found 2` differing), so the "bit for bit"
  claim in the task is pinned, not asserted.
- `low_rank_activation` scales before `silu` (`:286` of the graph); taking `silu` first fails the unit
  pin and is the difference between the pinned `0x3F3B_26A8` (silu(1)) and `0x3F7B_6541` (silu(4)/4).
- `gate_and_mean` keeps stream-major indexing and one scale on the sum; the summation-order fixture
  (`{1e8, …}` cancelling pair) separates 0.25 from 0.5, which I reproduced.
- `combine` reads its own residual row per stream and weights by `2*sigmoid(inject/hc)`; the numeric
  claims in its test comment (15.284782 = `0x4174_8E78`, 27.046375 = `0x41D8_5EFA`, and the swapped
  order's 12.946041 / 23.928055) are all true against Zig's `@exp`.
- Guards: every chain is `stream_count == 0` first, so no length is taken modulo 0; the refusal tests
  feed inputs that trip two adjacent guards and expect the earlier error (count 0 with an empty
  section; `out.len == 0` with whole `xn`; a part vector). `xn.len == out.len * stream_count` and
  `block.len * stream_count == out.len` are asserts, matching `conv1d.zig:63-65`, and are only reached
  from the true side — the implementer's own Concerns say so, and the plan dictates the split.
- Test fixtures carry the strong form the repo asks for: outputs pre-filled with an unrepresentable
  NaN and pinned after refusals; `assert(output_at(0, inject_at) != 0)` pins the fixture, not the code;
  the little-endian copy test feeds bytes the rest of the suite never sees.

Hand plants (tool-unreachable: state over time, index transposition, reassociation, test-helper
bodies, golden tables) — 9 planted this session, 8 killed:

| plant | result |
|---|---|
| `total` accumulator hoisted out of the element loop (`hyper.zig:156`) | killed (`expected -6, found -3`) |
| stream/element index transposed in the mean (`hyper.zig:158`) | killed (both golden tests) |
| `residual[base+element]` → `residual[element]` (`hyper.zig:198`) | killed (7 680 differing) |
| `f32_values` reading big-endian (`hc_mix_test.zig:192`) | killed (panic) |
| `gate`/`xn` arguments swapped at the golden call (`hc_mix_test.zig:749`) | killed |
| `hyper_worst_index[0][2]` 861 → 862 (`hc_mix_test.zig:702`) | killed — the index tables bite |
| `silu(lo)*inverse` instead of `silu(lo*inverse)` (`hyper.zig:128`) | killed |
| `(x*scale)*gamma` → `x*(scale*gamma)` (`hyper.zig:110`) | killed |
| scale each stream instead of the sum (`hyper.zig:159-161`) | **survived** — see Notes |

## TigerStyle

No loop unbounded, no recursion, no allocation, no swallowed error, no history reference. Names
follow the file's existing pattern; cites carry the source file and function. Comments explain why
and are, with the two exceptions under Nits, facts I checked: `vec.h:1046-1048`,
`vec.cpp:390-393`, `unary-ops.cpp:31-33`, `ops.cpp:3960/3963/3964`, `qwen4exp.cpp:298`, `:332-333`,
`hc_mix.c:249`, README's `10240 x 320` / `320 x 10240` rows all match the sources. `sigmoid`'s
saturation claims are true (`sigmoid(500) = 1.0`, `sigmoid(-500) = 0.0`). No function split to dodge
the length limit (`fn_lines_max` unchanged at 65). `assert(inverse > 0.0 and inverse <= 1.0)` is a
compound assert where TigerStyle prefers two, matching `cli/dequantize.zig:78` and
`ops/router.zig:105`.

## Mutation

`fitness.md`: 69 planted, 69 killed, 11 did not compile, 0 survived, 0 claimed equivalent — so there
were no equivalence claims to judge, and no `tests/equivalent_mutants.jsonl` entry in the diff. The
pass is not vacuous (it reached `src/ops/hyper.zig` guard chains and the `build.zig` row), and my
hand plants above cover the state-over-time and reassociation shapes it cannot plant.

## Nits (non-blocking)

- `src/ops/hyper.zig:219-220` — the comment is inverted: "with one mean over all four elements the
  first row is a thousand times the second". Measured on this fixture (`x = {3, 4, 3000, 4000}`,
  gamma 1, `epsilon_model`): one shared mean answers `0.0011999995` for the first row and
  `1.1999771` for the second, so the first row is a **thousandth** of the second (the numbers three
  lines below, `0.0011999995` and `0.0015999993` for the first stream, are already right). Say
  "the first row is a thousandth of the second". Plan-dictated text (`plan.md:581`); the
  deviation-4 pass corrected ten other plan comments and missed this one.
- `src/ops/hyper.zig:15` — the citation `qwen4exp.cpp:284` points at a blank line; the down
  projection that reads `xn` is `:285` (`ggml_tensor * lo = build_lora_mm(w_down, xn);`), with the
  inject projection at `:316` and the mean at `:298` already correct. Cite `:285`.
- `src/ops/hyper.zig:159-161` — the "scale the sum once" order is untested: replacing
  `total += xn[at] * sigmoid(gate[at]); … out[element] = total * inverse;` with
  `total += xn[at] * sigmoid(gate[at]) * inverse; … out[element] = total;` passes 436/436, because
  `1/4` is a power of two and scaling each term is exact, so no four-stream input can tell the two
  apart (which also makes the README's "not divided per stream" and `hc_mix_test.zig:546-548`
  unpin-able at that count). Pin it with a three-stream case in the `gate_and_mean` tests: `xn =
  {1e8, 3, 1}`, `gate = {0, 0, 0}`, `out.len = 1`, `stream_count = 3` — the sum-then-scale answer is
  `16666667` (`0x4B7E_502B`) and the per-term answer is `16666668` (`0x4B7E_502C`), measured.

## Notes

- The surviving plant above is equivalent for `stream_count = 4`, the count both recorded cases and
  the model fix, so nothing the shipped code produces is wrong; only a non-power-of-two count makes
  the two orders differ, and the third nit is what would pin it. It is not a defect of this change:
  the claim that the recorded bytes pin "not divided per stream" predates it (`README`, generated).
- `hyper_measured_ulp[1][3]` and `hyper_worst_index[1][3]` are never read (case 1 has no stage 3), so
  those two `0`s are inert table entries kept for symmetry. Not worth a cycle.
- Gate values are all where this diff should put them: `tests` 420 → 436 (12 unit + 4 golden),
  `loc` +625, `assert_density` 2.0276 → 2.0386, `usize_count` and `allocation_sites` unchanged.
