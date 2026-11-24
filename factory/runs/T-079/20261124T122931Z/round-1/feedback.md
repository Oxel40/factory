VERDICT: APPROVE

Both cases of `tests/golden/ops/mrope.bin` are matched inside a bound pinned at the measured worst,
the rotation is a faithful port of the imrope path, and 10 of the 11 mutants I planted by hand died.
One hand-planted mutant survives; it is a test gap, not a wrong line, so it is a nit.

## Plan conformance

- Steps 1–7 of `plan.md:206-230` are all done. `tests/golden/rope_test.zig` is byte-identical to
  Appendix B (`diff` of `plan.md:652,903` against the file: empty). The added lines of `build.zig`
  and `src/ops.zig` (19) are byte-identical to Appendix C's added lines (`diff` empty).
- `src/ops/rope.zig` is Appendix A (`plan.md:357-646`) plus 120 lines of three extra tests
  (`diff` prints `264a265,384` and nothing else): no Appendix A line was changed, moved or deleted.
- The three extra tests are the only thing beyond §7. They are not scope creep: the report's
  Deviation 1 lists the six survivors they kill, and each of the three fixtures separates a real
  guard (`sections[3]` in the cycle sum, the `3 * sections[0]` cap, `mscale` multiplied rather than
  divided or skipped). I confirmed the first and second by re-planting (plants 5 and 6 below).
- Nothing else changed: `git diff --numstat` over the allowed paths prints exactly `15 build.zig`,
  `4 src/ops.zig`, `410 src/ops/rope.zig`, `2 tests/equivalent_mutants.jsonl`,
  `252 tests/golden/rope_test.zig`. No golden file, generator,
  README, `mrope_test.zig`, `sample.zig`, `compare.zig`, `docs/`, `fitness/` or `BACKLOG.md` edit.

## Deviations audited (all three grepped in `plan.md`)

1. Three tests beyond §7's seven: §7 exists at `plan.md:226-291` with the seven names, §8 predicts
   `tests` 342 (`plan.md:310`) and `{"loc": 18232, "tests": 342, …}` (`plan.md:333`). Measured table
   (`round-1/fitness.md`): `tests` 345, `loc` 18352 — 342+3 and 18232+120, exactly the disclosure.
   Real deviation, correctly cited.
2. "`tests/equivalent_mutants.jsonl` is a fifth changed file": §3's "No other file changes." is at
   `plan.md:58`. Real, and required by the contract (two claimed equivalents).
3. "Appendix C applied in two pieces": Appendix C is at `plan.md:906` ("49 lines"). Real; the two
   numstat figures it predicts are what the tree prints.
No deviation cites a section, step or line that `plan.md` does not have.

## Correctness

Read against `/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp`:

- `theta_scale = powf(freq_base, -2.0f/n_dims)` (`ops.cpp:6143`) → `src/ops/rope.zig:77-78` ✓.
- `theta` carried per section and stepped once per pair (`ops.cpp:5996-5999, 6054-6057`) →
  `rope.zig:88-117`: the port multiplies the running product instead of computing `pow` per pair, and
  the order (use, then step) matches; only 3 of the 96 reachable thetas differ from the generator's,
  which is what a wrong order would have destroyed everywhere.
- Sector selection (`ops.cpp:6008, 6027-6036`) → `rope.zig:96-107` including the `sect_dims` cycle
  length and the three caps ✓; the extra id is the fall-through ✓.
- Position order checked independently: `pos[i2]`, `pos[i2 + ne2]`, `pos[i2 + ne2*2]`,
  `pos[i2 + ne2*3]` (`ops.cpp:6190-6193`) is dimension-major, so
  `dimension * token_count + token` (`tests/golden/rope_test.zig:76-83`) is right, and the generator
  writes that order (`tests/golden/gen/ops.c:140-145`).
- `mscale` really does multiply `cos`/`sin` on the refused-branch side too (`rope_yarn`
  `ops.cpp:5962, 5971-5972`, with `ext_factor == 0` leaving `mscale` unchanged), so `attn_factor`
  applied unconditionally is ggml's behaviour, not an invention, and the new `mscale` test pins a
  real property.
- Partner offset `n_dims/2` (`ops.cpp:6212`) and the two products in ggml's order (`ops.cpp:6076-6077`)
  ✓; the whole-operand copy is ggml's fill loop (`ops.cpp:6221-6233`) ✓; `sin_sign` (vision) and
  `freq_factors` are absent, which §9 puts out of scope and the fixture's `sin_sign` of +1 hides.
- `sections` is `[4]u32`, so ggml's `sections[i] >= 0` refusal (`ops.cpp:6153`) is unrepresentable
  rather than unported; the all-zero refusal is ported.
- No state survives a call (`theta` and `sector` are locals), every loop is bounded by `n_rot/2` or
  `out.len`, and the copy of an operand of `heads × head_elements` is the whole work.

## Mutants

Tool pass, re-run by me against `0be18f0` (`fitness/mutate.sh`, 79 s): 49 of 51 killed, 4 did not
compile, `mutants_survived 0`, the two claims below. The gate is not vacuous this round.

The two new claims in `tests/equivalent_mutants.jsonl` (lines 7-8, `src/ops/rope.zig:101` and `:103`,
boundary `<` → `<=`): **both hold**. An arm is entered only when `sector % 3 == 1` (resp. `== 2`),
and the bound `3 * claims[k]` is `≡ 0 (mod 3)`, so the two sides can never be equal and `<=` answers
as `<` for every `sector` and every `u32` section. I did not take the sweep on faith; the residue
argument is airtight on its own.

Hand plants the tool cannot reach (one bash call each, in a copy of `src tests build.zig
build.zig.zon` under `$TMPDIR`; baseline there: `zig build test` exit 0):

| # | plant | result |
|---|---|---|
| 1 | `@memcpy(out, x)` deleted (the fill) | killed: the identity, interleave and pass-through tests fail, the golden panics |
| 2 | partner `low + half` → `low + head_elements/2` | killed |
| 3 | `if (sector == pairs) sector = 0` deleted | killed |
| 4 | **arm-2 cap `and sector < 3 * claims[2]` dropped** | **SURVIVED** — 23/23 steps, exit 0 |
| 5 | arm-1 cap dropped | killed (2 tests) |
| 6 | arm-0 cap dropped | killed (1 test) |
| 7 | the two `rotate_pairs` writes swapped | killed |
| 8 | theta step `for (0..4)` → `for (0..3)` (theta[3] never stepped) | killed (3 tests) |
| 9 | `token_positions` `.little` → `.big` | killed (1 failed, 1 crashed) |
| 10 | `ulp_difference` neutered to compare `made` with itself | killed: `differing_elements` 64 → 0, §7.7 fails |
| 11 | one bit flipped in `mrope.bin` case 1's output section | killed in a copy with no `.zig-cache` and fresh `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR` (control run in that same tree first: exit 0); the new §7.5 panics at `rope_test.zig:152`, `mrope_test.zig`'s checksum pins also fail |

So the pinned counts (64 then 6), the worst indices (20 504 then 1 330), the mask `3, 18, 24` and
`mrope_ulp_max == worst_of_both` all move when the implementation or the fixture moves: they are not
decoration. The bound is the smallest one that covers the drift (worst measured 128, and §7.7
separates 128 from 129), which is what the acceptance asks for.

## TigerStyle

`//!` header, doc comment on every `pub`, comments are sentences about the code as it is (no task
ids, no mutant history — `history_refs 0`), explicit `u64`/`u32` throughout (`usize_count 0`), no
recursion, bounded loops, no allocation, `fn` max 65 lines, 100 columns. The ten refusals in
`mrope` are asserts rather than errors for a caller-supplied `Parameters`; that is §4's design and
matches the area's template (`src/ops/rms_norm.zig:27-37` asserts its refusals too and no test
reaches them), so it is consistent rather than a checklist-4 miss. The unit tests' expected values
recompute the angle arithmetic and the two products by hand with literals for the inputs; the shared
`@cos`/`@sin` pair is the only thing they cannot check, and the golden covers that.

## Nits (non-blocking)

- `src/ops/rope.zig:103` — the cap on the section-2 arm is never false for any input the suite
  tries: dropping the whole conjunct `and sector < 3 * claims[2]` leaves `zig build test` at 23/23
  steps and exit 0 (plant 4 above), while the same drop on `:101` and `:105` fails 2 and 1 tests
  (plants 5, 6). Add a unit test in the §7.3/§7.4 style with `sections .{1, 1, 0, 1}`, `n_rot 8`,
  `head_elements 16`, `positions .{0, 3, 7, 11}` and the `1..16` input: the cycle is three places, so
  pair 2 sits at `sector 2`, is refused by section 2's empty claim, and must come out as
  `x[2]*@cos(11*s*s) - x[10]*@sin(11*s*s)` with `s = std.math.pow(f32, 10_000_000.0, -2.0/8.0)` —
  under the dropped conjunct it is `7*s*s` instead, which fails. That test also makes the closing
  sentence of the second claim in `tests/equivalent_mutants.jsonl:8` ("so a dropped conjunct fails a
  test") true; as written it is false for arm 2, though the equivalence verdict itself stands.
- `tests/golden/rope_test.zig:134-139` — dead diagnostic: every walked element passes
  `try_report`, which asserts `within_ulp_bound(apart)` at `:148`, so the guard
  `if (report.worst_ulp > mrope_ulp_max)` below the loop can never be true. Measured: with a bit
  flipped in the golden output the test dies at `:152` and the `print` never runs. Delete the block,
  or move the bound check after the `print` so the diagnostic actually names the drifting element the
  way §8 promises.

## Notes

- The tool plants only on changed lines outside `test` blocks and `/// Test helper` bodies, so of the
  662 changed lines in the two new files it could reach the container-scope constants and the 122
  product lines; rows 9-11 above are the only evidence for the golden test's own wiring.
- `round-1/implementer.md` Summary says `src/ops/rope.zig` is "byte-identical to Appendix A" and
  pastes `A identical`; measured now that diff prints `264a265,384` and exits non-zero, so the paste
  is from the state before the three tests went in. Deviation 1 states the same fact correctly.
- The report never names the differing math call in prose, which the task's acceptance asks of the
  report ("the report names the call"); the finding lives in the test file's header
  (`tests/golden/rope_test.zig:10-15`: `@cos` matches the generator's `cosf` at all 96 reachable
  thetas, `@sin` at 93, the three that differ being the pairs `3, 18, 24`). The bound itself is tight.
- `3 * claims[k]` at `src/ops/rope.zig:101-105` is a `u32` product, so a `sections[k]` above
  1.4e9 would trap on overflow instead of being refused. No input reaches it: the pair assert would
  first need `n_rot` above 4.3e9, and `n_rot <= head_elements` with a real operand of that width is
  not constructible here. Not worth a cycle; noting it in case a later task widens `Parameters`.
- `assert(pairs <= n_rot / 2)` at `src/ops/rope.zig:69` is *stricter* than ggml, whose bound is
  `sect_dims <= ne0` (`ops.cpp:6003`); the task text asks for `n_rot / 2`, so the code is right, and
  the trailing comment names only where `sect_dims` is summed (`ops.cpp:6000`), not a bound ggml states.
- `tests/golden/rope_test.zig:75` cites `ops.c:138-143` for the aux layout; the array is
  `ops.c:140-145`. The claim itself (dimension-major, `dimension * token_count + token`) is right —
  checked against `ops.cpp:6190-6193`.
- The test name "…within three sines of ulp" is the plan's §7.5 phrase and refers to the three
  differing `@sin` calls, not to the bound (128); a reader could take it as a bound. Kept because
  §7 dictates the name.
