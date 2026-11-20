# T-048 round 1 — evaluation

VERDICT: REVISE

The plan's edit set is shipped exactly (§10 applied to `e57909f` plus the one declared deviation
line — I applied the appendix to a scratch base and diffed against the tree: the only difference is
`src/quant/k_quants.zig:649`, `comptime block` → `` `distinct` count``, which is true and is needed
by the T-033 cut). The acceptance criterion holds, measured here: base `zig build test` exits 0 and
prints 1 641 `sample N element M:` lines over a 1 645-line log; this tree exits 0 with a **0-line**
log. Every comment counterfactual the round puts in the tree is a measured fact (I re-ran them;
Mutation below). What is missing is the *bound* half of the three refusals the task added: each new
guard now has an input that reaches it, but three of them can be weakened or moved and the suite
stays green — the same shape the lessons record twice already.

1. `tests/golden/dequantize_test.zig:178` — `if (walked.samples == sample_count_max) return
   error.SampleCountTooLarge;` is reached by the new test at `:301-310`, but its boundary is
   unpinned: that test's only input has **six** samples where the limit is three. Two mutants
   survive the whole suite in this session: `>` instead of `==` (green, exit 0), and `==
   sample_count_max + 1` — the guard firing one sample late — also green. A file with four samples,
   which the limit exists to refuse, is walked to its end by both. Do instead: add a four-sample
   input to that same test, e.g. after `:310`
   `const quad = samples_q4_k ++ samples_q4_k;` then
   `try std.testing.expectError(error.SampleCountTooLarge, check_file(quad, .q4_k, true));`
   (74 816 bytes, 4 × 4 096 elements; keep the six-sample case, it is the one the task text asked
   for). Verified in a scratch copy: the addition passes unmutated, and it kills both mutants —
   each then reports `expected error.SampleCountTooLarge, found .{ .samples = 4, .elements = 16384 }`
   in that test. (Raising `sample_count_max` itself is not plantable: the `comptime
   assert(sample_count_max == 3)` at `:89` makes it a compile error — that part is fine.)
2. `tests/golden/dequantize_test.zig:126` — the `EmptySample` guard survives being weakened to
   `elements == 0 and byte_count == 0` (green, exit 0) because the only 0-element fixture,
   `:286-288`, declares `byte_count = 0` too: the guard's own condition is only tested at its
   degenerate value. Do instead: keep `:286-288` (its comment's counterfactual, a `Walk` of one
   empty sample, needs that pair) and add one more case to the same test that writes `elements = 0`
   with a byte count that is *not* the price of nothing — `std.mem.writeInt(u64, header[8..16], 8,
   .little);` then `try std.testing.expectError(error.EmptySample, check_file(&header, .f16, true));`
   — and say in its comment that the empty answer comes before that price is checked. Verified:
   passes unmutated, and kills the weakened guard.
3. `tests/golden/dequantize_test.zig:126` vs `:125` — the empty guard can be moved above the type
   check with the suite green (survivor, exit 0). This is the only order in the `read_sample` chain
   the suite leaves open: the type-before-truncation order *is* pinned by `:265` (with the type
   check moved below the truncation check that case answers `TruncatedSample`), and the plan's claim
   that the empty guard runs "before the element limit" is unpinnable by construction — `elements ==
   0` and `elements > element_count_max` cannot both hold, so put no case there. Do instead: one
   input tripping both of the pinnable pair — a 16-byte header with a foreign-but-walked type id,
   `elements = 0`, `byte_count = 0`, expecting `error.TypeMismatch`; verified killing: with the
   guard moved the case reports `expected error.TypeMismatch, found error.EmptySample`.

## What I verified as conformance

- Every nit in the task: item 1 (`quiet`) in all 11 `check_file` call sites, exactly one of them
  `false` (`:219`, the walk test) and the rest `true`; T-030 nits 1-5, T-031 (`Test helper:` ×3 in
  `src/quant/*.zig`), T-032 nits 2-5, T-033, T-034, T-035 (anchor deleted; `first_difference` still
  reached from `tests/golden/dequantize_test.zig:322-349` and re-exported at `src/quant.zig:20`, so
  deleting it killed no coverage), T-036 (the four counts gone, count stated nowhere). T-032 nit 1
  is correctly dropped: `src/quant/dequantize.zig:203-206` at the base already says what the nit
  asked. §6's greps all reproduce in this session (`8` test declarations in the golden file, `0` for
  each of the dead phrases).
- Comment facts, checked by running the thing rather than by arithmetic: with `scale_bias` set to 0
  in `src/quant/iq4.zig`, the IQ4_XS fixture prints element 0 `80000000`, 16 `00000000`, 32
  `80000000`, 224 `c5fa0800`, 240 `45de7800` — every pattern and both signed zeros in the comment at
  `src/quant/iq4.zig:293-296` are right, including the sign of the zero the implementer's Concerns
  flagged as unmeasured. `bf16_to_f32(0x0080) == 0x0080_0000` with exponent field 1 (2⁻¹²⁶, the
  smallest normal f32), and the fixture's sixth stored value really is `0x0001` (bytes 10-11) with
  `made[5] == 0x0001_0000` = 2⁻¹³³, as `src/quant/float.zig:165-167` says. `0x0080` itself is *not*
  one of the fixture's values — the sentence introduces it for the local below, which is what it
  does, so the comment is true.
- The Q5_K places comment (`src/quant/k_quants.zig:630`): element 64 is group 1's first sub-block,
  so its `qs` byte is `quant_base + group * subblock_elements = 48 + 32 = 80` and `first_bit =
  group * 2 = 2` into `qh[0]` (which is `0x01`, bit 2 clear) → `0.0`, positive. True.
- The deviation at `src/quant/k_quants.zig:649` is in scope and necessary: the `comptime` block
  below asserts only facts about `scales` and `quants`; the distinctness claim is established by the
  `seen`/`distinct` loop and `expectEqual(block_elements, distinct)` at `:683`. Leaving "the
  comptime block below checks" after the T-033 cut would have shipped a false fact.
- No product logic changed: applying the plan's §10 appendix to the base reproduces the shipped tree
  byte for byte except that one line, and every changed `src/` line is a comment or inside a `test`
  declaration — which is why the tool's Mutation section reads `not applicable`, correctly.
- Scope: 7 files, no `build.zig`/`fitness/`/docs touched, one declared deviation, no new `assert`,
  no test asserting nothing, no function split for the length gate, lines ≤ 99 in the touched `src/`
  files (the golden file's two 100-column lines are pre-existing and the gate is ≤ 100).

## Mutation (all runs in this session; the tool planted nothing, so these are mine)

Planted by hand in the harness the tool cannot reach — `tests/golden/dequantize_test.zig` guards and
the `src/quant/` test fixtures. **13 planted: 9 killed, 4 survived** (plus 2 re-planted on my
proposed fix copy to check the killing inputs, both killed).

Killed: `byte_count != block_bytes` → `>` (`expected error.ByteCountMismatch, found
error.TruncatedSample`, exactly the comment at `:277-279`) and → `>=`; the `EmptySample` guard
deleted (`found .{ .samples = 1, .elements = 0 }`, as `:281-285` claims); the `TooManyElements`
guard deleted (`panic: index out of bounds: index 4097, len 4096`, as `:296-299` implies); the
`SampleCountTooLarge` guard deleted (`found .{ .samples = 6, .elements = 16398`, as `:306-308`
claims); `mismatches += 1` moved below `if (quiet) continue` (2 tests fail — `quiet` suppresses
printing only, never the verdict, is pinned); the three Q4_K fixtures' `const scales =
blocks[2 * half_bytes ..]` origin shifted by `half_bytes` (3 tests fail); `scale_bias` → 0.

Survivors, each judged: items 1-3 above are the first three (missing tests, killing inputs named and
verified). The fourth is equivalent for tests: the walk test's `false` at `:219` → `true` stays
green, because nothing in the suite can read the binary's stderr; the `false` buys diagnostics, not
a verdict, and the verdict path is the mutant the flipped-value and flipped-block tests already
kill. No test for it belongs in the tree.

## Nits (non-blocking)

- None

## Notes (for the retro, not for a task)

- The three survivors are all in the *test harness's* guards, which `fitness/mutate.sh` never
  touches by design: a task whose whole `src/` diff is comments gets `not applicable` from the tool
  even when it adds behavioural guards in `tests/`. The hand plants above are what covered it; a
  second pass over `tests/` diff lines would have caught all three mechanically.
- The task text's own numbers for nits 4 and 5 (a `Walk` of 0 samples; "four samples"; 98 368
  bytes) are wrong as quoted in the plan, and the shipped comments state the measured values
  instead. The plan, not the implementer, made that call, and the measurements back it.
