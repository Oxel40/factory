VERDICT: APPROVE

## Plan conformance

Four files changed, exactly §3's list (`src/ops/conv1d.zig` new 209, `src/ops.zig` +3,
`tests/golden/conv1d_test.zig` +150 −1, `build.zig` +7 −1); nothing in `tests/golden/ops/`,
`gen/ops.c`, `src/model/`, `src/cli/`, `src/main.zig`, `build.zig.zon` (§9 respected). Every §6
Check re-run here: `wc -l` 209/46/216/681, `grep -c 'ops/conv1d.zig' src/ops.zig` 2,
`grep -c '^test ' tests/golden/conv1d_test.zig` 22, `build.zig:213–214` the two `ops_module`
imports. Appendix A–D extracted from `plan.md` and diffed against the tree: byte-identical except
the two lines the implementer declares. No scope creep, no split functions, `conv1d` is one
35-line body.

Both deviations audited against the plan text, and both are real and improve the prose:

- `plan.md:401` dictates "The line above that loop says why…". The `ggml_vec_dot_f32` NOTE is at
  `ggml-cpu/ops.cpp:9743`; the line directly above the tap loop (`:9747`) is `// d_conv` (`:9746`),
  so the plan's phrase describes no loop it is above. `src/ops/conv1d.zig:16` ("the comment above
  that sum") is the true relation: 9743 is the line above `float sumf = 0.0f;` at 9744.
- `plan.md:613` dictates "the last four tests…". The four op tests are the 9th–12th of 22
  (`tests/golden/conv1d_test.zig:373,394,438,463`, with ten tests after them from :489), so the
  implementer's "four of its tests" is the true statement. Both citations re-grepped here; the
  implementer's counts (9th–12th of 22) are exact.

All other cited facts re-checked at the reference: 9743/9744/9748/9750 hold the quoted text;
`qwen4exp.cpp:33` is the `LLM_KV_SSM_CONV_KERNEL` → `ssm_d_conv` read, `:920` the `ggml_ssm_conv`
call, `:923` the `ggml_silu` three lines later, `:1131–1183` `build_conv_state_at`, `:1167–1179`
the `ggml_view_3d`/`ggml_cont` tail; README records `conv_kernel: 4` and ne `{4, 10240, 1, 1}`.
Every acceptance item is met: test 6 (`moved == 0`, both cases, 128 channels), test 7
(`kept == 384` per case, `head_zero == 128`, `tail_is_token == 128` pins case 0's all-zero start),
tests 1 and 2 are the task's two named unit cases.

## Correctness

Traced test 1 by hand through `conv1d`: dot uses the pre-roll state (49 = 1·1+2·2+3·4+4·8,
26 = 1·8+2·4+3·2+4·1), then the forward read / write-one-slot-back roll yields 2,3,4 and the
second step gives 3,4,5 with 64/41 — matches the asserts. The in-place roll is safe: each read at
`state_base + column + 1` happens before the write at `state_base + column + 1` of the next
iteration. `taps == 1` (`state_columns == 0`) skips both inner loops and cannot underflow, because
`:60` runs before `:62`; `channels == 0` is handled. Index maxima in range
(`tap_base + state_columns = channels*taps − 1`). `0x4CBE_BC23` / `0x4CBE_BC24` and the
one-ulp-of-1e8 gap re-derived (1e8 exact, ulp 8). Verified independently that the prefill claim in
the golden file is sound: across both cases' 256 recorded output words, 0 carry `0xFFFF_FFFF` and
0 are zero bits, max |value| 0.116, so an unwritten slot cannot match by luck.

## Mutants

No `## Deviations`-adjacent equivalent-mutant claims: `mutants_equivalent 0` and
`tests/equivalent_mutants.jsonl` is untouched, so nothing to judge there. The gate was **not**
vacuous: 33 generated, 3 rejected by the compiler, 30 planted, 30 killed.

Hand plants (mutation tool skips test bodies, `comptime` blocks and `/// Test helper:` bodies) run
in a copy of `src tests build.zig build.zig.zon docs` under `$TMPDIR` with fresh
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`; baseline 366/366 exit 0, restored tree exit 0 again,
so the copy demonstrably fails. 6 planted, 6 killed:

1. `tests/golden/conv1d_test.zig:120` (`split`, unplanted by the tool): state column `+ column` →
   `+ 1 + column` → tests 6 and 7 fail.
2. `tests/golden/conv1d_test.zig:128` (`recorded`): output section offset `16 + window_bytes +
   kernel_bytes` → `16 + window_bytes` → test 6 fails.
3. `tests/golden/conv1d_test.zig:414` (test 7's expectation, inside a test body): `+ 1 + column` →
   `+ column` → test 7 fails, so the roll is pinned independently of `split`.
4. All four golden calls: `@intCast(taps)` → `@intCast(taps - 1)` → all four ABRT on the length
   asserts at `src/ops/conv1d.zig:63–65`, which also proves those asserts are live code.
5. Product, state over time (no operator reaches it): roll block moved before the dot → 6 tests
   fail (tests 1–5 of the op file plus golden test 6).
6. Product, per-channel token in the roll: `token[channel]` → `token[0]` at `:83` → op test 2, op
   test 5 and golden test 7 fail, so the depthwise property of the *roll*, not just the dot, is
   pinned.

## TigerStyle

Limits named (`kernel_taps_max`), every loop bounded, `u64`/`u32` throughout (`usize_count` 0), no
allocation, no recursion, asserts split and non-tautological (three different length relations;
the two `comptime` asserts at `tests/golden/conv1d_test.zig:38,41` tie `state_values` to
`channel_count * state_columns` and `taps` to `sample.op_aux_count_max / channel_count`, two
sources each — `op_aux_count_max` is 512, verified). Width is an error and length agreement is an
assert, which is what the task asks. Test-only container constants after the `// Tests` divider
match `src/ops/router.zig:156`. Negative space covered: refusal at 0 and 17 with literals, `taps`
1 and 16 on each side of the bound, zero channels, all-zero channel, and the two record-sensitivity
tests. No history references, no commented-out code.

## Nits (non-blocking)

- None

## Notes

- The tool's footer ("3 did not compile and count for nothing") is the honest read of the 3
  rejected mutants, and §7's claim that a `state_values` limit mutant "makes `conv1d`'s own
  `state.len == channels * state_columns` assert fire" is wrong in mechanism: changing
  `state_values` trips the `comptime` assert at `tests/golden/conv1d_test.zig:38`, so that mutant
  never compiles (it is one of the 3 invalid, not a killed one). No consequence for the verdict —
  nothing was claimed equivalent — but the kill argument in the plan's §7 for that constant should
  not be carried forward as evidence.
- Measured gap, not actionable and so not a nit: weakening `src/ops/conv1d.zig:65` from
  `kernel.len == channels * taps` to `>=` leaves all 366 tests passing, because every fixture hands
  an exact-length kernel. No test could pin the equality without contradicting the documented
  contract (an over-long buffer is a programmer error the op must refuse, and a panic is not
  observable from a test), so an exactness assert of this kind is untestable by construction;
  mutation of these asserts by *index* arithmetic is covered (plant 4 above).
- `src/ops/conv1d.zig:189–191`'s exhaustive switch has an empty arm, so it discards
  `KernelWidthInvalid` at runtime. It is the plan's pin on the single-member inferred error set, it
  is unique in the tree, and every "refuses a legal width" regression is caught by the four `try`
  calls before it — so the swallowing hides nothing. `=> unreachable` would be marginally louder;
  not worth a cycle.
- `src/ops/conv1d.zig:155`'s comment says the wider accumulator is "f64 all the way"; Zig evaluates
  that expression as a `comptime_float` and narrows once with `@floatCast`, which yields the same
  `0x4CBE_BC24`. Wording only.
- Golden tests 8 and 9 (`:438`, `:463`) constrain the *record* (a shifted state band and a reversed
  tap row agree with 0 of 128 channels), not the op: both would still pass with a shifted op.
  Tests 6 and 7 are what pin the op, and the 30 planted product mutants are what pin its arithmetic
  — the pairing is deliberate per §7, and I confirmed it does no harm by planting the shifted-band
  reader's counterpart (plants 1 and 3 both failed).
