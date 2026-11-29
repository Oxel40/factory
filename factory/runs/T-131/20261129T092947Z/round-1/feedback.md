VERDICT: REVISE

1. **The task's first acceptance item is not met: no exhaustive sweep was run this round.**
   `task.md:24` — "the report pastes the scratch program's count of differing inputs (0) and the
   command that printed it". The report says the opposite at
   `factory/runs/T-131/20261129T092947Z/round-1/implementer.md:222-226`: "`expf`'s bit-for-bit
   equality with glibc's `expf` is Appendix A's own claim … this round did not re-run the C sweep
   of §6 step 2", and plan §6 step 3 (a scratch Zig program sweeping all 2^32 against `expf`) is
   undone. Do it in this round and paste the program's output plus its command into the report.
   Two traps to write around, both measured by me this session:
   - In a `zig build-exe sweep.zig -lc` executable, `extern "c" fn expf` does **not** bind to
     libm: `objdump -d` of that binary shows `call compiler_rt.exp.expf` — Zig's own musl port.
     A sweep run that way compares the port with a different implementation and its meaning is
     lost. Resolve the reference with `dlopen("/usr/lib/libm.so.6", RTLD_NOW)` + `dlsym(handle,
     "expf")`, and prove the binding with `dladdr` printing the object the symbol lives in.
   - Print the iteration count too, or the sweep can be vacuous.
   What I measured, in `$TMPDIR/t131eval/sweep.zig` (the worktree's `src/ops/exp.zig` copied
   beside it, 16 threads, `-OReleaseFast -lc`):
   `reference expf from /usr/lib/libm.so.6` /
   `differing inputs = 0 of 4294967296; iterations = 4294967296; checksum = 835400678b77674e`,
   1.9 s wall / 25 s CPU. The harness demonstrably fails: `scaled_bits << 47` → `<< 46` at
   `src/ops/exp.zig:82` prints `differing inputs = 220102557`, and `poly_linear, tail, 1.0` →
   `…, 2.0` at `:89` prints `2239796897`. The claim is true; this round's record does not show it.
2. **Three of the six switched sites are pinned by no test.** Reverting each to `@exp` in a copy
   of `src tests build.zig build.zig.zon` under `$TMPDIR` left `zig build test` at exit 0, all
   564 tests: `src/ops/norm_gated.zig:54`, `src/ops/ple_gate.zig:47`,
   `src/ops/delta_net_gates.zig:52` (and the `softplus` branch at
   `src/ops/delta_net_gates.zig:60`). By contrast the same revert at `src/ops/hyper.zig:34`
   fails 2 tests and at `src/ops/attention.zig:111` fails 3 (`expected 3984, found 3985`). Add
   one bit-pattern assertion per file to the in-file tests of those three files, calling the
   private `sigmoid` / `softplus` directly, with the expected pattern written as a literal read
   from the host `libm` (never from `ops.expf`, which would be circular). Inputs I measured that
   tell the two apart: `sigmoid(@bitCast(@as(u32, 0x37a8_c017)))` is `0x3f00_0054` with the
   reference `expf` and `0x3f00_0055` with `@exp`; `softplus(@bitCast(@as(u32, 0x36d9_ffe0)))`
   is `0x3f31_7250` versus `0x3f31_724e`. Check each new test by planting `@exp` back into the
   line and watching that file's test fail.
3. **The three polynomial coefficients have no pin.** `src/ops/exp.zig:49-58` pins the `u64` bits
   of `shift_biased` and `invln2_scaled` but only the *order* of `poly_cubic`, `poly_quadratic`,
   `poly_linear` (`:55`). The mutation tool plants nothing in container-scope constants, and the
   output cannot see small changes either: in a copy, `0x1.c6af84b912394p-20` →
   `0x1.c6af86b912394p-20` at `src/ops/exp.zig:24` leaves `zig build test` at exit 0 (564/564),
   and the full sweep says that mutant changes exactly **2** of 4 294 967 296 inputs — so no test
   in the tree can catch it, and only the bit pattern can. Add three `comptime` asserts of the
   `@as(u64, @bitCast(...))` of each coefficient, in the same style as `:53-54`.
4. **`src/ops/exp.zig:27` states something false about a constant.** "the bits of 2^(i/32) minus
   the bits of i/32 itself": the quantity subtracted is `i << 47`, the bits `i/32` contributes to
   an `f64` exponent field, not the bits of the `f64` value `i/32` (for `i = 1` those are
   `0x0000_8000_0000_0000` and `0x3F70_0000_0000_0000`). A reader checking entry 1 gets nonsense.
   Write the formula `exp2f_data.c` itself gives — `bits(2^(i/32)) - (i << 47)` — or drop the
   clause.

## Nits (non-blocking)

- None

## Measurements this session

- **The port is bit-for-bit this host's `expf`.** 0 differing of 4 294 967 296 inputs, reference
  resolved by `dlopen`/`dlsym` and confirmed by `dladdr` → `/usr/lib/libm.so.6`
  (glibc 2.44; `expf(1) = 0x402d_f854`, which is the pins row at `src/ops/exp.zig:128`).
  Same 0 in `-ODebug`. The Debug sweep also proves no assert in `expf`, `poly` or `outside` fires
  for any of the 2^32 inputs.
- **The three `@setFloatMode(.strict);` equivalences (`tests/equivalent_mutants.jsonl:27`) hold.**
  Deleting `:64`, `:74`, `:98` individually *and* all three at once: 0 differing inputs over all
  2^32, identical checksum, in both Debug and ReleaseFast. Zig's default float mode is `.strict`,
  and the `@mulAdd` calls are the only FMA in the listing, so the pragma guards nothing this
  target can reach. Claim accepted; the report's own caveat about an FMA-bearing target is right.
- **Plants in a writable copy (`$TMPDIR` copy of `src tests build.zig build.zig.zon`,
  `ZIG_LOCAL_CACHE_DIR` in `$TMPDIR`)** — killed: wrong pins row `0x402d_f854` → `…855`
  (pins test); `top12_nan_limit 0x7f7 → 0x7f8`; `x > overflow_threshold → >=`;
  `x < underflow_threshold → <=`; `top12_main_limit 0x42a → 0x42b` and `> → >=` (both fire an
  assert, so `outside`'s precondition assert at `:99` is the pair to the call-site guard, not a
  restatement); `scaled_bits << 47 → << 48`; `@truncate(scaled_bits) → @truncate(scaled_bits >> 1)`;
  table entry 7 changed by ~2^-32 (fails `dense_attn_test` differing counts, not the pins).
  Survived: the three reverts and the `poly_cubic` change in item 2/3; `delta_net.zig:69` back to
  the f64 `@exp` decay — which is correct to leave, because the tie Deviation 4 reports is real
  (the run then prints `gdn_step case 0: 645 of 99072 elements differ, worst 8 ulps at 202`,
  identical to the kept `expf` decay).
- **Plan-conformance audit.** Every appendix B–H change is in the diff and nothing else is; the
  comment rewrites in Deviation 3 are sanctioned by §8 ("the header comments of five op files get
  rewritten, not added to" — `comment_ratio` stayed 0.310). Tolerences only tightened
  (`dense_attn_ulp_max 3_985 → 3_984`, `gdn_ulp_max 4_096 → 1_152`) and `measured_combine_ulp
  8_192 → 0` meets §9's last item. Reference claims check out in the checkout:
  `op_sigmoid` and `ggml_vec_sigmoid_f32` are `1.f/(1.f + expf(-x))`, `ggml_vec_silu_f32`
  (vec.cpp) goes through `ggml_v_silu` → `ggml_v_expf`, so leaving `silu`, `swiglu`, softmax and
  the router on `@exp` is right, and the report's verdict list covers every
  `grep -rn '@exp\b' src tests` hit (26 lines; the five `src/ops/` SIMD sites, `attention.zig:212`
  which is a test asserting the softmax's own overflow, and the test/README/generator mentions).
  Deviation 2 is real and necessary: `exp2f_data` appears in no file of the Strata checkout
  (`grep -rlw exp2f_data /home/erik/Documents/gits/Strata` prints nothing), so the plan's own
  Appendix A line 15 would make `symbols_bad` 2; the committed wording brings it back to 1
  (only the pre-existing `dual_hidden_size`). That is a plan-internal contradiction (§8 says
  "`exp2f_data` does not, so it is not backticked"; the Appendix A fence backticks it), not an
  implementer error.
- **Mutation gate not vacuous:** 41 planted over the changed lines, 38 killed, 3 invalid, 0
  unclaimed survivors.

## Notes (for the retro; nothing queued)

- **Deviation 1 cites a plan step that does not exist.** It is titled "§5's pragma sweep has
  nothing to remove" and says "§5 walks `@setFloatMode(.strict)` in the ops files". plan.md §5 is
  `## 5. Template` (lines 100-106) and contains no pragma sweep; the only `@setFloatMode`
  mentions in plan.md are §4 line 81 and the Appendix A fence (lines 310, 320, 344). The
  deviation's facts are true — `git grep -n setFloatMode 7ff270e -- 'src/ops/*.zig'` is empty —
  and it justified doing nothing, so the diff is unaffected, but the approved record now
  describes an instruction the plan never gave.
- `implementer.md:223` calls the pinning "12 pinned bit patterns"; the file's `pins` table has 29
  rows (`src/ops/exp.zig:118-146`) and five tests. Round 2's report should state 29.
- `src/ops/delta_net_gates.zig:5-7` attributes both `expf` uses to `ggml_vec_exp_f32` and
  `ggml_vec_sigmoid_f32`. The sigmoid half is right; the softplus branch's reference is
  `op_softplus` of `ggml-cpu/unary-ops.cpp`, which calls `expf` directly and is already cited
  correctly at `:56`. Slightly wrong attribution in a header, no reader is led to a bug — not
  worth a cycle on its own.
- The plan's `fitness-prediction` `loc` was 27 844; measured 27 845 — the one-comment-line
  deviation. `line_length_max` 100, `fn_lines_max` 65 and `tests` 564 all landed as predicted.
- Gate-table sanity: `zig build test` prints `expected error.TooManyExperts, found void`,
  `expected 1, found 2` and an `expected this output:` block even when it exits 0 — the plan's
  §8 records all three as pre-existing at `7ff270e`; every plant number above was read from exit
  codes and `error: '…' failed:` lines, never from those prints.
