## T-131: An `expf` that matches the reference bit for bit
status: in-progress

Zig's runtime `@exp` on `f32` is compiler-rt's port of musl's older `expf`
(`/usr/lib/zig/compiler_rt/exp.zig`). The golden generator links glibc 2.44's `expf` (`-lm` in
`tests/golden/gen/run.sh`), a different algorithm: T-111 measured a 1-ulp difference, which a
cancellation in the hyper-connection combine amplifies to 8,192 ulps at element 8,160 of
`hc_mix`'s combine section, and the same drift shows in `swiglu` (3 ulps) and `gdn_step` (worst
4,096). T-099 compares the whole forward pass with llama.cpp and will meet it at every layer. The
ops should compute what the reference computes, so that a tolerance measures a real difference.

Add `src/ops/exp.zig` with `expf(x: f32) f32`, and use it in place of `@exp` in every op whose
reference path calls scalar `expf`. glibc's and current musl's `expf` share one algorithm (ARM's
optimized-routines, table `exp2f_data`); Zig ships musl's table at
`/usr/lib/zig/libc/musl/src/math/exp2f_data.c` (MIT). Whether a port of it, or `@exp` in `f64`
rounded to `f32`, matches glibc on every input is a fact to measure, not to reason out: compare
each candidate with the C library on all 2^32 inputs in a scratch program in `$TMPDIR` (not a
test), and paste the count of inputs that differ.

Some reference paths call ggml's `ggml_v_expf` SIMD polynomial instead (the softmax in
`tests/golden/gen/dense_attn.c` says so). Those stay as they are in this task: name each one.

### Acceptance
- `expf` equals glibc's `expf` on every `f32` input: the report pastes the scratch program's
  count of differing inputs (0) and the command that printed it.
- Tests pin `expf` on inputs written as bit patterns: the operand at `hc_mix` element 8,160, ±0,
  the smallest and largest finite inputs, the overflow and underflow thresholds and one input on
  each side of them, a denormal result, NaN and ±inf.
- Every `@exp` on an `f32` under `src/ops/` whose reference calls scalar `expf` calls `expf`
  instead. The report lists every `@exp` that `grep -rn '@exp' src` prints with its verdict, and
  names the `ggml_v_expf` sites it left alone.
- Each changed op's golden ulp tolerance is set to its new measured worst, pinned by equality
  (`factory/lessons.md`), with the before and after worst in the report. `hc_mix`'s combine
  section falls from 8,192 ulps.
- Every gate passes, `tests-releasesafe` included.

