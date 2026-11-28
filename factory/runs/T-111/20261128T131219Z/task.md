## T-111: Find why `hc_mix_test` fails in ReleaseSafe
status: in-progress

T-107's retro measured `zig build test -Doptimize=ReleaseSafe` failing at that task's base:
`hc_mix_test`'s golden comparison is off by up to 5 ULP against its ±1 limit. The same test passes
in Debug, which is all the fitness gates run. The golden values come from ggml's CPU code, so a
mode that changes our float results (fused multiply-add, vectorized reduction order, a different
`exp`) means either the op is not computing what ggml computes, or the bound only holds by luck in
Debug. Later tasks will run the model in ReleaseFast, where the same drift would look like a
wrong layer.

- Reproduce it at this task's base, in ReleaseSafe and ReleaseFast. Name every golden test that
  fails in either mode, not only `hc_mix_test`.
- Find the cause for each: which operation's result differs between modes, and why (a fused
  `@mulAdd` the optimizer forms, a reduction it reorders, a library function it swaps).
- Fix it so the op computes the same arithmetic in every mode, as ggml's scalar path does (for
  example, an explicit order of operations, or `@setFloatMode(.strict)` in that function), without
  loosening any ULP limit. If a limit truly has to change, stop and ask in
  `factory/questions/T-111.md` with the measurements.

### Acceptance
- `zig build test` passes in Debug, ReleaseSafe and ReleaseFast. The report quotes all three.
- The report names the cause of each failure, with the measured ULP difference before and after.
- No ULP limit changes.

