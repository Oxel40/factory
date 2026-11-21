## T-056: RMSNorm, the first reference op
status: in-progress

M2 starts here (`docs/ROADMAP.md`). This task places the `ops` area: `src/ops/` with its root
file `src/ops.zig`, layered above `quant` and below `model` (`fitness/analyzer/src/layers.zig`
already lists it). `src/main.zig` references the new root, as it does the others.

- `src/ops/rms_norm.zig`: `pub fn rms_norm(out: []f32, x: []const f32, weight: []const f32,
  epsilon: f32) void`, ported from ggml's `ggml_compute_forward_rms_norm_f32` (`ggml-cpu/ops.cpp`)
  followed by the `ggml_mul` by the weight, with the same accumulator type and the same order of
  operations, citing both. `epsilon` is a parameter: `ops` may not import `model`.
- Assert the shapes (all four slices the same length, above 0) and that `epsilon` is positive and
  finite.
- `tests/golden/ops_test.zig` (or the file T-050 created for its framing test) checks the op
  against both RMSNorm cases of `tests/golden/ops/`, through the shared sample reader from T-049.

### Acceptance
- Both golden cases match **bit for bit**. The generator follows plain C float semantics
  (`-ffp-contract=off`), so a mismatch is a porting difference: find it rather than add a
  tolerance. If one is truly needed, the planner asks with `NEEDS_GUIDANCE`.
- Unit tests cover: a zero vector (the result is 0, not NaN), a length-1 vector, and the
  large-value case where an f32 accumulator would lose precision.

