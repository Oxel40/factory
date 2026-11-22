## T-057: SwiGLU reference op
status: in-progress

`src/ops/swiglu.zig`: `pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void`,
`silu(gate) * up` element by element, ported from ggml's `ggml_vec_swiglu_f32` (or `ggml_silu_f32`
and the multiply, whichever T-050's generator called), citing it.

`silu` uses `exp`, and Zig's `@exp` need not round like the C library's `expf`, so this op cannot
promise bit equality. The plan measures the largest difference in ULPs against both SwiGLU golden
cases of `tests/golden/ops/` and the test pins that bound: at most 4 ULPs per element. If it is
larger, port ggml's `exp` approximation instead of using `@exp`.

### Acceptance
- Every element of both golden cases is within the pinned ULP bound, which is at most 4. The test
  prints the worst element's index and its ULP difference when it fails.
- Unit tests cover: large positive gates (silu(x) → x), large negative gates (silu(x) → -0 or a
  tiny negative, never NaN), `gate = 0`, and mismatched lengths refused by an assert.

