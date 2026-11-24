## T-079: mRoPE reference op
status: in-progress

The fourth M2 op. Its golden is `tests/golden/ops/mrope.bin` (T-059). The README section "mRoPE"
lists all nine parameters with their sources. Port the rotation of `ggml_rope_multi` in
`GGML_ROPE_TYPE_IMROPE` mode, as the attention layers call it (Strata's
`src/models/qwen4exp.cpp:822-831`). The CPU kernel is the mrope/imrope path of
`ggml_compute_forward_rope_f32` in `ggml-cpu/ops.cpp`, with its cache of `theta` values.

- `src/ops/rope.zig`: rotate `heads × 256` values of one token in place, or out of place if the
  plan prefers. The parameters come in a struct (`n_rot`, `sections`, `freq_base`, `freq_scale`,
  `ext_factor`, `attn_factor`, `beta_fast`, `beta_slow`, `n_ctx_orig`), and each token has 4
  positions. `ops` may not import `model`, so the caller passes the values in.
- Assert the shapes, and assert that the sections sum to at most `n_rot / 2`. Only the first
  `n_rot` dims of a head rotate: test that the other 192 pass through unchanged.

### Acceptance
- Both cases of `mrope.bin` (24 query heads, 2 key heads, positions 0, 1, 4096 and 131071) match
  bit for bit. If Zig's `sin`, `cos` or `pow` differ from the C library's, the report names the
  call, and the test uses the smallest ULP bound that covers it, as T-057 did for SwiGLU.
- Unit tests cover: position 0 is the identity, and the sections pick the positions the way IMROPE
  interleaves them.

