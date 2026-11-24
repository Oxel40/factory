## T-081: DeltaNet causal conv1d reference op
status: in-progress

The sixth M2 op. Its golden is `tests/golden/ops/conv1d.bin` (T-065). For one token, each channel
dots its 4-column window with its 4 kernel taps. The README section "DeltaNet causal conv1d" gives
the exact layout: channel `j` at `4 * j`, oldest column first, and an `f32` sum in tap order 0 to
3, as `ggml-cpu/ops.cpp:9741-9750` does it (not `f64`). No activation: `silu` is applied later in
the layer.

- `src/ops/conv1d.zig`: a step function that takes the state (3 columns per channel), the new
  token's column, and the kernel. It writes one output per channel and the state the next token
  reads (columns 1 to 3).
- Assert that the state, token, kernel and output lengths agree. The kernel width comes from the
  caller (4 for this model) and is checked against a named maximum.

### Acceptance
- Both cases of `conv1d.bin` match bit for bit, including the first case's all-zero starting state.
- Unit tests cover: the state after two steps equals the last three inputs, and a one-hot kernel
  copies the matching column.

