## T-065: Golden data for the DeltaNet causal conv1d
status: in-progress

The sixth M2 op golden, through the framing T-059 added. No op is added to `src/`.

`ggml_ssm_conv` with kernel 4, as Strata calls it in `src/models/qwen4exp.cpp:910-920` (the
window it takes is `ggml.c:5666-5673`). The conv runs over 10 240 channels; record the first
128 (one DeltaNet head, `qwen4exp.ssm.state_size`), with the kernel taken from the model's
`blk.0.ssm_conv1d.weight`, so the file stays small.

- Case 0: one token after a zero state.
- Case 1: one token after three earlier tokens, drawn from the generator's splitmix64 stream.
- Each case records the state before, the input token, the output, and the state after: the
  last three columns of the window, the way `build_conv_state_at` stores them.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte, and the op goldens stay under
  `op_file_bytes_max`.
- The README names the Strata source lines and every parameter's value and source.
- `ops.c` calls ggml for every value it writes.
- A test shows the golden is causal: changing a value after the current token leaves the
  recorded output unchanged.


