## T-082: Golden data for the DeltaNet recurrent step
status: in-progress

The first M2 golden with no op behind it yet. Like T-059, T-064 and T-065, it adds a generator
and a golden file, with no op in `src/`. The op is the one-token gated delta rule of the 36
recurrent layers: `build_delta_net_autoregressive` in Strata's
`src/models/delta-net-base.cpp:289-372`. Build exactly that graph of plain ggml ops (scale, exp,
mul, sum_rows, sub, transpose, repeat, add, permute), not Strata's fused GDN op. That graph is the
reference. The step's inputs come from `build_layer_attn_linear` (`src/models/qwen4exp.cpp:861-986`):
`q` and `k` after the L2 norm, `v`, the gate `g` (`softplus(alpha + dt) * a`, a log decay) and
`beta` after the sigmoid. Record those inputs as drawn values, not computed from weights.

- Shapes: head size 128 (`ssm.state_size`), 16 key heads (`ssm.group_count`), 48 value heads
  (`ssm.time_step_rank`). One state is 128 × 128 f32 per value head. Record fewer heads than the
  model has, enough to pin which key head each value head reads: at least 2 key heads and 3 value
  heads per key head. The repeat at `qwen4exp.cpp:948-952` tiles the key heads. The README must say
  which key head value head `h` reads, and why.
- Record at least two cases: a zero starting state (the first token of a sequence) and a drawn
  one. Each case holds the inputs, the starting state, the output `o` and the state after.
- The state is large. The op goldens share `op_file_bytes_max` in `tests/golden/ops_test.zig`,
  and this task may raise it from 1 MiB to 4 MiB. The README notes the new total.
- If T-077 has merged, the generator for this op is its own C file. Otherwise it is a new section
  of `tests/golden/gen/ops.c`.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte.
- The README cites the source lines of every step and every shape, and names the head mapping.
- The tests read the file and check its framing, in their own test file under `tests/golden/`.

