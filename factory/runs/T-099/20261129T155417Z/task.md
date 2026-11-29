## T-099: `app forward --check`: run the model and compare it with the reference, layer by layer
status: in-progress

Milestone M3. The harness every later M3 task is measured with. `fitness/holistic/m3/README.md`
describes the reference: one forward pass of llama.cpp's CPU `qwen4exp` graph (the same ggml
arithmetic as the M2 op goldens) for token 760 at position 0. It holds the wide residual before
layer 0 and after every layer, the experts each layer routed to with their weights, and the
logits. The files are outside the repository; the README gives their path, format and sha256.

Add `app forward --check DIR`:
1. Bind the model (T-097).
2. Look up the embedding row of the first reference token: dequantize one row of `token_embd`.
3. Build the wide residual as `hc` copies of the embedding (`qwen4exp.cpp:389-392`).
4. Run every layer that is implemented. In this task none is: each layer reports `missing`.
5. After each step, compare the residual with the reference and print one line per checkpoint
   (input, layer 0 .. 47, logits): the max absolute difference, the relative L2 error, and
   `missing` where the step does not exist yet.

With `--json`, print the same as one JSON object per line
(`{"checkpoint": "layer", "layer": 0, "max_abs": ..., "rel_l2": ...}`), so that the humans' fitness
function can read it. Position 0 only: more positions need state, which is M4.

### Acceptance
- On the real model, the `input` checkpoint matches the reference (the plan states the measured
  error), and every layer reports `missing`.
- The reader refuses a reference with the wrong size or sha256, naming the file.
- Tests cover the reader and the comparison on synthetic files, including a NaN in either side
  (it must report a failure, never a match).

