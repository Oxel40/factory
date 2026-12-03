## T-138: The model's matvec computes what ggml computes
status: in-progress

Milestone M3. `ops.matvec` quantizes `x` once per call to the format's `vec_dot_type` (T-135),
then dots each row with T-136's or T-137's dot product. This replaces dequantize + f64. Every
caller (the FFN, the DeltaNet mixer, the layer) gets the new arithmetic through `ops.matvec`.
The quantized input goes in a caller-owned scratch buffer, and the op still allocates nothing.
Drop the dequantize scratch if nothing needs it any more.

### Acceptance
- The matvec golden test compares every format with ggml's output bit for bit. The exact column
  stays in the goldens as documentation only.
- On the real model, `app forward --check` reports layer 0 at `rel_l2 <= 1e-3`, and its route
  line says `match`. Paste the whole output. If this is not reached, answer `NEEDS_GUIDANCE`
  with the numbers (see "Tolerance" in `fitness/holistic/m3/README.md`).

