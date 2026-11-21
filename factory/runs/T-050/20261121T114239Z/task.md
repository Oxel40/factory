## T-050: Golden data for the first reference ops: RMSNorm, matvec and SwiGLU
status: in-progress

Milestone M2 (CPU reference ops; see `docs/ROADMAP.md`) tests every op against golden output
from Strata's ggml, as M1 did for the formats (T-027). This task writes the generator for the
first three ops and checks in its output. It adds no op to `src/`.

The goldens are M2's measuring instrument, so every output value must come from ggml:

- Extend `tests/golden/gen/` with `ops.c`, built by `run.sh` like `dequant.c` (the same flags:
  `-mcpu=baseline -ffp-contract=off`, so the output does not depend on the machine). It computes
  each op with ggml's own CPU implementation, through a small ggml graph on one thread, and
  cites the function it calls. Read Strata's ggml in place, as `dequant.c` does.
- **RMSNorm:** `ggml_rms_norm` with the model's epsilon from the GGUF metadata, then
  `ggml_mul` by a real 2560-element norm weight of block 0 (find its name with `app inspect`).
  Inputs: two 2560-element vectors, one of them with values around 1e3, so a sum of squares
  in f32 would lose precision.
- **Matvec:** `ggml_mul_mat` of 16 real rows of one tensor of each of these formats: Q4_K,
  Q6_K, IQ3_S, IQ4_XS and BF16, times one f32 input vector. ggml quantizes the input vector to the
  format's `vec_dot_type` first, so record that output **and** a second, exact one: each row
  dequantized with the format's `to_float`, dotted with the input in `double`, written as f32.
  That `double` dot product is the only arithmetic behind a value `ops.c` writes; say so in a
  comment.
- **SwiGLU:** `silu(gate) * up` with ggml's ops (`ggml_swiglu_split`, or `ggml_silu` then
  `ggml_mul` if this ggml lacks it), on two 640-element vectors (the expert size) that include
  large positive and negative values.
- Inputs are deterministic: a fixed-seed generator written into `ops.c`, its seed in the README.
- Output: `tests/golden/ops/<op>.bin` and a `README.md` that documents the layout, every case
  (op, source tensor, rows, the ggml function) and Strata's commit. Lay each case out as a
  header naming the op and its shapes, then its inputs, then its outputs, all little-endian.
  The plan specifies it exactly.
- A framing test reads every file and checks its layout, as `framing_test.zig` does for the
  quant samples, through the shared reader from T-049.

### Acceptance
- The files and the README exist; all of them together are under 1 MB.
- Running `tests/golden/gen/run.sh` again reproduces every file under `tests/golden/` byte for
  byte (`git diff --exit-code tests/golden` after the run).
- `ops.c` calls ggml for every value it writes, except the documented `double` dot product. The
  evaluator checks this by reading it.
- The README states, per matvec format, the largest relative difference between ggml's output
  and the exact one, measured by the generator. M2's matvec tolerance will be set from it.

