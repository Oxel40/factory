## T-134: Golden data for ggml's matvec in every format the model uses
status: in-progress

Milestone M3; see "Tolerance" in `fitness/holistic/m3/README.md`. Our `ops.matvec` dots
dequantized rows in f64. ggml first quantizes the input vector to the format's `vec_dot_type`
and dots in integers. `tests/golden/ops/README.md` measured that gap at up to 9.4 % per row, and
T-102 measured 1 % at layer 0 and a swapped expert pair. T-134 to T-138 port ggml's arithmetic,
so the product computes what the reference computes. This task writes the goldens. It adds no
code to `src/`.

- `tests/golden/gen/matvec.c` records `ggml_mul_mat` for Q4_K, Q6_K, IQ3_S, IQ4_XS and BF16.
  Add a case for every other format the model's tensors use: IQ4_NL, IQ3_XXS, IQ2_S, Q2_0, Q5_K,
  Q8_0, F16 and F32 (`app inspect` lists the tensors; take real rows). A format whose tensors
  are short gets the rows it has.
- For every case, also record the input vector **as ggml quantized it**: the `vec_dot_type`
  blocks that `from_float` in that type's CPU traits writes. Then T-135 can test the quantizer
  apart from the dot.
- Keep the existing flags and pins (`run.sh`: x86-64 baseline, `-ffp-contract=off`).

### Acceptance
- Running `tests/golden/gen/run.sh` again reproduces every file under `tests/golden/` byte for
  byte.
- The table in `tests/golden/ops/README.md` lists every format the model uses, with its
  `vec_dot_type` and the largest relative difference between ggml's output and the exact one.
- The framing test reads the new layout, and the existing `matvec_test.zig` still passes.

