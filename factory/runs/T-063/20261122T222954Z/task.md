## T-063: Pin the SIMD width of the golden generator
status: in-progress

`tests/golden/gen/run.sh` builds ggml with `-mcpu=baseline`, and this toolchain no longer
accepts that flag (`printf '\n' | zig c++ -mcpu=baseline -E -dM -` fails with `unsupported
option '-mcpu='`). So the goldens cannot be regenerated, and nothing pins which SIMD path ggml
takes. That matters: the SwiGLU golden's 640 output words are exactly the SSE2
`ggml_v_expf`/`ggml_v_silu` polynomial's. A build that defaults to AVX2 or AVX-512 would take
another polynomial and move every SwiGLU output byte. Do this before any new golden is
generated.

- Replace `-mcpu=baseline` with flags that the toolchain accepts and that pin the SIMD width to
  SSE2 on x86-64 (for example `-mno-avx -mno-avx2 -mno-avx512f -mno-fma`). Check with
  `zig c++ <flags> -E -dM -` that `__AVX__` and `__FMA__` are not defined.
- Fix the comments at `run.sh:21` and `:40`: x86-64 always takes the `__SSE2__` branch of
  `ggml_vec_swiglu_f32`, and say so instead of "no SIMD path".
- Regenerate. The quant and op goldens must come out byte for byte as checked in. If any byte
  moves, stop and report which file and why; do not commit changed goldens.

Decided by the humans (T-057 proposal): the SwiGLU op keeps its ULP tolerance. We do not port
ggml's SSE2 polynomial, because the runtime will have its own SIMD and GPU paths. The bound of
4 ULP stays as long as the goldens do not change.

### Acceptance
- `tests/golden/gen/run.sh` runs on the factory host and reproduces every checked-in file under
  `tests/golden/` byte for byte (`git status --porcelain tests/golden` prints nothing after it).
- The README and the `run.sh` comments name the flags and the SIMD path they select.
- Only `tests/golden/gen/` and `tests/golden/ops/README.md` change.


