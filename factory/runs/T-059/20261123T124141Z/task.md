## T-059: Golden data for mRoPE
status: in-progress

The fourth M2 op golden, the way T-050 did the first three: extend `tests/golden/gen/ops.c` and
check in `tests/golden/ops/mrope.bin`, with its README section and framing tests. No op is added
to `src/`. T-059 first asked for three ops in one task. Its two implementer attempts read ggml
for over two hours and wrote nothing, so it is now three tasks: this one, T-064 (router top-k)
and T-065 (causal conv1d). Each new task's planner works only from its own task text.

**mRoPE:** `ggml_rope_multi` as the attention layers call it, on a query of 24 heads and a key of
2 heads, 256 dims per head, at token positions 0, 1, 4096 and 131071. Strata's call is
`src/models/qwen4exp.cpp:822-831` in Strata's llama.cpp. The earlier attempt's planner resolved
these values; check each against the source and the GGUF metadata (`app inspect`), and cite the
file and line of each in `ops.c` and the README:

| parameter | value | source found |
|---|---|---|
| `n_rot` | 64 | `qwen4exp.rope.dimension_count` |
| sections | 11/11/10/0 | `qwen4exp.rope.dimension_sections` |
| mode | `GGML_ROPE_TYPE_IMROPE` (40) | `ggml.h:254`, `llama-model.cpp:3069-3070` |
| `freq_base` | 1e7 | `qwen4exp.rope.freq_base` |
| `n_ctx_orig` | 262144 | `qwen4exp.context_length`, via `llama-context.cpp:136-138` |
| `freq_scale` | 1.0 | `llama-hparams.h` default; no GGUF key |
| `ext_factor` | 0.0 | `llama-context.cpp:173`, the scaling type is not YaRN |
| `attn_factor` | 1.0 | `llama-hparams.h:160` |
| `beta_fast` / `beta_slow` | 32 / 1 | `llama-hparams.h:161-162` |

The existing case framing gives operand `b` the length of one row of `a`, and RoPE's operands
(a query of 24 576 values, 4 positions) do not fit it. Add a second, documented framing to
`tests/golden/sample.zig` next to the first. It keeps the first one's properties: a 16-byte
header, sections back to back, lengths derived rather than stored as byte counts, a walk that
ends exactly at the end of the file, and a checksum per case. Its header names the op instead of
a tensor format. T-064 and T-065 reuse it.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte.
- The op goldens together stay under `op_file_bytes_max` (1 MiB, `tests/golden/ops_test.zig`):
  the budget is per group, not for all of `tests/golden/`.
- The README names the Strata source lines the op follows and every parameter's value and
  source.
- `ops.c` calls ggml for every value it writes; the evaluator checks this by reading it.
- The new framing has refusal tests like the first one's (short header, unknown op, too many
  values, the walk ends only at the end of the file), and every count in its header has a named
  maximum that is checked before the count sizes anything.
- The mRoPE comparison tests live in their own file under `tests/golden/`, as T-066 set up.


