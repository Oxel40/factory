## T-009: Model configuration
status: in-progress

Milestone M0. Read the `qwen4exp` hyperparameters from metadata into a validated struct. Every
later layer reads its shapes from here.

Add `src/model/config.zig`: `pub const Config` and
`pub fn from_metadata(file: *const gguf.File) !Config`. `general.architecture` must be
`qwen4exp` (otherwise `error.UnsupportedArchitecture`). Read these keys, each prefixed with
`qwen4exp.`; a missing one is `error.MissingKey`:

`block_count`, `context_length`, `embedding_length`, `attention.head_count`,
`attention.head_count_kv`, `attention.key_length`, `attention.value_length`,
`attention.layer_norm_rms_epsilon` (f32), `rope.dimension_count`, `rope.freq_base` (f32),
`expert_count`, `expert_used_count`, `expert_feed_forward_length`,
`expert_shared_feed_forward_length`, `full_attention_interval`, `ssm.conv_kernel`,
`ssm.state_size`, `ssm.group_count`, `ssm.time_step_rank`, `ssm.inner_size`,
`hyper_connection.count`, `hyper_connection.low_rank`, `attention.indexer.head_count`,
`attention.indexer.key_length`, `attention.indexer.top_k`.

- Integer keys go through one helper, `get_u32`, that accepts any GGUF integer type and returns
  `error.OutOfRange` when the value doesn't fit in a u32. The file's exact types are not fixed.
- Validate relationships with errors, not assertions (it's input): `head_count` is a multiple
  of `head_count_kv`; `expert_used_count <= expert_count`; `block_count` is a multiple of
  `full_attention_interval`.
- `pub fn is_full_attention(config: *const Config, layer: u32) bool`: true for layers 3, 7, 11,
  ... (`(layer + 1) % full_attention_interval == 0`).

### Acceptance
- Tests with a T-006-built file holding the real model's values (`docs/ROADMAP.md`): every
  field; a missing key; a wrong architecture; a value over u32; a broken relationship.
  `is_full_attention` for layers 0-7 and 47.

