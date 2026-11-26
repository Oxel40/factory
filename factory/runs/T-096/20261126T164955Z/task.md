## T-096: Model configuration for every layer
status: in-progress

Milestone M3 (first token); see `docs/ROADMAP.md`. `src/model/config.zig` reads the attention
geometry, but a forward pass needs every hyperparameter the layers use. Add them from the GGUF
metadata, checked when read, so that the later M3 tasks take sizes from one place:

- hyper-connections: the stream count (`hc`, 4) and the low rank (320);
- MoE: expert count (512), experts used (10), expert and shared-expert widths (640);
- DeltaNet: conv kernel (4), state size (128), group count (16), head count (48), inner size
  (6144);
- attention: rope sections (11/11/10), rotary dims (64), rope base;
- PLE: the head and table counts, row width (160), conv kernel, and which layers inject PLE;
- per layer: whether it is a DeltaNet layer or an attention layer. Port `is_recr` from Strata's
  `third_party/strata-llama/src/llama-hparams.cpp:27-36`, and `is_ple` from the bits
  `load_arch_hparams` sets (`qwen4exp.cpp:65-82`).

Strata reads these in `load_arch_hparams` (`third_party/strata-llama/src/models/qwen4exp.cpp:26`).
`app inspect`'s output must not change: `real-model-inspect` pins it.

### Acceptance
- Every value above is a field of the config, read from the metadata of the synthetic GGUF
  fixtures, with an error naming the key when a key is missing or inconsistent (for example, an
  expert count below the experts used).
- `layer_kind(il)` and `injects_ple(il)` equal Strata's `is_recr` and `is_ple` for all 48 layers
  of the real model's values. The plan shows this with a probe in `$TMPDIR`: layers 3, 7, ..., 47
  are attention, and PLE injects where Strata says.
- Tests cover every new error and the layer-kind pattern for a 4-layer and an 8-layer config.

