## T-106: Layer kinds and the PLE scalars in the model configuration
status: in-progress

Milestone M3. Needs T-096. Add to `Config` what the layers need beyond what it reads today (it
already has the MoE, DeltaNet, hyper-connection and attention sizes):
- `layer_kind(il)`: DeltaNet or attention. Port Strata's rule (`qwen4exp.cpp:127-135`): with no
  `attention.recurrent_layers` key (the real model has none), layer `il` is recurrent unless
  `(il + 1) % full_attention_interval == 0`; an interval of 0 is an error naming the key. A file
  that has the `recurrent_layers` key is refused with an error naming it (not supported yet).
- The PLE scalars, read when the file has the `ple.layers` key (`qwen4exp.cpp:64-102`):
  n-gram size, heads per n-gram, conv kernel, EOS token id, the optional image token id (EOS when
  absent), and `embedding_length_per_layer_input`; the derived head count
  `(ngram_size - 1) * heads_per_ngram`, with Strata's range checks (`:97-102`). The array keys
  (`ple.layers` itself, head offsets and vocab sizes, layer multipliers) are T-107's.

Only the keys this task reads: no array reader, no builder change.

### Acceptance
- Every new field is read from the synthetic fixture, and each missing or out-of-range key fails
  with an error naming it.
- Tests pin `layer_kind` for a 4-layer and an 8-layer config. A probe in `$TMPDIR` on the real
  model shows attention at layers 3, 7, ..., 47 and DeltaNet everywhere else (36 layers).

