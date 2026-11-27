## T-097: Bind a layer's weights by name
status: in-progress

Milestone M3. Add `src/model/weights.zig`: typed structs whose fields are the tensors one layer
uses, each an `ops.Tensor` view into the memory-mapped shards. Resolve them by name (`blk.N.*`)
and check their shapes against the config (T-106, T-107). Needs T-107. Keep one struct per concern: the DeltaNet mixer,
the attention mixer, the FFN (router, expert stacks, shared expert and its gate), the two
hyper-connection mixes, and PLE. A `Model` also binds `token_embd`, `output` (the tied
`token_embd` when `output` is absent) and `hc_head_*`.

The names and shapes are in Strata's `load_arch_tensors`
(`third_party/strata-llama/src/models/qwen4exp.cpp:150-259`). Reading a tensor reads nothing:
binding only resolves offsets.

### Acceptance
- Binding a synthetic GGUF of two layers (one DeltaNet, one attention, built with the GGUF test
  builder) yields every field. A missing tensor and a misshaped tensor each fail with an error
  naming the tensor and the layer.
- The plan shows binding all 48 layers of the real model succeeding (a probe in `$TMPDIR`
  through the product's own API), and how long it takes. Binding must not read tensor data.
- No `std.mem.eql` chain over names in a hot path: names are resolved once, at bind time.

