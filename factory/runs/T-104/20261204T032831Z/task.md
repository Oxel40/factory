## T-104: The attention mixer for one token
status: in-progress

Milestone M3. Port `build_layer_attn` (`qwen4exp.cpp:775-860`) for one token at position 0, as a
mixer of its own with unit tests. T-139 wires it into the layer and `app forward`.
1. The q, k and v projections.
2. The q and k RMSNorm.
3. Partial mRoPE (`ops.mrope`).
4. Dense attention over one cached token (`ops.attention`; the QSA indexer selects every token
   below about 2050, see `docs/ROADMAP.md`).
5. The output gate and projection.

Keep the KV cache in a struct the caller owns, for M4.

### Acceptance
- Unit tests on synthetic weights of one query head and one KV head, with the arithmetic of each
  step checked against the M2 ops it composes.
- No change to `src/cli/`.

