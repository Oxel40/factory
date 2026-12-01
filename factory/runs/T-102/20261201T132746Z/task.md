## T-102: One whole layer: hyper-connections around the mixer and the FFN
status: in-progress

Milestone M3. Assemble a DeltaNet layer as Strata's layer loop does (`qwen4exp.cpp:394-443`):
1. `hc` mix with the attention weights.
2. The mixer (T-101).
3. `hc` combine.
4. `hc` mix with the FFN weights.
5. The FFN (T-100).
6. `hc` combine.

Use the M2 hyper-connection ops. `app forward` runs layer 0 for real.

### Acceptance
- **`app forward --check` reports layer 0 within tolerance of the reference.** The humans fix the
  tolerance from the measured error (the plan states it). The reference residual after layer 0
  is the target, and the input is our own embedding.
- The experts layer 0's router picks at position 0, from the FFN input this task produces, equal
  the reference's routing dump `ffn_moe_topk-0.bin` (`fitness/holistic/m3/README.md`): moved here
  from T-100, which had no FFN input to give the router (`factory/questions/T-100.md`).
- Layers 1 and 2 run too, and the plan reports their errors (PLE is missing at layer 1, so that
  one may not match yet).
- A unit test runs the whole layer on a synthetic two-stream, small-width model.

