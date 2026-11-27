## T-098: The layers' glue ops: L2 norm, gated RMSNorm, softplus and the sigmoid gates
status: in-progress

Milestone M3. The small elementwise steps the layers need between the M2 ops. Port each from
Strata, operation for operation, with the epsilon in the same place:
- the L2 norm of DeltaNet's q and k (`build_gdn_l2_norm`, in Strata's delta-net base graph);
- the gated RMSNorm after the recurrent step (`build_norm_gated`, `qwen4exp.cpp:476`);
- softplus and the decay of DeltaNet's dt/alpha/beta gates (`build_layer_attn_linear`,
  `qwen4exp.cpp:861`);
- the PLE gate `sigmoid(sign(s) * sqrt(clamp(|s|, 1e-6, inf)))` (`build_ple`,
  `qwen4exp.cpp:1206`).

Put them in `src/ops/`, one concern per file.

### Acceptance
- Unit tests pin each op on hand-computed values, including zero and negative inputs, an input
  whose L2 norm is 0 (show what Strata does there), and softplus of large and very negative
  inputs (no overflow).
- Each function cites the Strata line it ports.

