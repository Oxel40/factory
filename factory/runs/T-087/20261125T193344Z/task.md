## T-087: Hyper-connection reference ops
status: in-progress

The ops behind T-086's golden. `src/ops/hyper.zig` provides the grouped norm, the gate and mean
step of the mix, and the combine. Each is a separate function that the model layer will call
around the matvecs. They match T-086's stage boundaries, so each can be tested alone.

### Acceptance
- Every stage of T-086's golden matches, bit for bit or within a ULP bound that the report
  justifies (`exp` in `sigmoid` and `silu`).
- Unit tests cover: an all-zero inject makes the combine a plain residual add (the comment at
  `qwen4exp.cpp:331` says so), and 4 equal streams mix to that stream gated.

