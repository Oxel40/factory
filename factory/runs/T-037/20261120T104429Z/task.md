## T-037: Dequantize IQ2_S
status: in-progress

Milestone M1. On the pattern of T-035: port `dequantize_row_iq2_s` (`ggml-quants.c`) into
`src/quant/iq2_s.zig`, with `iq2s_grid` (1024 × u64) added to `src/quant/iq_tables.zig` and to
its table test if T-035 didn't add it. The 10-bit grid index takes its high bits from `qh`, and
each 16-element half has its own 4-bit scale: `db = d * (0.5f + (scale & 0xf)) * 0.25f`.

### Acceptance
- The golden test passes bit for bit on `iq2_s.bin`. With this, all 13 golden files are covered.
- `dequantize` returns `error.UnsupportedTensorType` for no type in `TensorType`. Delete that
  case, and the test of it from T-030, if nothing can reach it any more.

