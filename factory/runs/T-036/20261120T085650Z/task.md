## T-036: Dequantize IQ3_S
status: in-progress

Milestone M1. On the pattern of T-035: port `dequantize_row_iq3_s` (`ggml-quants.c`) into
`src/quant/iq3_s.zig`, with `iq3s_grid` (512 × u32) added to `src/quant/iq_tables.zig` and to
its table test if T-035 didn't add it. The 9-bit grid index takes its high bit from `qh`, and
the signs come from `signs` directly. Port the two-halves loop exactly as ggml writes it.

### Acceptance
- The golden test passes bit for bit on `iq3_s.bin`.
- The table test covers `iq3s_grid`.

