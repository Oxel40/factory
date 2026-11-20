## T-033: Dequantize Q6_K
status: in-progress

Milestone M1. On the pattern of T-032: port `dequantize_row_q6_K` (`ggml-quants.c`) into
`src/quant/k_quants.zig`. Each element has 4 low bits in `ql` and 2 high bits in `qh`, and the
signed 8-bit scales come one per 16 elements. Follow ggml's index arithmetic over the two
128-element halves exactly: this is where a port goes wrong.

### Acceptance
- The golden test passes bit for bit on `q6_k.bin`.
- A unit test on a hand-built block whose element `i` decodes to a value that identifies `i`, so
  any mixed-up index shows which one.

