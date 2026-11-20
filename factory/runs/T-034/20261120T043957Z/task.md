## T-034: Dequantize IQ4_NL and IQ4_XS
status: in-progress

Milestone M1. The two non-linear 4-bit formats share the 16-entry table `kvalues_iq4nl`
(`ggml-common.h`).

- `src/quant/iq4.zig`: the table, `dequantize_row_iq4_nl` (32-element blocks, one f16 scale)
  and `dequantize_row_iq4_xs` (256-element blocks, 6-bit scales split into `scales_l` and
  `scales_h`, with an offset of 32).
- Copy the table exactly and cite its source.
- Add both formats to `dequantize` and to the golden test.

### Acceptance
- The golden test passes bit for bit on `iq4_nl.bin` and `iq4_xs.bin`.
- A unit test of IQ4_XS's scale reconstruction for sub-blocks 0 and 7, at both ends of the
  6-bit range.

