## T-035: Dequantize IQ3_XXS, with checked lookup tables
status: in-progress

Milestone M1. The IQ formats decode through large lookup tables from `ggml-common.h`. A typo
in a table entry that no golden sample touches would pass every test, so this task also gives
tables a golden of their own.

- Extend `tests/golden/gen/dequant.c` to write each table the IQ formats use, straight from
  ggml's arrays, to `tests/golden/quant/tables/<name>.bin` (raw little-endian elements):
  `ksigns_iq2xs`, `kmask_iq2xs`, `iq3xxs_grid`, `iq3s_grid` and `iq2s_grid`. `run.sh` must
  still reproduce every file byte for byte. Document the files in the README it writes.
- `src/quant/iq_tables.zig`: the tables the IQ dequantizers need, copied exactly. A test
  compares every Zig table, entry for entry, with its golden file.
- `src/quant/iq3_xxs.zig`: port `dequantize_row_iq3_xxs` (`ggml-quants.c`): `iq3xxs_grid`
  (256 × u32), signs from `ksigns_iq2xs` and `kmask_iq2xs`, and the scale from the top 4 bits of
  `aux32`, as `d * (0.5f + (aux32 >> 28)) * 0.5f`, in that order.
- Add it to `dequantize` and to the golden test.

### Acceptance
- The golden test passes bit for bit on `iq3_xxs.bin`.
- The table test fails if any one entry is changed. The evaluator checks this in a scratch copy.
- `tests/golden/gen/run.sh` reproduces `tests/golden/quant/` byte for byte, tables included.

