//! The module root at `src/` for a test module that lives outside this directory. Zig resolves a
//! module's relative `@import` inside the directory of that module's root file, so a test rooted
//! in `tests/golden/` cannot name `src/quant/dequantize.zig` as a path; it imports this root
//! instead. Only names are re-exported here: `main.zig` names this root in its test block, and
//! the product's own path to `quant/dequantize.zig` runs through `src/cli/`, not through
//! `main.zig`; nothing below re-declares a type, a function or a table of entries. It is also the
//! area root of `src/quant/`: the block at the end names every file of the area, so a file no
//! other file imports still reaches the build and its tests run.

const tensor_type_module = @import("gguf/tensor_type.zig");
const dequantize_module = @import("quant/dequantize.zig");
const iq_tables_module = @import("quant/iq_tables.zig");
const q8_0_module = @import("quant/q8_0.zig");
const q8_k_module = @import("quant/q8_k.zig");

pub const TensorType = tensor_type_module.TensorType;
pub const from_u32 = tensor_type_module.from_u32;
pub const row_bytes = tensor_type_module.row_bytes;
pub const dequantize = dequantize_module.dequantize;
pub const quantize_q8_0 = q8_0_module.quantize_q8_0;
pub const quantize_q8_k = q8_k_module.quantize_q8_k;
pub const kmask_iq2xs = iq_tables_module.kmask_iq2xs;
pub const ksigns_iq2xs = iq_tables_module.ksigns_iq2xs;
pub const iq3xxs_grid = iq_tables_module.iq3xxs_grid;
pub const iq3s_grid = iq_tables_module.iq3s_grid;
pub const iq2s_grid = iq_tables_module.iq2s_grid;
pub const first_difference = iq_tables_module.first_difference;

test {
    _ = @import("quant/dequantize.zig");
    _ = @import("quant/float.zig");
    _ = @import("quant/iq2_s.zig");
    _ = @import("quant/iq3_s.zig");
    _ = @import("quant/iq3_xxs.zig");
    _ = @import("quant/iq4.zig");
    _ = @import("quant/iq_tables.zig");
    _ = @import("quant/k_quants.zig");
    _ = @import("quant/q2_0.zig");
    _ = @import("quant/q8_0.zig");
    _ = @import("quant/q8_k.zig");
    _ = @import("quant/testing.zig");
}
