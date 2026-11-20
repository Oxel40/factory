//! The module root at `src/` for a test module that lives outside this directory. Zig resolves a
//! module's relative `@import` inside the directory of that module's root file, so a test rooted
//! in `tests/golden/` cannot name `src/quant/dequantize.zig` as a path; it imports this root
//! instead. Only names are re-exported here: `main.zig` imports the same files directly, and
//! nothing below re-declares a type, a function or a table of entries.

const tensor_type_module = @import("gguf/tensor_type.zig");
const dequantize_module = @import("quant/dequantize.zig");
const iq_tables_module = @import("quant/iq_tables.zig");

pub const TensorType = tensor_type_module.TensorType;
pub const from_u32 = tensor_type_module.from_u32;
pub const row_bytes = tensor_type_module.row_bytes;
pub const dequantize = dequantize_module.dequantize;
pub const kmask_iq2xs = iq_tables_module.kmask_iq2xs;
pub const ksigns_iq2xs = iq_tables_module.ksigns_iq2xs;
pub const iq3xxs_grid = iq_tables_module.iq3xxs_grid;
pub const iq3s_grid = iq_tables_module.iq3s_grid;
pub const iq2s_grid = iq_tables_module.iq2s_grid;
pub const first_difference = iq_tables_module.first_difference;
