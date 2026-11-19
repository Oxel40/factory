//! The module root at `src/` for a test module that lives outside this directory. Zig resolves a
//! module's relative `@import` inside the directory of that module's root file, so a test rooted
//! in `tests/golden/` cannot name `src/quant/dequantize.zig` as a path; it imports this root
//! instead. Only names are re-exported here: `main.zig` imports the same files directly, and
//! nothing below is a second copy of anything.

const tensor_type_module = @import("gguf/tensor_type.zig");
const dequantize_module = @import("quant/dequantize.zig");

pub const TensorType = tensor_type_module.TensorType;
pub const from_u32 = tensor_type_module.from_u32;
pub const row_bytes = tensor_type_module.row_bytes;
pub const dequantize = dequantize_module.dequantize;
