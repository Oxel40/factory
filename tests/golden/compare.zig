//! What more than one golden op test file needs: the case tables of `tests/golden/ops/`, the
//! bytes of the three op goldens, and the helpers that compare what an op of `src/ops/` writes
//! with the output section ggml wrote. The tables hold numbers read off the generated files, and
//! the bytes come from `@embedFile`, so nothing here opens a file or reads the model.
//! `ops_test.zig` pins what the three files are - their framing, their byte ranges, their
//! checksums and their README - and `rms_norm_test.zig`, `swiglu_test.zig` and `matvec_test.zig`
//! hand one op the operands of its own case. Each of the four reaches this file by a relative
//! `@import`, the way `tests/golden/sample.zig` is reached.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader, whose f32 width the helpers use

pub const rms_norm_bin = @embedFile("ops/rms_norm.bin");
pub const matvec_bin = @embedFile("ops/matvec.bin");
pub const swiglu_bin = @embedFile("ops/swiglu.bin");

/// One case of an op file: the four fields its header declares, the operand width the size
/// table prices for that format, the half-open byte range the generated file gives it, and the
/// FNV-1a of its output section. Every number was read off the generated file.
pub const Case = struct {
    kind: TensorType,
    vector_elements: u32,
    row_count: u32,
    output_values: u32,
    tensor_bytes: u64,
    first_byte: u64,
    last_byte: u64,
    output_checksum: u64, // over the `output_values` f32 values, in order
};

/// One op file: its bytes, the format its cases share (`null` where the file holds one case per
/// format and so names none), its cases in order, its length and its FNV-1a.
pub const File = struct {
    bytes: []const u8,
    kind: ?TensorType,
    cases: []const Case,
    file_bytes: u64,
    checksum: u64, // over those bytes
};

pub const rms_norm_cases = [_]Case{
    .{
        .kind = .f32,
        .vector_elements = 2_560,
        .row_count = 1,
        .output_values = 2_560,
        .tensor_bytes = 10_240,
        .first_byte = 0,
        .last_byte = 30_736,
        .output_checksum = 0x69d3_cda7_f73a_effc,
    },
};

pub const matvec_cases = [_]Case{
    .{
        .kind = .q4_k,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 23_040,
        .first_byte = 0,
        .last_byte = 33_424,
        .output_checksum = 0x58fd_81d9_6a1a_91b8,
    },
    .{
        .kind = .q6_k,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 33_600,
        .first_byte = 33_424,
        .last_byte = 77_408,
        .output_checksum = 0x29be_53ae_1bec_ae10,
    },
    .{
        .kind = .iq3_s,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 17_600,
        .first_byte = 77_408,
        .last_byte = 105_392,
        .output_checksum = 0xcde4_d728_6ae4_7d68,
    },
    .{
        .kind = .iq4_xs,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 21_760,
        .first_byte = 105_392,
        .last_byte = 137_536,
        .output_checksum = 0xaec1_30be_7ae4_5f83,
    },
    .{
        .kind = .bf16,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 81_920,
        .first_byte = 137_536,
        .last_byte = 229_840,
        .output_checksum = 0xe0a1_f86a_3edf_0391,
    },
};

pub const swiglu_cases = [_]Case{
    .{
        .kind = .f32,
        .vector_elements = 640,
        .row_count = 1,
        .output_values = 640,
        .tensor_bytes = 2_560,
        .first_byte = 0,
        .last_byte = 7_696,
        .output_checksum = 0x5be0_ca43_6a50_86a5,
    },
};

pub const files = [_]File{
    .{
        .bytes = rms_norm_bin,
        .kind = .f32, // the norm weight is f32, as the file's one case declares
        .cases = &rms_norm_cases,
        .file_bytes = 30_736,
        .checksum = 0xd40f_567c_6c36_f3cc,
    },
    .{
        .bytes = matvec_bin,
        .kind = null, // one case per quantized format, so the file names no single one
        .cases = &matvec_cases,
        .file_bytes = 229_840,
        .checksum = 0x3afb_c8ac_5820_e07c,
    },
    .{
        .bytes = swiglu_bin,
        .kind = .f32, // the gate vector is f32, as the file's one case declares
        .cases = &swiglu_cases,
        .file_bytes = 7_696,
        .checksum = 0x7604_e53f_b22b_2f79,
    },
};

/// Test helper: one little-endian f32 of an output section, at byte `at`.
pub fn f32_at(bytes: []const u8, at: u64) f32 {
    assert(at + 4 <= bytes.len); // the value is inside the section the caller named
    return @bitCast(std.mem.readInt(u32, bytes[@intCast(at)..][0..4], .little));
}

// What no op writes for these cases: a float whose bits are all ones is a quiet NaN, every operand
// of every case here is finite, and so an output slot that an op left unwritten keeps it:
// `count_differences` below counts such a slot as a difference, never as a match.
pub const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the `values.len` little-endian f32 values of `bytes`, read into `values` in place.
/// Four bytes per value, taken through `readInt` from a fixed-size window, so the alignment of the
/// embedded file's bytes is nothing the read has to assume.
pub fn f32_values(bytes: []const u8, values: []f32) void {
    assert(bytes.len == values.len * sample.f32_bytes_per_element);
    for (values, 0..) |*value, index| {
        const at = index * sample.f32_bytes_per_element;
        value.* = @bitCast(std.mem.readInt(u32, bytes[at..][0..4], .little));
    }
}

/// Test helper: how many of `made` differ in their bits from the f32 values held by `output`. The
/// first four differences are printed with the index of the value, which is how a porting
/// difference gets found rather than only counted.
pub fn count_differences(made: []const f32, output: []const u8) u32 {
    assert(made.len * sample.f32_bytes_per_element == output.len);
    var different: u32 = 0;
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
        if (@as(u32, @bitCast(value)) != golden_bits) {
            if (different < 4) {
                std.debug.print("output[{d}] is {x:0>8}, the golden holds {x:0>8}\n", .{
                    index, @as(u32, @bitCast(value)), golden_bits,
                });
            }
            different += 1;
        }
    }
    return different;
}
