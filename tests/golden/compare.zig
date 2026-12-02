//! What more than one golden op test file needs: the case tables of `tests/golden/ops/`, the
//! bytes of the three op goldens, and the helpers that compare what an op of `src/ops/` writes
//! with the output section ggml wrote. The tables hold numbers read off the generated files, and
//! the bytes come from `@embedFile`. They are embedded here and not read from `ops_table.zig`
//! because `ops_test.zig` concatenates `matvec_bin` with `++`, which needs `@embedFile`'s arrays.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader, whose f32 width the helpers use

pub const rms_norm_bin = @embedFile("ops/rms_norm.bin");
pub const matvec_bin = @embedFile("ops/matvec.bin");
pub const swiglu_bin = @embedFile("ops/swiglu.bin");

/// The half-open byte range one case of a generated op file occupies: `[first_byte, last_byte)`.
pub const CaseRange = struct {
    first_byte: u64,
    last_byte: u64,
};

/// What `cover_of` answers about a list of case ranges: `.ok`, or the first way it is not the file.
pub const Cover = enum {
    ok, // the cases tile the file: none empty, none missing, none claiming a byte twice
    no_cases, // an empty list covers nothing, whatever the file costs
    first_not_at_start, // the first case does not begin at byte 0
    empty_case, // one case claims no byte: its end is at or before its start
    gap, // a byte between two cases belongs to neither of them
    overlap, // a byte belongs to two cases
    ends_early, // the last case stops before the file does
    past_file_end, // the last case runs past the end of the file
};

/// The one byte-range walk of the golden op tests: the case tables of this file and of
/// `dense_attn_test.zig`, `gdn_step_test.zig`, `hc_mix_test.zig` and `mrope_test.zig`.
pub fn cover_of(cases: anytype, file_bytes: u64) Cover {
    if (cases.len == 0) return .no_cases;
    if (cases[0].range.first_byte != 0) return .first_not_at_start;
    if (cases[0].range.last_byte == 0) return .empty_case;
    var index: u32 = 1;
    while (index < cases.len) : (index += 1) {
        const previous_end: u64 = cases[index - 1].range.last_byte;
        const first: u64 = cases[index].range.first_byte;
        if (first < previous_end) return .overlap; // one byte claimed by two cases
        if (first > previous_end) return .gap; // a byte claimed by neither case
        if (cases[index].range.last_byte <= first) return .empty_case;
    }
    const end: u64 = cases[cases.len - 1].range.last_byte;
    if (end < file_bytes) return .ends_early; // a tail of the file no case claims
    if (end > file_bytes) return .past_file_end; // a case longer than the file that holds it
    return .ok;
}

comptime {
    assert(cover_of(&rms_norm_cases, rms_norm_bin.len) == .ok);
    assert(cover_of(&matvec_cases, matvec_bin.len) == .ok);
    assert(cover_of(&swiglu_cases, swiglu_bin.len) == .ok);
}

/// One case of an op file: its five header fields, the section lengths they price, its byte
/// range, and the checksum of each of its two f32-and-block sections of interest.
pub const Case = struct {
    kind: TensorType,
    vec_dot_type_id: u32, // the ggml id of the type holding operand b as ggml dots it
    vector_elements: u32,
    row_count: u32,
    output_values: u32,
    tensor_bytes: u64,
    vec_dot_bytes: u64, // units: bytes, of that type's row of `vector_elements` elements
    vec_dot_checksum: u64, // over those `vec_dot_bytes` bytes
    range: CaseRange,
    output_checksum: u64, // over the `output_values` f32 values, in order
};

/// One op file: its bytes, the format its cases share (null for none), its cases, length, checksum.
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
        .vec_dot_type_id = 0, // f32
        .vector_elements = 2_560,
        .row_count = 1,
        .output_values = 2_560,
        .tensor_bytes = 10_240,
        .vec_dot_bytes = 10_240,
        .vec_dot_checksum = 0x6649_407a_d5a0_5a4c,
        .range = .{ .first_byte = 0, .last_byte = 40_980 },
        .output_checksum = 0x69d3_cda7_f73a_effc,
    },
};

pub const matvec_cases = [_]Case{
    .{
        .kind = .q4_k,
        .vec_dot_type_id = 15, // q8_K
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 23_040,
        .vec_dot_bytes = 2_920,
        .vec_dot_checksum = 0xda8a_c2d9_231d_e851,
        .range = .{ .first_byte = 0, .last_byte = 36_348 },
        .output_checksum = 0x58fd_81d9_6a1a_91b8,
    },
    .{
        .kind = .q6_k,
        .vec_dot_type_id = 15, // q8_K
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 33_600,
        .vec_dot_bytes = 2_920,
        .vec_dot_checksum = 0xda8a_c2d9_231d_e851,
        .range = .{ .first_byte = 36_348, .last_byte = 83_256 },
        .output_checksum = 0xe338_84ec_f0e2_36a3,
    },
    .{
        .kind = .iq3_s,
        .vec_dot_type_id = 15, // q8_K
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 17_600,
        .vec_dot_bytes = 2_920,
        .vec_dot_checksum = 0xda8a_c2d9_231d_e851,
        .range = .{ .first_byte = 83_256, .last_byte = 114_164 },
        .output_checksum = 0x02a6_c352_b497_8aeb,
    },
    .{
        .kind = .iq4_xs,
        .vec_dot_type_id = 15, // q8_K
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 21_760,
        .vec_dot_bytes = 2_920,
        .vec_dot_checksum = 0xda8a_c2d9_231d_e851,
        .range = .{ .first_byte = 114_164, .last_byte = 149_232 },
        .output_checksum = 0x880d_a667_b565_c4c1,
    },
    .{
        .kind = .bf16,
        .vec_dot_type_id = 30, // bf16
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 81_920,
        .vec_dot_bytes = 5_120,
        .vec_dot_checksum = 0x3394_6cce_6ccd_344c,
        .range = .{ .first_byte = 149_232, .last_byte = 246_660 },
        .output_checksum = 0xdf87_8db5_7c06_bb7e,
    },
    .{
        .kind = .iq4_nl,
        .vec_dot_type_id = 8, // q8_0
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 23_040,
        .vec_dot_bytes = 2_720,
        .vec_dot_checksum = 0xa210_6408_7757_7ca8,
        .range = .{ .first_byte = 246_660, .last_byte = 282_808 },
        .output_checksum = 0x8aeb_6b6f_aa01_2e35,
    },
    .{
        .kind = .iq3_xxs,
        .vec_dot_type_id = 15, // q8_K
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 15_680,
        .vec_dot_bytes = 2_920,
        .vec_dot_checksum = 0xda8a_c2d9_231d_e851,
        .range = .{ .first_byte = 282_808, .last_byte = 311_796 },
        .output_checksum = 0x2d68_9045_7b72_1b14,
    },
    .{
        .kind = .iq2_s,
        .vec_dot_type_id = 15, // q8_K
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 13_120,
        .vec_dot_bytes = 2_920,
        .vec_dot_checksum = 0xda8a_c2d9_231d_e851,
        .range = .{ .first_byte = 311_796, .last_byte = 338_224 },
        .output_checksum = 0xa85c_8c19_6e76_835a,
    },
    .{
        .kind = .q2_0,
        .vec_dot_type_id = 8, // q8_0
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 11_520,
        .vec_dot_bytes = 2_720,
        .vec_dot_checksum = 0xa210_6408_7757_7ca8,
        .range = .{ .first_byte = 338_224, .last_byte = 362_852 },
        .output_checksum = 0xae0b_b671_a554_ef6c,
    },
    .{
        .kind = .q5_k,
        .vec_dot_type_id = 15, // q8_K
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 28_160,
        .vec_dot_bytes = 2_920,
        .vec_dot_checksum = 0xda8a_c2d9_231d_e851,
        .range = .{ .first_byte = 362_852, .last_byte = 404_320 },
        .output_checksum = 0xc6c4_b6d4_ae60_a4ce,
    },
    .{
        .kind = .q8_0,
        .vec_dot_type_id = 8, // q8_0
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 43_520,
        .vec_dot_bytes = 2_720,
        .vec_dot_checksum = 0xa210_6408_7757_7ca8,
        .range = .{ .first_byte = 404_320, .last_byte = 460_948 },
        .output_checksum = 0x5aca_7b7b_dd5a_3450,
    },
    .{
        .kind = .f16,
        .vec_dot_type_id = 1, // f16
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 81_920,
        .vec_dot_bytes = 5_120,
        .vec_dot_checksum = 0x65e4_722d_1aaa_c3cb,
        .range = .{ .first_byte = 460_948, .last_byte = 558_376 },
        .output_checksum = 0xff51_facf_bfb0_ea70,
    },
    .{
        .kind = .f32,
        .vec_dot_type_id = 0, // f32
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 163_840,
        .vec_dot_bytes = 10_240,
        .vec_dot_checksum = 0xd98d_54e7_b8ed_f29d,
        .range = .{ .first_byte = 558_376, .last_byte = 742_844 },
        .output_checksum = 0x2b56_25bc_f1cc_a2d1,
    },
};

pub const swiglu_cases = [_]Case{
    .{
        .kind = .f32,
        .vec_dot_type_id = 0, // f32
        .vector_elements = 640,
        .row_count = 1,
        .output_values = 640,
        .tensor_bytes = 2_560,
        .vec_dot_bytes = 2_560,
        .vec_dot_checksum = 0xbc02_13d1_a567_e12c,
        .range = .{ .first_byte = 0, .last_byte = 10_260 },
        .output_checksum = 0x5be0_ca43_6a50_86a5,
    },
};

pub const files = [_]File{
    .{
        .bytes = rms_norm_bin,
        .kind = .f32,
        .cases = &rms_norm_cases,
        .file_bytes = 40_980,
        .checksum = 0x7fd6_3f7f_ff73_9259,
    },
    .{
        .bytes = matvec_bin,
        .kind = null, // one case per format of the model, so the file names no single one
        .cases = &matvec_cases,
        .file_bytes = 742_844,
        .checksum = 0xcc3d_4807_95f4_f222,
    },
    .{
        .bytes = swiglu_bin,
        .kind = .f32,
        .cases = &swiglu_cases,
        .file_bytes = 10_260,
        .checksum = 0x82f5_bd28_467e_4cc8,
    },
};

/// Test helper: one little-endian f32 of an output section, at byte `at`.
pub fn f32_at(bytes: []const u8, at: u64) f32 {
    assert(at + 4 <= bytes.len); // the value is inside the section the caller named
    return @bitCast(std.mem.readInt(u32, bytes[@intCast(at)..][0..4], .little));
}

// What no op writes for these cases: a float whose bits are all ones is a quiet NaN, and every
// operand of every case here is finite, so an output slot an op left unwritten keeps it.
pub const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the `values.len` little-endian f32 values of `bytes`, read into `values` in place,
/// four bytes per value through `readInt`, so no alignment is assumed about the embedded bytes.
pub fn f32_values(bytes: []const u8, values: []f32) void {
    assert(bytes.len == values.len * sample.f32_bytes_per_element);
    for (values, 0..) |*value, index| {
        const at = index * sample.f32_bytes_per_element;
        value.* = @bitCast(std.mem.readInt(u32, bytes[at..][0..4], .little));
    }
}

/// Test helper: how many of `made` differ in their bits from the f32 values held by `output`. The
/// first four differences are printed with their index.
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

/// Test helper: the bits of one f32 as an ordered key that grows with the value: a negative float
/// keeps its sign bit and has its 31 magnitude bits inverted, and the whole is read as `i32`.
pub fn ulp_order(bits: u32) i32 {
    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
    return @bitCast(flipped);
}

/// Test helper: how many f32 steps `made` sits from `golden`; every key is an `i32`, so the
/// distance fits a `u32`. A quiet NaN carries the key of a huge negative, over two billion steps
/// from any finite value: that is how an unwritten slot is caught, without an assert that would
/// panic before the report is printed.
pub fn ulp_difference(made: f32, golden: f32) u32 {
    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
        @as(i64, ulp_order(@bitCast(golden)));
    return @intCast(if (apart < 0) -apart else apart);
}

/// What one comparison reports: the worst ulp difference, where it was reached, how many differ.
pub const Report = struct {
    worst_ulp: u32,
    worst_index: u32,
    differing_elements: u32,
};

/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
/// values `golden` holds, element by element. When any element differs, the worst one is printed -
/// its index, both bit patterns and its distance - before the Report is returned. This function
/// holds no bound: the bound lives in the caller's `<op>_ulp_max`. The `>` of the worst scan is
/// what names the first element of a tie.
pub fn worst_ulp_difference(made: []const f32, golden: []const u8) Report {
    assert(made.len * sample.f32_bytes_per_element == golden.len); // one f32 per four bytes
    assert(made.len > 0); // an empty pair of sections would report a worst that never happened
    var report: Report = .{ .worst_ulp = 0, .worst_index = 0, .differing_elements = 0 };
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, golden[at..][0..4], .little);
        const apart = ulp_difference(value, @bitCast(golden_bits));
        if (apart != 0) report.differing_elements += 1;
        if (apart > report.worst_ulp) {
            report.worst_ulp = apart;
            report.worst_index = @intCast(index);
        }
    }
    if (report.differing_elements != 0) {
        const at = report.worst_index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, golden[@intCast(at)..][0..4], .little);
        const line = "golden output[{d}] {x:0>8} is {d} ulps from {x:0>8}, {d} of {d} differ\n";
        std.debug.print(line, .{
            report.worst_index,
            @as(u32, @bitCast(made[@intCast(report.worst_index)])),
            report.worst_ulp,
            golden_bits,
            report.differing_elements,
            made.len,
        });
    }
    return report;
}

test "the ulp distance counts representable f32 steps, and an unwritten slot is over two billion" {
    const one: f32 = 1.0; // bits 0x3F80_0000, the ulp of this binade is 2^-23
    try expectEqual(@as(u32, 0), ulp_difference(one, one)); // a value against itself
    try expectEqual(@as(u32, 1), ulp_difference(one, @bitCast(@as(u32, 0x3F80_0001)))); // its next
    try expectEqual(@as(u32, 1), ulp_difference(@bitCast(@as(u32, 0x3F80_0001)), one)); // both ways
    // The two zeros are one step apart: -0.0 carries the key -1 and +0.0 the key 0.
    try expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    try expectEqual(@as(u32, 1), ulp_difference(-0.0, 0.0));
    // A sign change crosses every value in between: -1.0 and 1.0 sit 2_130_706_433 steps apart.
    try expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
    try expectEqual(@as(u32, 2_130_706_433), ulp_difference(1.0, -1.0));
    // An output slot the op never wrote holds `unwritten`, over two billion steps from finite.
    try expectEqual(@as(u32, 2_147_483_648), ulp_difference(unwritten, 0.0));
    try expectEqual(@as(u32, 2_147_483_648), ulp_difference(0.0, unwritten));
    try expectEqual(@as(u32, 3_212_836_864), ulp_difference(unwritten, one)); // and from 1.0
    // The key itself is monotone, which is what makes the distance a subtraction of keys.
    const keys = [_]i32{
        ulp_order(@bitCast(-std.math.floatMax(f32))),
        ulp_order(@bitCast(@as(f32, -1.0))),
        ulp_order(@bitCast(@as(f32, -0.0))),
        ulp_order(@bitCast(@as(f32, 0.0))),
        ulp_order(@bitCast(@as(f32, 1.0))),
        ulp_order(@bitCast(std.math.floatMax(f32))),
    };
    assert(keys[0] < keys[1] and keys[1] < keys[2] and keys[2] < keys[3]);
    assert(keys[3] < keys[4] and keys[4] < keys[5]);
    assert(keys[2] == -1 and keys[3] == 0); // the two zeros, and the one step between them
}

test "the report counts the differences and names the first element of a tie for the worst" {
    // Elements 0 and 1 sit 3 ulps from their recorded value and element 2 agrees with it, so the
    // worst is a genuine tie and the scan's `>` must name element 0.
    const unit: u32 = @bitCast(@as(f32, 1.0));
    const off: u32 = unit + 3; // 3 ulps from 1.0, the same sign and exponent
    var golden: [12]u8 = undefined;
    std.mem.writeInt(u32, golden[0..4], off, .little); // 1.0 is 3 ulps from it
    std.mem.writeInt(u32, golden[4..8], unit, .little); // and the value 3 ulps away is 3 from it
    std.mem.writeInt(u32, golden[8..12], unit, .little); // the third element agrees with the golden
    const made = [_]f32{ @bitCast(unit), @bitCast(off), @bitCast(unit) };
    const report = worst_ulp_difference(&made, &golden);
    try expectEqual(@as(u32, 3), report.worst_ulp);
    try expectEqual(@as(u32, 2), report.differing_elements);
    try expectEqual(@as(u32, 0), report.worst_index);
    // The fixture's own shape: one f32 per four bytes, and only the middle value agrees.
    assert(golden.len == made.len * sample.f32_bytes_per_element);
    assert(@as(u32, @bitCast(made[2])) == std.mem.readInt(u32, golden[8..][0..4], .little));
}

test "the report returns a difference no bound holds instead of asserting it away" {
    // An op that never wrote this section at all: the one value still holds `unwritten`, and it is
    // the caller's own bound comparison that fails, after the print.
    const golden = [_]u8{ 0x00, 0x00, 0x80, 0x3F }; // 1.0f
    const made = [_]f32{unwritten};
    const report = worst_ulp_difference(&made, &golden);
    try expectEqual(@as(u32, 1), report.differing_elements); // the slot differs in every bit
    try expectEqual(@as(u32, 0), report.worst_index); // and it is the one the print names
    try expectEqual(@as(u32, 3_212_836_864), report.worst_ulp); // over two billion ulps
}

/// Test helper: a case of the byte-range walk and nothing else.
const Fixture = struct {
    range: CaseRange,
};

/// Test helper: two cases that tile a 180-byte file and meet at byte 100.
const tiling = [_]Fixture{
    .{ .range = .{ .first_byte = 0, .last_byte = 100 } },
    .{ .range = .{ .first_byte = 100, .last_byte = 180 } },
};

test "the shared walk accepts a table that tiles its file and names the two ways its end is off" {
    try expectEqual(Cover.ok, cover_of(&tiling, 180)); // the tiling at the file's own length
    // One byte more and one byte less than the tiling's end, at the bound itself.
    try expectEqual(Cover.ends_early, cover_of(&tiling, 181)); // a tail of the file no case claims
    try expectEqual(Cover.past_file_end, cover_of(&tiling, 179)); // a case longer than its file
    // The empty list, at a non-zero file length and at a length of zero.
    try expectEqual(Cover.no_cases, cover_of(&[_]Fixture{}, 180));
    try expectEqual(Cover.no_cases, cover_of(&[_]Fixture{}, 0));
}

test "the shared walk refuses a table that starts late, leaves a byte out, or claims one twice" {
    // One byte into the file at the head, and one byte of gap at the seam where the cases meet.
    const late = [_]Fixture{
        .{ .range = .{ .first_byte = 1, .last_byte = 100 } },
        tiling[1],
    };
    try expectEqual(Cover.first_not_at_start, cover_of(&late, 180));
    const gap = [_]Fixture{
        tiling[0],
        .{ .range = .{ .first_byte = 101, .last_byte = 180 } },
    };
    try expectEqual(Cover.gap, cover_of(&gap, 180));
    const overlap = [_]Fixture{
        tiling[0],
        .{ .range = .{ .first_byte = 99, .last_byte = 180 } },
    };
    try expectEqual(Cover.overlap, cover_of(&overlap, 180));
}

test "the shared walk refuses a case that claims no byte, at the head of the list and in it" {
    // The guard runs twice, once for the first element and once for each later one, so each
    // position gets its own empty case: `[0, 0)` at the head and `[60, 60)` in the middle.
    const head = [_]Fixture{
        .{ .range = .{ .first_byte = 0, .last_byte = 0 } },
        .{ .range = .{ .first_byte = 0, .last_byte = 180 } },
    };
    try expectEqual(Cover.empty_case, cover_of(&head, 180));
    const middle = [_]Fixture{
        .{ .range = .{ .first_byte = 0, .last_byte = 60 } },
        .{ .range = .{ .first_byte = 60, .last_byte = 60 } },
        .{ .range = .{ .first_byte = 60, .last_byte = 180 } },
    };
    try expectEqual(Cover.empty_case, cover_of(&middle, 180));
}

/// Test helper: the four byte sections of the case that starts at `position` in the file. The
/// offsets come from the header the reader has already checked, which is what keeps these slices
/// inside the embedded bytes.
pub const MatvecSections = struct {
    a: []const u8,
    b: []const u8,
    vec_dot: []const u8, // operand `b` as the case's `vec_dot_type` stores it
    ggml: []const u8, // ggml's `row_count` values
    exact: []const u8, // `exact_dots`' `row_count` values
};
pub fn matvec_sections(file: []const u8, position: u64, case: sample.Case) MatvecSections {
    assert(case.output_values == 2 * case.row_count); // Precondition: two halves of `row_count`
    const a_start: u64 = position + sample.case_header_bytes;
    const b_start: u64 = a_start + case.tensor_bytes;
    const vec_dot_start: u64 = b_start + case.vector_bytes;
    const output_start: u64 = vec_dot_start + case.vec_dot_bytes;
    const half: u64 = case.row_count * sample.f32_bytes_per_element;
    return .{
        .a = file[a_start..][0..case.tensor_bytes],
        .b = file[b_start..][0..case.vector_bytes],
        .vec_dot = file[vec_dot_start..][0..case.vec_dot_bytes],
        .ggml = file[output_start..][0..half],
        .exact = file[output_start + half ..][0..half],
    };
}
