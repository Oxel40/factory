//! What more than one golden op test file needs: the case tables of `tests/golden/ops/`, the
//! bytes of the three op goldens, and the helpers that compare what an op of `src/ops/` writes
//! with the output section ggml wrote. The tables hold numbers read off the generated files, and
//! the bytes come from `@embedFile`, so nothing here opens a file or reads the model. The three
//! are embedded here rather than read from `ops_table.zig` because `ops_test.zig` concatenates the
//! matvec bytes with `++`, which works on the arrays `@embedFile` gives and not on the slice that
//! table holds; the three are kept as one group.
//! `ops_test.zig` pins what the three files are - their framing, their byte ranges, their
//! checksums and their README - and `rms_norm_test.zig`, `swiglu_test.zig` and `matvec_test.zig`
//! hand one op the operands of its own case. Each of the four reaches this file by a relative
//! `@import`, the way `tests/golden/sample.zig` is reached.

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
/// The `Case` of this file and the `Case` of `dense_attn_test.zig`, `gdn_step_test.zig`,
/// `hc_mix_test.zig` and `mrope_test.zig` hold these two fields under the field name `range` and
/// nowhere else, so `cover_of` below can walk any of their tables and those five files declare no
/// byte-range field of their own. Both are `u64` because a generated file's length is a `u64`
/// (`ops_table.Entry.file_bytes`) and the largest golden file, `gdn_step.bin`, is 1 589 376 bytes.
pub const CaseRange = struct {
    first_byte: u64,
    last_byte: u64,
};

/// What `cover_of` answers about a list of case ranges: `.ok` when the list is exactly the file,
/// and otherwise the first way it is not. One verdict per way, so the verdict tests below can name
/// the refusal they mean and a changed comparison in `cover_of` shows up as the wrong verdict
/// rather than as a build that quietly accepts the table.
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

/// The one byte-range walk of the golden op tests. The three case tables of this file and the
/// `cases` table of each of the four test files named above are checked by one such call, in a
/// `comptime` block, so a table that drifted from the generated file is a build error and not a
/// test that reads the wrong bytes. The caller hands the list and the length of the file it is the
/// map of; each element carries the range in its `range` field. Verdicts rather than asserts, so
/// the verdict tests below can hand this helper a broken list and read which reason it answers, and
/// so the comptime callers assert `.ok` and nothing else.
pub fn cover_of(cases: anytype, file_bytes: u64) Cover {
    if (cases.len == 0) return .no_cases; // covers nothing, so no file is covered
    if (cases[0].range.first_byte != 0) return .first_not_at_start; // a head the file does not hold
    if (cases[0].range.last_byte == 0) return .empty_case; // its first byte at its first byte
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
    // The three case tables tile the three files of the case framing, each at the length the row
    // of `ops_table.zig` records for it. These are the `ok` verdicts the walk of the op test files
    // and the verdict tests below are written against.
    assert(cover_of(&rms_norm_cases, rms_norm_bin.len) == .ok);
    assert(cover_of(&matvec_cases, matvec_bin.len) == .ok);
    assert(cover_of(&swiglu_cases, swiglu_bin.len) == .ok);
}

/// One case of an op file: the four fields its header declares, the operand width the size
/// table prices for that format, the half-open byte range the generated file gives it, and the
/// FNV-1a of its output section. Every number was read off the generated file.
pub const Case = struct {
    kind: TensorType,
    vector_elements: u32,
    row_count: u32,
    output_values: u32,
    tensor_bytes: u64,
    range: CaseRange,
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
        .range = .{ .first_byte = 0, .last_byte = 30_736 },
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
        .range = .{ .first_byte = 0, .last_byte = 33_424 },
        .output_checksum = 0x58fd_81d9_6a1a_91b8,
    },
    .{
        .kind = .q6_k,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 33_600,
        .range = .{ .first_byte = 33_424, .last_byte = 77_408 },
        .output_checksum = 0x29be_53ae_1bec_ae10,
    },
    .{
        .kind = .iq3_s,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 17_600,
        .range = .{ .first_byte = 77_408, .last_byte = 105_392 },
        .output_checksum = 0xcde4_d728_6ae4_7d68,
    },
    .{
        .kind = .iq4_xs,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 21_760,
        .range = .{ .first_byte = 105_392, .last_byte = 137_536 },
        .output_checksum = 0xaec1_30be_7ae4_5f83,
    },
    .{
        .kind = .bf16,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 81_920,
        .range = .{ .first_byte = 137_536, .last_byte = 229_840 },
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
        .range = .{ .first_byte = 0, .last_byte = 7_696 },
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

/// Test helper: the bits of one f32 as an ordered key that grows with the value: a negative float
/// keeps its sign bit and has its 31 magnitude bits inverted, which sorts -max below -1.0 below
/// -0.0, and the whole is read as `i32`, where the most negative float is the most negative key
/// and +max the most positive. The distance between two keys is the number of representable f32
/// values between them, one for -0.0 and +0.0.
pub fn ulp_order(bits: u32) i32 {
    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
    return @bitCast(flipped);
}

/// Test helper: how many f32 steps `made` sits from `golden`. Every key is an `i32`, so the
/// distance fits a `u32`. A quiet NaN carries the key of a huge negative, which puts it over two
/// billion steps from any finite value: an output slot the op left unwritten - one still holding
/// `unwritten` above - is never inside a bound of a few ulps, and that is how an unwritten slot is
/// caught here, without an assert that would panic before the report was printed.
pub fn ulp_difference(made: f32, golden: f32) u32 {
    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
        @as(i64, ulp_order(@bitCast(golden)));
    return @intCast(if (apart < 0) -apart else apart);
}

/// What one comparison of an op's output against a golden output section reports: the largest ulp
/// difference over its elements, the index of the first element that reached it, and how many
/// elements differ at all. Every field is read: `worst_ulp` against the caller's own bound, and
/// the other two by the tests that pin where a difference was measured and how many there are.
pub const Report = struct {
    worst_ulp: u32,
    worst_index: u32,
    differing_elements: u32,
};

/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
/// values `golden` holds, element by element. When any element differs, the worst one is printed -
/// its index, both bit patterns and its distance - before the Report is returned, so a drifting
/// element is named on the way to the failed comparison instead of hidden behind an assert: this
/// function holds no bound, because the bound is a property of the op and lives in the caller's
/// `<op>_ulp_max`. The `>` of the worst scan is what names the first element of a tie.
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
    // The two zeros are neighbours one step apart, because the key folds the sign bit instead of
    // mirroring magnitudes around zero: -0.0 carries the key -1 and +0.0 the key 0.
    try expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    try expectEqual(@as(u32, 1), ulp_difference(-0.0, 0.0));
    // A sign change crosses every value in between: -1.0 and 1.0 sit 2 * 0x3F80_0000 + 1 =
    // 2_130_706_433 steps apart, and that distance is the same from either end.
    try expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
    try expectEqual(@as(u32, 2_130_706_433), ulp_difference(1.0, -1.0));
    // What an output slot the op never wrote holds: `unwritten`, a quiet NaN, over two billion
    // steps from any finite value and therefore inside no op's bound.
    try expectEqual(@as(u32, 2_147_483_648), ulp_difference(unwritten, 0.0));
    try expectEqual(@as(u32, 2_147_483_648), ulp_difference(0.0, unwritten));
    try expectEqual(@as(u32, 3_212_836_864), ulp_difference(unwritten, one)); // and from 1.0
    // The key itself is monotone, which is what makes the distance a subtraction of keys: the
    // most negative float below -1.0 below -0.0 below +0.0 below 1.0 below the most positive.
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
    // Three values against three recorded ones. Elements 0 and 1 sit 3 ulps from their recorded
    // value and element 2 agrees with it, so the worst is a genuine tie and the scan's `>` must
    // name element 0: every ulp bound in this area is quoted at the element it was measured at,
    // and a report that named the last element of a tie would point a fix at the wrong one.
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
    // The fixture's own shape, which is what the three pins above are about: a section is one f32
    // per four bytes, and only its middle pair of values agrees.
    assert(golden.len == made.len * sample.f32_bytes_per_element);
    assert(@as(u32, @bitCast(made[2])) == std.mem.readInt(u32, golden[8..][0..4], .little));
}

test "the report returns a difference no bound holds instead of asserting it away" {
    // An op that never wrote this section at all: the one value still holds `unwritten`, so the
    // report carries the NaN distance of `ulp_difference` above, and it is the caller's own bound
    // comparison that fails - after the print. An `std.math.isFinite` assert in the distance, or a
    // bound check inside this function, would panic here and name nothing.
    const golden = [_]u8{ 0x00, 0x00, 0x80, 0x3F }; // 1.0f
    const made = [_]f32{unwritten};
    const report = worst_ulp_difference(&made, &golden);
    try expectEqual(@as(u32, 1), report.differing_elements); // the slot differs in every bit
    try expectEqual(@as(u32, 0), report.worst_index); // and it is the one the print names
    try expectEqual(@as(u32, 3_212_836_864), report.worst_ulp); // over two billion ulps
}

/// Test helper: a case of the byte-range walk and nothing else. `cover_of` reads the `range` field
/// of every element and no other field, so these fixtures are ranges. Each fixture below is the
/// input that trips one verdict, and all eight verdicts of `Cover` have one.
const Fixture = struct {
    range: CaseRange,
};

/// Test helper: two cases that tile a 180-byte file and meet at byte 100. The first test below
/// passes this pair itself, and the second replaces one of its two elements in each broken table.
const tiling = [_]Fixture{
    .{ .range = .{ .first_byte = 0, .last_byte = 100 } },
    .{ .range = .{ .first_byte = 100, .last_byte = 180 } },
};

test "the shared walk accepts a table that tiles its file and names the two ways its end is off" {
    try expectEqual(Cover.ok, cover_of(&tiling, 180)); // the tiling at the file's own length
    // One byte more and one byte less than the tiling's end: the pair separates `<` from `>` at the
    // bound itself, so a comparison moved by one byte is a different verdict, not a passed table.
    try expectEqual(Cover.ends_early, cover_of(&tiling, 181)); // a tail of the file no case claims
    try expectEqual(Cover.past_file_end, cover_of(&tiling, 179)); // a case longer than its file
    // The empty list, at a non-zero file length and at zero: it claims nothing either way, and both
    // framings of `sample.zig` refuse an empty file, so no golden file of this area holds no case.
    try expectEqual(Cover.no_cases, cover_of(&[_]Fixture{}, 180));
    try expectEqual(Cover.no_cases, cover_of(&[_]Fixture{}, 0));
}

test "the shared walk refuses a table that starts late, leaves a byte out, or claims one twice" {
    // The first case one byte into the file, and one byte of gap at the seam where the two cases
    // meet at byte 100: `tiling` itself, starting at 0 and meeting at 100, is the other side.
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
    // The guard runs twice, once for the first element and once for each element that follows the
    // one before it, so each position gets its own empty case: `[0, 0)` at the head and `[60, 60)`
    // between two cases that would otherwise tile a 180-byte file.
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
