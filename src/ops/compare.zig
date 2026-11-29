//! The two numbers that say how far one array of f32 sits from the array it is checked against:
//! the largest element difference and the relative L2 distance. `cli/forward.zig` prints them for
//! every checkpoint of a forward pass against the captured reference of
//! `fitness/holistic/m3/README.md`.

const std = @import("std");
const assert = std.debug.assert;

/// Why a comparison answers with no number at all.
pub const Error = error{
    /// The two arrays hold different element counts: nothing lines up to be compared.
    LengthMismatch,
    /// One array holds a NaN or an infinity. `@max` on `f32` takes the other operand when one is
    /// a NaN, so a scan without this guard reports the largest *finite* difference and a NaN in
    /// either array reads as a match.
    NotFinite,
    /// The expected array is all zeros: the relative error has no denominator.
    ZeroReference,
};

/// The two errors of one array against the array it is checked against. `max_abs` is in the
/// elements' own units; `rel_l2` is a ratio of two L2 norms, so it is dimensionless. Both
/// accumulate in `f64`: the squares of a wide residual summed in `f32` would round.
pub const Diff = struct {
    max_abs: f64,
    rel_l2: f64,
};

/// `given` measured against `expected`, element by element. A NaN or an infinity in either array
/// is a failed comparison, not a difference: `Error.NotFinite`.
pub fn compare(expected: []const f32, given: []const f32) Error!Diff {
    // Precondition: the two arrays line up element by element, so they hold the same count.
    if (expected.len != given.len) return error.LengthMismatch;

    var worst: f64 = 0; // units: the elements' own units
    var expected_squared: f64 = 0; // units: elements squared
    var difference_squared: f64 = 0; // the same
    for (expected, given) |want, got| {
        if (!std.math.isFinite(want) or !std.math.isFinite(got)) return error.NotFinite;
        const difference: f64 = @as(f64, got) - @as(f64, want);
        const magnitude: f64 = @abs(difference);
        if (magnitude > worst) worst = magnitude;
        expected_squared += @as(f64, want) * @as(f64, want);
        difference_squared += difference * difference;
    }
    if (expected_squared == 0) return error.ZeroReference; // the denominator below is never zero

    const norm: f64 = @sqrt(difference_squared);
    assert(worst >= 0); // Postcondition: a distance is never negative
    assert(worst <= norm); // Postcondition: no single difference passes the norm of all of them
    return .{ .max_abs = worst, .rel_l2 = norm / @sqrt(expected_squared) };
}

test "two equal arrays differ by nothing" {
    const expected = [_]f32{ 1, -2, 0.5, 0 };
    const diff: Diff = try compare(&expected, &expected);
    try std.testing.expectEqual(@as(f64, 0), diff.max_abs);
    try std.testing.expectEqual(@as(f64, 0), diff.rel_l2);
}

test "the maximum and the relative norm are the two different sums" {
    // One element off by 3 in an array of norm 4: the largest difference is 3, the relative norm
    // is 3/4. A comparison that reported one as the other would fail here.
    const expected = [_]f32{ 4, 0, 0 };
    const given = [_]f32{ 1, 0, 0 };
    const diff: Diff = try compare(&expected, &given);
    try std.testing.expectEqual(@as(f64, 3), diff.max_abs);
    try std.testing.expectEqual(@as(f64, 0.75), diff.rel_l2);
}

test "the expected array is the denominator, not the given one" {
    // The same pair swapped gives a different ratio: 3 over the norm of the *expected* array.
    const diff: Diff = try compare(&[_]f32{ 1, 0, 0 }, &[_]f32{ 4, 0, 0 });
    try std.testing.expectEqual(@as(f64, 3), diff.max_abs);
    try std.testing.expectEqual(@as(f64, 3), diff.rel_l2);
}

test "a NaN in either array is a failure, never a match" {
    const nan: f32 = std.math.nan(f32);
    const good = [_]f32{ 1, 2, 3 };
    const with_nan = [_]f32{ 1, nan, 3 };
    try std.testing.expectError(error.NotFinite, compare(&good, &with_nan));
    try std.testing.expectError(error.NotFinite, compare(&with_nan, &good));
}

test "an infinity in either array is a failure too" {
    const inf: f32 = std.math.inf(f32);
    const good = [_]f32{ 1, 2, 3 };
    const with_inf = [_]f32{ 1, inf, 3 };
    try std.testing.expectError(error.NotFinite, compare(&good, &with_inf));
    try std.testing.expectError(error.NotFinite, compare(&with_inf, &good));
}

test "arrays of different lengths compare nothing" {
    try std.testing.expectError(error.LengthMismatch, compare(&[_]f32{ 1, 2 }, &[_]f32{1}));
    try std.testing.expectError(error.LengthMismatch, compare(&[_]f32{1}, &[_]f32{ 1, 2 }));
    try std.testing.expectError(error.LengthMismatch, compare(&[_]f32{}, &[_]f32{1}));
}

test "an all-zero expected array has no relative error" {
    try std.testing.expectError(error.ZeroReference, compare(&[_]f32{ 0, 0 }, &[_]f32{ 1, 2 }));
    try std.testing.expectError(error.ZeroReference, compare(&[_]f32{ 0, 0 }, &[_]f32{ 0, 0 }));
}

test "the largest difference is the largest of the array, not the first of them" {
    // A difference of 3 first and a larger one of 4 last: a scan that kept the first difference,
    // or stopped at the first non-zero one, would report 3 here rather than 4. The two differences
    // are a 3-4-5 triple, so the relative norm is exactly 5 over the expected array's own norm 5.
    const expected = [_]f32{ 5, 0, 0, 0 };
    const given = [_]f32{ 2, 0, 0, 4 };
    const diff: Diff = try compare(&expected, &given);
    try std.testing.expectEqual(@as(f64, 4), diff.max_abs); // the last element's difference wins
    try std.testing.expectEqual(@as(f64, 1), diff.rel_l2); // sqrt(9 + 16) over sqrt(25)
}

test "a NaN in an all-zero array is refused for its value, not for its denominator" {
    // Two guards answer for the same array: the finite check comes first, so the NaN's tag is the
    // one reported. Swap the two and this answers `ZeroReference`.
    const nan: f32 = std.math.nan(f32);
    try std.testing.expectError(error.NotFinite, compare(&[_]f32{ 0, 0 }, &[_]f32{ nan, 1 }));
}

test "compare allocates nothing, so it has no allocation failure to report" {
    // No `Allocator` in the signature and no container in the body: the two arrays are all the
    // storage a comparison touches, so `checkAllAllocationFailures` has nothing to fail here.
    const expected = [_]f32{ 1, 1 };
    const diff: Diff = try compare(&expected, &[_]f32{ 2, 2 });
    try std.testing.expectEqual(@as(f64, 1), diff.max_abs); // each element off by one
    try std.testing.expectEqual(@as(f64, 1), diff.rel_l2); // the same two sums, so the ratio is 1
}
