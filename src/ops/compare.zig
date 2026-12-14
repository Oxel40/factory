//! The two numbers that say how far one array of f32 sits from the array it is checked against:
//! the largest element difference and the relative L2 distance. `cli/report.zig` prints them for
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

/// The Kullback-Leibler divergence of the two softmaxes: `expected`'s distribution over the
/// product's, `sum P * ln(P / Q)` with `P` the softmax of `expected` and `Q` that of `given`. Each
/// softmax subtracts its own array's maximum first, which leaves the distribution unchanged and
/// keeps the exponentials finite for a row as wide as a vocabulary. Two arrays that hold the same
/// values diverge by exactly 0. `Error.NotFinite` answers a NaN or an infinity in either array, and
/// a `Q` of zero where `P` is not: the divergence there is infinity, which no `f64` reports.
pub fn softmax_kl(expected: []const f32, given: []const f32) Error!f64 {
    if (expected.len != given.len) return error.LengthMismatch; // the two rows do not line up
    assert(expected.len > 0); // Precondition: a row of no values holds no distribution

    var expected_max: f32 = expected[0]; // the shift of the reference's softmax
    var given_max: f32 = given[0]; // and the product's
    for (expected) |value| {
        if (!std.math.isFinite(value)) return error.NotFinite;
        expected_max = @max(expected_max, value);
    }
    for (given) |value| {
        if (!std.math.isFinite(value)) return error.NotFinite;
        given_max = @max(given_max, value);
    }

    var expected_sum: f64 = 0; // the denominator of `P`
    var given_sum: f64 = 0; // and that of `Q`
    for (expected) |value| expected_sum += @exp(@as(f64, value) - @as(f64, expected_max));
    for (given) |value| given_sum += @exp(@as(f64, value) - @as(f64, given_max));
    assert(expected_sum > 0 and given_sum > 0); // each holds the `exp(0)` of its own maximum

    var total: f64 = 0; // the divergence, a dimensionless ratio of two distributions
    for (expected, given) |want, got| {
        const p: f64 = @exp(@as(f64, want) - @as(f64, expected_max)) / expected_sum;
        if (p == 0) continue; // a probability of 0 contributes nothing, and `ln 0` is no number
        const q: f64 = @exp(@as(f64, got) - @as(f64, given_max)) / given_sum;
        if (q == 0) return error.NotFinite; // a positive `P` over a zero `Q` diverges to infinity
        total += p * @log(p / q);
    }
    assert(total >= 0); // Postcondition: Gibbs' inequality, a divergence is never negative
    return total;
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

test "two rows that hold the same values diverge by nothing" {
    const row = [_]f32{ 3, -1, 0.5, 3 };
    const same: f64 = try softmax_kl(&row, &row);
    try std.testing.expectEqual(@as(f64, 0), same);
}

test "each softmax is shifted by its own maximum, not by zero" {
    // The same two distributions as the fixture below, shifted by 1000: taken from zero, every
    // exponential there is an infinity and the answer is a NaN rather than a number.
    const want: f64 = 0.12011450695827758; // the divergence of a uniform pair from a 1-and-0 pair
    try std.testing.expectApproxEqAbs(
        want,
        try softmax_kl(&[_]f32{ 1000, 1000 }, &[_]f32{ 1000, 1001 }),
        1.0e-12,
    );
    try std.testing.expectApproxEqAbs(
        want,
        try softmax_kl(&[_]f32{ 0, 0 }, &[_]f32{ 0, 1 }),
        1.0e-12,
    );
}

test "the expected row is the first operand of the divergence, not the second" {
    // The two directions differ: 0.120114 over 0.110944 for the same pair of rows.
    try std.testing.expectApproxEqAbs(
        0.12011450695827758,
        try softmax_kl(&[_]f32{ 0, 0 }, &[_]f32{ 0, 1 }),
        1.0e-9,
    );
    try std.testing.expectApproxEqAbs(
        0.11094407167172735,
        try softmax_kl(&[_]f32{ 0, 1 }, &[_]f32{ 0, 0 }),
        1.0e-9,
    );
}

test "a reference probability of zero contributes nothing to the divergence" {
    // `exp(0 - 0) / 1` is 1 and `exp(-800)` underflows to 0, so the second element's term is 0 and
    // the whole divergence is `ln(1 / 0.5)`. Without the skip, `0 * ln(0 / 0.5)` is a NaN.
    try std.testing.expectApproxEqAbs(
        0.6931471805599453,
        try softmax_kl(&[_]f32{ 0, -800 }, &[_]f32{ 0, 0 }),
        1.0e-12,
    );
}

test "a product probability of zero where the reference is not diverges to infinity" {
    // The pair above swapped: `Q` holds a zero where `P` holds a half, and no `f64` holds the sum.
    try std.testing.expectError(
        error.NotFinite,
        softmax_kl(&[_]f32{ 0, 0 }, &[_]f32{ 0, -800 }),
    );
}

test "each softmax is shifted by its own largest value, never its smallest" {
    // The rows below span more than `f64`'s exponential range. Shifted by the largest value of its
    // own row, every exponential stays finite; shifted by the smallest, the largest exponential is
    // an infinity, which turns the sum of that row into an infinity too and leaves a probability of
    // 0 or a `NaN` where the other row holds a positive one. Each case below pins one of the three
    // ways that shows up: an answer of its own, a `NaN` where the divergence must be a number, and
    // a refusal where the row has an answer.
    try std.testing.expectApproxEqAbs(
        3.357635673132111e1, // the second row is the one that spans the range
        try softmax_kl(&[_]f32{ 0, -3 }, &[_]f32{ 712, 0 }),
        1.0e-9,
    );
    try std.testing.expectApproxEqAbs(
        4.858735157374196e-2, // the first row spans it, and one term underflows to nothing
        try softmax_kl(&[_]f32{ 712, -800 }, &[_]f32{ 0, -3 }),
        1.0e-9,
    );
    try std.testing.expectError(
        Error.NotFinite, // and a row that underflows to no probability at all is refused
        softmax_kl(&[_]f32{ 0, -3 }, &[_]f32{ 0, -800 }),
    );
}

test "a NaN, an infinity and a row of another length refuse the divergence" {
    const nan: f32 = std.math.nan(f32);
    try std.testing.expectError(error.NotFinite, softmax_kl(&[_]f32{ nan, 1 }, &[_]f32{ 0, 1 }));
    try std.testing.expectError(error.NotFinite, softmax_kl(&[_]f32{ 0, 1 }, &[_]f32{ nan, 1 }));
    const inf: f32 = std.math.inf(f32);
    try std.testing.expectError(error.NotFinite, softmax_kl(&[_]f32{ inf, 1 }, &[_]f32{ 0, 1 }));
    try std.testing.expectError(error.LengthMismatch, softmax_kl(&[_]f32{ 0, 1 }, &[_]f32{0}));
    try std.testing.expectError(error.LengthMismatch, softmax_kl(&[_]f32{0}, &[_]f32{ 0, 1 }));
}
