//! The exponential the reference C files call `expf`, reproduced bit for bit.
//!
//! Ported from the `expf` of glibc's `sysdeps/ieee754/flt-32/e_expf.c` -- the ARM
//! optimized-routines algorithm whose table and coefficients are Zig's own copy of musl's
//! `exp2f_data.c`. Every arithmetic step is spelled out so the result does not depend on what
//! the compiler decides to fuse: the two fused multiply-adds that build `k` and its tail are
//! written with `@mulAdd`, which is what the implementation this host's `libm` selects does.
//!
//! The op files whose reference path is a scalar `expf` call `expf`; the ones whose reference
//! path is the SIMD branch call `vec_expf`, which is a different function: at an argument of 1.0
//! `expf` answers 0x402d_f854 and `vec_expf` answers 0x402d_f855, one ulp apart.

const std = @import("std");
const assert = std.debug.assert;

/// Table bits: 2^5 entries, from glibc's `exp2f_data.c`.
const table_bits: u6 = 5;
const n_table: u32 = 1 << table_bits;
/// Rounding trick: adding this and subtracting it again rounds the scaled exponent to an
/// integer double, and its low bits are that integer.
const shift_biased: f64 = 0x1.8p52;
/// 32 / ln 2, the scale that puts the exponent of 2 in units of 1/32.
const invln2_scaled: f64 = 0x1.71547652b82fep+5;
/// Coefficients of the cubic in the tail, each already divided by its power of 32.
const poly_cubic: f64 = 0x1.c6af84b912394p-20;
const poly_quadratic: f64 = 0x1.ebfce50fac4f3p-13;
const poly_linear: f64 = 0x1.62e42ff0c52d6p-6;
/// `exp2f_data.c`'s table: entry i holds `bits(2^(i/32)) - (i << 47)`, so adding the scaled
/// `k` shifted up by 47 to entry `k % 32` gives the bits of `2^(k/32)`.
const pow2_over_table = [_]u64{
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
};

/// Largest top-12-bit magnitude the polynomial path takes; it covers zero, subnormals and
/// every input the polynomial can answer without overflowing.
const top12_main_limit: u32 = 0x42a;
/// A top-12-bit pattern above this is a NaN; the pattern itself is `+inf`'s exponent.
const top12_nan_limit: u32 = 0x7f7;
/// The largest input with a finite result, and the smallest with a zero one: the two thresholds
/// the reference's out-of-range branch compares against. Units: f32 bit patterns.
const overflow_threshold: f32 = @bitCast(@as(u32, 0x42b1_7217));
const underflow_threshold: f32 = @bitCast(@as(u32, 0xc2cf_f1b4));

comptime {
    assert(n_table == 1 << table_bits and pow2_over_table.len == n_table);
    assert(pow2_over_table[0] == 0x3ff0_0000_0000_0000); // 2^0
    assert(pow2_over_table[n_table - 1] == 0x3fefd076_5b6e4540); // 2^(31/32)
    assert(@as(u64, @bitCast(shift_biased)) == 0x4338_0000_0000_0000);
    assert(@as(u64, @bitCast(invln2_scaled)) == 0x4047_1547_652b_82fe);
    assert(@as(u64, @bitCast(poly_cubic)) == 0x3ebc_6af8_4b91_2394);
    assert(@as(u64, @bitCast(poly_quadratic)) == 0x3f2e_bfce_50fa_c4f3);
    assert(@as(u64, @bitCast(poly_linear)) == 0x3f96_2e42_ff0c_52d6);
    assert(@abs(poly_cubic) < @abs(poly_quadratic) and @abs(poly_quadratic) < @abs(poly_linear));
    assert(overflow_threshold > 88.7 and overflow_threshold < 88.8); // ln FLT_MAX
    assert(underflow_threshold < -103.9 and underflow_threshold > -104.0); // ln FLT_MIN subnormal
}

/// `e^x` for every `f32` input, the bits glibc's `expf` returns for it: `expf(-inf)` is `+0`,
/// `expf(-0)` is `1`, inputs above `overflow_threshold` give `+inf` and inputs below
/// `underflow_threshold` give `+0`. A NaN input comes back a NaN.
pub fn expf(x: f32) f32 {
    @setFloatMode(.strict);
    const bits: u32 = @bitCast(x);
    const top12: u32 = (bits >> 20) & 0x7ff; // the sign off: one branch covers both signs
    if (top12 > top12_main_limit) return outside(x, bits, top12);
    return poly(x);
}

/// The polynomial path: `e^x = 2^(k/32) * (cubic in the tail)` with `k` the nearest multiple of
/// 1/32 to `x * log2(e) * 32`. Test helper: reached only through `expf`.
fn poly(x: f32) f32 {
    @setFloatMode(.strict);
    const xd: f64 = @floatCast(x);
    const scaled: f64 = @mulAdd(f64, invln2_scaled, xd, shift_biased);
    const scaled_bits: u64 = @bitCast(scaled);
    const index: u5 = @truncate(scaled_bits); // k modulo 32
    const rounded: f64 = scaled - shift_biased; // the nearest integer to x * log2(e) * 32
    const tail: f64 = @mulAdd(f64, invln2_scaled, xd, -rounded); // what rounding left
    assert(@abs(tail) <= 0.5);
    const head: f64 = @bitCast((scaled_bits << 47) +% pow2_over_table[index]); // 2^(k/32)
    assert(head > 0 and std.math.isFinite(head));
    const tail2: f64 = tail * tail;
    const series: f64 = @mulAdd(
        f64,
        @mulAdd(f64, poly_cubic, tail, poly_quadratic),
        tail2,
        @mulAdd(f64, poly_linear, tail, 1.0),
    );
    const result: f32 = @floatCast(head * series);
    assert(std.math.isFinite(result) and result >= 0); // the polynomial path never overflows
    return result;
}

/// The reference's out-of-range branch, in its order. Test helper: reached only through `expf`.
fn outside(x: f32, bits: u32, top12: u32) f32 {
    @setFloatMode(.strict);
    assert(top12 > top12_main_limit);
    if (bits == 0xff80_0000) return 0; // -inf: the exponential underflows to +0, signless
    if (top12 > top12_nan_limit) return x + x; // +inf stays +inf, a NaN is quieted
    if (x > overflow_threshold) return std.math.inf(f32);
    if (x < underflow_threshold) return 0;
    return poly(x);
}

/// The scale that puts an argument in units of log2, the `0x1.715476p+0f` of the reference.
/// Units: log2 per unit of the argument.
const vec_log2e: f32 = 0x1.715476p+0;
/// The rounding bias, `0x1.8p23f` = 1.5 * 2^23: adding it to the scaled argument rounds the
/// integer part into the low bits of `z`, and subtracting it again leaves that integer.
/// Units: none.
const vec_round_bias: f32 = 0x1.8p23;
/// The range reduction takes ln 2 off the argument in two steps: `0x1.62e4p-1f` first, then the
/// part of ln 2 the first left out, `0x1.7f7d1cp-20f`. Units: none.
const vec_ln2_high: f32 = 0x1.62e4p-1;
const vec_ln2_low: f32 = 0x1.7f7d1cp-20;
/// The five coefficients of the reference's polynomial in `b`, named as the reference names them.
const vec_c3: f32 = 0x1.0e4020p-7;
const vec_c4: f32 = 0x1.573e2ep-5;
const vec_c5: f32 = 0x1.555e66p-3;
const vec_c6: f32 = 0x1.fffdb6p-2;
const vec_c7: f32 = 0x1.ffffecp-1;
/// The limit on `|n|`, in units of log2, past which `2^n` can no longer be read out of the bits
/// of `z` and the answer is scaled instead: about 87.3 in the argument itself.
const vec_wide_limit: f32 = 126.0;
/// The limit on `|n|`, same units, past which the answer is a whole overflow or underflow:
/// about 133.2 in the argument itself.
const vec_huge_limit: f32 = 192.0;
/// The exponent shift that moves the exponent field of `z` to the top of the word. Units: bits.
const vec_exponent_shift: u5 = 23;
/// The bits of `1.0f`, added to the shifted exponent field to make `2^n`.
const vec_one_bits: u32 = 0x3F80_0000;
/// The bits of `2^126`, the scale of the wide branch, and the bits of `2^128` as a mask, used as
/// its sign: adding the two gives `2^-126` and so inverts the scale.
const vec_scale_bits: u32 = 0x7F00_0000;
const vec_sign_bits: u32 = 0x8200_0000;

comptime {
    assert(vec_round_bias == 12582912.0); // 1.5 * 2^23: the mantissa holds the scaled argument
    assert(vec_wide_limit < vec_huge_limit); // the scaled branch is reached before the overflow
    assert(vec_ln2_high > 0.69 and vec_ln2_high < 0.70); // ln 2, the range reduction's first step
    assert(vec_scale_bits +% vec_sign_bits == 0x0100_0000); // 2^126 scaled by the mask is 2^-126
}

/// `e^x` with the polynomial the x86-64 baseline SIMD path uses: `ggml_v_expf` of ggml-cpu/vec.h,
/// one `f32` lane at a time. Its `MADD128` and `NMADD128` are the plain multiply and add of the
/// build that records the goldens -- no FMA, `-ffp-contract=off` -- so each step is written on its
/// own here, and `@setFloatMode(.strict)` keeps the compiler from contracting them again. It is a
/// different function from `expf`, not a faster spelling of it: the recorded `silu`, `swiglu` and
/// `soft_max` bytes come from this one, and `softplus` and `sigmoid` from `expf`. Which SIMD branch
/// the reference builds for is the CPU's choice; the recorded build is the SSE2 one, the
/// `-msse2 -mfpmath=sse` of `tests/golden/gen/run.sh`, and this function answers that build's
/// `ggml_v_expf` bit for bit over every one of the 2^32 f32 bit patterns.
/// `+inf` gives `+inf`, `-inf` gives `+0`, and a NaN comes back a NaN.
pub fn vec_expf(x: f32) f32 {
    @setFloatMode(.strict);
    const z: f32 = x * vec_log2e + vec_round_bias;
    const n: f32 = z - vec_round_bias; // the integer part of x * log2(e)
    var b: f32 = x - n * vec_ln2_high; // the argument left over the whole multiples of ln 2
    b = b - n * vec_ln2_low; // and the part of ln 2 the first step left out
    const e: u32 = @as(u32, @bitCast(z)) << vec_exponent_shift;
    assert(e & 0x7F_FFFF == 0); // the shift leaves the mantissa clear, so `k` is a power of 2
    const k: f32 = @bitCast(e +% vec_one_bits); // 2^n
    const magnitude: f32 = @abs(n);
    const wide: bool = magnitude > vec_wide_limit;
    const u: f32 = b * b;
    const j: f32 = (vec_c3 * b + vec_c4) * u + (vec_c5 * b + vec_c6); // the even part, in u
    const series: f32 = j * u + vec_c7 * b; // the odd part folded in last
    if (!wide) return series * k + k;
    const sign: u32 = if (n <= 0.0) vec_sign_bits else 0; // at or below zero n, the reciprocal
    const s1: f32 = @bitCast(vec_scale_bits +% sign); // 2^126, or 2^-126 for a negative n
    const s2: f32 = @bitCast(e -% sign);
    if (magnitude > vec_huge_limit) return s1 * s1; // the scale squared is inf, or 0 for n below 0
    assert(@as(u32, @bitCast(s1)) & 0x7F_FFFF == 0); // the scale is a power of 2, not a rounded sum
    return (s2 * series + s2) * s1;
}

// Test helpers referenced from src/ops.zig's test block.

const expect = std.testing.expect;

/// One input, the bits the reference returns for it, and why the row is here.
/// Units: `x` and `y` are f32 bit patterns.
const Pin = struct { x: u32, y: u32, why: []const u8 };

/// Each expected bit pattern is what this host's `libm` `expf` returns for the input.
const pins = [_]Pin{
    .{ .x = 0x0000_0000, .y = 0x3f80_0000, .why = "+0" },
    .{ .x = 0x8000_0000, .y = 0x3f80_0000, .why = "-0" },
    .{ .x = 0x0000_0001, .y = 0x3f80_0000, .why = "the smallest positive subnormal" },
    .{ .x = 0x8000_0001, .y = 0x3f80_0000, .why = "the smallest negative subnormal" },
    .{ .x = 0x007f_ffff, .y = 0x3f80_0000, .why = "the largest subnormal" },
    .{ .x = 0x0080_0000, .y = 0x3f80_0000, .why = "the smallest normal" },
    .{ .x = 0x3e74_8fa9, .y = 0x3fa2_878d, .why = "hc_mix element 8160's gate operand" },
    .{ .x = 0x3380_0000, .y = 0x3f80_0001, .why = "2^-24, the half-ulp that rounds up" },
    .{ .x = 0x3daa_aaab, .y = 0x3f8b_1fac, .why = "1/12, the decay of gdn_step case 0" },
    .{ .x = 0x3f00_0000, .y = 0x3fd3_094c, .why = "0.5" },
    .{ .x = 0x3f80_0000, .y = 0x402d_f854, .why = "1" },
    .{ .x = 0xbf80_0000, .y = 0x3ebc_5ab2, .why = "-1" },
    .{ .x = 0x42b1_7216, .y = 0x7f7f_ff04, .why = "one below the overflow threshold" },
    .{ .x = 0x42b1_7217, .y = 0x7f7f_ff84, .why = "the largest input with a finite result" },
    .{ .x = 0x42b1_7218, .y = 0x7f80_0000, .why = "the smallest input that overflows" },
    .{ .x = 0x42b1_ffff, .y = 0x7f80_0000, .why = "89, well past the overflow threshold" },
    .{ .x = 0x7f7f_ffff, .y = 0x7f80_0000, .why = "the largest finite input" },
    .{ .x = 0xc2ae_ac50, .y = 0x007f_ffe6, .why = "a denormal result" },
    .{ .x = 0xc2cf_f1b3, .y = 0x0000_0001, .why = "one below the underflow threshold" },
    .{ .x = 0xc2cf_f1b4, .y = 0x0000_0001, .why = "the largest input with a nonzero result" },
    .{ .x = 0xc2cf_f1b5, .y = 0x0000_0000, .why = "the smallest magnitude that flushes to +0" },
    .{ .x = 0xc2d0_0000, .y = 0x0000_0000, .why = "-104, past the underflow threshold" },
    .{ .x = 0xff7f_ffff, .y = 0x0000_0000, .why = "the largest finite negative input" },
    .{ .x = 0x7f80_0000, .y = 0x7f80_0000, .why = "+inf" },
    .{ .x = 0xff80_0000, .y = 0x0000_0000, .why = "-inf, which gives +0, not -0" },
    .{ .x = 0x7fc0_0000, .y = 0x7fc0_0000, .why = "a quiet NaN" },
    .{ .x = 0xffc0_0000, .y = 0xffc0_0000, .why = "a negative quiet NaN" },
    .{ .x = 0x7f80_0001, .y = 0x7fc0_0001, .why = "a signaling NaN, quieted with its payload" },
    .{ .x = 0x7fa0_0000, .y = 0x7fe0_0000, .why = "a signaling NaN, second half" },
};

test "expf returns the reference bits for every pinned input" {
    for (pins) |pin| {
        const made: u32 = @bitCast(expf(@bitCast(pin.x)));
        if (made != pin.y) {
            std.debug.print("expf({x:0>8}) = {x:0>8}, the reference gives {x:0>8} ({s})\n", .{
                pin.x, made, pin.y, pin.why,
            });
            return error.TestExpectedResult;
        }
    }
}

test "the overflow threshold has a finite side and an infinite side" {
    try expect(@as(u32, @bitCast(overflow_threshold)) == 0x42b1_7217);
    const last_finite = expf(overflow_threshold);
    const first_infinite = expf(@bitCast(@as(u32, @bitCast(overflow_threshold)) + 1));
    try expect(std.math.isFinite(last_finite)); // the threshold itself is still answerable
    try expect(std.math.isInf(first_infinite) and first_infinite > 0);
}

test "the underflow threshold keeps the smallest subnormal and loses the next" {
    try expect(@as(u32, @bitCast(underflow_threshold)) == 0xc2cf_f1b4);
    try expect(@as(u32, @bitCast(expf(underflow_threshold))) == 0x0000_0001);
    const next: f32 = @bitCast(@as(u32, @bitCast(underflow_threshold)) + 1);
    try expect(@as(u32, @bitCast(expf(next))) == 0); // the next magnitude flushes to +0
}

test "the exponential of the infinities and the NaNs keeps the reference's ends" {
    try expect(expf(std.math.inf(f32)) > 0 and std.math.isInf(expf(std.math.inf(f32))));
    try expect(@as(u32, @bitCast(expf(-std.math.inf(f32)))) == 0); // +0: the sign bit stays clear
    try expect(@as(u32, @bitCast(expf(-@as(f32, 0)))) == 0x3f80_0000); // expf(-0) is exactly 1
    try expect(std.math.isNan(expf(@bitCast(@as(u32, 0x7fc0_0000)))));
    try expect(std.math.isNan(expf(@bitCast(@as(u32, 0x7f80_0001))))); // a signaling NaN, quieted
}

test "a denormal result comes out of the polynomial path, not the out-of-range branch" {
    const x: f32 = @bitCast(@as(u32, 0xc2ae_ac50));
    const made: u32 = @bitCast(expf(x));
    try expect(made == 0x007f_ffe6); // 1.17549071e-38: the smallest normal, two ulps down
    const flushed: u32 = @bitCast(expf(@bitCast(@as(u32, 0xc2cf_f1b5))));
    try expect(flushed == 0); // one ulp further out and the reference flushes to +0
}

test "the vector exponential answers the reference at the pinned inputs" {
    // Each pair is the SSE2 reference build's `ggml_v_expf` at that input, f32 bits in and f32
    // bits out: the two zeros, the two infinities, the two signs of 1 and of 10, 0.942695, the
    // two signs of 88 and of 87.3365, the two signs of 104 which is past the overflow, the first
    // element of each recorded `conv_output_raw` node, and two inputs whose `n` is -126, the
    // magnitude past which `vec_wide_limit` takes the wide path instead.
    const pinned = [_]Pin{
        .{ .x = 0x0000_0000, .y = 0x3F80_0000, .why = "+0 -> 1" },
        .{ .x = 0x8000_0000, .y = 0x3F80_0000, .why = "-0 -> 1" },
        .{ .x = 0x3F80_0000, .y = 0x402D_F855, .why = "1 -> e" },
        .{ .x = 0xBF80_0000, .y = 0x3EBC_5AB2, .why = "-1 -> 1/e" },
        .{ .x = 0x4120_0000, .y = 0x46AC_14F0, .why = "10" },
        .{ .x = 0x3F71_5476, .y = 0x4024_47ED, .why = "0.942695" },
        .{ .x = 0x42B0_0000, .y = 0x7EF8_82B7, .why = "88" },
        .{ .x = 0xC2B0_0000, .y = 0x0041_EDC4, .why = "-88" },
        .{ .x = 0x42AE_AC50, .y = 0x7E80_001A, .why = "87.3365" },
        .{ .x = 0xC2AE_AC50, .y = 0x007F_FFE6, .why = "-87.3365, a denormal" },
        .{ .x = 0xC2AE_AC7E, .y = 0x007F_F467, .why = "-87.3369, n of -126" },
        .{ .x = 0xC2AF_3F64, .y = 0x0060_0A41, .why = "-87.6238, n of -126" },
        .{ .x = 0x42D0_0000, .y = 0x7F80_0000, .why = "104, past the overflow" },
        .{ .x = 0xC2D0_0000, .y = 0x0000_0000, .why = "-104, past the underflow" },
        .{ .x = 0x7F80_0000, .y = 0x7F80_0000, .why = "+inf" },
        .{ .x = 0xFF80_0000, .y = 0x0000_0000, .why = "-inf -> +0" },
        .{ .x = 0x3C60_1D19, .y = 0x3F81_C34E, .why = "a recorded conv_output_raw element" },
        .{ .x = 0xBCF4_EA9E, .y = 0x3F78_75AB, .why = "a recorded conv_output_raw element" },
    };
    for (pinned) |pair| try expect(@as(u32, @bitCast(vec_expf(@bitCast(pair.x)))) == pair.y);
    // No input of any sign, infinity or zero leaves the sign bit set in the answer: exp is never
    // negative, so a scale whose sign bit leaked is caught here and not by the pairs above alone.
    for (pinned) |pair| assert(@as(u32, @bitCast(vec_expf(@bitCast(pair.x)))) & 0x8000_0000 == 0);
}
