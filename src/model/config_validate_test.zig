//! The tests of what `config.zig` decides about a `Config` rather than how it reads one: the
//! relations and bounds `validate` refuses, and the layer pattern `is_full_attention`,
//! `layer_kind` and `injects_ple` derive. A `Config` reaches a test here either as the fixture
//! file of `testing.zig` read by `from_metadata` or as `hand_config` writes it field by field.
const std = @import("std");

const gguf = @import("../gguf/file.zig");

const config_module = @import("config.zig"); // the guards and derived values these tests ask
const model_testing = @import("testing.zig"); // the fixture these tests build on

const Config = config_module.Config;
const Error = config_module.Error;
const Layer_kind = config_module.Layer_kind;
const from_metadata = config_module.from_metadata;
const injects_ple = config_module.injects_ple;
const layer_kind = config_module.layer_kind;
const is_full_attention = config_module.is_full_attention;
const validate = config_module.validate;
const ple_head_count_max = config_module.ple_head_count_max;
const key_ple_layers = config_module.key_ple_layers;
const key_ple_head_offsets = config_module.key_ple_head_offsets;
const key_ple_head_vocab_sizes = config_module.key_ple_head_vocab_sizes;
const ple_head_range_max = config_module.ple_head_range_max;

const config_of = model_testing.config_of;
const expect_config_error = model_testing.expect_config_error;
const parse_fixture = model_testing.parse_fixture;
const fixture_buffer_bytes = model_testing.fixture_buffer_bytes;

test "head_count must be a whole multiple of head_count_kv, which may not be zero" {
    var odd_buffer: [fixture_buffer_bytes]u8 = undefined;
    var odd: gguf.File = try parse_fixture(std.testing.allocator, &odd_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count",
        .replacement = .{ .uint32 = 25 }, // 25 of 2: one head left over
    });
    defer gguf.deinit(&odd, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&odd));

    var none_buffer: [fixture_buffer_bytes]u8 = undefined;
    var none: gguf.File = try parse_fixture(std.testing.allocator, &none_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 0 }, // refused as a relation, not as a division by zero
    });
    defer gguf.deinit(&none, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&none));

    var other_buffer: [fixture_buffer_bytes]u8 = undefined;
    var other: gguf.File = try parse_fixture(std.testing.allocator, &other_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 3 }, // 24 of 3: the rule is divisibility, not this model's 2
    });
    defer gguf.deinit(&other, std.testing.allocator);
    const config: Config = try from_metadata(&other);
    try std.testing.expectEqual(@as(u32, 8), config.head_count / config.head_count_kv);
}

test "expert_used_count may equal expert_count but not exceed it" {
    var equal_buffer: [fixture_buffer_bytes]u8 = undefined;
    var equal: gguf.File = try parse_fixture(std.testing.allocator, &equal_buffer, .{
        .replaced_key = "qwen4exp.expert_used_count",
        .replacement = .{ .uint32 = 512 }, // the boundary: equal is allowed
    });
    defer gguf.deinit(&equal, std.testing.allocator);
    const config: Config = try from_metadata(&equal);
    try std.testing.expectEqual(config.expert_count, config.expert_used_count);

    const over = [_]u32{ 513, 1_000, std.math.maxInt(u32) };
    for (over) |used| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.expert_used_count",
            .replacement = .{ .uint32 = used },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.TooManyExperts, from_metadata(&file));
    }
}

test "block_count must be a whole multiple of full_attention_interval, which may not be zero" {
    const intervals = [_]u32{ 5, 0 };
    for (intervals) |interval| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.full_attention_interval",
            .replacement = .{ .uint32 = interval },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.BlockCountNotMultiple, from_metadata(&file));
    }

    var six_buffer: [fixture_buffer_bytes]u8 = undefined;
    var six: gguf.File = try parse_fixture(std.testing.allocator, &six_buffer, .{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 6 }, // 48 of 6, and not this model's 4
    });
    defer gguf.deinit(&six, std.testing.allocator);
    const config: Config = try from_metadata(&six);
    try std.testing.expect(is_full_attention(&config, 5)); // layers 5 and 11, not 3 and 7
    try std.testing.expect(!is_full_attention(&config, 4));
}

test "two broken relations report the first one: head count before experts" {
    var plain_buffer: [fixture_buffer_bytes]u8 = undefined;
    var plain: gguf.File = try parse_fixture(std.testing.allocator, &plain_buffer, .{});
    defer gguf.deinit(&plain, std.testing.allocator);
    const model: Config = try from_metadata(&plain);
    try std.testing.expectEqual(@as(u32, 24), model.head_count);
    try std.testing.expectEqual(@as(u32, 10), model.expert_used_count);
    try std.testing.expectEqual(@as(u32, 512), model.expert_count);

    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 5 }, // 24 heads, and 5 does not tile 24
        .replaced_key2 = "qwen4exp.expert_count",
        .replacement2 = .{ .uint32 = 1 }, // below the fixture's 10 experts used
    });
    defer gguf.deinit(&file, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&file));
}

test "is_full_attention is true for layers 3, 7, ... 47 of the real model" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    const config: Config = try from_metadata(&file);

    const first_eight = [_]bool{ false, false, false, true, false, false, false, true };
    for (first_eight, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, is_full_attention(&config, layer));
    }
    try std.testing.expect(!is_full_attention(&config, 46));
    try std.testing.expect(is_full_attention(&config, 47)); // the model's last layer
    try std.testing.expect(!is_full_attention(&config, 48)); // and one past it

    var full_layers: u32 = 0;
    for (0..config.block_count) |layer_index| {
        const layer: u32 = @intCast(layer_index);
        if (is_full_attention(&config, layer)) full_layers += 1;
    }
    try std.testing.expectEqual(@as(u32, 48), config.block_count); // the loop's own bound
    try std.testing.expectEqual(@as(u32, 12), full_layers); // 48 / 4, the roadmap's 12 layers
}

test "is_full_attention does not divide by zero and does not overflow at maxInt(u32)" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    var config: Config = try from_metadata(&file);

    config.full_attention_interval = 0;
    try std.testing.expect(!is_full_attention(&config, 0));
    try std.testing.expect(!is_full_attention(&config, 47));
    try std.testing.expect(!is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 1; // every layer
    try std.testing.expect(is_full_attention(&config, 0));
    try std.testing.expect(is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 2; // 4_294_967_296 is a multiple of 2
    try std.testing.expect(!is_full_attention(&config, 0));
    try std.testing.expect(is_full_attention(&config, 1));
    try std.testing.expect(is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 3; // and 4_294_967_296 is not a multiple of 3
    try std.testing.expect(!is_full_attention(&config, std.math.maxInt(u32)));
}

test "the conv kernel and the per-layer width are refused at zero, the conv kernel first" {
    // Both zero in one file: the conv guard is the first of the two, so it is the answer.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 0 },
        .replaced_key2 = "qwen4exp.embedding_length_per_layer_input",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleConvKernelZero);

    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 0 },
    }, error.PleConvKernelZero); // the width still holds the fixture's own 160

    try expect_config_error(.{
        .replaced_key = "qwen4exp.embedding_length_per_layer_input",
        .replacement = .{ .uint32 = 0 },
    }, error.PleEmbeddingLengthZero); // the conv kernel still holds the fixture's own 4

    // The other side of both bounds: one tap and one column are a window and an embedding.
    const one: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 1 },
        .replaced_key2 = "qwen4exp.embedding_length_per_layer_input",
        .replacement2 = .{ .uint32 = 1 },
    });
    try std.testing.expectEqual(@as(u32, 1), one.ple.conv_kernel);
    try std.testing.expectEqual(@as(u32, 1), one.ple.embedding_length_per_layer_input);
}

test "the n-gram size is refused outside 2..8, and its bound runs before the product" {
    // The three refusals are written as literals, so moving a bound in `check_ple_counts` moves no
    // input along with it. `0` is the n-gram whose subtraction would trap unguarded.
    for ([_]u32{ 0, 1, 9 }) |ngram| {
        try expect_config_error(.{
            .replaced_key = "qwen4exp.ple.ngram_size",
            .replacement = .{ .uint32 = ngram },
        }, error.PleNgramSizeInvalid);
    }

    const two: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 }, // the lower bound, at it
    });
    try std.testing.expectEqual(@as(u32, 8), two.ple.head_count); // (2 - 1) * the fixture's 8

    const wide: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 8 }, // the upper bound, at it
    });
    try std.testing.expectEqual(@as(u32, 8), wide.ple.ngram_size);
    try std.testing.expectEqual(@as(u32, 56), wide.ple.head_count); // (8 - 1) * the fixture's 8
}

test "the head count is derived and bounded, after the n-gram bound" {
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = 0 },
    }, error.PleHeadCountInvalid); // (3 - 1) * 0 heads

    const one: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 1 },
    });
    try std.testing.expectEqual(@as(u32, 1), one.ple.head_count); // (2 - 1) * 1, the smallest

    const full: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 }, // the upper bound, at it
    });
    try std.testing.expectEqual(@as(u32, 64), full.ple.head_count); // (2 - 1) * 64

    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 65 }, // one past the bound
    }, error.PleHeadCountInvalid);

    // Reachable only because the product is `u64`: `2 * 4_294_967_295` in `u32` would trap.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = std.math.maxInt(u32) },
    }, error.PleHeadCountInvalid); // (3 - 1) * 4_294_967_295
}

test "the two PLE bounds refuse each other's neighbour: n-gram before head count" {
    // Both PLE counts broken in one file: the n-gram question comes first, so n-gram 9 with no
    // heads answers `PleNgramSizeInvalid`, which the heads-only refusal above cannot show.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 9 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleNgramSizeInvalid);

    // An n-gram the count check refuses and a conv kernel the length check refuses, in one file:
    // `check_ple_lengths` runs before `check_ple_counts`, so the conv kernel is the answer.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 0 },
        .replaced_key2 = "qwen4exp.ple.conv_kernel",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleConvKernelZero);
}

test "layer_kind names the four-layer cycle" {
    const four: Config = try config_of(.{
        .replaced_key = "qwen4exp.block_count",
        .replacement = .{ .uint32 = 4 }, // 4 tiles the fixture's interval 4
    });
    try std.testing.expectEqual(@as(u32, 4), four.block_count); // the cycle this array describes

    const kinds = [_]Layer_kind{
        .delta_net, .delta_net, .delta_net, .attention,
    };
    for (kinds, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&four, layer));
    }
}

test "layer_kind names the eight-layer cycle and the interval that tiles it twice" {
    const eight: Config = try config_of(.{
        .replaced_key = "qwen4exp.block_count",
        .replacement = .{ .uint32 = 8 }, // 8 tiles the fixture's interval 4: attention at 3 and 7
    });
    try std.testing.expectEqual(@as(u32, 8), eight.block_count); // the cycle this array describes
    const cycle = [_]Layer_kind{
        .delta_net, .delta_net, .delta_net, .attention,
        .delta_net, .delta_net, .delta_net, .attention,
    };
    for (cycle, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&eight, layer));
    }

    const twice: Config = try config_of(.{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 2 }, // the fixture's 48 tiles 2: every other layer
    });
    try std.testing.expectEqual(@as(u32, 48), twice.block_count);
    const alternating = [_]Layer_kind{
        .delta_net, .attention, .delta_net, .attention,
        .delta_net, .attention, .delta_net, .attention,
    };
    for (alternating, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&twice, layer));
    }

    // Patched by hand, as the zero-interval test of `is_full_attention` does: `validate` keeps a
    // zero interval out of every read `Config`, so only a hand-made one reaches `layer_kind`.
    var zero: Config = try config_of(.{});
    zero.full_attention_interval = 0;
    try std.testing.expectError(error.FullAttentionIntervalZero, layer_kind(&zero, 0));
    try std.testing.expectError(error.FullAttentionIntervalZero, layer_kind(&zero, 47));
}
test "a PLE layer index names a layer of this model, on both sides of block_count" {
    // The fixture's `block_count` is 48, so 47 is the last index the file can name.
    const last: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
    });
    try std.testing.expectEqual(@as(u32, 47), last.ple.layers); // the accepted side, read back

    // The other accepted end: 0 is a layer of this model too, so a guard that refused it alongside
    // the negatives would answer `PleLayerOutOfRange` on this file.
    const first: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 0 } },
    });
    try std.testing.expectEqual(@as(u32, 0), first.ple.layers); // the layer index, read back
    try std.testing.expect(injects_ple(&first, 0)); // and the block sits at the layer it names
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 48 } },
    }, error.PleLayerOutOfRange);

    // The half an `int32` key alone never shows: the element is signed, and `-1` reads as
    // 4_294_967_295 in the `u32` field, past every model's layer count.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = -1 } },
    }, error.PleLayerOutOfRange);

    // Both range guards in one file, and which answers: the layer index is out of range *and* head
    // 15's size is zero. The layer guard runs first, because it prices the layer the block belongs
    // to before any head is looked at.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 48 } },
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleLayerOutOfRange);
    // The same file with the layer index back inside answers the head guard.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleHeadRangeInvalid);
}

test "a head's offset and row count fit the row index the gather addresses" {
    // The reference's guard, over every element. The fixture's own sizes are ~2e7, so a pair can
    // pass each half alone and fail the sum: offset 2_147_483_646 fits `int32`, and adding the
    // fixture's size for head 7, 20_000_077, gives 2_167_483_723 -- past `maxInt(i32)`.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 7, .value = 2_147_483_646 } },
    }, error.PleHeadRangeInvalid);

    // The offset past the row index on its own, before any sum is taken.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 3, .value = 2_147_483_648 } },
    }, error.PleHeadRangeInvalid);

    // The pair exactly at the bound is accepted: the fixture's size for head 5 is 20_000_063, so
    // offset 2_127_483_584 puts the sum at 2_147_483_647, `maxInt(i32)`. `>` instead of `>=` in the
    // guard would refuse this file, and every other answer here stays green.
    const at_bound: Config = try config_of(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 5, .value = 2_127_483_584 } },
    });
    try std.testing.expectEqual(@as(u64, 2_127_483_584), at_bound.ple.head_offsets[5]);

    // A head with no rows: its offset is the fixture's own 180_000_455, so the offset and the sum
    // both fit and only the zero half of the guard refuses. Dropping that conjunct survives every
    // other case in this file.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 9, .value = 0 } },
    }, error.PleHeadRangeInvalid);

    // The size half at the bound, accepted: the fixture's offset for head 0 is 0, so a size of
    // exactly `maxInt(i32)` sums to the bound. Widening that half to `>=` refuses this file; the
    // test below keeps that half from being a guard that only ever refuses.
    const size_at_bound: Config = try config_of(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 2_147_483_647 } },
    });
    try std.testing.expectEqual(@as(u64, 2_147_483_647), size_at_bound.ple.head_vocab_sizes[0]);

    // The last head is the one the guard has to reach, not only the first: this is the sixteenth of
    // sixteen, so a walk that stopped one short of `head_count` would let it through.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleHeadRangeInvalid);

    // The last head, accepted: the fixture's offset for head 15 is 300_001_275, and a size of
    // 1_800_000_000 puts the sum at 2_100_001_275, inside the bound. The element is the sixteenth,
    // so an accepted file shows the guard walked to it and the value came back in the field.
    const extra: Config = try config_of(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 15, .value = 1_800_000_000 } },
    });
    try std.testing.expectEqual(@as(u64, 1_800_000_000), extra.ple.head_vocab_sizes[15]);
    const short_of_range: Config = try config_of(.{});
    try std.testing.expectEqual(@as(u64, 0), short_of_range.ple.head_vocab_sizes[16]);
}

test "injects_ple names exactly the layer the `ple.layers` array holds" {
    const config: Config = try config_of(.{});
    try std.testing.expect(injects_ple(&config, 1)); // the real shard's layer: PLE injects
    try std.testing.expect(!injects_ple(&config, 0)); // below it
    try std.testing.expect(!injects_ple(&config, 2)); // above it, a DeltaNet layer
    try std.testing.expect(!injects_ple(&config, 47)); // the last layer of the fixture's model

    // The layer the file names, read from the array and asked back: a reader that hard-coded 1, or
    // left the field at its zero, answers differently at 47 and at 1.
    const high: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
    });
    try std.testing.expect(injects_ple(&high, 47));
    try std.testing.expect(!injects_ple(&high, 1));

    // No PLE block at all: the gate key is gone, so every field of `Ple` is zero and no layer
    // injects -- including layer 0, which is the index the zeroed field names.
    const none: Config = try config_of(.{ .omitted_key = key_ple_layers });
    try std.testing.expect(!injects_ple(&none, 0));
    try std.testing.expect(!injects_ple(&none, 1));
}

test "a PLE head size past the row index is refused before that sum is taken" {
    var huge: Config = try hand_config();
    huge.ple.head_offsets[0] = ple_head_range_max; // `maxInt(i32)`, the bound itself
    huge.ple.head_vocab_sizes[0] = std.math.maxInt(u64); // past any bound the sum could hold
    try expect_refuses(huge, error.PleHeadRangeInvalid);

    try std.testing.expectEqual(@as(u32, 6), huge.ple.head_count);
}

/// Test helper: a `Config` written field by field and already accepted by `validate`;
/// the blocks below refuse it by breaking its relations and bounds.
fn hand_config() Error!Config {
    var config: Config = std.mem.zeroes(Config);
    config.block_count = 6;
    config.context_length = 32;
    config.embedding_length = 8;
    config.head_count = 4;
    config.head_count_kv = 2;
    config.attention_key_length = 4;
    config.attention_value_length = 6;
    config.layer_norm_rms_epsilon = 0.00001;
    config.rope_dimension_count = 4;
    config.rope_freq_base = 10000.0;
    config.expert_count = 5;
    config.expert_used_count = 2;
    config.expert_feed_forward_length = 5;
    config.expert_shared_feed_forward_length = 5;
    config.full_attention_interval = 3;
    config.ssm_conv_kernel = 2;
    config.ssm_state_size = 2;
    config.ssm_group_count = 2;
    config.ssm_time_step_rank = 3;
    config.ssm_inner_size = 6;
    config.hyper_connection_count = 4;
    config.hyper_connection_low_rank = 2;
    config.indexer_head_count = 2;
    config.indexer_key_length = 2;
    config.indexer_top_k = 4;
    config.ple.ngram_size = 3;
    config.ple.heads_per_ngram = 3; // (3 - 1) * 3 = the 6 heads the block declares
    config.ple.conv_kernel = 2;
    config.ple.embedding_length_per_layer_input = 16;
    config.ple.head_count = 6;
    config.ple.layers = 5; // the last of the 6 blocks, one below `block_count`
    config.ple.layer_multipliers = @splat(1);
    config.ple.head_offsets = @splat(7); // every head starts at row 7 ...
    config.ple.head_vocab_sizes = @splat(4); // ... and holds 4 rows, so its pair ends at row 11
    try validate(&config); // Precondition: the baseline passes every guard broken below
    return config;
}

/// Test helper: asserts that `validate` refuses `config` with `expected`.
fn expect_refuses(config: Config, expected: Error) !void {
    try std.testing.expectError(expected, validate(&config));
}

test "a hand-assembled Config passes validate, and the refusal helper reports another error" {
    const base: Config = try hand_config();
    try validate(&base); // the baseline a file could have written
    try std.testing.expectEqual(@as(u32, 6), base.ple.head_count); // the count the gate reads
    try std.testing.expect(injects_ple(&base, 5)); // ... at the last of the 6 blocks
    try std.testing.expect(!injects_ple(&base, 4)); // and at no other

    // Every refusal test below routes through `expect_refuses`, so the helper is pinned once, the
    // way `compare_u64` and `compare_bytes` pin themselves in src/gguf/fuzz.zig: a config that
    // answers nothing comes back as a failed expectation, not as a pass.
    var past: Config = base;
    past.ple.head_count = 65;
    const accepted: Error!void = validate(&base);
    const missed: anyerror!void = std.testing.expectError(error.TooManyExperts, accepted);
    try std.testing.expectError(error.TestExpectedError, missed);
    try expect_refuses(past, error.PleHeadCountInvalid);
}

test "a hand-assembled Config with no PLE block passes validate with the whole group zero" {
    var none: Config = try hand_config();
    none.ple.ngram_size = 0;
    none.ple.heads_per_ngram = 0;
    none.ple.conv_kernel = 0;
    none.ple.embedding_length_per_layer_input = 0;
    none.ple.head_count = 0;
    none.ple.layers = 0;
    none.ple.layer_multipliers = @splat(0);
    none.ple.head_offsets = @splat(0);
    none.ple.head_vocab_sizes = @splat(0);
    try validate(&none);
    try std.testing.expect(!injects_ple(&none, 0)); // the zero layer index injects nothing either

    var absent: Config = try hand_config();
    absent.ple.head_count = 0;
    absent.ple.ngram_size = 0;
    absent.ple.layers = 9; // past the 6 blocks
    absent.ple.head_offsets = @splat(std.math.maxInt(u64));
    absent.ple.head_vocab_sizes = @splat(0);
    try validate(&absent);
}

test "the PLE head count is bounded by the length of the two arrays it indexes" {
    // The array's own length, at it: `ple_head_count_max` is what `head_offsets` and
    // `head_vocab_sizes` are declared with, so 64 heads is the most the walk can read.
    var full: Config = try hand_config();
    full.ple.heads_per_ngram = 32; // (3 - 1) * 32 = the 64 heads declared
    full.ple.head_count = ple_head_count_max;
    try validate(&full);

    // One head past those two arrays, and 100 heads, the count a caller of `bind_model` can hand
    // over today: the walk would read past the end of both arrays, so the count is refused before
    // the walk starts, not by it.
    for ([_]u32{ 65, 100 }) |heads| {
        var past: Config = full;
        past.ple.head_count = heads;
        try expect_refuses(past, error.PleHeadCountInvalid);
    }

    var wide: Config = full;
    wide.ple.heads_per_ngram = 33;
    wide.ple.head_count = 66;
    try expect_refuses(wide, error.PleHeadCountInvalid);
}

test "a PLE head count its two factors do not derive is refused, and one they do is not" {
    // One head fewer and one head more than the 6 that the baseline's (3 - 1) * 3 derives. A count
    // bounded only by the two arrays' length lets both through.
    for ([_]u32{ 5, 7 }) |heads| {
        var off: Config = try hand_config();
        off.ple.head_count = heads;
        try expect_refuses(off, error.PleHeadCountMismatch);
    }

    const Shape = struct { ngram: u32, per_ngram: u32, heads: u32 };
    for ([_]Shape{
        .{ .ngram = 3, .per_ngram = 3, .heads = 6 },
        .{ .ngram = 2, .per_ngram = 6, .heads = 6 },
        .{ .ngram = 4, .per_ngram = 2, .heads = 6 },
        .{ .ngram = 3, .per_ngram = 4, .heads = 8 },
    }) |shape| {
        var derived: Config = try hand_config();
        derived.ple.ngram_size = shape.ngram;
        derived.ple.heads_per_ngram = shape.per_ngram;
        derived.ple.head_count = shape.heads;
        try validate(&derived);
    }

    var no_heads: Config = try hand_config();
    no_heads.ple.heads_per_ngram = 0;
    try expect_refuses(no_heads, error.PleHeadCountMismatch);

    // The widest `heads_per_ngram` a file can name: (3 - 1) * 4_294_967_295 is 8_589_934_590 heads,
    // a product a `u32` would wrap. Taken wide, it is compared, and cannot land on 6 by accident.
    var huge: Config = try hand_config();
    huge.ple.heads_per_ngram = std.math.maxInt(u32);
    try expect_refuses(huge, error.PleHeadCountMismatch);
}

test "a PLE head pair is bounded before its sum, at the bound and past it" {
    // The pair that ends exactly at the row index the gather addresses: `ple_head_range_max` minus
    // one, plus one row. A guard of `>=` on that sum refuses this config, which is not one row too
    // large.
    var at: Config = try hand_config();
    at.ple.head_offsets[0] = ple_head_range_max - 1;
    at.ple.head_vocab_sizes[0] = 1;
    try validate(&at);

    // One row past it, and each half past it on its own: the offset and the size are separate
    // conjuncts, so a guard that lost one of them is caught by the other config.
    var past_offset: Config = at;
    past_offset.ple.head_offsets[0] = ple_head_range_max;
    try expect_refuses(past_offset, error.PleHeadRangeInvalid);

    var past_size: Config = at;
    past_size.ple.head_vocab_sizes[0] = std.math.maxInt(u64);
    try expect_refuses(past_size, error.PleHeadRangeInvalid);

    // The pair whose sum wraps a `u64`: each half is bounded before the addition, so the answer is
    // an error rather than the `panic: integer overflow` an unguarded `offset + size` gives.
    var wrapped: Config = at;
    wrapped.ple.head_offsets[0] = std.math.maxInt(u64);
    try expect_refuses(wrapped, error.PleHeadRangeInvalid);

    // A head of no rows, refused by that conjunct alone: its offset, and its sum with a zero size,
    // both sit inside the bound. This is the pair that leaves `ple_rows_min` with no row at all.
    var empty: Config = try hand_config();
    empty.ple.head_vocab_sizes[0] = 0;
    try expect_refuses(empty, error.PleHeadRangeInvalid);
}

test "the PLE layer index is bounded by block_count, at it and past it" {
    const last: Config = try hand_config(); // layer 5 of 6 blocks, accepted by the baseline
    try validate(&last);

    var at_count: Config = last;
    at_count.ple.layers = 6; // `block_count` itself: the array of blocks has no slot 6
    try expect_refuses(at_count, error.PleLayerOutOfRange);

    var past: Config = last;
    past.ple.layers = 9;
    try expect_refuses(past, error.PleLayerOutOfRange);
}

test "the PLE n-gram size is refused outside the range the op implements, at both bounds" {
    for ([_]u32{ 0, 1, 9 }) |ngram| {
        var outside: Config = try hand_config();
        outside.ple.ngram_size = ngram;
        try expect_refuses(outside, error.PleNgramSizeInvalid);
    }
    const Shape = struct { ngram: u32, per_ngram: u32, heads: u32 };
    for ([_]Shape{
        .{ .ngram = 2, .per_ngram = 6, .heads = 6 },
        .{ .ngram = 8, .per_ngram = 3, .heads = 21 },
    }) |shape| { // both bounds of `ngram_size`, at them
        var inside: Config = try hand_config();
        inside.ple.ngram_size = shape.ngram;
        inside.ple.heads_per_ngram = shape.per_ngram;
        inside.ple.head_count = shape.heads;
        try validate(&inside);
    }
}

test "a PLE block with no conv taps or no per-layer width is refused, the taps first" {
    var no_taps: Config = try hand_config();
    no_taps.ple.conv_kernel = 0;
    try expect_refuses(no_taps, error.PleConvKernelZero);

    var no_width: Config = try hand_config();
    no_width.ple.embedding_length_per_layer_input = 0;
    try expect_refuses(no_width, error.PleEmbeddingLengthZero);

    // Both zero in one config: the conv guard is the first of the two, so it is the answer.
    var neither: Config = try hand_config();
    neither.ple.conv_kernel = 0;
    neither.ple.embedding_length_per_layer_input = 0;
    try expect_refuses(neither, error.PleConvKernelZero);

    // The other side of both bounds: one tap and one column are a window and an embedding.
    var thin: Config = try hand_config();
    thin.ple.conv_kernel = 1;
    thin.ple.embedding_length_per_layer_input = 1;
    try validate(&thin);
}

test "attention heads the KV heads do not tile are refused at each end and at a divisor of 0" {
    var uneven: Config = try hand_config();
    uneven.head_count = 5; // 2 KV heads tile no whole number of them
    try expect_refuses(uneven, error.HeadCountNotMultiple);

    var wider_kv: Config = try hand_config();
    wider_kv.head_count_kv = 3; // 3 KV heads tile no whole number of the 4 heads
    try expect_refuses(wider_kv, error.HeadCountNotMultiple);

    var no_kv: Config = try hand_config();
    no_kv.head_count_kv = 0; // a divisor of 0 tiles nothing, and divides nothing
    try expect_refuses(no_kv, error.HeadCountNotMultiple);

    var exact: Config = try hand_config();
    exact.head_count = 6;
    exact.head_count_kv = 3;
    try validate(&exact);
}

test "more experts used than the model holds is refused, the equal count is not" {
    var too_many: Config = try hand_config();
    too_many.expert_used_count = 6; // one past the model's 5
    try expect_refuses(too_many, error.TooManyExperts);

    var all: Config = try hand_config();
    all.expert_used_count = 5; // the count itself: using every expert is the model's business
    try validate(&all);
}

test "block_count not tiled by the full-attention interval is refused, an interval of 0 too" {
    var uneven: Config = try hand_config();
    uneven.block_count = 7; // the interval of 3 tiles no whole number of blocks
    try expect_refuses(uneven, error.BlockCountNotMultiple);

    var no_interval: Config = try hand_config();
    no_interval.full_attention_interval = 0;
    try expect_refuses(no_interval, error.BlockCountNotMultiple);

    var one_interval: Config = try hand_config();
    one_interval.full_attention_interval = 6; // one interval covering all 6 blocks
    try validate(&one_interval);
}

test "the three relations run before the PLE group, whichever of them breaks" {
    var heads_and_ple: Config = try hand_config();
    heads_and_ple.head_count = 5;
    heads_and_ple.ple.head_count = 100;
    heads_and_ple.ple.conv_kernel = 0;
    try expect_refuses(heads_and_ple, error.HeadCountNotMultiple);

    var experts_and_ple: Config = try hand_config();
    experts_and_ple.expert_used_count = 6;
    experts_and_ple.ple.ngram_size = 9;
    try expect_refuses(experts_and_ple, error.TooManyExperts);

    var tiling_and_ple: Config = try hand_config();
    tiling_and_ple.block_count = 7;
    tiling_and_ple.ple.layers = 9;
    try expect_refuses(tiling_and_ple, error.BlockCountNotMultiple);
}

test "the PLE guards refuse each other's neighbour, in the order validate runs them" {
    // Six junctions, one per pair of adjacent guards. Each config trips two guards and expects
    // the earlier one's error, which is the only input that tells the two orders apart.
    var lengths_and_ngram: Config = try hand_config();
    lengths_and_ngram.ple.conv_kernel = 0;
    lengths_and_ngram.ple.ngram_size = 9;
    try expect_refuses(lengths_and_ngram, error.PleConvKernelZero);

    var ngram_and_heads: Config = try hand_config();
    ngram_and_heads.ple.ngram_size = 9;
    ngram_and_heads.ple.head_count = 100;
    try expect_refuses(ngram_and_heads, error.PleNgramSizeInvalid);

    var arrays_and_derived: Config = try hand_config();
    arrays_and_derived.ple.head_count = 65; // past both arrays, and no (3 - 1) * 3 either
    try expect_refuses(arrays_and_derived, error.PleHeadCountInvalid);

    var derived_and_layer: Config = try hand_config();
    derived_and_layer.ple.heads_per_ngram = 30; // (3 - 1) * 30 = 60, not the 64 named here
    derived_and_layer.ple.head_count = ple_head_count_max; // at the arrays' length, so they pass
    derived_and_layer.ple.layers = 6; // `block_count`: refused by the layer guard, if it ran
    try expect_refuses(derived_and_layer, error.PleHeadCountMismatch);

    var heads_and_layer: Config = try hand_config();
    heads_and_layer.ple.head_count = 100;
    heads_and_layer.ple.layers = 6; // `block_count`: refused by the layer guard, if it ran
    try expect_refuses(heads_and_layer, error.PleHeadCountInvalid);

    var layer_and_ranges: Config = try hand_config();
    layer_and_ranges.ple.layers = 6;
    layer_and_ranges.ple.head_vocab_sizes[0] = 0; // refused by the range walk, if it ran
    try expect_refuses(layer_and_ranges, error.PleLayerOutOfRange);
}
