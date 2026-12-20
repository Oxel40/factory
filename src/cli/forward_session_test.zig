//! The tests of `model/session.zig` over a model image: one sequence through the state a session
//! owns, and the sequence after it. Each test opens an image of `forward_image.zig` and drives
//! `Session.forward`, the entry point a sequence walks.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig");
const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture path these tests open
const model_attention = @import("../model/attention.zig");
const model_config = @import("../model/config.zig");
const forward_command = @import("forward.zig");
const model_layer = @import("../model/layer.zig");
const model_session = @import("../model/session.zig");
const model_weights = @import("../model/weights.zig");

const img = @import("forward_image.zig");

const Config = model_config.Config;
const ModelFiles = gguf_model.ModelFiles;
const Session = model_session.Session;

/// Test helper: the model one session reads: the parsed shard, and the three views of it the
/// session borrows. `files` owns the bytes every other field points at.
const Model_hold = struct {
    files: ModelFiles = .{},
    config: Config = undefined,
    binder: model_weights.Binder = undefined,
    bound: model_weights.Model = undefined,
    derived: model_weights.Derived = undefined,
};

/// Test helper: the model one session reads, opened and bound but not yet carved into a session:
/// `files` owns the bytes every other field points at.
fn open_model(io: std.Io, gpa: std.mem.Allocator, hold: *Model_hold, shard: []const u8) !void {
    hold.files = try gguf_model.open(io, gpa, shard);
    hold.config = try model_config.from_metadata(&hold.files.files[0]);
    hold.binder = model_weights.Binder.init(&hold.files, &hold.config);
    hold.bound = try hold.binder.bind_model();
    hold.derived = try hold.binder.derived();
    assert(hold.files.shard_count == 1); // one shard carries the whole image
    assert(hold.derived.key_len == hold.config.attention_key_length); // the head the config prices
    assert(hold.derived.value_len == hold.config.attention_value_length); // and its value rows
}

/// Test helper: the session over the shard at `shard`, carved at `capacity` positions. `hold`
/// outlives the session it returns: every tensor the walk reads is a view of `hold.files`.
fn open_session(
    io: std.Io,
    gpa: std.mem.Allocator,
    hold: *Model_hold,
    shard: []const u8,
    capacity: u64,
) !Session {
    try open_model(io, gpa, hold, shard);
    const session: Session = try Session.init(
        gpa,
        &hold.config,
        &hold.binder,
        &hold.derived,
        &hold.bound,
        capacity,
    );
    // At most one state slot per block, and an attention run only where some block owns a cache --
    // the pairing `init` builds, which a session over an attention-free image answers on its own.
    assert(session.delta.len + session.cache.len <= session.config.block_count);
    assert((session.attention != null) == (session.cache.len >= 1));
    return session;
}

/// Test helper: the run image with a PLE mix at block 1, written to `dir` and named by the path
/// `open_session` takes. `file_buffer` and `path_buffer` belong to the caller.
fn run_ple_shard(
    io: std.Io,
    dir: *std.testing.TmpDir,
    file_buffer: []u8,
    path_buffer: []u8,
) ![]const u8 {
    const image: []const u8 = try img.run_ple_image_file(file_buffer);
    try dir.dir.writeFile(io, .{ .sub_path = gguf_testing.fixture_shard_name, .data = image });
    return gguf_testing.tmp_path(path_buffer, dir, gguf_testing.fixture_shard_name);
}

/// Test helper: a copy of a row of logits, so the next token cannot write over the one under test.
fn keep_row(gpa: std.mem.Allocator, row: *std.ArrayList(f32), logits: []const f32) !void {
    row.clearRetainingCapacity();
    try row.appendSlice(gpa, logits);
}

/// Test helper: the sequence state a session carries, copied out of the slots the walk steps on:
/// the convolution history and state matrices of each recurrent block, the rows each KV cache has
/// written, the PLE stage's own history, and the n-gram window behind it.
const State_copy = struct {
    conv: std.ArrayList(f32) = .empty,
    ssm: std.ArrayList(f32) = .empty,
    ple_conv: std.ArrayList(f32) = .empty,
    caches: std.ArrayList(u64) = .empty, // one entry per attention block, in block order
    history: u64 = 0, // slots of the PLE window this sequence filled

    fn copy(gpa: std.mem.Allocator, session: *Session, self: *State_copy) !void {
        var conv_elements: u64 = 0; // units: f32 of convolution history over the recurrent blocks
        var ssm_elements: u64 = 0; // units: f32 of state matrix over the same blocks
        for (session.delta) |*slot| {
            conv_elements += slot.buffers.conv_state.len;
            ssm_elements += slot.buffers.ssm_state.len;
        }
        var ple_elements: u64 = 0; // units: f32 of the PLE stage's own convolution history
        if (session.ple) |*stage| ple_elements = stage.run.buffers.conv_state.len;
        self.conv.clearRetainingCapacity();
        self.ssm.clearRetainingCapacity();
        self.ple_conv.clearRetainingCapacity();
        self.caches.clearRetainingCapacity();
        for (session.delta) |*slot| {
            try self.conv.appendSlice(gpa, slot.buffers.conv_state);
            try self.ssm.appendSlice(gpa, slot.buffers.ssm_state);
        }
        for (session.cache) |*slot| try self.caches.append(gpa, slot.cache.written);
        if (session.ple) |*stage| {
            try self.ple_conv.appendSlice(gpa, stage.run.buffers.conv_state);
            self.history = stage.history.window().len;
        }
        // The copy holds exactly what the session's slots hold, so a field left out reads short.
        assert(self.conv.items.len == conv_elements);
        assert(self.ssm.items.len == ssm_elements);
        assert(self.ple_conv.items.len == ple_elements);
        assert(self.caches.items.len == session.cache.len); // one count per attention block
    }

    fn deinit(self: *State_copy, gpa: std.mem.Allocator) void {
        self.conv.deinit(gpa);
        self.ssm.deinit(gpa);
        self.ple_conv.deinit(gpa);
        self.caches.deinit(gpa);
    }
};

test "the second token of a sequence reads the state the first left" {
    // One session over the PLE image, and a second session that never saw the first token. The same
    // token at the same position answers different logits in the two: the row the first session
    // steps block 0 with is the one its own previous token wrote there, and the fresh session's
    // block 0 starts at zeros. The rows differ by bits, not by tolerance: the state is the only
    // thing that changed between the two walks.
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_run_ple_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try run_ple_shard(io, &dir, &file_buffer, &path_buffer);

    var hold_first: Model_hold = .{};
    defer gguf_model.close(&hold_first.files, io);
    var first: Session = try open_session(io, gpa, &hold_first, shard, 4);
    defer first.deinit(gpa);

    var hold_fresh: Model_hold = .{};
    defer gguf_model.close(&hold_fresh.files, io);
    var fresh: Session = try open_session(io, gpa, &hold_fresh, shard, 4);
    defer fresh.deinit(gpa);

    _ = try first.forward(1); // the state the second token of this sequence reads
    const stepped: []const f32 = try first.forward(2);
    const fresh_row: []const f32 = try fresh.forward(2); // the same token, at position 0
    try std.testing.expectEqual(stepped.len, fresh_row.len); // one row of logits each
    try std.testing.expect(!std.mem.eql(f32, stepped, fresh_row));
}

test "reset gives the first token's logits back, bit for bit" {
    // A sequence of two tokens, then a new sequence in the same session: the first token of the new
    // sequence answers exactly what the first sequence's first token answered, and the position is
    // back at the first slot. Every bit of the row is compared: a state slot the reset missed would
    // move at least one logit.
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_run_ple_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try run_ple_shard(io, &dir, &file_buffer, &path_buffer);

    var hold: Model_hold = .{};
    defer gguf_model.close(&hold.files, io);
    var session: Session = try open_session(io, gpa, &hold, shard, 4);
    defer session.deinit(gpa);

    var first_a: std.ArrayList(f32) = .empty;
    defer first_a.deinit(gpa);
    try keep_row(gpa, &first_a, try session.forward(1));
    _ = try session.forward(2); // a second token, so the reset has state to clear
    session.reset();
    try std.testing.expectEqual(@as(u64, 0), session.position);
    const again: []const f32 = try session.forward(1);
    try std.testing.expectEqualSlices(f32, first_a.items, again);
    try std.testing.expectEqual(@as(u64, 1), session.position);
}

test "a full session refuses the next token and keeps the state it had" {
    // Two positions, three tokens: the third is refused, and the refusal writes nothing -- not the
    // position, not a state matrix, not a cache row count, not the PLE history. The copy after
    // the accepted token differs from the copy a reset leaves, so the equality below compares a
    // state the walk actually moved with itself.
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_run_ple_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try run_ple_shard(io, &dir, &file_buffer, &path_buffer);

    var hold: Model_hold = .{};
    defer gguf_model.close(&hold.files, io);
    var session: Session = try open_session(io, gpa, &hold, shard, 2);
    defer session.deinit(gpa);

    var zeroed: State_copy = .{};
    defer zeroed.deinit(gpa);
    var stepped: State_copy = .{};
    defer stepped.deinit(gpa);

    session.reset();
    try State_copy.copy(gpa, &session, &zeroed);
    _ = try session.forward(1);
    _ = try session.forward(2);
    try std.testing.expectEqual(@as(u64, 2), session.position);
    try State_copy.copy(gpa, &session, &stepped);
    try std.testing.expect(!std.mem.eql(f32, zeroed.conv.items, stepped.conv.items));
    try std.testing.expectEqual(@as(u64, 2), stepped.history); // both tokens are predecessors now

    try std.testing.expectError(
        model_session.Error.SessionFull,
        session.forward(3),
    );
    try std.testing.expectEqual(@as(u64, 2), session.position); // the refusal did not step
    var refused: State_copy = .{};
    defer refused.deinit(gpa);
    try State_copy.copy(gpa, &session, &refused);
    try std.testing.expectEqualSlices(f32, stepped.conv.items, refused.conv.items);
    try std.testing.expectEqualSlices(f32, stepped.ssm.items, refused.ssm.items);
    try std.testing.expectEqualSlices(f32, stepped.ple_conv.items, refused.ple_conv.items);
    // The same copy filled again starts over: each field holds one session's state, not two's.
    try State_copy.copy(gpa, &session, &refused);
    try std.testing.expectEqualSlices(u64, stepped.caches.items, refused.caches.items);
    try std.testing.expectEqual(stepped.history, refused.history);
}

test "a session with room for the token steps it" {
    // The other side of the capacity guard: the same three tokens in a session carved one position
    // longer are all accepted, so the refusal above is the capacity and not the third token.
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_run_ple_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try run_ple_shard(io, &dir, &file_buffer, &path_buffer);

    var hold: Model_hold = .{};
    defer gguf_model.close(&hold.files, io);
    var session: Session = try open_session(io, gpa, &hold, shard, 3);
    defer session.deinit(gpa);

    _ = try session.forward(1);
    _ = try session.forward(2);
    const third: []const f32 = try session.forward(3);
    try std.testing.expectEqual(@as(u64, 3), session.position);
    assert(third.len == session.head.logits.len); // the row the session's head wrote
    var third_copy: std.ArrayList(f32) = .empty;
    defer third_copy.deinit(gpa);
    try keep_row(gpa, &third_copy, third);

    var hold_short: Model_hold = .{};
    defer gguf_model.close(&hold_short.files, io);
    var shorter: Session = try open_session(io, gpa, &hold_short, shard, 2);
    defer shorter.deinit(gpa);
    _ = try shorter.forward(1);
    _ = try shorter.forward(2);
    try std.testing.expectError(model_session.Error.SessionFull, shorter.forward(3));
    // Two positions of sequence, then a reset, and the same token at position 0 answers once more.
    shorter.reset();
    _ = try shorter.forward(3);
    try std.testing.expectEqual(@as(u64, 1), shorter.position);
    try std.testing.expect(!std.mem.eql(f32, third_copy.items, shorter.logits()));
}

/// Test helper: `Session.init` with the allocator its caller hands it, so every allocation of a new
/// session can be failed in turn: the runs of the walk, each block's state, each cache, and the
/// parsed shard the model is bound from.
fn session_with_allocator(allocator: std.mem.Allocator, io: std.Io, shard: []const u8) !void {
    var hold: Model_hold = .{};
    defer gguf_model.close(&hold.files, io);
    hold.files = try gguf_model.open(io, allocator, shard);
    hold.config = try model_config.from_metadata(&hold.files.files[0]);
    hold.binder = model_weights.Binder.init(&hold.files, &hold.config);
    hold.bound = try hold.binder.bind_model();
    hold.derived = try hold.binder.derived();
    var session: Session = try Session.init(
        allocator,
        &hold.config,
        &hold.binder,
        &hold.derived,
        &hold.bound,
        4,
    );
    defer session.deinit(allocator);
    // A session carved here owns one state slot per block and a cache for each attention block.
    assert(session.delta.len + session.cache.len == hold.config.block_count);
}

test "every allocation a session makes is reported when it fails, and none of them leaks" {
    const io = std.testing.io;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_run_ple_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try run_ple_shard(io, &dir, &file_buffer, &path_buffer);
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        session_with_allocator,
        .{ io, shard },
    );
}

test "reset writes back every state slot the last sequence dirtied" {
    // The zeroing `reset` owns is pinned from the dirty side: every state slot the session
    // carries is written over with a value the walk never answers, and the copy after the
    // reset reads it back at zero. Fresh memory can arrive zeroed, so reading a new session
    // cannot tell a missed `zero_state` from one that ran; writing the pattern first can.
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_run_ple_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try run_ple_shard(io, &dir, &file_buffer, &path_buffer);

    var hold: Model_hold = .{};
    defer gguf_model.close(&hold.files, io);
    var session: Session = try open_session(io, gpa, &hold, shard, 4);
    defer session.deinit(gpa);

    _ = try session.forward(1); // a walked token, so the n-gram window holds a predecessor
    for (session.delta) |*slot| {
        @memset(slot.buffers.conv_state, 1.0); // the convolution history of the block
        @memset(slot.buffers.ssm_state, 1.0); // and its state matrix
    }
    if (session.ple) |*stage| @memset(stage.run.buffers.conv_state, 1.0); // the stage's history
    for (session.cache) |*slot| slot.cache.written = 7; // rows a cache believes it holds
    session.reset();

    var cleared: State_copy = .{};
    defer cleared.deinit(gpa);
    try State_copy.copy(gpa, &session, &cleared);
    assert(cleared.conv.items.len > 0 and cleared.ssm.items.len > 0); // the slots written over
    assert(cleared.ple_conv.items.len > 0); // and the PLE stage's own history
    for (cleared.conv.items) |value| try std.testing.expectEqual(@as(f32, 0), value);
    for (cleared.ssm.items) |value| try std.testing.expectEqual(@as(f32, 0), value);
    for (cleared.ple_conv.items) |value| try std.testing.expectEqual(@as(f32, 0), value);
    for (cleared.caches.items) |written| try std.testing.expectEqual(@as(u64, 0), written);
    try std.testing.expectEqual(@as(u64, 0), cleared.history); // the window holds no predecessor
    try std.testing.expectEqual(@as(u64, 0), session.position); // the sequence starts over
}

test "a session carved for every-interval attention frees each refused cache" {
    // `carve_state`'s `free_cache` errdefer runs when the cache loop fails after carving one
    // cache, so the three-block images, with one attention block each, cannot reach it. Every
    // block of this one is an attention block -- interval 1 over three blocks -- and the
    // allocation walk fails the second and third cache's memory in turn, each with one carved.
    const io = std.testing.io;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const image: []const u8 = try img.image_file(&file_buffer, &img.image_model_rows, 3, 1, 2);
    try dir.dir.writeFile(io, .{ .sub_path = gguf_testing.fixture_shard_name, .data = image });
    const shard = gguf_testing.tmp_path(&path_buffer, &dir, gguf_testing.fixture_shard_name);

    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        session_with_allocator,
        .{ io, shard },
    );
}

test "the command's capacity is the model's context, capped by the dense cache" {
    const cap = model_session.capacity_max; // units: positions of a dense KV cache
    try std.testing.expectEqual(cap, forward_command.capacity_for(cap)); // exactly at the cap
    try std.testing.expectEqual(cap, forward_command.capacity_for(cap * 4)); // a longer context
    try std.testing.expectEqual(@as(u64, 7), forward_command.capacity_for(7)); // a shorter one
}

test "a model with no blocks of its own carves no state slot and no cache bound" {
    // The dense-cache capacity guard prices KV cache rows, so it belongs to the carve that makes
    // them: a model with no attention block has no row to bound, and an image whose block count is
    // zero passes `validate` -- zero is tiled by every interval. Such a session owns no state slot
    // at all, and it carves even past `capacity_max` positions.
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const image: []const u8 = try img.image_file(&file_buffer, &img.image_model_rows, 0, 1, 2);
    try dir.dir.writeFile(io, .{ .sub_path = gguf_testing.fixture_shard_name, .data = image });
    const shard = gguf_testing.tmp_path(&path_buffer, &dir, gguf_testing.fixture_shard_name);

    var hold: Model_hold = .{};
    defer gguf_model.close(&hold.files, io);
    var session: Session = try open_session(io, gpa, &hold, shard, model_session.capacity_max + 1);
    defer session.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 0), session.delta.len); // no recurrent block, no slot
    try std.testing.expectEqual(@as(u64, 0), session.cache.len); // no attention block, no cache
    try std.testing.expect(session.attention == null); // and no attention run carved for one
}

test "a block whose session owns no state slot of its kind is refused" {
    // `step_block` prices the slot its block was assigned against the arrays the session owns. The
    // run-PLE image has three blocks, two recurrent and one attention, so shortening each array to
    // no slot at all puts both blocks' slot numbers exactly at the length each guard compares with,
    // and the third block of each kind is the one that stands past the end.
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_run_ple_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try run_ple_shard(io, &dir, &file_buffer, &path_buffer);

    var hold: Model_hold = .{};
    defer gguf_model.close(&hold.files, io);
    var session: Session = try open_session(io, gpa, &hold, shard, 4);
    defer session.deinit(gpa);
    try session.begin_token(7); // a stepped token, so an attention block has a position to read

    var recurrent: ?model_weights.Layer = null; // the first block of each kind the image declares
    var attention: ?model_weights.Layer = null;
    var recurrent_at: u32 = 0;
    var attention_at: u32 = 0;
    for (0..hold.config.block_count) |index| {
        const one: model_weights.Layer = try hold.binder.bind_layer(@intCast(index));
        if (one.kind == .delta_net and recurrent == null) {
            recurrent = one;
            recurrent_at = @intCast(index);
        }
        if (one.kind == .attention and attention == null) {
            attention = one;
            attention_at = @intCast(index);
        }
    }
    assert(recurrent != null and attention != null); // the image owns a block of each kind
    assert(session.delta.len >= 1 and session.cache.len >= 1); // and the session owns both kinds

    const slots: []model_session.Mixer_run = session.delta; // the array `deinit` frees through
    session.delta = slots[0..0]; // slot 0 of an array holding no slot at all
    try std.testing.expectError(
        model_layer.Error.MixerNotBuilt,
        session.step_block(recurrent_at, &recurrent.?),
    );
    session.delta = slots;

    const caches: []model_session.Cache_run = session.cache;
    session.cache = caches[0..0]; // the same refusal on the other kind of state
    try std.testing.expectError(
        model_layer.Error.MixerNotBuilt,
        session.step_block(attention_at, &attention.?),
    );
    session.cache = caches;
    try std.testing.expectEqual(@as(u64, 1), session.position); // neither refusal stepped a token
}

test "every allocation of a session over an attention block is a failure the session unwinds" {
    // The attention run is carved before the state runs, so a failure in either one unwinds the
    // mask and the run's memory alongside them; the walk fails each allocation of `init` in turn,
    // and `std.testing.allocator` reports what any of them leaves behind.
    const io = std.testing.io;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_run_ple_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try run_ple_shard(io, &dir, &file_buffer, &path_buffer);

    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        session_with_allocator,
        .{ io, shard },
    );
}

test "a new session holds its state at the start of its first sequence" {
    // `init` resets what it just carved: fresh memory does not arrive zeroed, so the zero the
    // first token walks on is written by `init` itself, and a caller that never names `reset`
    // still starts a clean sequence. The copy reads every state slot the session owns.
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_run_ple_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try run_ple_shard(io, &dir, &file_buffer, &path_buffer);

    var hold: Model_hold = .{};
    defer gguf_model.close(&hold.files, io);
    var session: Session = try open_session(io, gpa, &hold, shard, 4);
    defer session.deinit(gpa);

    var start: State_copy = .{};
    defer start.deinit(gpa);
    try State_copy.copy(gpa, &session, &start);
    assert(start.conv.items.len > 0 and start.ssm.items.len > 0); // the image owns recurrent state
    assert(start.ple_conv.items.len > 0); // and the PLE stage owns its convolution history
    for (start.conv.items) |value| try std.testing.expectEqual(@as(f32, 0), value);
    for (start.ssm.items) |value| try std.testing.expectEqual(@as(f32, 0), value);
    for (start.ple_conv.items) |value| try std.testing.expectEqual(@as(f32, 0), value);
    for (start.caches.items) |written| try std.testing.expectEqual(@as(u64, 0), written);
    try std.testing.expectEqual(@as(u64, 0), start.history); // no predecessor is in the window yet
}

test "a session with room for no position is refused, and one position prices one KV row" {
    // `init` prices a cache row for every position of the window, so a session with room for none
    // has no row to carve: it answers its own error rather than reaching `cache_elements`' guard on
    // zero rows. One position is the narrowest session that builds: of this image's two blocks one
    // owns a cache, and that cache holds exactly the row `cache_elements` prices for a single row.
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const image: []const u8 = try img.image_file(&file_buffer, &img.image_rows, 2, 2, 2);
    try dir.dir.writeFile(io, .{ .sub_path = gguf_testing.fixture_shard_name, .data = image });
    const shard = gguf_testing.tmp_path(&path_buffer, &dir, gguf_testing.fixture_shard_name);

    var hold: Model_hold = .{};
    defer gguf_model.close(&hold.files, io);
    try open_model(io, gpa, &hold, shard);

    try std.testing.expectError(
        model_session.Error.NoPositions,
        Session.init(gpa, &hold.config, &hold.binder, &hold.derived, &hold.bound, 0),
    );
    var one: Session = try Session.init(
        gpa,
        &hold.config,
        &hold.binder,
        &hold.derived,
        &hold.bound,
        1,
    );
    defer one.deinit(gpa);
    assert(one.attention != null); // the image holds an attention block, so a run was carved
    assert(one.cache.len == 1); // and exactly one of its two blocks owns a cache
    try std.testing.expectEqual(@as(u64, 1), one.cache[0].cache.rows); // the one row it holds
    // keys and values of one KV head of two values, one row each, plus that row's one score
    try std.testing.expectEqual(@as(u64, 2 * 1 * 2 + 1), one.cache[0].memory.len);
}

test "a rope wider than the key head refuses the run and frees the mask carved with it" {
    // `attention_run` carves its buffers, then its mask, then reads the rope parameters, so the
    // mask is an allocation only the run's own `errdefer` can reach: `std.testing.allocator`
    // reports what a refusal there leaves behind. The image's own counts carve a run; narrowing
    // the key head under the rope the same metadata declares is the count that refuses it.
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var file_buffer: [img.image_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const image: []const u8 = try img.image_file(&file_buffer, &img.image_rows, 2, 2, 2);
    try dir.dir.writeFile(io, .{ .sub_path = gguf_testing.fixture_shard_name, .data = image });
    const shard = gguf_testing.tmp_path(&path_buffer, &dir, gguf_testing.fixture_shard_name);

    var hold: Model_hold = .{};
    defer gguf_model.close(&hold.files, io);
    try open_model(io, gpa, &hold, shard);
    assert(hold.config.rope_dimension_count == 2); // the rope width the image's metadata declares

    const intact: model_session.Attention_run = try model_session.attention_run(
        gpa,
        &hold.config,
        &hold.derived,
        2,
    );
    assert(intact.shape.head_elements == 2); // the head that rope width has to fit inside
    // The score scale the run carries for a head of two elements: 1 over the square root of 2.
    try std.testing.expectEqual(@as(f32, 0x1.6a09e6p-1), intact.scale);
    gpa.free(intact.memory);
    gpa.free(intact.mask);

    hold.config.attention_key_length = 1; // narrower than the rope the same metadata declares
    try std.testing.expectError(
        model_attention.Error.RopeBeyondHead,
        model_session.attention_run(gpa, &hold.config, &hold.derived, 2),
    );
}
