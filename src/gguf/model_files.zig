//! Shard names and tensor lookup across a model split into shards (`docs/GGUF.md`, "Split
//! files"): `<prefix>-00001-of-00002.gguf`, `<prefix>-00002-of-00002.gguf`, five digits, 1-based.
//! `shard_path` derives one shard's file name from the first shard's name, inside the caller's
//! buffer, `open` memory-maps and parses the shards a model is split across, and `find_tensor`
//! answers a tensor name against the `ModelFiles` those shards fill. `close` is `open`'s mirror:
//! unmap each shard, close its handle, then free the two arrays each parse allocated.
//!
//! Two rules this file owns. First, only the **first** shard's name is a valid input: the
//! digits being rewritten are the ones that `-00001-` writes down, so a name already reading
//! `-00002-` is refused rather than silently renumbered. Second, the `-of-0000N` field is copied
//! through unchanged and never cross-checked against `count`, because `docs/GGUF.md` names no
//! error for that disagreement and inventing one would add a rule the format does not have.
//!
//! A `ModelFiles` is a fixed array of at most `shard_count_max` parsed `File`s plus the number of
//! slots that hold one. Every file in it comes from `gguf_file.parse`, whose `check_data` bounds
//! each tensor's bytes against the buffer it was handed; that is the invariant that lets
//! `find_tensor` return `?Tensor` with no error set. Each `File` **borrows** its `bytes`: for one
//! that `open` builds, those bytes are the mapping stored beside it in `maps`, and nothing is
//! copied out of them while any returned `Tensor` is held.

const std = @import("std");
const assert = std.debug.assert;

const gguf_builder = @import("builder.zig"); // test-only: the writer these tests build with
const gguf_file = @import("file.zig");
const gguf_metadata = @import("metadata.zig");
const gguf_tensor_info = @import("tensor_info.zig");
const gguf_testing = @import("testing.zig"); // test-only: the fixture path these tests open

const File = gguf_file.File;
const MemoryMap = std.Io.File.MemoryMap; // one shard's bytes, mapped read-only
const TensorInfo = gguf_tensor_info.TensorInfo;
const Value = gguf_metadata.Value;

/// How many shards one model may be split across. Units: shards. This bounds `ModelFiles`' array,
/// every loop over it, and the shard numbers a name can carry.
pub const shard_count_max: u16 = 8;

const shard_digits: u8 = 5; // digits of a shard number inside a name
const shard_index_first: []const u8 = "00001"; // the *first* shard's own field, matched verbatim
const shard_of: []const u8 = "-of-"; // between the two digit fields
const shard_extension: []const u8 = ".gguf"; // the GGUF extension
const index_field_offset: u64 = 1; // bytes from the suffix's start to each part
const of_field_offset: u64 = index_field_offset + shard_digits; // 6
const count_field_offset: u64 = of_field_offset + shard_of.len; // 10
const extension_offset: u64 = count_field_offset + shard_digits; // 15
const shard_suffix_bytes: u64 = extension_offset + shard_extension.len; // 20 bytes

/// Every way `shard_path` refuses. The request itself is refused first (`TooManyShards`,
/// `InvalidShardIndex`), then the caller's capacity, then the name's shape.
pub const Error = error{
    InvalidShardIndex,
    InvalidShardName,
    PathTooLong,
    TooManyShards,
};

/// Longest path `open` accepts, and the size of the buffer a sibling's name is derived into.
/// Units: bytes. Longer than any path this model is ever given, short enough to sit on a stack.
pub const path_bytes_max: u64 = 4096;

/// The metadata key a split model declares the number of its shards under (`docs/GGUF.md`, "Split
/// files"). Its value must be a `uint16`: a wider count decoded into `u16` would silently lose
/// the shards that decide which files get opened.
pub const key_split_count: []const u8 = "split.count";

/// Everything `open` can fail with: this file's request refusals (`Error`, which is
/// `shard_path`'s), `InvalidSplitCount`, whatever `gguf_file.parse` reports for a corrupt shard,
/// and the operating errors of opening, stat-ing and mapping a file, passed through unchanged.
pub const OpenError = error{InvalidSplitCount} || Error || gguf_file.Error ||
    std.Io.File.OpenError || std.Io.File.StatError || MemoryMap.CreateError;

comptime {
    // New constants only, and each fires on a wrong literal rather than on its own definition:
    // the path limit has to hold the shortest name `shard_path` writes, and stay a stack buffer.
    assert(path_bytes_max > shard_suffix_bytes); // 4096 bytes vs the 20-byte suffix
    assert(path_bytes_max <= 65_536); // longer than any real path, small enough for a stack
    assert(key_split_count.len > 0); // an empty key would match the wrong entry
}

/// The shards of one model, in order: `files[0]` is shard 1. Every one of them comes from
/// `gguf_file.parse`, which is what bounds the bytes `find_tensor` hands out. Each `File`
/// **borrows** its `bytes`, so those bytes have to stay alive while any `Tensor` returned from
/// here is held: for a `ModelFiles` that `open` built, the bytes are the mappings in `maps`, and
/// one shard owns nothing unless its map is in the matching slot. The invariant is that
/// `maps[0..shard_count]` hold the live maps of `files[0..shard_count]`, slot for slot, and
/// `maps[shard_count..]` are null. Unused slots hold `empty_file`, whose views are zero long, so
/// `ModelFiles{}` is a valid model of no shards at all, and one assembled by hand has no maps.
pub const ModelFiles = struct {
    files: [shard_count_max]File = @splat(empty_file),
    maps: [shard_count_max]?MemoryMap = @splat(@as(?MemoryMap, null)),
    shard_count: u16 = 0, // how many slots hold a real parsed file
    allocator: ?std.mem.Allocator = null, // what `open` parsed with; `close` then needs none
};

const empty_file: File = .{ // an unused slot: zero-length views, never read
    .bytes = &.{},
    .alignment = gguf_file.alignment_default,
    .data_start = 0,
    .entries = &.{},
    .tensors = &.{},
};

/// One tensor and its bytes. `info` is a copy of the parsed info — its `name` still views the
/// shard's bytes — and `data` is a view into that same shard's bytes, never a copy. Both stay
/// valid only while the shard's `bytes` do.
pub const Tensor = struct {
    info: TensorInfo,
    data: []const u8,
};

comptime {
    // The offsets above are the shape `docs/GGUF.md` writes down, and they are what the guards
    // slice by: a part moved in one of the literals moves the length with it, and the 20 below is
    // the whole length of the `-00001-of-00002.gguf` suffix that document spells out.
    assert(shard_suffix_bytes == 20);
    assert(shard_index_first.len == shard_digits); // the field really is five digits wide
    assert(shard_of.len == 4); // the "-of-" between the two fields
    assert(shard_extension.len == 5); // and the extension
    // Every index this limit allows fits the five digits of a name, and the ceiling has to be a
    // limit some model can reach: `docs/GGUF.md` writes an example split in two.
    assert(@as(u64, shard_count_max) <= 99_999); // the upper bound: five digits in a name
    assert(shard_count_max >= 2); // and the lower one, from the format's own example
}

/// The path of shard `index` (1-based) of a model split into `count` shards, written into
/// `buffer` as a copy of `first` — the **first** shard's path — with its five-digit shard field
/// rewritten. The answer is a view into `buffer`, exactly as long as `first`.
///
/// The guards are ordered: the request is refused before a byte of the name is looked at, and the
/// buffer's capacity before the name's shape, because nothing may be written before it is known
/// to fit. A model of one shard has no shard field at all, so its path — which may be anything
/// at all — is copied verbatim, neither validated nor renumbered.
pub fn shard_path(buffer: []u8, first: []const u8, index: u16, count: u16) Error![]const u8 {
    if (count > shard_count_max) return error.TooManyShards; // before the name is looked at
    if (index < 1) return error.InvalidShardIndex; // shard numbers in names are 1-based
    if (index > count) return error.InvalidShardIndex; // not a shard of this many shards
    if (@as(u64, buffer.len) < @as(u64, first.len)) return error.PathTooLong; // nothing written

    @memcpy(buffer[0..first.len], first);
    const path: []u8 = buffer[0..first.len]; // a view into `buffer`, as long as `first`

    if (count == 1) return path; // unsplit: no shard field exists to validate or rewrite

    if (@as(u64, first.len) < shard_suffix_bytes) return error.InvalidShardName; // can't fit one
    const suffix_start: u64 = @as(u64, first.len) - shard_suffix_bytes; // cannot underflow
    const suffix: []const u8 = first[@intCast(suffix_start)..];
    if (suffix[0] != '-') return error.InvalidShardName; // the dash that opens the suffix
    if (!std.mem.eql(u8, suffix[index_field_offset..][0..shard_digits], shard_index_first)) {
        return error.InvalidShardName; // only the *first* shard's name is a valid input
    }
    if (!std.mem.eql(u8, suffix[of_field_offset..][0..shard_of.len], shard_of)) {
        return error.InvalidShardName; // not "-of-" between the two fields
    }
    for (suffix[count_field_offset..][0..shard_digits]) |digit| {
        if (digit < '0' or digit > '9') return error.InvalidShardName; // a count field of digits
    }
    if (!std.mem.eql(u8, suffix[extension_offset..][0..shard_extension.len], shard_extension)) {
        return error.InvalidShardName; // the name does not end in ".gguf"
    }

    const digits_start: u64 = suffix_start + index_field_offset;
    write_shard_digits(path[digits_start..][0..shard_digits], index);
    // The field that was rewritten, read back at the offset the suffix says it is at: five digits
    // zero-padded, and `index` <= `shard_count_max` means its only nonzero digit is the last.
    assert(path[digits_start] == '0');
    assert(path[digits_start + shard_digits - 1] == '0' + @as(u8, @truncate(index)));
    // Nothing but that field moved: the extension is still the last five bytes of the answer.
    assert(path[path.len - 1] == shard_extension[shard_extension.len - 1]);
    return path;
}

/// The five decimal digits of a shard number, most significant first, into `target`. Names hold
/// 1-based shard numbers, so `value` is never 0, and it is inside the ceiling `shard_path`
/// enforces, which is why five digits are enough.
fn write_shard_digits(target: []u8, value: u16) void {
    assert(target.len == shard_digits); // Precondition: the field width this file writes.
    assert(value >= 1); // Precondition: shard numbers are 1-based, never 0.
    assert(value <= shard_count_max); // Paired: inside the ceiling `shard_path` enforces.
    var number: u16 = value;
    for (0..shard_digits) |position| {
        const reverse: u8 = shard_digits - 1 - @as(u8, @intCast(position)); // last digit first
        target[reverse] = @as(u8, @intCast(number % 10)) + '0';
        number /= 10;
    }
    // Postconditions, and both fire if the digits were written the other way round: with a value
    // under 10 the leading digit is a pad zero and the final one is the value itself.
    assert(target[0] == '0');
    assert(target[target.len - 1] == '0' + @as(u8, @truncate(value)));
}

/// The first tensor named `name` in this model, searching every shard in order, or null. The name
/// is matched exactly, as in `gguf_file.find_tensor`: case-sensitive, and a prefix of a name is
/// not that name. Both halves of the answer are views into the shard that held it, so a caller
/// that keeps the `ModelFiles` keeps them valid.
///
/// `data` cannot be out of bounds for a `File` that came out of `gguf_file.parse`: `check_data`
/// bounded every tensor there. So a failure here means a hand-assembled, corrupt `File` — a
/// programmer error rather than an operating one; reporting it as "no such tensor" would hide a
/// corrupt model behind a missing name.
pub fn find_tensor(files: *const ModelFiles, name: []const u8) ?Tensor {
    assert(files.shard_count <= shard_count_max); // Invariant: the count bounds the fixed array.
    for (files.files[0..files.shard_count]) |*shard| {
        const info: TensorInfo = gguf_file.find_tensor(shard, name) orelse continue;
        // `parse` refused any tensor whose bytes ran past the buffer it was handed, so this
        // re-check cannot fail for a `File` that came from it: a hand-assembled one out of
        // bounds is a programmer error, and `?Tensor` has no error to report in any case.
        const data: []const u8 = gguf_file.tensor_data(shard, &info) catch unreachable;
        assert(std.mem.eql(u8, info.name, name)); // The info answers the name that was asked.
        // Both halves of the answer are views into *this* shard's bytes, the same non-copy
        // guarantee `gguf_file.parse` makes: nothing here is a copy, and nothing points into a
        // different shard. The upper bound is what a wrong shard would trip.
        const bytes_end: u64 = @intFromPtr(shard.bytes.ptr) + @as(u64, shard.bytes.len);
        assert(@intFromPtr(info.name.ptr) < bytes_end); // the name, inside this shard ...
        assert(@intFromPtr(data.ptr) + @as(u64, data.len) <= bytes_end); // ... and all of `data`
        return .{ .info = info, .data = data };
    }
    return null; // Negative space: no shard of this model holds this name.
}

/// One shard, opened and parsed: `slot` receives the `File`, `map_slot` the mapping its bytes
/// view. The order of the body is the design — open, stat, map, parse — and the two `errdefer`s
/// undo it in the opposite order, registered the way round so `mapped.destroy` runs
/// before `handle.close`: the mapping is what holds the file's pages. Neither out-param is
/// written unless the shard parsed whole, so a caller that fails here has nothing to release.
fn open_shard(
    io: std.Io,
    allocator: std.mem.Allocator,
    path: []const u8,
    slot: *File,
    map_slot: *?MemoryMap,
) OpenError!void {
    // `cwd()` plus `openFile` takes an absolute *or* a relative path, which is what a CLI
    // argument is. A directory is refused here, by std's own `error.IsDir`, before anything is
    // mapped.
    const mode: std.Io.Dir.OpenFileOptions = .{ .allow_directory = false };
    var handle: std.Io.File = try std.Io.Dir.cwd().openFile(io, path, mode);
    errdefer handle.close(io); // this frame owns the handle until the map does
    const stat: std.Io.File.Stat = try handle.stat(io);
    // `.populate = false` is the option that must be spelled out: std's default is true, which on
    // Linux becomes MAP_POPULATE and faults in all 83.6 GB of a model before one byte is parsed.
    var mapped: MemoryMap = try handle.createMemoryMap(io, .{
        .len = @intCast(stat.size),
        .protection = .{ .read = true, .write = false },
        .populate = false,
    });
    errdefer mapped.destroy(io); // registered second, so it runs first

    slot.* = try gguf_file.parse(allocator, mapped.memory); // the `File` borrows the map
    assert(slot.bytes.ptr == mapped.memory.ptr); // this shard views *this* map, not a copy of it
    assert(slot.bytes.len == mapped.memory.len); // ... and all of it, not a truncated view
    map_slot.* = mapped; // last: the two out-params land together, or neither does
}

/// How many shards this model is split across, read from the first shard's `split.count`, or 1
/// when it declares none. Guards in order: the key's absence is answered before its type is
/// looked at, the type before the value, and an impossible count is refused **before any sibling
/// is opened** — mapping shards for a count this file cannot honour is work the answer already
/// knows is wasted.
fn split_count(file: *const File) OpenError!u16 {
    const value: Value = gguf_file.find_metadata(file, key_split_count) orelse return 1;
    if (std.meta.activeTag(value) != .uint16) return error.InvalidSplitCount;
    const count: u16 = value.uint16;
    if (count < 1) return error.InvalidSplitCount; // a model of no shards cannot be opened
    if (count > shard_count_max) return error.TooManyShards; // the ceiling `shard_path` enforces
    return count;
}

/// The model whose first shard is `path`: every shard it is split across memory-mapped read-only
/// and parsed, in shard order. `path` has to name the **first** shard; `shard_path` derives each
/// sibling's name from it, and refuses a path that names another shard, or an unsplit name for a
/// model that declares more than one shard. If any shard fails to open, every shard mapped so far
/// is unmapped and closed and its arrays freed before the error reaches the caller.
///
/// `count` shards occupy slots `0..count-1`: shard *number* `n`, the 1-based number a name
/// carries, lives in slot `n - 1`. The loop below fills the `count - 1` slots from 1 up.
pub fn open(io: std.Io, allocator: std.mem.Allocator, path: []const u8) OpenError!ModelFiles {
    if (@as(u64, path.len) > path_bytes_max) return error.PathTooLong; // nothing opened yet
    var files: ModelFiles = .{ .allocator = allocator };
    errdefer close(&files, io); // every shard registered so far, and no other

    try open_shard(io, allocator, path, &files.files[0], &files.maps[0]);
    files.shard_count = 1; // from here on, `close` owns shard 1
    assert(files.maps[0] != null); // a registered shard has its map in the matching slot

    const count: u16 = try split_count(&files.files[0]);
    // One iteration per sibling shard, slots 1 to count-1. `split_count` refused anything over
    // `shard_count_max`, so `slot` is at most 7 and `slot + 1` cannot overflow.
    for (1..count) |slot_from_range| {
        const slot: u16 = @intCast(slot_from_range); // the 0-based slot this shard lands in
        const number: u16 = slot + 1; // the 1-based shard number the name carries
        // Inside the loop because `sibling` is a view into this buffer, and `open_shard` parses
        // those bytes before the next iteration overwrites them.
        var buffer: [path_bytes_max]u8 = undefined;
        const sibling: []const u8 = try shard_path(&buffer, path, number, count);
        try open_shard(io, allocator, sibling, &files.files[slot], &files.maps[slot]);
        files.shard_count = number; // registered only once that shard parsed whole
    }

    // Every declared shard is open, and `open` never hands back a model of no shards: the loop
    // above registered one slot per number from 2 to `count`, and `split_count` refused 0.
    assert(files.shard_count == count);
    return files;
}

/// Releases what `open` took: each shard unmapped, then its handle closed, then the two arrays
/// that parse allocated. `destroy` comes before `close` because the mapping is what holds the
/// file's pages, and `mapped.file` is read before `destroy` blanks the map. `shard_count` is
/// zeroed last, so a `find_tensor` after this walks nothing rather than pages that are gone.
/// A `ModelFiles` assembled by hand — which is what the `find_tensor` tests below build — has no
/// maps and no allocator recorded, and those slots are skipped rather than panicked on. Close the
/// model **once**: `ModelFiles` is a value, so a copy of it holds the same mappings and the same
/// two arrays, and closing a copy after the original releases them twice.
pub fn close(files: *ModelFiles, io: std.Io) void {
    assert(files.shard_count <= shard_count_max); // the count bounds both fixed arrays
    for (files.maps[0..files.shard_count], 0..) |*slot, index| {
        if (slot.*) |*mapped| {
            assert(files.files[index].bytes.ptr == mapped.memory.ptr); // one slot, both arrays
            assert(files.files[index].bytes.len == mapped.memory.len); // and all of it, not less
            const handle: std.Io.File = mapped.file; // read it before `destroy` blanks the map
            mapped.destroy(io); // the mapping first: it holds the file's pages
            handle.close(io);
        }
        slot.* = null; // the invariant: `maps[shard_count..]` stay null, whatever the count is
    }
    if (files.allocator) |allocator| {
        for (files.files[0..files.shard_count]) |*shard| gguf_file.deinit(shard, allocator);
    }
    files.shard_count = 0; // last: the loops above had to see every shard
}

// The two shards the `find_tensor` fixtures below build in memory with `gguf_builder`, both a
// complete GGUF with their own header, one metadata entry and their own tensors, as
// `docs/GGUF.md` requires of a split model. Units: bytes.
const entry_bytes: u64 = 8 + 20 + 4 + (8 + 8); // "general.architecture" = "qwen4exp": 48
const weight_info_bytes: u64 = 8 + 10 + 4 + 2 * 8 + 4 + 8; // "blk.weight", 2 dims: 50
const bias_info_bytes: u64 = 8 + 8 + 4 + 8 + 4 + 8; // "blk.bias", 1 dim: 40
const shared_info_bytes: u64 = 8 + 13 + 4 + 8 + 4 + 8; // "shared.weight", 1 dim: 45
const embd_info_bytes: u64 = 8 + 27 + 4 + 2 * 8 + 4 + 8; // "per_layer_token_embd.weight": 67
const first_infos_bytes: u64 = 24 + entry_bytes + // the first shard: header, 1 entry, 3 infos
    weight_info_bytes + bias_info_bytes + shared_info_bytes; // 207
const second_infos_bytes: u64 = 24 + entry_bytes + // the second: header, 1 entry, 2 infos
    embd_info_bytes + shared_info_bytes; // 184

const weight_bytes: u64 = 288; // "blk.weight": 2 Q4_K rows of one 256-element block (2 x 144)
const bias_bytes: u64 = 68; // "blk.bias": 2 Q8_0 blocks (2 x 34)
const first_shared_offset: u64 = 384; // 288 + 68 = 356 rounded up to 32: 28 bytes of padding
const first_shared_bytes: u64 = 102; // the first shard's "shared.weight": 3 Q8_0 blocks
const embd_bytes: u64 = 72; // 4 IQ4_NL blocks of 32 elements (4 x 18)
// 96, not 64: the nearest 32-byte boundary past the embedding's 72 bytes. The builder writes any
// offset it is handed and `parse` only checks alignment, so 64 would parse too, but it would make
// two tensors share bytes 64..72, and the "byte for byte" claims below would stop meaning that
// each tensor has its own bytes.
const second_shared_offset: u64 = 96;
const second_shared_bytes: u64 = 34; // the second shard's: 1 Q8_0 block
const first_data_bytes: u64 = first_shared_offset + first_shared_bytes; // 486
const second_data_bytes: u64 = second_shared_offset + second_shared_bytes; // 130

const first_weight_offset: u64 = 0; // "blk.weight" starts the first data section
const first_bias_offset: u64 = 288; // right after the weight's 288 bytes
const first_bias_end: u64 = first_bias_offset + bias_bytes; // 356; padding runs to 384
const weight_name: []const u8 = "blk.weight";
const bias_name: []const u8 = "blk.bias";
const shared_name: []const u8 = "shared.weight"; // in **both** shards, at different sizes
const embd_name: []const u8 = "per_layer_token_embd.weight";

const weight_dims = [_]u64{ 256, 2 }; // one Q4_K block a row, 2 rows
const bias_dims = [_]u64{64}; // two Q8_0 blocks
const first_shared_dims = [_]u64{96}; // three Q8_0 blocks
const embd_dims = [_]u64{ 32, 4 }; // four IQ4_NL blocks
const second_shared_dims = [_]u64{32}; // one Q8_0 block

comptime {
    // The fixture's shape, counted rather than assumed: the two residues are what put the data
    // sections at 224 and 192, and the strict `<` names the padding between the tensors as
    // padding rather than as tensor bytes.
    assert(first_infos_bytes == 207);
    assert(second_infos_bytes == 184);
    assert(first_infos_bytes % 32 == 15);
    assert(second_infos_bytes % 32 == 24);
    assert(weight_bytes + bias_bytes < first_shared_offset); // 356 < 384: that gap is padding
    assert(first_bias_end == weight_bytes + bias_bytes); // two tensors, back to back, no hole
    assert(first_data_bytes == 486); // the total the map above adds up to, counted by hand
    assert(embd_bytes < second_shared_offset); // the second shard's padding, named the same way
    assert(second_data_bytes == 130); // 96 + 34, likewise independent of the definition
}

/// Test helper: one shard's data section, byte `i` holding `i + salt` truncated to `u8`. The two
/// shards use salts far apart, so their bytes are not the same pattern. That is defence in depth:
/// what pins which shard a returned slice came from is the pointer assertions in the tests, and
/// this only stops a wrong-shard slice from matching on content alone.
fn write_data(target: []u8, salt: u64) void {
    assert(@as(u64, target.len) > 0); // Precondition: an empty section matches vacuously.
    for (0..@as(u64, target.len)) |index| target[index] = @truncate(index + salt);
    assert(target[0] == @as(u8, @truncate(salt))); // Paired: the pattern starts at `salt`.
}

/// Test helper: the first shard — one entry, three tensor infos, padding to the default
/// alignment, then `data`. The tensors sit where the constants above say they are, so the two
/// shards disagree about where "shared.weight" lives.
fn build_first_shard(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
    assert(@as(u64, data.len) == first_data_bytes); // Precondition: exactly this shard's data.
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 3, 1);
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_tensor(weight_name, &weight_dims, .q4_k, first_weight_offset);
    try builder.add_tensor(bias_name, &bias_dims, .q8_0, first_bias_offset);
    try builder.add_tensor(shared_name, &first_shared_dims, .q8_0, first_shared_offset);
    assert(builder.position == first_infos_bytes); // Paired: the byte map the fixtures count.
    return builder.finish(gguf_file.alignment_default, data);
}

/// Test helper: the second shard, the same shape with two different tensors.
/// "per_layer_token_embd.weight" is in no other shard, and "shared.weight" here has a third of
/// the bytes the first one gives it.
fn build_second_shard(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
    assert(@as(u64, data.len) == second_data_bytes); // Precondition: exactly this shard's data.
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 2, 1);
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_tensor(embd_name, &embd_dims, .iq4_nl, 0);
    try builder.add_tensor(shared_name, &second_shared_dims, .q8_0, second_shared_offset);
    assert(builder.position == second_infos_bytes); // Paired: the byte map the fixtures count.
    return builder.finish(gguf_file.alignment_default, data);
}

test "shard 1 and shard 2 of a two-shard name" {
    const first = "model-00001-of-00002.gguf"; // 25 bytes, the shape docs/GGUF.md writes
    var buffer: [first.len]u8 = undefined;
    const second: []const u8 = try shard_path(&buffer, first, 2, 2);

    // The exact string, which is what pins the digits to their positions rather than somewhere
    // in the last twenty bytes.
    try std.testing.expectEqualStrings("model-00002-of-00002.gguf", second);
    // The answer is the caller's own buffer, rewritten in place rather than appended to.
    try std.testing.expectEqual(@intFromPtr(&buffer), @intFromPtr(second.ptr));
    try std.testing.expectEqual(@as(u64, first.len), @as(u64, second.len));

    // What the rewrite leaves alone: the six bytes before the field, and the fourteen from the
    // field's end on, `-of-00002` and the extension included.
    try std.testing.expectEqualStrings("model-", second[0..6]);
    try std.testing.expectEqualStrings("-of-00002.gguf", second[11..]);
    try std.testing.expectEqual(@as(u8, '2'), second[10]); // the one digit that changed ...
    try std.testing.expectEqual(@as(u8, '0'), second[6]); // ... and the pad zeros before it

    // Index 1 of a two-shard model is the input itself, rewritten to the same five digits.
    var again: [first.len]u8 = undefined;
    const same: []const u8 = try shard_path(&again, first, 1, 2);
    try std.testing.expectEqualStrings(first, same);
    try std.testing.expectEqual(@as(u8, '1'), same[10]); // the field keeps the first shard's 1
}

test "the last shard of an 8-shard name keeps the count field verbatim" {
    const first = "dir/sub/Qwen3.8-IQ3_S-00001-of-00008.gguf"; // 41 bytes, prefix and all
    var buffer: [first.len]u8 = undefined;
    const last: []const u8 = try shard_path(&buffer, first, shard_count_max, shard_count_max);
    try std.testing.expectEqualStrings("dir/sub/Qwen3.8-IQ3_S-00008-of-00008.gguf", last);

    // The field's start, located by the suffix's own offsets rather than by the literal above.
    const digits: u64 = @as(u64, first.len) - shard_suffix_bytes + index_field_offset; // 22
    try std.testing.expectEqual(@as(u64, 22), digits);
    try std.testing.expectEqual(@as(u8, '8'), last[digits + 4]); // the last digit is the index
    for ([_]u16{ 1, 2, 7, shard_count_max }) |index| {
        var each: [first.len]u8 = undefined;
        const path: []const u8 = try shard_path(&each, first, index, shard_count_max);
        try std.testing.expectEqual(@as(u8, '0' + @as(u8, @intCast(index))), path[digits + 4]);
        // Everything outside the five-digit field is byte-identical to the input, the `-of-00008`
        // group included: that field is copied, never rewritten from the `count` argument.
        try std.testing.expectEqualStrings(first[0..digits], path[0..digits]);
        try std.testing.expectEqualStrings(first[digits + 5 ..], path[digits + 5 ..]);
        try std.testing.expectEqual(@as(u64, first.len), @as(u64, path.len));
    }
}

test "a non-split name with count 1 is returned unchanged, split or not" {
    const plain = "Qwen3.8-IQ3_S.gguf"; // a one-shard model's path may be anything at all
    var buffer: [plain.len]u8 = undefined;
    const copied: []const u8 = try shard_path(&buffer, plain, 1, 1);
    try std.testing.expectEqualStrings(plain, copied);
    try std.testing.expectEqual(@as(u64, plain.len), @as(u64, copied.len)); // same length

    // A name that *does* carry a shard field is still copied verbatim at count 1: its digits are
    // neither validated nor renumbered, because a one-shard model has no shard field to rewrite.
    const split = "model-00001-of-00003.gguf";
    var keeps: [split.len]u8 = undefined;
    const kept: []const u8 = try shard_path(&keeps, split, 1, 1);
    try std.testing.expectEqualStrings("model-00001-of-00003.gguf", kept); // not "-of-00001"
    try std.testing.expectEqual(@as(u8, '3'), kept[19]); // the count field, untouched ...
    try std.testing.expectEqual(@as(u8, '1'), kept[10]); // ... and the shard field, untouched too

    // Even the empty name is a legal path for a model that is not split: a zero-length answer,
    // not `InvalidShardName`, because nothing was ever asked about its shape.
    var room: [1]u8 = @splat(0xa5);
    const nothing: []const u8 = try shard_path(&room, "", 1, 1);
    try std.testing.expectEqual(@as(u64, 0), @as(u64, nothing.len));
    try std.testing.expectEqual(@as(u8, 0xa5), room[0]); // and it wrote no byte of the buffer
}

test "a malformed split name is InvalidShardName" {
    // Each name fails exactly one clause of the pattern, and every one is asked for with an
    // index and count that pass the two request guards and a buffer longer than the name, so the
    // capacity guard is provably not the reason for the refusal.
    const malformed = [_][]const u8{
        "model.gguf", // no shard field at all
        "", // shorter than the 20-byte pattern
        "model.ggufx.gg", // an extension that is not ".gguf"
        "model-0001-of-00002.gguf", // four digits, not five
        "model-0002-of-00002.gguf", // the *second* shard's own name is not a valid input
        "model-10000-of-00002.gguf", // five digits, but not the first shard's
        "model-00001_of_00002.gguf", // underscores where "-of-" belongs
        "model-00001-of-0000x.gguf", // a count field that is not all digits
        "model-00001-of-xxxxx.gguf", // ... and neither is this one
        "model-00001-of-00002.ggfx", // the whole pattern, and an extension that is not ".gguf"
        "model-00001-of-00002.gguf.", // something after the extension
        "_00001-of-00002.gguf", // exactly 20 bytes, wrong opening byte
        "-0001-of-00002.gguf", // 19 bytes: one digit short of the pattern
    };
    for (malformed) |name| {
        var buffer: [64]u8 = @splat(0xa5); // room for every name in the table
        assert(@as(u64, name.len) < @as(u64, buffer.len)); // capacity is not what refuses here
        try std.testing.expectError(error.InvalidShardName, shard_path(&buffer, name, 2, 2));
    }

    // The positive edge of the same rule: a name that is *nothing but* the 20-byte pattern, an
    // empty prefix and no byte to spare, is a valid shard name.
    const bare = "-00001-of-00002.gguf";
    assert(@as(u64, bare.len) == shard_suffix_bytes); // no prefix at all: the exact pattern
    var bare_buffer: [bare.len]u8 = undefined;
    const rewritten: []const u8 = try shard_path(&bare_buffer, bare, 2, 2);
    try std.testing.expectEqualStrings("-00002-of-00002.gguf", rewritten);
    try std.testing.expectEqual(@as(u8, '2'), rewritten[5]); // bytes 1..6 are the shard field
}

test "count over shard_count_max is TooManyShards, before the name is read" {
    const malformed = "model.gguf"; // it holds no shard field either, so the count guard must win
    for ([_]u16{ shard_count_max + 1, 9, 100, std.math.maxInt(u16) }) |count| {
        assert(count > shard_count_max); // negative space: every one is over the ceiling
        var buffer: [64]u8 = @splat(0xa5);
        const refused = shard_path(&buffer, malformed, 2, count);
        try std.testing.expectError(error.TooManyShards, refused);
        try std.testing.expectEqual(@as(u8, 0xa5), buffer[0]); // the name was never looked at
    }

    // Both request guards apply to this call — 9 shards is over the ceiling and 0 is not a shard
    // number — and the answer is the count's error, which is what puts that guard first.
    var ceiling: [64]u8 = @splat(0xa5);
    const both = shard_path(&ceiling, malformed, 0, shard_count_max + 1);
    try std.testing.expectError(error.TooManyShards, both);

    // The ceiling itself is inclusive: 8 shards is accepted, and shard 8 of an 8-shard name is
    // the answer; one more than the ceiling is refused on this very same well-formed name.
    const name = "model-00001-of-00008.gguf";
    var buffer: [name.len]u8 = undefined;
    const last: []const u8 = try shard_path(&buffer, name, shard_count_max, shard_count_max);
    try std.testing.expectEqualStrings("model-00008-of-00008.gguf", last);
    try std.testing.expectError(
        error.TooManyShards,
        shard_path(&buffer, name, 1, shard_count_max + 1),
    );
}

test "an index that is not a shard of this model is InvalidShardIndex" {
    const first = "model-00001-of-00002.gguf"; // well-formed: only the index can refuse here
    for ([_]u16{ 0, 3, 65_535 }) |index| {
        var buffer: [first.len]u8 = @splat(0xa5);
        const refused = shard_path(&buffer, first, index, 2);
        try std.testing.expectError(error.InvalidShardIndex, refused);
        try std.testing.expectEqual(@as(u8, 0xa5), buffer[0]); // the refused call wrote nothing
    }

    // The index guard runs before the `count == 1` copy, so an index that is not a shard of one
    // shard is refused even for a name this function would otherwise copy through untouched.
    var one: [8]u8 = @splat(0xa5);
    try std.testing.expectError(error.InvalidShardIndex, shard_path(&one, "x.gguf", 2, 1));
    try std.testing.expectEqual(@as(u8, 0xa5), one[0]); // no copy happened either

    // Both guards apply to this call — 3 is not a shard of 2, and the name has no shard field —
    // and the answer is the index's error, which is what puts that guard first.
    var two: [8]u8 = @splat(0xa5);
    try std.testing.expectError(error.InvalidShardIndex, shard_path(&two, "x.gguf", 3, 2));
    try std.testing.expectEqual(@as(u8, 0xa5), two[0]);

    // And again against the capacity guard, once from each side of the index range: this buffer
    // is far too small for the 25-byte name, and the index is not a shard of two, so the index's
    // answer is what says which of the two guards runs first. `index < 1` and `index > count` are
    // separate guards, so each needs its own call against the too-small buffer.
    for ([_]u16{ 0, 3 }) |out_of_range| {
        var tiny: [4]u8 = @splat(0xa5);
        const refused = shard_path(&tiny, first, out_of_range, 2);
        try std.testing.expectError(error.InvalidShardIndex, refused);
        try std.testing.expectEqual(@as(u8, 0xa5), tiny[0]); // the refused call copied nothing
    }

    // A model of zero shards has no shard of it, whatever the index: `index > count` refuses 1,
    // which is the only guard that can — `index < 1` passes and the name is well-formed with room
    // to spare, so a weakened `index > count` would rewrite the digits and answer a path for a
    // model that has no shards at all.
    var zero: [first.len]u8 = @splat(0xa5);
    try std.testing.expectError(error.InvalidShardIndex, shard_path(&zero, first, 1, 0));
    try std.testing.expectEqual(@as(u8, 0xa5), zero[0]); // and it wrote nothing either
}

test "a buffer shorter than the path is PathTooLong, before the name is read" {
    const first = "model-00001-of-00002.gguf"; // 25 bytes
    var fits: [first.len]u8 = undefined;
    const second: []const u8 = try shard_path(&fits, first, 2, 2);
    try std.testing.expectEqualStrings("model-00002-of-00002.gguf", second); // an exact fit works

    // One byte short of an exact fit: refused, and the refused call copied nothing.
    var short: [first.len - 1]u8 = @splat(0xa5);
    try std.testing.expectError(error.PathTooLong, shard_path(&short, first, 2, 2));
    try std.testing.expectEqual(@as(u8, 0xa5), short[0]);

    // A malformed name **and** a buffer too small for it: capacity is refused first, so the
    // answer is PathTooLong and never InvalidShardName.
    var tiny: [4]u8 = @splat(0xa5);
    try std.testing.expectError(error.PathTooLong, shard_path(&tiny, "model.gguf", 2, 2));
    try std.testing.expectEqual(@as(u8, 0xa5), tiny[0]);

    // Every length below the name's own, with count 1: the boundary is the exact fit, not "room
    // to spare", and each refused call left its own byte untouched.
    for (0..@as(u64, first.len)) |length| {
        var room: [first.len]u8 = @splat(0xa5);
        try std.testing.expectError(error.PathTooLong, shard_path(room[0..length], first, 1, 1));
        try std.testing.expectEqual(@as(u8, 0xa5), room[length]); // the byte just past the view
    }
    var exact: [first.len]u8 = undefined;
    const whole: []const u8 = try shard_path(&exact, first, 1, 1);
    try std.testing.expectEqualStrings(first, whole); // the length at the boundary does fit
}

test "open refuses a path longer than path_bytes_max before it opens anything" {
    // Neither path is opened: over the limit this file's length guard answers, and at the limit's
    // own length it is std's path conversion that refuses, before any syscall. No file named by
    // either path has to exist, and none is created.
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();

    // Literal lengths, never `path_bytes_max + 1` and `path_bytes_max`: a pair sized from the
    // constant moves with it and pins nothing, so these two are what pin the limit itself.
    var over_limit: [4097]u8 = @splat('a'); // one past the limit: this file refuses it
    try std.testing.expectError(error.PathTooLong, open(io, std.testing.allocator, &over_limit));

    var at_limit: [4096]u8 = @splat('a'); // the limit itself: this file takes it, std does not
    try std.testing.expectError(error.NameTooLong, open(io, std.testing.allocator, &at_limit));
}

test "the count field of a shard name only has to be digits" {
    // A count field holding a `9`: the only name in this file whose count field would trip a
    // digit test shifted by one, because `digit > '9'` accepts a 9 and `digit >= '9'` refuses it.
    // The declared count (8) and the name's field (00090) disagree, and `shard_path` never
    // compares them: it checks the field's *shape* and rewrites only the index field.
    var buffer: [path_bytes_max]u8 = undefined;
    const first: []const u8 = "model-00001-of-00090.gguf";
    const path: []const u8 = try shard_path(&buffer, first, 2, 8);
    try std.testing.expectEqualStrings("model-00002-of-00090.gguf", path);

    // The two bytes just outside the digit range, in the same position: ':' is `'9' + 1` and '/'
    // is `'0' - 1`, so an operand shifted either way refuses the name above and accepts one of
    // these. Both are refused, and by the name's own error, not by the shard-count ceiling.
    const after_nine: []const u8 = "model-00001-of-000:0.gguf"; // ':' follows '9'
    const before_zero: []const u8 = "model-00001-of-000/0.gguf"; // '/' precedes '0'
    for ([_][]const u8{ after_nine, before_zero }) |name| {
        try std.testing.expectError(error.InvalidShardName, shard_path(&buffer, name, 2, 8));
    }
}

test "split_count reads the declared shard count and bounds it" {
    // `split_count` is private and takes a plain `*const File`, so a hand-assembled file with one
    // metadata entry is the whole input: no path, no mapping, no file I/O. Each case writes the
    // key as a literal, never as `key_split_count`, so a typo cannot agree with itself on
    // both sides of a fixture.
    const Declared = struct { value: Value, expected: u16 };
    const declared = [_]Declared{
        .{ .value = .{ .uint16 = 1 }, .expected = 1 }, // the lower boundary is *inside* the limit
        .{ .value = .{ .uint16 = 8 }, .expected = 8 }, // shard_count_max, the upper one, inside
    };
    for (declared) |case| {
        var entries = [_]gguf_metadata.Entry{.{ .key = "split.count", .value = case.value }};
        const file: File = .{
            .bytes = &.{},
            .alignment = gguf_file.alignment_default,
            .data_start = 0,
            .entries = &entries,
            .tensors = &.{},
        };
        try std.testing.expectEqual(case.expected, try split_count(&file));
    }

    // A file that declares no count at all is an unsplit model.
    try std.testing.expectEqual(@as(u16, 1), try split_count(&empty_file));

    // Zero is refused as itself, not returned: a model of no shards cannot be opened. The `9`
    // reaches the ceiling instead, one past the 8 that fits, so that ceiling is pinned against
    // `shard_count_max` and not against one less than it. Every other tag is refused before its
    // number is read: a count decoded wider than `u16` is never truncated to one, and a
    // non-integer never becomes one. Each carries a value that would be legal had the tag been
    // right, so only the tag guard can refuse it.
    const Refusal = struct { value: Value, expected: OpenError };
    const refusals = [_]Refusal{
        .{ .value = .{ .uint16 = 0 }, .expected = error.InvalidSplitCount },
        .{ .value = .{ .uint16 = 9 }, .expected = error.TooManyShards },
        .{ .value = .{ .uint32 = 2 }, .expected = error.InvalidSplitCount },
        .{ .value = .{ .uint8 = 2 }, .expected = error.InvalidSplitCount },
        .{ .value = .{ .string = "2" }, .expected = error.InvalidSplitCount },
    };
    for (refusals) |case| {
        var entries = [_]gguf_metadata.Entry{.{ .key = "split.count", .value = case.value }};
        const file: File = .{
            .bytes = &.{},
            .alignment = gguf_file.alignment_default,
            .data_start = 0,
            .entries = &entries,
            .tensors = &.{},
        };
        try std.testing.expectError(case.expected, split_count(&file));
    }
}

test "find_tensor finds a tensor in each of two shards and its data is that shard's bytes" {
    // The 32 is the widest padding the alignment can need between the infos and the data.
    var first_buffer: [first_infos_bytes + 32 + first_data_bytes]u8 = @splat(0xa5); // 725 bytes
    var second_buffer: [second_infos_bytes + 32 + second_data_bytes]u8 = @splat(0xa5); // 346
    var first_data: [first_data_bytes]u8 = undefined;
    var second_data: [second_data_bytes]u8 = undefined;
    write_data(&first_data, 1);
    write_data(&second_data, 200); // a different pattern from the first shard's

    const first_bytes: []const u8 = try build_first_shard(&first_buffer, &first_data);
    const second_bytes: []const u8 = try build_second_shard(&second_buffer, &second_data);
    var first_file: File = try gguf_file.parse(std.testing.allocator, first_bytes);
    defer gguf_file.deinit(&first_file, std.testing.allocator);
    var second_file: File = try gguf_file.parse(std.testing.allocator, second_bytes);
    defer gguf_file.deinit(&second_file, std.testing.allocator);

    // The fixture's shape, counted from the 207 and 184 byte map rather than from `parse`: the
    // data sections start at 224 and 192.
    try std.testing.expectEqual(@as(u64, 224), first_file.data_start);
    try std.testing.expectEqual(@as(u64, 192), second_file.data_start);

    var files: ModelFiles = .{};
    files.files[0] = first_file;
    files.files[1] = second_file;
    files.shard_count = 2;

    const Case = struct { name: []const u8, data: []const u8 };
    const cases = [_]Case{
        .{ .name = weight_name, .data = first_data[first_weight_offset..first_bias_offset] },
        .{ .name = bias_name, .data = first_data[first_bias_offset..first_bias_end] },
        .{ .name = embd_name, .data = second_data[0..embd_bytes] },
    };
    for (cases) |case| {
        const found: Tensor = find_tensor(&files, case.name) orelse
            return error.TestUnexpectedResult; // this model holds this tensor
        try std.testing.expectEqualStrings(case.name, found.info.name);
        try std.testing.expectEqual(@as(u64, case.data.len), @as(u64, found.data.len));
        // Byte for byte what the builder wrote there: a `data` slice taken from the wrong offset,
        // or the wrong shard, or one byte short at either end fails here.
        try std.testing.expectEqualSlices(u8, case.data, found.data);
    }

    // Where the answer points, not just what it holds: the embedding lives in the *second* file's
    // buffer at that file's own data start, so the first buffer is not silently used for it.
    const embd: Tensor = find_tensor(&files, embd_name) orelse
        return error.TestUnexpectedResult; // shard 2 holds this name, shard 1 does not
    try std.testing.expectEqual(@as(u64, 0), embd.info.offset); // its offset within its own shard
    try std.testing.expectEqual(@intFromPtr(second_bytes.ptr) + 192, @intFromPtr(embd.data.ptr));
    const weight: Tensor = find_tensor(&files, weight_name) orelse
        return error.TestUnexpectedResult; // and this one is in shard 1 alone
    try std.testing.expectEqual(@as(u64, 0), weight.info.offset); // ditto, in the first shard
    try std.testing.expectEqual(@intFromPtr(first_bytes.ptr) + 224, @intFromPtr(weight.data.ptr));
}

test "find_tensor takes the earlier shard when two shards hold the same name" {
    var first_buffer: [first_infos_bytes + 32 + first_data_bytes]u8 = @splat(0xa5);
    var second_buffer: [second_infos_bytes + 32 + second_data_bytes]u8 = @splat(0xa5);
    var first_data: [first_data_bytes]u8 = undefined;
    var second_data: [second_data_bytes]u8 = undefined;
    write_data(&first_data, 1);
    write_data(&second_data, 200);
    const first_bytes: []const u8 = try build_first_shard(&first_buffer, &first_data);
    const second_bytes: []const u8 = try build_second_shard(&second_buffer, &second_data);
    var first_file: File = try gguf_file.parse(std.testing.allocator, first_bytes);
    defer gguf_file.deinit(&first_file, std.testing.allocator);
    var second_file: File = try gguf_file.parse(std.testing.allocator, second_bytes);
    defer gguf_file.deinit(&second_file, std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 224), first_file.data_start); // the fixture, again
    try std.testing.expectEqual(@as(u64, 192), second_file.data_start); // from the other residue

    // "shared.weight" is in both shards, at different offsets and sizes, so which copy comes back
    // says which shard was searched first.
    var forward: ModelFiles = .{};
    forward.files[0] = first_file;
    forward.files[1] = second_file;
    forward.shard_count = 2;
    const from_first: Tensor = find_tensor(&forward, shared_name) orelse
        return error.TestUnexpectedResult; // both shards hold this name
    try std.testing.expectEqual(first_shared_offset, from_first.info.offset); // 384, shard 1's
    try std.testing.expectEqual(@as(u64, first_shared_bytes), @as(u64, from_first.data.len));
    try std.testing.expectEqualSlices(u8, first_data[first_shared_offset..], from_first.data);

    // The reversed array has to give the *other* copy: an implementation that scanned the shards
    // backwards reaches the first assertion above too, and fails only here.
    var backward: ModelFiles = .{};
    backward.files[0] = second_file;
    backward.files[1] = first_file;
    backward.shard_count = 2;
    const from_second: Tensor = find_tensor(&backward, shared_name) orelse
        return error.TestUnexpectedResult; // and this name is in both, in this order too
    try std.testing.expectEqual(second_shared_offset, from_second.info.offset); // 96, shard 2's
    try std.testing.expectEqual(@as(u64, second_shared_bytes), @as(u64, from_second.data.len));
    try std.testing.expectEqualSlices(u8, second_data[second_shared_offset..], from_second.data);
}

test "find_tensor returns null for a name no shard holds" {
    var first_buffer: [first_infos_bytes + 32 + first_data_bytes]u8 = @splat(0xa5);
    var second_buffer: [second_infos_bytes + 32 + second_data_bytes]u8 = @splat(0xa5);
    var first_data: [first_data_bytes]u8 = undefined;
    var second_data: [second_data_bytes]u8 = undefined;
    write_data(&first_data, 1);
    write_data(&second_data, 200);
    const first_bytes: []const u8 = try build_first_shard(&first_buffer, &first_data);
    const second_bytes: []const u8 = try build_second_shard(&second_buffer, &second_data);
    var first_file: File = try gguf_file.parse(std.testing.allocator, first_bytes);
    defer gguf_file.deinit(&first_file, std.testing.allocator);
    var second_file: File = try gguf_file.parse(std.testing.allocator, second_bytes);
    defer gguf_file.deinit(&second_file, std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 224), first_file.data_start); // the fixture parses whole
    try std.testing.expectEqual(@as(u64, 192), second_file.data_start);

    var files: ModelFiles = .{};
    files.files[0] = first_file;
    files.files[1] = second_file;
    files.shard_count = 2;

    // Near misses against names this two-shard model does hold: one extra byte, one missing byte,
    // the wrong case, and a key from a shard's metadata rather than a tensor name.
    for ([_][]const u8{
        "",
        "blk",
        "blk.weightx",
        "blk.bia",
        "BLK.WEIGHT", // wrong case
        "per_layer_token_embd.weight.", // one byte past a real name
        "shared.weigh", // a prefix of a name in **both** shards
        "general.architecture", // an entry key, not a tensor name
    }) |name| {
        try std.testing.expectEqual(null, find_tensor(&files, name));
    }

    // The empty model: no shard registered, so the names the fixture holds everywhere are absent,
    // and the search over the slots runs zero times.
    var empty: ModelFiles = .{};
    try std.testing.expectEqual(@as(u16, 0), empty.shard_count); // zero slots, not the default 8
    try std.testing.expectEqual(null, find_tensor(&empty, weight_name)); // held by a real shard
    try std.testing.expectEqual(null, find_tensor(&empty, "")); // and the empty name, as always

    // One shard only: the second shard's parsed file sits in the next slot but is **not**
    // registered, so a
    // search that ran past `shard_count` into the fixed array's other slots would find this name
    // here and fail. The registered shard's own tensor still comes back with all 68 of its bytes.
    var only: ModelFiles = .{};
    only.files[0] = first_file;
    only.files[1] = second_file; // a real shard in an unregistered slot, never searched
    only.shard_count = 1; // shard 2 is not part of this model
    try std.testing.expectEqual(null, find_tensor(&only, embd_name)); // in the unregistered slot
    const bias: Tensor = find_tensor(&only, bias_name) orelse
        return error.TestUnexpectedResult; // shard 1 does hold this one
    const written: []const u8 = first_data[first_bias_offset..first_bias_end]; // the 68 bytes
    try std.testing.expectEqualSlices(u8, written, bias.data);
    try std.testing.expectEqual(@as(u64, bias_bytes), @as(u64, bias.data.len));
}

// The three shards of a model that **declares** its shard count, written into a real directory by
// the tests below: the same tensors as the fixtures above and one metadata entry more, the
// `split.count` that tells `open` how many siblings to look for. Units: bytes.
const split_entry_bytes: u64 = 8 + 11 + 4 + 2; // "split.count" = 3: prefix, key, type id, u16
const split_first_infos_bytes: u64 = 24 + entry_bytes + split_entry_bytes + weight_info_bytes;
const split_second_infos_bytes: u64 = 24 + entry_bytes + embd_info_bytes; // 24+48+67 = 139
const split_third_infos_bytes: u64 = 24 + entry_bytes + bias_info_bytes; // 24+48+40 = 112
const split_first_data_bytes: u64 = weight_bytes; // 288: "blk.weight" alone
const split_second_data_bytes: u64 = embd_bytes; // 72: the embedding alone
const split_third_data_bytes: u64 = bias_bytes; // 68: the bias, held by no other shard
// The first two data sections start at 160, the nearest multiple of the default 32-byte alignment
// past each file's own infos: 147 and 139 bytes of header, entries and infos, 13 and 21 bytes of
// padding. The third shard's infos are 112 bytes, so its own section starts at 128, after 16
// bytes of padding: the three files differ only in how much padding they carry.
const split_data_start_bytes: u64 = 160;
const split_third_data_start_bytes: u64 = 128; // the nearest 32-byte boundary past 112

const first_shard_name: []const u8 = "model-00001-of-00003.gguf"; // the name `open` is given
const second_shard_name: []const u8 = "model-00002-of-00003.gguf"; // the one `shard_path` derives
const third_shard_name: []const u8 = "model-00003-of-00003.gguf"; // and the one after that

comptime {
    // The entry's four parts, counted: a GGUF string key is 8 length bytes plus its bytes, then a
    // 4-byte type id, then the value's own width.
    assert(split_entry_bytes == 25);
    assert(split_first_infos_bytes == 147); // the first two residues put their data at 160 ...
    assert(split_second_infos_bytes == 139);
    assert(split_third_infos_bytes == 112); // ... and the third's residue puts its data at 128
    assert(split_first_infos_bytes % 32 == 19); // ... 13 bytes of padding after the first ...
    assert(split_second_infos_bytes % 32 == 11); // ... 21 after the second ...
    assert(split_third_infos_bytes % 32 == 16); // ... and 16 after the third
    assert(split_data_start_bytes % 32 == 0); // a multiple of the default alignment ...
    assert(split_data_start_bytes - split_first_infos_bytes < 32); // ... and the nearest one
    assert(split_data_start_bytes - split_second_infos_bytes < 32); // for the second file too
    assert(split_third_data_start_bytes - split_third_infos_bytes == 16); // and for the third
    assert(split_third_data_bytes < split_third_data_start_bytes); // its tensor fits its file
}

/// Test helper: the first shard of a split model: two metadata entries (the architecture and
/// `split.count`, which declares `shards` shards) and one tensor info, then `data`. The declared
/// count is what makes `open` go looking for the sibling files.
fn build_split_first(buffer: []u8, data: []const u8, shards: u16) gguf_builder.Error![]const u8 {
    assert(@as(u64, data.len) == split_first_data_bytes); // Precondition: this shard's data.
    assert(shards >= 1); // Paired: `split_count` refuses a model of no shards.
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 2);
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_int("split.count", u16, shards);
    try builder.add_tensor(weight_name, &weight_dims, .q4_k, first_weight_offset);
    assert(builder.position == split_first_infos_bytes); // Paired: the byte map counted above.
    return builder.finish(gguf_file.alignment_default, data);
}

/// Test helper: the second shard of the same model: one entry, one tensor info, then `data`. Its
/// tensor is in no other shard, so finding it says this shard was really opened.
fn build_split_second(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
    assert(@as(u64, data.len) == split_second_data_bytes); // Precondition: this shard's data.
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 1);
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_tensor(embd_name, &embd_dims, .iq4_nl, 0);
    assert(builder.position == split_second_infos_bytes); // Paired: the byte map counted above.
    return builder.finish(gguf_file.alignment_default, data);
}

/// Test helper: the third shard of the same model: one entry, one tensor info, then `data`. Its
/// tensor is in no other shard, so reading it back says this shard was opened too, which is what
/// the second iteration of `open`'s sibling loop does.
fn build_split_third(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
    assert(@as(u64, data.len) == split_third_data_bytes); // Precondition: this shard's data.
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 1);
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_tensor(bias_name, &bias_dims, .q8_0, 0);
    assert(builder.position == split_third_infos_bytes); // Paired: the byte map counted above.
    return builder.finish(gguf_file.alignment_default, data);
}

test "open maps a three-shard model, and each tensor's bytes come from its own shard" {
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{}); // a real directory, as `open` needs
    defer tmp.cleanup();

    var first_buffer: [split_first_infos_bytes + 32 + split_first_data_bytes]u8 = @splat(0xa5);
    var second_buffer: [split_second_infos_bytes + 32 + split_second_data_bytes]u8 = @splat(0xa5);
    var third_buffer: [split_third_infos_bytes + 32 + split_third_data_bytes]u8 = @splat(0xa5);
    var first_data: [split_first_data_bytes]u8 = undefined;
    var second_data: [split_second_data_bytes]u8 = undefined;
    var third_data: [split_third_data_bytes]u8 = undefined;
    write_data(&first_data, 1);
    write_data(&second_data, 200); // a different pattern from the first shard's bytes
    write_data(&third_data, 400); // and different again from the second shard's
    const first_bytes: []const u8 = try build_split_first(&first_buffer, &first_data, 3);
    const second_bytes: []const u8 = try build_split_second(&second_buffer, &second_data);
    const third_bytes: []const u8 = try build_split_third(&third_buffer, &third_data);
    // Each fixture's size, pinned on the bytes the writer built: the data start named above plus
    // that shard's own tensor bytes.
    try std.testing.expectEqual(@as(u64, 448), @as(u64, first_bytes.len));
    try std.testing.expectEqual(@as(u64, 232), @as(u64, second_bytes.len));
    try std.testing.expectEqual(@as(u64, 196), @as(u64, third_bytes.len));

    // The three names a three-shard model carries: `open` is given the first and derives the
    // other two, one per iteration of its sibling loop.
    try tmp.dir.writeFile(io, .{ .sub_path = first_shard_name, .data = first_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = second_shard_name, .data = second_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = third_shard_name, .data = third_bytes });

    var path_buffer: [path_bytes_max]u8 = undefined;
    const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp, first_shard_name);
    var model: ModelFiles = try open(io, std.testing.allocator, path);
    defer close(&model, io); // whatever the assertions below do, the shards get unmapped

    // Three shards registered means the sibling loop ran twice. Handing `shard_path` the count
    // where it expects the shard number asks for shard 3 of a count of 2 and never reaches this
    // line, and an implementation that opened only one sibling leaves `maps[2]` empty.
    try std.testing.expectEqual(@as(u16, 3), model.shard_count); // the declared count, opened
    // Every registered shard owns a mapping, and its `bytes` are that whole mapping: not a copy,
    // and not another shard's. The three lengths are the three file sizes above.
    const first_map: MemoryMap = model.maps[0].?;
    const second_map: MemoryMap = model.maps[1].?;
    const third_map: MemoryMap = model.maps[2].?; // unwraps: a third map has to exist
    try std.testing.expectEqual(@as(u64, 448), @as(u64, first_map.memory.len));
    try std.testing.expectEqual(@as(u64, 232), @as(u64, second_map.memory.len));
    try std.testing.expectEqual(@as(u64, 196), @as(u64, third_map.memory.len));
    try std.testing.expectEqual(
        @intFromPtr(first_map.memory.ptr),
        @intFromPtr(model.files[0].bytes.ptr),
    );
    try std.testing.expectEqual(
        @intFromPtr(second_map.memory.ptr),
        @intFromPtr(model.files[1].bytes.ptr),
    );
    try std.testing.expectEqual(
        @intFromPtr(third_map.memory.ptr),
        @intFromPtr(model.files[2].bytes.ptr),
    );
    // Each file's data section starts where *its own* infos end, padded out to the default
    // alignment, and each tensor's bytes sit at that start of the mapping of its own file.
    try std.testing.expectEqual(split_data_start_bytes, model.files[0].data_start);
    try std.testing.expectEqual(split_data_start_bytes, model.files[1].data_start);
    try std.testing.expectEqual(split_third_data_start_bytes, model.files[2].data_start);

    const weight: Tensor = find_tensor(&model, weight_name) orelse
        return error.TestUnexpectedResult; // the first shard holds this one
    try std.testing.expectEqualSlices(u8, &first_data, weight.data); // all 288 bytes
    try std.testing.expectEqual(
        @intFromPtr(first_map.memory.ptr) + split_data_start_bytes,
        @intFromPtr(weight.data.ptr),
    );

    const embd: Tensor = find_tensor(&model, embd_name) orelse
        return error.TestUnexpectedResult; // and only the second shard holds this one
    try std.testing.expectEqualSlices(u8, &second_data, embd.data); // all 72 bytes, likewise
    try std.testing.expectEqual(
        @intFromPtr(second_map.memory.ptr) + split_data_start_bytes,
        @intFromPtr(embd.data.ptr),
    );

    const bias: Tensor = find_tensor(&model, bias_name) orelse
        return error.TestUnexpectedResult; // and only the third shard holds this one
    try std.testing.expectEqualSlices(u8, &third_data, bias.data); // all 68 bytes, likewise
    try std.testing.expectEqual(
        @intFromPtr(third_map.memory.ptr) + split_third_data_start_bytes,
        @intFromPtr(bias.data.ptr),
    );
}

test "close unmaps every shard, and a second close unmaps nothing" {
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var first_buffer: [split_first_infos_bytes + 32 + split_first_data_bytes]u8 = @splat(0xa5);
    var second_buffer: [split_second_infos_bytes + 32 + split_second_data_bytes]u8 = @splat(0xa5);
    var third_buffer: [split_third_infos_bytes + 32 + split_third_data_bytes]u8 = @splat(0xa5);
    var first_data: [split_first_data_bytes]u8 = undefined;
    var second_data: [split_second_data_bytes]u8 = undefined;
    var third_data: [split_third_data_bytes]u8 = undefined;
    write_data(&first_data, 1);
    write_data(&second_data, 200);
    write_data(&third_data, 400);
    const first_bytes: []const u8 = try build_split_first(&first_buffer, &first_data, 3);
    const second_bytes: []const u8 = try build_split_second(&second_buffer, &second_data);
    const third_bytes: []const u8 = try build_split_third(&third_buffer, &third_data);
    try tmp.dir.writeFile(io, .{ .sub_path = first_shard_name, .data = first_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = second_shard_name, .data = second_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = third_shard_name, .data = third_bytes });
    var path_buffer: [path_bytes_max]u8 = undefined;
    const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp, first_shard_name);

    var model: ModelFiles = try open(io, std.testing.allocator, path);
    defer close(&model, io); // the third close, on the way out of the test
    close(&model, io);

    // Nothing is registered and no map is left: `close` zeroes the count last, so the loops above
    // ran over all three shards, and the slots they cleared are the ones the assertions read.
    try std.testing.expectEqual(@as(u16, 0), model.shard_count);
    try std.testing.expectEqual(null, model.maps[0]);
    try std.testing.expectEqual(null, model.maps[1]);
    try std.testing.expectEqual(null, model.maps[2]);
    // A lookup after `close` walks the zero registered slots, so it answers null rather than
    // reading pages that are gone or arrays that were freed.
    try std.testing.expectEqual(null, find_tensor(&model, weight_name));
    try std.testing.expectEqual(null, find_tensor(&model, embd_name));
    try std.testing.expectEqual(null, find_tensor(&model, bias_name));

    close(&model, io); // the second close: no slot holds a map, so nothing is released twice
    try std.testing.expectEqual(@as(u16, 0), model.shard_count);
    try std.testing.expectEqual(null, model.maps[0]);
    try std.testing.expectEqual(null, model.maps[1]);
    try std.testing.expectEqual(null, model.maps[2]);
}

test "a declared second shard that is not there is refused, and the first is released" {
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var first_buffer: [split_first_infos_bytes + 32 + split_first_data_bytes]u8 = @splat(0xa5);
    var second_buffer: [split_second_infos_bytes + 32 + split_second_data_bytes]u8 = @splat(0xa5);
    var first_data: [split_first_data_bytes]u8 = undefined;
    var second_data: [split_second_data_bytes]u8 = undefined;
    write_data(&first_data, 1);
    write_data(&second_data, 200);
    const first_bytes: []const u8 = try build_split_first(&first_buffer, &first_data, 3);
    const second_bytes: []const u8 = try build_split_second(&second_buffer, &second_data);
    // Only the first shard is on disk, and it declares three. `std.testing.allocator` fails this
    // test if an allocation is still live when it ends, which is what pins the release of the
    // first shard's two parsed arrays on the error path.
    try tmp.dir.writeFile(io, .{ .sub_path = first_shard_name, .data = first_bytes });
    var path_buffer: [path_bytes_max]u8 = undefined;
    const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp, first_shard_name);
    try std.testing.expectError(error.FileNotFound, open(io, std.testing.allocator, path));

    // The same path again, now that the second shard exists but stops 32 bytes short of the data
    // its info prices: a different error, from a different shard. It is the *sibling's* name that
    // was missing above, and `open` got far enough to map and parse that sibling here.
    try tmp.dir.writeFile(io, .{
        .sub_path = second_shard_name,
        .data = second_bytes[0 .. second_bytes.len - 32],
    });
    try std.testing.expectError(
        error.TensorOutOfBounds,
        open(io, std.testing.allocator, path),
    );
}

test "open on a directory is refused before anything is mapped" {
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // `tmpDir` made this directory, and nothing was written into it. Its own path needs no join:
    // `gguf_testing.tmp_subdirectory` names it relative to this process's working directory.
    try std.testing.expectError(
        error.IsDir,
        open(io, std.testing.allocator, gguf_testing.tmp_subdirectory),
    );
}

test "the shared fixture shard is opened as the one-shard F32 model it is" {
    // The shared fixture of `src/gguf/testing.zig`, opened instead of refused: every other test
    // that builds it asks `open` or a caller of it for an error (`MissingKey`, `FileNotFound`,
    // `TensorOutOfBounds`), so nothing pinned what the shard itself holds. The type id and the
    // byte count are literals here, not `build_shard`'s `.f32` nor `fixture_row_elements * 4`:
    // rewrite that element type as `.f16` and the id below reads 1 while the same 12 elements come
    // back as 24 bytes.
    var data: [gguf_testing.fixture_row_elements * 4]u8 = undefined;
    write_data(&data, 40); // a pattern, so the byte comparison below is not an empty match
    var shard_buffer: [1024]u8 = undefined;
    const shard_bytes: []const u8 = try gguf_testing.build_shard(&shard_buffer, &data);
    // The fixture's own size, pinned on the bytes the writer built: 24 of header plus one info
    // of four dimensions (8 + 1 + 4 + 4 * 8 + 4 + 8 = 57), padded out to the 96th byte for the
    // default 32-byte alignment, then the tensor's 48 bytes. `src/cli/inspect.zig:245` reads the
    // same 144 from the other side of the fixture; the two cannot drift apart unnoticed.
    try std.testing.expectEqual(@as(u64, 144), @as(u64, shard_bytes.len));

    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{}); // a real directory, as `open` needs
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = gguf_testing.fixture_shard_name,
        .data = shard_bytes,
    });
    var path_buffer: [path_bytes_max]u8 = undefined;
    const path: []const u8 = gguf_testing.tmp_path(
        &path_buffer,
        &tmp,
        gguf_testing.fixture_shard_name,
    );

    var model: ModelFiles = try open(io, std.testing.allocator, path);
    defer close(&model, io); // the two arrays `parse` allocated inside it
    const tensor: Tensor = find_tensor(&model, gguf_testing.fixture_tensor_name) orelse
        return error.TestUnexpectedResult; // this shard holds exactly this one tensor
    // The type id 0 is F32 in the table of `docs/GGUF.md:62`, and F16 is id 1 at :63. The length
    // is what that id prices the fixture's 12 elements at, so the two lines together pin the
    // element type, which is the constant `src/gguf/testing.zig:34` chooses for every test.
    try std.testing.expectEqual(@as(u32, 0), @backingInt(tensor.info.tensor_type));
    try std.testing.expectEqual(@as(u64, 48), @as(u64, tensor.data.len));
    // The 48 bytes written and the view `find_tensor` hands back, equal byte for byte: the view
    // starts at the padded data start, so a 48-byte view taken from the front of the file (the
    // header's own bytes) fails on this line while the length line above still passes.
    try std.testing.expectEqualSlices(u8, &data, tensor.data);
}
