//! The forward pass `fitness/holistic/m3/README.md` describes, read back out of the directory
//! `capture.sh` wrote: one raw little-endian file per tensor of that graph, and the `SHA256SUMS`
//! list that records what each file's bytes must hash to. A file is read whole, sized against what
//! the caller expects, and hashed against its row of that list before a single value is decoded, so
//! a truncated or edited capture refuses rather than being compared against the wrong numbers. A
//! refusal names the file it stopped at: an error tag carries no payload, and a report that says
//! only `ChecksumMismatch` says nothing about which file of the directory to recapture.

const std = @import("std");
const assert = std.debug.assert;

const Sha256 = std.crypto.hash.sha2.Sha256;

/// The list every file's expected digest is read from, spelled as `capture.sh` writes it.
pub const checksum_list_name: []const u8 = "SHA256SUMS";

/// The one-token-per-line list the captured pass was run on.
pub const token_list_name: []const u8 = "tokens.txt";

/// The wide residual before block 0: `hc` copies of the first token's embedding row.
pub const residual_first_name: []const u8 = "hc_init.bin";

/// The logits of the token the captured pass ended on: `result_output.bin`, 248320 f32 values in
/// 993280 bytes, one per vocabulary row. The list that records that name is the capture's top-level
/// `SHA256SUMS`, the one `row_of` reads; `nodes/index.tsv` holds no row for this file.
pub const logits_name: []const u8 = "result_output.bin";

/// Bytes of the longest residual name this reader builds: `l_last-`, the block number, `.bin`.
/// The reference holds 48 blocks, so two digits is all the number ever is. Units: bytes.
pub const residual_name_bytes_max: u64 = 16;

/// The largest block number a residual name can carry: `l_last-<digits>.bin` inside
/// `residual_name_bytes_max`, which leaves five of them. Units: blocks.
pub const block_number_max: u64 = 99_999;

/// Bytes of the longest routing name this reader builds: `ffn_moe_topk-`, the block number,
/// `.bin`. Units: bytes.
pub const routing_name_bytes_max: u64 = 24;

/// Every PLE stage file the capture holds for a block that injects, in the order the graph computes
/// them. `ple_embd` is gathered once for the model, so it carries no block number.
pub const ple_stage_names = [_][]const u8{
    "ple_embd",
    "ple_key",
    "ple_value",
    "ple_key_normed",
    "ple_query_normed",
    "ple_gate",
    "ple_gated_value",
    "ple_conv_in",
    "ple_conv_out",
    "ple_out",
};

/// Units: files, one per PLE stage of one block.
pub const ple_stage_count: u64 = ple_stage_names.len;

/// Exact width of `ple_stage_name`'s buffer: `ple_query_normed`, the longest stage name at 16
/// bytes, the `-`, a block number of two digits, and `.bin`. Units: bytes.
pub const ple_stage_name_bytes_max: u64 = 23;

/// Bytes of the longest name kept in a `Trace`. The same width `model/weights.zig`'s trace holds.
/// Units: bytes.
const name_bytes_max: u64 = 64;

/// Bytes the digest list is read up to. The real capture's list is 302 rows, 27 754 bytes, its
/// longest row 102 characters. Units: bytes.
pub const checksum_list_bytes_max: u64 = 32_768;

/// The directory the capture's named nodes live in.
pub const node_dir_name: []const u8 = "nodes";

/// The list of `nodes/`'s files, in the order the graph computed them.
pub const node_index_name: []const u8 = "nodes/index.tsv";

/// The digest list of the `nodes/` directory itself, flat inside it like the top level's.
pub const node_checksum_list_name: []const u8 = "nodes/SHA256SUMS";

/// Bytes the node index is read up to. The real capture's index holds 106 rows of at most 50
/// characters, 4 028 bytes. Units: bytes.
pub const node_index_bytes_max: u64 = 8_192;

/// The type of node file this reader decodes: every file of `nodes/` the graph wrote is f32.
pub const node_type_f32: []const u8 = "f32";

/// Bytes of the longest path this reader builds inside `nodes/`: `nodes/` and one name of the
/// index. The widest name of the real capture's index is 38 characters, and its path 44 bytes.
/// Units: bytes.
pub const node_path_bytes_max: u64 = 64;

/// Bytes of the longest name `nodes/index.tsv` may hold: `node_values` builds `nodes/<name>`, and
/// that path has to fit `node_path_bytes_max`. Units: bytes.
const node_name_bytes_max: u64 = node_path_bytes_max - (node_dir_name.len + 1);

/// Bytes the token list is read up to. Position 0 reads the first line, so a list longer than this
/// is refused rather than searched. Units: bytes.
const token_list_bytes_max: u64 = 64;

/// Hex characters of one sha256 digest, as `sha256sum` writes them. Units: characters.
pub const digest_hex_bytes: u64 = 2 * Sha256.digest_length;

/// Bytes of one f32 of a `.bin` file, little-endian as ggml writes it. Units: bytes.
pub const f32_bytes: u64 = 4;

/// Bytes of one routing id: the `int32_t` of the reference's `ffn_moe_topk` tensor.
/// Units: bytes.
pub const routing_id_bytes: u64 = 4;

/// Two characters between a digest and the name that follows it on a row of the list.
pub const digest_name_separator_bytes: u64 = 2;

/// Why the reader stopped. Every refusal names the file it stopped at, in `Trace`.
pub const Error = error{
    /// The directory holds no file by that name — or the directory itself is not there.
    FileNotFound,
    /// The file's byte count is not exactly the width the caller's array is: a truncated or
    /// extended capture, or one shaped for a different model.
    SizeMismatch,
    /// The file's bytes do not hash to its row of the digest list.
    ChecksumMismatch,
    /// The digest list holds no row for the file.
    MissingChecksum,
    /// A row of the digest list is not `64 lowercase hex digits`, two spaces, and a name.
    BadChecksumList,
    /// A routing id is negative: the `int32_t` the reference writes names no expert.
    BadRoutingId,
    /// The token list is empty, or its first line is not a decimal token id.
    BadTokenList,
    /// The first token of the token list is `maxInt(u64)`, which indexes no embedding row.
    TokenTooLarge,
    /// A row of `nodes/index.tsv` is not `name<TAB>type<TAB>elements`, or names a type this reader
    /// does not decode.
    BadIndexList,
    /// The capture has one of `nodes/index.tsv` and `nodes/SHA256SUMS` and not the other: half a
    /// node list says nothing about the nodes it left out.
    HalfNodeList,
};

/// What reading the directory adds to those reasons: opening a file, reading it, and allocating
/// room for its bytes.
pub const ReadError = Error || std.Io.Dir.ReadFileAllocError;

/// What the last refusal stopped at, filled by `refuse` and read by the caller that reports it.
pub const Trace = struct {
    name: [name_bytes_max]u8 = undefined,
    name_length: u64 = 0,

    /// The refused name, as far as the buffer holds it.
    pub fn name_of(self: *const Trace) []const u8 {
        return self.name[0..self.name_length];
    }
};

/// One row of the digest list: the hex digest, and the file's name with the `./` that
/// `sha256sum` was told to write already taken off.
const Row = struct {
    digest: []const u8,
    name: []const u8,
};

/// One row of `nodes/index.tsv`: the file's name inside `nodes/` and the number of f32 values the
/// file holds. Both borrow the index bytes the `Reference` owns.
pub const Node = struct {
    name: []const u8,
    elements: u64,
};

/// One captured directory, verified file by file. `dir` belongs to the caller and stays open for
/// the run; `sums` is the flat digest list of the top-level files, `node_sums` the list of `nodes/`
/// itself, and `nodes` the rows of `nodes/index.tsv`, in the capture's order. All four are read
/// once by `open`.
pub const Reference = struct {
    dir: std.Io.Dir,
    sums: []u8,
    node_sums: []u8 = "",
    index: []u8 = "",
    nodes: []Node = &.{},
    trace: Trace = .{},

    /// Frees the digest lists, the index and the rows parsed from it. The directory is the caller's
    /// to close. A capture with no `nodes/` directory holds none of the three node fields, and an
    /// empty one was never allocated.
    pub fn deinit(self: *Reference, gpa: std.mem.Allocator) void {
        gpa.free(self.sums);
        free_read(gpa, self.index);
        free_read(gpa, self.node_sums);
        if (self.nodes.len != 0) gpa.free(self.nodes);
    }

    /// The name of the residual after block `block`, into `buffer`, which `residual_name_bytes_max`
    /// bounds. The reference's own names, which `capture.sh` took from the graph's node names.
    pub fn residual_name(buffer: []u8, block: u64) []const u8 {
        assert(@as(u64, buffer.len) == residual_name_bytes_max); // the caller's buffer is the bound
        const name: []const u8 = std.fmt.bufPrint(
            buffer,
            "l_last-{d}.bin",
            .{block},
        ) catch unreachable; // the bound above prices the longest number ever printed here
        assert(name.len <= residual_name_bytes_max); // the name fits the buffer it was built in
        return name;
    }

    /// How many blocks this capture records a residual layer line for: the run of
    /// `l_last-<block>.bin` names its digest list holds, from block 0 up. It stops at the first
    /// block the list does not name, and at `block_number_max`, the highest number a name carries.
    pub fn recorded_blocks(self: *Reference) ReadError!u64 {
        var block: u64 = 0; // units: blocks with a residual line, from the first
        while (block <= block_number_max) : (block += 1) {
            var buffer: [residual_name_bytes_max]u8 = undefined;
            _ = self.row_of(residual_name(&buffer, block)) catch |err| {
                if (err == Error.MissingChecksum) return block; // the list simply stops here
                return err; // a malformed list is a refusal, not a run that ends
            };
        }
        return block; // units: blocks, the whole range a name can number
    }

    /// The name of the routing of block `block`, into `buffer`, which `routing_name_bytes_max`
    /// bounds. The reference's own names, which `capture.sh` took from the graph's node names.
    pub fn routing_name(buffer: []u8, block: u64) []const u8 {
        assert(@as(u64, buffer.len) == routing_name_bytes_max); // the caller's buffer is the bound
        const name: []const u8 = std.fmt.bufPrint(
            buffer,
            "ffn_moe_topk-{d}.bin",
            .{block},
        ) catch unreachable; // the bound above prices the longest number ever printed here
        assert(name.len <= routing_name_bytes_max); // the name fits the buffer it was built in
        return name;
    }

    /// The name of the capture's file for PLE stage `stage` of block `block`, into `buffer`, which
    /// `ple_stage_name_bytes_max` bounds. The names are the ones `capture.sh` took from the graph's
    /// node names; `ple_embd` is the one of them the graph builds once for the whole model.
    pub fn ple_stage_name(buffer: []u8, block: u64, stage: u64) []const u8 {
        assert(@as(u64, buffer.len) == ple_stage_name_bytes_max); // the buffer is the bound
        assert(stage < ple_stage_count); // a stage the capture names, and no other
        const stem: []const u8 = ple_stage_names[stage];
        const name: []const u8 = if (std.mem.eql(u8, stem, "ple_embd"))
            std.fmt.bufPrint(buffer, "{s}.bin", .{stem}) catch unreachable
        else
            std.fmt.bufPrint(buffer, "{s}-{d}.bin", .{ stem, block }) catch unreachable;
        assert(name.len <= ple_stage_name_bytes_max); // the name fits the buffer it was built in
        return name;
    }

    /// The bytes of the node file `node`, verified against `nodes/SHA256SUMS` and decoded into
    /// `out`, which must hold exactly `node.elements` f32 values. A capture with no node list
    /// answers `MissingChecksum`, which is what a caller that asked for a node of a capture that
    /// holds none deserves.
    pub fn node_values(
        self: *Reference,
        io: std.Io,
        gpa: std.mem.Allocator,
        node: *const Node,
        out: []f32,
    ) ReadError!void {
        assert(@as(u64, out.len) == node.elements); // the caller sized its row from the index
        var path: [node_path_bytes_max]u8 = undefined;
        const sub_path: []const u8 = std.fmt.bufPrint(
            &path,
            "{s}/{s}",
            .{ node_dir_name, node.name },
        ) catch unreachable; // the bound below prices the longest name the index holds
        assert(@as(u64, sub_path.len) <= node_path_bytes_max); // the name fit the buffer it built
        const bytes: []u8 = try self.read_bytes_in(
            io,
            gpa,
            self.node_sums,
            sub_path,
            node.name, // the digest list of `nodes/` records the bare name
            node.elements * f32_bytes,
            node.elements * f32_bytes,
        );
        defer gpa.free(bytes);
        var at: u64 = 0; // units: bytes of `bytes` decoded so far
        for (out) |*value| {
            value.* = @bitCast(std.mem.readInt(u32, bytes[at..][0..4], .little));
            at += f32_bytes;
        }
        assert(at == bytes.len); // Postcondition: the decode walked the file to its end
        assert(at % f32_bytes == 0); // Postcondition: it walked whole values, never half one
    }

    /// The `out.len` expert ids the router of block `sub_path` chose, in the router's own order.
    /// The file holds `int32_t` values as ggml writes them; an id that is negative names no expert
    /// and is refused, so no caller has to know what a negative expert index would mean.
    pub fn routing(
        self: *Reference,
        io: std.Io,
        gpa: std.mem.Allocator,
        sub_path: []const u8,
        out: []u32,
    ) ReadError!void {
        const bytes: []u8 = try self.read_bytes(
            io,
            gpa,
            sub_path,
            @as(u64, out.len) * routing_id_bytes, // the limit and the exact size are one number
            @as(u64, out.len) * routing_id_bytes,
        );
        defer gpa.free(bytes); // the decoded ids are copies, so the file's bytes end here
        var at: u64 = 0; // units: bytes of `bytes` decoded so far
        for (out) |*id| {
            const signed: i32 = std.mem.readInt(i32, bytes[at..][0..4], .little);
            if (signed < 0) {
                return self.refuse(sub_path, error.BadRoutingId); // no expert has that id
            }
            id.* = @intCast(signed);
            at += routing_id_bytes;
        }
        assert(at == bytes.len); // Postcondition: the decode walked the file to its end
        assert(at % routing_id_bytes == 0); // Postcondition: it walked whole ids, never half one
    }

    /// The wide residual of `out.len` f32 values, decoded out of `sub_path` into `out`. The file's
    /// byte count is checked before a value is read, and its digest before the file is decoded.
    pub fn residual(
        self: *Reference,
        io: std.Io,
        gpa: std.mem.Allocator,
        sub_path: []const u8,
        out: []f32,
    ) ReadError!void {
        const bytes: []u8 = try self.read_bytes(
            io,
            gpa,
            sub_path,
            @as(u64, out.len) * f32_bytes, // the limit and the exact size are the same number here
            @as(u64, out.len) * f32_bytes,
        );
        defer gpa.free(bytes); // the decoded values are copies, so the file's bytes end here
        var at: u64 = 0; // units: bytes of `bytes` decoded so far
        for (out) |*value| {
            value.* = @bitCast(std.mem.readInt(u32, bytes[at..][0..4], .little));
            at += f32_bytes;
        }
        assert(at == bytes.len); // Postcondition: the decode walked the file to its end
        assert(at % f32_bytes == 0); // Postcondition: it walked whole values, never half one
    }

    /// The first token of `token_list_name`, the id the captured pass ran on. Its digest is checked
    /// like any other file's, so a token list edited after the capture is caught here too.
    pub fn first_token(self: *Reference, io: std.Io, gpa: std.mem.Allocator) ReadError!u64 {
        const bytes: []u8 = try self.read_bytes(
            io,
            gpa,
            token_list_name,
            token_list_bytes_max,
            null,
        );
        defer gpa.free(bytes);
        assert(@as(u64, bytes.len) <= token_list_bytes_max); // kept to the limit the read was given
        const line_end = std.mem.indexOfScalar(u8, bytes, '\n') orelse bytes.len;
        const line: []const u8 = bytes[0..line_end];
        assert(line.len == bytes.len or bytes[line.len] == '\n'); // the line ends at a newline
        const token: u64 = std.fmt.parseInt(u64, line, 10) catch {
            return self.refuse(token_list_name, error.BadTokenList); // the line is no decimal id
        };
        if (token == std.math.maxInt(u64)) {
            // no embedding row of any model is indexed by the maximum
            return self.refuse(token_list_name, error.TokenTooLarge);
        }
        return token;
    }

    /// Records the refused `name`, then answers `reason`. The name is the whole report: an error
    /// tag says which check failed and this says which file it failed on.
    fn refuse(self: *Reference, name: []const u8, reason: ReadError) ReadError {
        assert(@as(u64, name.len) <= name_bytes_max); // the trace holds the whole name
        self.trace.name_length = @intCast(name.len);
        @memcpy(self.trace.name[0..name.len], name);
        assert(std.mem.eql(u8, self.trace.name_of(), name)); // the refused name reached the trace
        return reason;
    }

    /// The row of the top-level list for `name`.
    fn row_of(self: *Reference, name: []const u8) ReadError!Row {
        return self.row_in(self.sums, name);
    }

    /// The list's row for `name`. Every row walked is checked as it is walked, so a malformed list
    /// is refused even when the row asked for would have been usable, and a list that simply does
    /// not mention the file answers `MissingChecksum`. A name with a `/` in it is refused: each of
    /// the capture's two lists is flat within its own directory.
    fn row_in(self: *Reference, sums: []const u8, name: []const u8) ReadError!Row {
        var rest: []const u8 = sums;
        while (rest.len > 0) {
            const cut: u64 = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
            const line: []const u8 = rest[0..cut];
            rest = if (cut == rest.len) "" else rest[cut + 1 ..];
            if (line.len == 0) continue; // the closing newline `sha256sum` writes
            if (line.len <= digest_hex_bytes + digest_name_separator_bytes) {
                return self.refuse(name, error.BadChecksumList); // no room for digest and name
            }
            if (!is_digest_hex(line[0..digest_hex_bytes])) {
                return self.refuse(name, error.BadChecksumList); // a digest is lowercase hex
            }
            if (!std.mem.eql(u8, line[digest_hex_bytes..][0..digest_name_separator_bytes], "  ")) {
                return self.refuse(name, error.BadChecksumList); // two spaces, no other bytes
            }
            const recorded: []const u8 = line[digest_hex_bytes + digest_name_separator_bytes ..];
            var stripped: []const u8 = recorded; // `sha256sum` was told to write `./name`
            if (std.mem.startsWith(u8, stripped, "./")) stripped = stripped[2..];
            if (stripped.len == 0 or std.mem.indexOfScalar(u8, stripped, '/') != null) {
                return self.refuse(name, error.BadChecksumList); // the list is flat: no path
            }
            // Postcondition: the row is the digest, the separator and the recorded name, and the
            // name looked up is that name with at most the `./` prefix removed.
            assert(line.len == digest_hex_bytes + digest_name_separator_bytes + recorded.len);
            assert(stripped.len == recorded.len or stripped.len + 2 == recorded.len);
            if (std.mem.eql(u8, stripped, name)) {
                return .{ .digest = line[0..digest_hex_bytes], .name = stripped };
            }
        }
        return self.refuse(name, error.MissingChecksum);
    }

    /// The bytes of `sub_path`, verified against the top-level digest list: read whole, sized to
    /// the caller's limit, hashed against its row. The caller owns the returned slice.
    fn read_bytes(
        self: *Reference,
        io: std.Io,
        gpa: std.mem.Allocator,
        sub_path: []const u8,
        limit_bytes: u64,
        exact_bytes: ?u64,
    ) ReadError![]u8 {
        return self.read_bytes_in(
            io,
            gpa,
            self.sums,
            sub_path,
            sub_path, // a flat list records the file by the path it is opened by
            limit_bytes,
            exact_bytes,
        );
    }

    /// The bytes of `sub_path`, verified against the digest list `sums`, whose row for the file is
    /// recorded under `list_name`. The node read separates the two: the file
    /// `nodes/0000-hc_norm-0.bin` is opened by its path and recorded by its bare name.
    fn read_bytes_in(
        self: *Reference,
        io: std.Io,
        gpa: std.mem.Allocator,
        sums: []const u8,
        sub_path: []const u8,
        list_name: []const u8,
        limit_bytes: u64,
        exact_bytes: ?u64,
    ) ReadError![]u8 {
        const row: Row = try self.row_in(sums, list_name); // the list is read before the file
        // One byte more than the caller's array prices: `readFileAlloc` reports a stream longer
        // than its limit rather than filling it, so a file of exactly `limit_bytes + 1` bytes is
        // read here and refused by the length check below.
        const room: u64 = limit_bytes + 1;
        const read: ReadError![]u8 = self.dir.readFileAlloc(io, sub_path, gpa, .limited(room));
        const bytes: []u8 = read catch |err| switch (err) {
            error.FileNotFound => return self.refuse(sub_path, error.FileNotFound),
            // longer than the limit the caller's array prices
            error.StreamTooLong => return self.refuse(sub_path, error.SizeMismatch),
            else => |other| return other,
        };
        errdefer gpa.free(bytes);
        // A residual is the size its shape says; a text file is anything up to its limit. Both are
        // refused by name before the digest is spent on them: a truncated capture is the failure a
        // reference directory actually suffers.
        if (@as(u64, bytes.len) > limit_bytes) return self.refuse(sub_path, error.SizeMismatch);
        if (exact_bytes) |want| {
            // The `errdefer` above frees what the read allocated before the refusal leaves.
            if (@as(u64, bytes.len) != want) return self.refuse(sub_path, error.SizeMismatch);
        }
        var digest: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(bytes, &digest, .{});
        var hex: [digest_hex_bytes]u8 = undefined;
        const written: []const u8 = std.fmt.bufPrint(&hex, "{x}", .{digest}) catch unreachable;
        assert(written.len == digest_hex_bytes); // a digest prints as exactly its hex width
        if (!std.mem.eql(u8, written, row.digest)) {
            return self.refuse(sub_path, error.ChecksumMismatch); // the bytes are not the capture's
        }
        return bytes;
    }
};

/// Whether every character of `text` is a lowercase hex digit, which is all `sha256sum` writes. An
/// uppercase digest is refused rather than compared, so a list from another tool is caught rather
/// than half-matched.
fn is_digest_hex(text: []const u8) bool {
    assert(@as(u64, text.len) == digest_hex_bytes); // the caller passed a whole digest
    for (text) |character| {
        const digit: bool = character >= '0' and character <= '9';
        const letter: bool = character >= 'a' and character <= 'f';
        if (!digit and !letter) return false;
    }
    return true;
}

/// The rows of `nodes/index.tsv`, in the file's own order: `name<TAB>type<TAB>ne0<TAB>ne1<TAB>
/// ne2<TAB>ne3`, so a row's value count is the product of its four shape fields. A row of a type
/// other than f32 is refused rather than skipped, so a capture that starts holding a node of
/// another type stops the walk rather than silently dropping a line.
pub fn parse_index(
    gpa: std.mem.Allocator,
    text: []const u8,
) (std.mem.Allocator.Error || error{BadIndexList})![]Node {
    var rows: std.ArrayList(Node) = .empty;
    errdefer rows.deinit(gpa);
    var rest: []const u8 = text;
    while (rest.len > 0) {
        const cut: u64 = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
        const line: []const u8 = rest[0..cut];
        rest = if (cut == rest.len) "" else rest[cut + 1 ..];
        if (line.len == 0) continue; // the closing newline
        const fields: [index_row_fields][]const u8 = split_fields(line) orelse {
            return error.BadIndexList; // a row names its file, its type and its shape
        };
        if (std.mem.indexOfScalar(u8, fields[0], '/') != null) {
            return error.BadIndexList; // a row names one file of `nodes/`, never a path
        }
        if (fields[0].len > node_name_bytes_max) {
            return error.BadIndexList; // `node_values` builds `nodes/<name>` in a bound buffer
        }
        if (!std.mem.eql(u8, fields[1], node_type_f32)) return error.BadIndexList; // no other type
        var elements: u64 = 1;
        for (fields[name_fields..]) |extent| {
            const side: u64 = std.fmt.parseInt(u64, extent, 10) catch {
                return error.BadIndexList; // a shape field is a decimal number of values
            };
            elements = std.math.mul(u64, elements, side) catch {
                return error.BadIndexList; // a shape whose product wraps names no file
            };
        }
        if (elements == 0) return error.BadIndexList; // a node file of no values holds no row
        if (elements > std.math.maxInt(u64) / f32_bytes) {
            return error.BadIndexList; // its byte count would not fit a length
        }
        try rows.append(gpa, .{ .name = fields[0], .elements = elements });
    }
    // The caller frees what this returns as one block of exactly one row per line, so the list
    // hands over its storage rather than a view of a longer allocation.
    assert(rows.items.len <= text.len); // a row costs more than one byte of the index
    return rows.toOwnedSlice(gpa);
}

/// Fields of an index row before the shape: the name and the ggml type.
const name_fields: u64 = 2;

/// Shape fields of an index row, as the capture's own record of a tensor spells it: `ne0 ne1 ne2
/// ne3`, the first varying fastest.
const shape_fields: u64 = 4;

/// Fields of an index row: the name, the ggml type, and the tensor's four shape fields, whose
/// product is the file's value count.
const index_row_fields: u64 = name_fields + shape_fields;

/// The `index_row_fields` TAB-separated fields of an index row, or null when the row has fewer,
/// has an empty field, or holds a further tab past the last field. The last field runs to the end
/// of the row, which is why a row of six fields carries five tabs.
fn split_fields(line: []const u8) ?[index_row_fields][]const u8 {
    var fields: [index_row_fields][]const u8 = undefined;
    var rest: []const u8 = line;
    for (fields[0 .. index_row_fields - 1]) |*field| {
        const cut: u64 = std.mem.indexOfScalar(u8, rest, '\t') orelse return null; // one short
        field.* = rest[0..cut]; // of the tabs a full row holds
        rest = rest[cut + 1 ..];
    }
    fields[index_row_fields - 1] = rest; // the last field has no tab after it
    if (std.mem.indexOfScalar(u8, rest, '\t') != null) return null; // a seventh field
    for (fields) |field| {
        if (field.len == 0) return null; // an empty field names no file, type or extent
    }
    return fields;
}

/// The digest list of a directory, read whole and checked row by row. `dir` is the caller's, and
/// stays open for every read that follows. A capture with a `nodes/` directory is read with its two
/// node lists too: the index of the nodes and that directory's own digest list.
pub fn open(io: std.Io, gpa: std.mem.Allocator, dir: std.Io.Dir) ReadError!Reference {
    var reference: Reference = .{ .dir = dir, .sums = undefined };
    try open_into(io, gpa, dir, &reference);
    return reference;
}

/// `open` over a `reference` the caller owns, so that a refusal leaves the caller able to read
/// `reference.trace`: `refuse` names the file it stopped at, and an error union hands over no
/// `Reference`. Every field of `reference` is filled here -- `dir`, `sums`, `index`, `node_sums`,
/// `nodes` and `trace` -- and the caller frees them with `deinit` on every path out.
pub fn open_into(
    io: std.Io,
    gpa: std.mem.Allocator,
    dir: std.Io.Dir,
    reference: *Reference,
) ReadError!void {
    reference.* = .{ .dir = dir, .sums = undefined };
    reference.sums = dir.readFileAlloc(
        io,
        checksum_list_name,
        gpa,
        .limited(checksum_list_bytes_max),
    ) catch |err| switch (err) {
        error.FileNotFound => return reference.refuse(checksum_list_name, error.FileNotFound),
        error.StreamTooLong => return reference.refuse(checksum_list_name, error.SizeMismatch),
        else => |other| return other,
    };
    errdefer gpa.free(reference.sums);
    assert(@as(u64, reference.sums.len) <= checksum_list_bytes_max); // the limit the read was given
    _ = try reference.row_of(residual_first_name); // the list names the first checkpoint

    // The node lists come together or not at all: a capture with an index and no digest list would
    // compare node files against nothing, and one with a digest list and no index names no order.
    const index_read = read_node_file(io, gpa, dir, node_index_name, node_index_bytes_max);
    const sums_read = read_node_file(
        io,
        gpa,
        dir,
        node_checksum_list_name,
        checksum_list_bytes_max,
    );
    const index_bytes: ?[]u8 = index_read catch |err| {
        if (sums_read) |maybe| {
            if (maybe) |held| gpa.free(held); // both lists are freed on the way out
        } else |_| {}
        return reference.refuse(node_index_name, err); // a list read too long names its file
    };
    const node_sums: ?[]u8 = sums_read catch |err| {
        free_read(gpa, index_bytes);
        return reference.refuse(node_checksum_list_name, err);
    };
    if ((index_bytes == null) != (node_sums == null)) {
        free_read(gpa, index_bytes); // the capture has one list and not the other
        free_read(gpa, node_sums);
        return reference.refuse(node_index_name, error.HalfNodeList);
    }
    reference.index = index_bytes orelse "";
    reference.node_sums = node_sums orelse "";
    errdefer {
        free_read(gpa, reference.index);
        free_read(gpa, reference.node_sums);
    }
    assert(@as(u64, reference.index.len) <= node_index_bytes_max); // the limit the read was given
    assert(@as(u64, reference.node_sums.len) <= checksum_list_bytes_max); // the same bound again
    if (index_bytes == null) return; // no node capture at all: the walk prints no node line
    reference.nodes = parse_index(gpa, reference.index) catch |err| switch (err) {
        error.OutOfMemory => return err, // the allocator refused, no file is at fault
        error.BadIndexList => return reference.refuse(node_index_name, error.BadIndexList),
    };
    if (reference.nodes.len == 0) {
        // The capture wrote an index and it holds no row: a walk that printed no node line would
        // report a node list it never compared, so a blank index is refused where it is blank.
        return reference.refuse(node_index_name, error.BadIndexList);
    }
}

/// One file up to `limit_bytes`, or null when the capture does not hold it -- a capture from before
/// the node capture has neither node list, and the walk prints no node line for it.
fn read_node_file(
    io: std.Io,
    gpa: std.mem.Allocator,
    dir: std.Io.Dir,
    sub_path: []const u8,
    limit_bytes: u64,
) ReadError!?[]u8 {
    const bytes: []u8 = dir.readFileAlloc(io, sub_path, gpa, .limited(limit_bytes)) catch |err|
        switch (err) {
            error.FileNotFound => return null, // the capture holds no such file
            error.StreamTooLong => return error.SizeMismatch, // one bound, as the other lists
            else => return err, // the read stopped for another reason
        };
    assert(@as(u64, bytes.len) <= limit_bytes); // the limit the read was given
    return bytes;
}

/// Free a node read that the capture did not have to answer. A capture with no `nodes/` directory
/// leaves the field empty, and an empty read was never allocated.
fn free_read(gpa: std.mem.Allocator, bytes: ?[]const u8) void {
    if (bytes) |held| if (held.len != 0) gpa.free(held); // an empty read was never allocated
}

comptime {
    assert(routing_name_bytes_max > "ffn_moe_topk-47.bin".len); // the longest routing name
    assert(ple_stage_count == 10); // the capture's record: ten PLE stages for block 1
    assert(ple_stage_name_bytes_max >= "ple_query_normed-47.bin".len); // the bound holds that name
    assert(checksum_list_bytes_max > token_list_bytes_max); // the digest list is the bigger file
    assert(digest_hex_bytes == 64); // the width `sha256sum` writes, which the rows are read at
    assert(residual_name_bytes_max > "l_last-47.bin".len); // the longest name the reference holds
    const widest_name: []const u8 = std.fmt.comptimePrint("l_last-{d}.bin", .{block_number_max});
    assert(widest_name.len == residual_name_bytes_max); // the largest block number fills it exactly
    assert(name_bytes_max >= "per_layer_causal_conv.weight".len); // a name of the reference's own
    assert(node_path_bytes_max == node_dir_name.len + 1 + node_name_bytes_max); // `nodes/` + name
    assert(node_name_bytes_max >= "0033-ffn_moe_weights_sum_clamped-0.bin".len); // the widest row
}
