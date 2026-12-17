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
const checksum_list_bytes_max: u64 = 32_768;

/// The directory the capture's named nodes live in.
pub const node_dir_name: []const u8 = "nodes";

/// The list of `nodes/`'s files, in the order the graph computed them.
pub const node_index_name: []const u8 = "nodes/index.tsv";

/// The digest list of the `nodes/` directory itself, flat inside it like the top level's.
pub const node_checksum_list_name: []const u8 = "nodes/SHA256SUMS";

/// Bytes the node index is read up to. The real capture's index holds 106 rows of at most 50
/// characters, 4 028 bytes. Units: bytes.
const node_index_bytes_max: u64 = 8_192;

/// The type of node file this reader decodes: every file of `nodes/` the graph wrote is f32.
const node_type_f32: []const u8 = "f32";

/// Bytes of the longest path this reader builds inside `nodes/`: `nodes/` and one name of the
/// index. The widest name of the real capture's index is 38 characters, and its path 44 bytes.
/// Units: bytes.
const node_path_bytes_max: u64 = 64;

/// Bytes of the longest name `nodes/index.tsv` may hold: `node_values` builds `nodes/<name>`, and
/// that path has to fit `node_path_bytes_max`. Units: bytes.
const node_name_bytes_max: u64 = node_path_bytes_max - (node_dir_name.len + 1);

/// Bytes the token list is read up to. Position 0 reads the first line, so a list longer than this
/// is refused rather than searched. Units: bytes.
const token_list_bytes_max: u64 = 64;

/// Hex characters of one sha256 digest, as `sha256sum` writes them. Units: characters.
const digest_hex_bytes: u64 = 2 * Sha256.digest_length;

/// Bytes of one f32 of a `.bin` file, little-endian as ggml writes it. Units: bytes.
const f32_bytes: u64 = 4;

/// Bytes of one routing id: the `int32_t` of the reference's `ffn_moe_topk` tensor.
/// Units: bytes.
const routing_id_bytes: u64 = 4;

/// Two characters between a digest and the name that follows it on a row of the list.
const digest_name_separator_bytes: u64 = 2;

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
    assert(name_bytes_max >= "per_layer_causal_conv.weight".len); // a name of the reference's own
    assert(node_path_bytes_max == node_dir_name.len + 1 + node_name_bytes_max); // `nodes/` + name
    assert(node_name_bytes_max >= "0033-ffn_moe_weights_sum_clamped-0.bin".len); // the widest row
}

/// Test helper: the padding a token list needs to reach a byte bound. Units: bytes.
const spaces: [64]u8 = @splat(' ');

/// Test helper: a directory of three files — `hc_init.bin` holding `residual_bytes`, `tokens.txt`
/// holding `token_text`, and the digest list `list`, written exactly as given, so a test can
/// write a capture whose list is one row wrong or written for bytes the file does not hold.
fn write_capture(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    residual_bytes: []const u8,
    token_text: []const u8,
    list: []const u8,
) !void {
    assert(@as(u64, residual_bytes.len) > 0); // a capture holds values a test reads back
    assert(token_text.len > 0); // an empty token list would spell no token to read back
    try tmp.dir.writeFile(io, .{ .sub_path = residual_first_name, .data = residual_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = token_list_name, .data = token_text });
    try tmp.dir.writeFile(io, .{ .sub_path = checksum_list_name, .data = list });
}

/// Test helper: the digest list of the two files above, of `hex`, two spaces, `./name`.
fn digest_list(buffer: []u8, residual_bytes: []const u8, token_text: []const u8) []const u8 {
    assert(buffer.len >= 2 * (digest_hex_bytes + digest_name_separator_bytes)); // two digest rows
    assert(@as(u64, residual_bytes.len) > 0); // the first row names the residual a test reads back
    var residual_digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(residual_bytes, &residual_digest, .{});
    var token_digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(token_text, &token_digest, .{});
    return std.fmt.bufPrint(
        buffer,
        "{x}  ./{s}\n{x}  ./{s}\n",
        .{ residual_digest, residual_first_name, token_digest, token_list_name },
    ) catch unreachable; // two rows of 88 bytes fit every buffer a test below declares
}

/// Test helper: the reference over `tmp`'s directory. The caller closes nothing but the reference:
/// `open` does not own the directory it is handed, and `tmp.cleanup` removes it.
fn open_fixture(io: std.Io, tmp: *std.testing.TmpDir) ReadError!Reference {
    const dir: std.Io.Dir = try tmp.dir.openDir(io, ".", .{});
    return open(io, std.testing.allocator, dir);
}

/// The fixture residual: four f32 values, 16 bytes of file.
const fixture_residual = [_]f32{ 1, 2, 3, 4 };

/// Test helper: the fixture's bytes, little-endian f32 as ggml writes them.
fn fixture_bytes() [fixture_residual.len * 4]u8 {
    var bytes: [fixture_residual.len * 4]u8 = undefined;
    for (fixture_residual, 0..) |value, at| {
        std.mem.writeInt(u32, bytes[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    assert(bytes[2] == 0x80); // 1.0 little-endian: an unwritten helper leaves this undefined
    assert(bytes[7] == 0x40); // 2.0's last byte, so a loop that stopped after one value fails here
    return bytes;
}

test "open_into writes the directory its own call names into the caller's reference" {
    // A caller may hand over a `Reference` that already holds another capture's directory. The read
    // after the call comes from the directory this call was given, not that one: a reader that kept
    // the directory it found would open the old capture's files here.
    var stale: std.testing.TmpDir = std.testing.tmpDir(.{}); // a directory holding no capture file
    defer stale.cleanup();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var list: [512]u8 = undefined;
    const top: []const u8 = digest_list(&list, &file_bytes, "7\n");
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", top);
    const stale_dir: std.Io.Dir = try stale.dir.openDir(std.testing.io, ".", .{});
    var reference: Reference = .{ .dir = stale_dir, .sums = undefined };
    const held_dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
    try open_into(std.testing.io, std.testing.allocator, held_dir, &reference);
    defer reference.deinit(std.testing.allocator);
    var residual: [fixture_residual.len]f32 = @splat(0);
    try reference.residual(std.testing.io, std.testing.allocator, residual_first_name, &residual);
    try std.testing.expectEqualSlices(f32, &fixture_residual, &residual); // from `held_dir`
}

test "a capture that hashes reads its token and its first residual" {
    const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [512]u8 = undefined;
    const list: []const u8 = digest_list(&list_buffer, &file_bytes, "7\n");
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", list);

    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);

    const token: u64 = try reference.first_token(std.testing.io, std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 7), token);
    var residual: [fixture_residual.len]f32 = @splat(0);
    try reference.residual(std.testing.io, std.testing.allocator, residual_first_name, &residual);
    try std.testing.expectEqualSlices(f32, &fixture_residual, &residual);
}

test "the residual file of a block is named by its block number" {
    var buffer: [residual_name_bytes_max]u8 = undefined;
    try std.testing.expectEqualStrings("l_last-0.bin", Reference.residual_name(&buffer, 0));
    try std.testing.expectEqualStrings("l_last-47.bin", Reference.residual_name(&buffer, 47));
    try std.testing.expectEqualStrings("l_last-100.bin", Reference.residual_name(&buffer, 100));
}

test "a residual one value shorter than the array is refused, naming the file" {
    var file_bytes: [(fixture_residual.len - 1) * 4]u8 = undefined; // 12 bytes for a 16-byte array
    @memset(&file_bytes, 0);
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [512]u8 = undefined;
    const list: []const u8 = digest_list(&list_buffer, &file_bytes, "7\n");
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", list);

    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    var residual: [fixture_residual.len]f32 = @splat(0);
    try std.testing.expectError(
        error.SizeMismatch,
        reference.residual(std.testing.io, std.testing.allocator, residual_first_name, &residual),
    );
    try std.testing.expectEqualStrings(residual_first_name, reference.trace.name_of());
}

test "a residual longer than the array is refused too, naming the file" {
    var file_bytes: [(fixture_residual.len + 1) * 4]u8 = undefined; // 20 bytes for a 16-byte array
    @memset(&file_bytes, 0);
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [512]u8 = undefined;
    const list: []const u8 = digest_list(&list_buffer, &file_bytes, "7\n");
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", list);

    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    var residual: [fixture_residual.len]f32 = @splat(0);
    try std.testing.expectError(
        error.SizeMismatch,
        reference.residual(std.testing.io, std.testing.allocator, residual_first_name, &residual),
    );
    try std.testing.expectEqualStrings(residual_first_name, reference.trace.name_of());
}

test "one byte edited after the list was written is a mismatch, naming the file" {
    var file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [512]u8 = undefined;
    // The list is written first, from the bytes as they were, and only then is one bit of the file
    // flipped: an edited capture, which is what the digest is here to catch.
    const list: []const u8 = digest_list(&list_buffer, &file_bytes, "7\n");
    file_bytes[3] ^= 1;
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", list);

    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    var residual: [fixture_residual.len]f32 = @splat(0);
    try std.testing.expectError(
        error.ChecksumMismatch,
        reference.residual(std.testing.io, std.testing.allocator, residual_first_name, &residual),
    );
    try std.testing.expectEqualStrings(residual_first_name, reference.trace.name_of());
}

test "a file the digest list does not mention is refused by name" {
    const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const other: []const u8 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const list: []const u8 = other ++ "  ./other.bin\n";
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", list);

    // The list is checked against the checkpoints the report needs as soon as the directory is
    // opened, so a capture with no row for `hc_init.bin` is refused there, before any file of its
    // own is read.
    try std.testing.expectError(
        error.MissingChecksum,
        open_fixture(std.testing.io, &tmp),
    );
}

test "a digest list written in another shape is refused before it can match" {
    // Three rows `sha256sum` never writes: an uppercase digest, a digest one character short, and
    // one space where the separator is two. Each is the list's only row, so the walk that looks up
    // `hc_init.bin` meets the malformed row itself rather than walking past it to a good one.
    const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    const hex: []const u8 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const upper: []const u8 = "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef";
    var buffers: [5][512]u8 = undefined;
    const rows = [_][]const u8{
        list_row(&buffers[0], upper, "  ", residual_first_name),
        list_row(&buffers[1], hex[0..63], "  ", residual_first_name),
        list_row(&buffers[2], hex, " ", residual_first_name),
        list_row(&buffers[3], "abc", "  ", residual_first_name), // no room for a name at all
        list_row(&buffers[4], hex, "  ", ""), // a row that names nothing: no file to check
        hex ++ "\n", // a row of the digest alone: no separator, no name
        hex ++ " \n", // one byte longer: still no separator of two
    };
    for (rows) |list| {
        var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", list);
        try std.testing.expectError(error.BadChecksumList, open_fixture(std.testing.io, &tmp));
    }
}

test "a token list that spells no token id is refused, naming the file" {
    // The list hashes the bytes the fixture really writes, so what is refused is the token list's
    // content and not a digest that stopped matching it.
    const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [512]u8 = undefined;
    const list: []const u8 = digest_list(&list_buffer, &file_bytes, "seven\n");
    try write_capture(std.testing.io, &tmp, &file_bytes, "seven\n", list);

    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    try std.testing.expectError(
        error.BadTokenList,
        reference.first_token(std.testing.io, std.testing.allocator),
    );
    try std.testing.expectEqualStrings(token_list_name, reference.trace.name_of());
}

test "the first token of a multi-line list is the first line's, not every line's" {
    // A second line that would parse to a different id: a reader that took the whole file, or the
    // last line, would answer 11 rather than 7, or refuse the newline as part of the number.
    const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [512]u8 = undefined;
    const list: []const u8 = digest_list(&list_buffer, &file_bytes, "7\n11\n");
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n11\n", list);

    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    const token: u64 = try reference.first_token(std.testing.io, std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 7), token);
}

/// Test helper: one digest-list row: `digest`, `separator`, `./name`.
fn list_row(buffer: []u8, digest: []const u8, separator: []const u8, name: []const u8) []const u8 {
    const columns: []const u8 = "{s}{s}./{s}\n";
    return std.fmt.bufPrint(buffer, columns, .{ digest, separator, name }) catch unreachable;
}

/// Test helper: every read a capture answers, with the allocator under test: the digest list, the
/// token list, and the first residual.
fn read_capture_with_allocator(allocator: std.mem.Allocator, tmp: *std.testing.TmpDir) !void {
    var dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
    defer dir.close(std.testing.io);
    var reference: Reference = try open(std.testing.io, allocator, dir);
    defer reference.deinit(allocator);
    const token: u64 = try reference.first_token(std.testing.io, allocator);
    try std.testing.expectEqual(@as(u64, 7), token); // the one token this capture's list holds
    var residual: [fixture_residual.len]f32 = @splat(0);
    try reference.residual(std.testing.io, allocator, residual_first_name, &residual);
    // The fixture's own values, decoded whole at whatever allocation the checker failed.
    try std.testing.expectEqualSlices(f32, &fixture_residual, &residual);
}

test "every allocation of a capture read is reported, and none of them leaks" {
    // The one allocation-heavy path the command takes: `open` reads the digest list, and
    // `first_token` and `residual` each read a file. The checker fails one allocation at a time, so
    // a missing `errdefer` shows up as a leaked byte count and a swallowed refusal as a success.
    const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [512]u8 = undefined;
    const list: []const u8 = digest_list(&list_buffer, &file_bytes, "7\n");
    try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", list);
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        read_capture_with_allocator,
        .{&tmp},
    );
}

test "a residual one byte off its shape, in either direction, is refused, naming the file" {
    // A file whose length is not a whole number of values at all: the size the reader prices comes
    // from the caller's array, and a length check loose enough to ignore a stray byte would let the
    // decode read the last value past the end of what the capture holds.
    const sizes = [_]u64{ fixture_residual.len * 4 - 1, fixture_residual.len * 4 + 1 };
    for (sizes) |size| {
        var file_bytes: [fixture_residual.len * 4 + 1]u8 = @splat(0);
        const bytes: []const u8 = file_bytes[0..size];
        var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var list_buffer: [512]u8 = undefined;
        const list: []const u8 = digest_list(&list_buffer, bytes, "7\n");
        try write_capture(std.testing.io, &tmp, bytes, "7\n", list);

        var reference: Reference = try open_fixture(std.testing.io, &tmp);
        defer reference.deinit(std.testing.allocator);
        var residual: [fixture_residual.len]f32 = @splat(0);
        try std.testing.expectError(
            error.SizeMismatch,
            reference.residual(
                std.testing.io,
                std.testing.allocator,
                residual_first_name,
                &residual,
            ),
        );
        const refused_name: []const u8 = reference.trace.name_of();
        try std.testing.expectEqualStrings(residual_first_name, refused_name);
    }
}

test "the token list is read up to its bound and refused one byte past it, naming it" {
    // The bound is the second number in `token_list_bytes_max + 1`: a list of that many bytes is
    // read, and one byte more is refused by name rather than searched. A reader that read past the
    // bound would answer the token here instead of the refusal.
    const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var token_buffer: [64]u8 = undefined;
    const inside: []const u8 = std.fmt.bufPrint(&token_buffer, "7\n{s}", .{spaces[0..62]}) catch
        unreachable; // "7\n" plus the padding: exactly `token_list_bytes_max` bytes
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [1024]u8 = undefined;
    const list: []const u8 = digest_list(&list_buffer, &file_bytes, inside);
    try std.testing.expectEqual(@as(u64, 64), @as(u64, inside.len)); // the bound, from the fixture
    try write_capture(std.testing.io, &tmp, &file_bytes, inside, list);
    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    const token: u64 = try reference.first_token(std.testing.io, std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 7), token); // read to the bound, and parsed

    var past: [65]u8 = undefined; // one byte past the bound
    @memcpy(past[0..64], inside);
    past[64] = '\n';
    var over: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer over.cleanup();
    const over_list: []const u8 = digest_list(&list_buffer, &file_bytes, &past);
    try write_capture(std.testing.io, &over, &file_bytes, &past, over_list);
    var over_reference: Reference = try open_fixture(std.testing.io, &over);
    defer over_reference.deinit(std.testing.allocator);
    try std.testing.expectError(
        error.SizeMismatch,
        over_reference.first_token(std.testing.io, std.testing.allocator),
    );
    const refused_name: []const u8 = over_reference.trace.name_of();
    try std.testing.expectEqualStrings(token_list_name, refused_name); // the file it refused
}

test "the digest list is read up to its bound and refused one byte past it, naming it" {
    // Two lists of `x`: the bound itself is read, and its content is what is refused; one byte more
    // never reaches a row. The tags are the whole point -- a smaller bound would answer the second
    // fixture with `SizeMismatch` too, and a larger one would read the first past its rows.
    var inside: [32767]u8 = @splat('x'); // units: bytes, one less than the bound this reader sets
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = checksum_list_name,
        .data = &inside,
    });
    try std.testing.expectError(error.BadChecksumList, open_fixture(std.testing.io, &tmp));

    var past: [32768]u8 = @splat('x'); // units: bytes, the bound itself: never read
    var over: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer over.cleanup();
    try over.dir.writeFile(std.testing.io, .{
        .sub_path = checksum_list_name,
        .data = &past,
    });
    var over_dir: std.Io.Dir = try over.dir.openDir(std.testing.io, ".", .{});
    defer over_dir.close(std.testing.io);
    try std.testing.expectError(
        error.SizeMismatch,
        open(std.testing.io, std.testing.allocator, over_dir),
    );
}

test "the trace holds a refused name at the width its buffer is priced at" {
    // The width is a number here, not `name_bytes_max`: a name of this many bytes fits whole, and
    // `name_of` reads back exactly the bytes put in. A wider buffer would leave this fixture short.
    var trace: Trace = .{};
    try std.testing.expectEqual(@as(u64, 64), @as(u64, trace.name.len)); // units: bytes
    @memcpy(trace.name[0..11], "hc_init.bin");
    trace.name_length = 11;
    try std.testing.expectEqualStrings("hc_init.bin", trace.name_of());
}

test "the block name is built into a buffer of the bound it is priced at" {
    // The buffer's length is written here as the number the reference's own names need, not as
    // `residual_name_bytes_max`: a bound that grew would leave this fixture the wrong size and the
    // builder would refuse it rather than print the name.
    var buffer: [16]u8 = undefined; // units: bytes, the width of `l_last-47.bin` and its room
    try std.testing.expectEqualStrings("l_last-0.bin", Reference.residual_name(&buffer, 0));
    try std.testing.expectEqualStrings("l_last-47.bin", Reference.residual_name(&buffer, 47));
}

/// The fixture routing file: the ten `int32_t` ids of the real capture's block 0.
const fixture_routing = [_]i32{ 71, 215, 32, 286, 309, 130, 342, 160, 46, 226 };

/// Test helper: the fixture's routing bytes, little-endian `int32_t` as ggml writes them.
fn routing_fixture_bytes() [fixture_routing.len * 4]u8 {
    var bytes: [fixture_routing.len * 4]u8 = undefined;
    for (fixture_routing, 0..) |id, at| {
        std.mem.writeInt(i32, bytes[@intCast(at * 4)..][0..4], id, .little);
    }
    assert(bytes[3] == 0x00); // 71 little-endian: four bytes, and the top one is zero
    assert(bytes[7] == 0x00); // 215's fourth byte, so a loop over one value fails here
    return bytes;
}

/// Test helper: a capture of the three files a routing read needs: the first residual, the token
/// list, and `ffn_moe_topk-0.bin`, plus the digest list `list` written exactly as given.
fn write_routing_capture(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    residual_bytes: []const u8,
    token_text: []const u8,
    routing_bytes: []const u8,
    list: []const u8,
    block: u64,
) !void {
    assert(@as(u64, routing_bytes.len) > 0); // a routing file holds ids a test reads back
    assert(@as(u64, routing_bytes.len) % routing_id_bytes == 0); // whole ids, never a half one
    try write_capture(io, tmp, residual_bytes, token_text, list);
    var name_buffer: [routing_name_bytes_max]u8 = undefined;
    const name: []const u8 = Reference.routing_name(&name_buffer, block);
    try tmp.dir.writeFile(io, .{ .sub_path = name, .data = routing_bytes });
}

/// Test helper: the digest list of the three files above, of `hex`, two spaces, `./name`.
fn routing_digest_list(
    buffer: []u8,
    residual_bytes: []const u8,
    token_text: []const u8,
    routing_bytes: []const u8,
    block: u64,
) []const u8 {
    assert(buffer.len >= 3 * (digest_hex_bytes + digest_name_separator_bytes + 32)); // three rows
    var name_buffer: [routing_name_bytes_max]u8 = undefined;
    const name: []const u8 = Reference.routing_name(&name_buffer, block);
    var residual_digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(residual_bytes, &residual_digest, .{});
    var token_digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(token_text, &token_digest, .{});
    var routing_digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(routing_bytes, &routing_digest, .{});
    return std.fmt.bufPrint(
        buffer,
        "{x}  ./{s}\n{x}  ./{s}\n{x}  ./{s}\n",
        .{
            residual_digest, residual_first_name,
            token_digest,    token_list_name,
            routing_digest,  name,
        },
    ) catch unreachable; // three rows of 88 bytes fit the buffer every routing test declares
}

/// Test helper: the routing of the fixture directory, read back into `out`.
fn read_fixture_routing(io: std.Io, reference: *Reference, out: []u32) ReadError!void {
    var name_buffer: [routing_name_bytes_max]u8 = undefined;
    const name: []const u8 = Reference.routing_name(&name_buffer, 0);
    return reference.routing(io, std.testing.allocator, name, out);
}

test "a routing file answers the block's expert ids in the router's order" {
    const residual_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    const routing_bytes: [fixture_routing.len * 4]u8 = routing_fixture_bytes();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [1024]u8 = undefined;
    const list: []const u8 = routing_digest_list(
        &list_buffer,
        &residual_bytes,
        "7\n",
        &routing_bytes,
        0,
    );
    try write_routing_capture(
        std.testing.io,
        &tmp,
        &residual_bytes,
        "7\n",
        &routing_bytes,
        list,
        0,
    );

    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    var ids: [fixture_routing.len]u32 = @splat(0xFFFF_FFFF); // a value no capture holds, so an
    // unwritten slot cannot match the fixture by luck
    try read_fixture_routing(std.testing.io, &reference, &ids);
    const want = [_]u32{ 71, 215, 32, 286, 309, 130, 342, 160, 46, 226 };
    try std.testing.expectEqualSlices(u32, &want, &ids);
}

test "a routing file of a different id count than the array is refused, naming the file" {
    // Both directions: the capture's ten ids into an array of nine, and nine ids into an array of
    // ten. A size check that only looked one way would compare a short read, or decode past the
    // end of the file.
    const residual_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    const sizes = [_]u64{ (fixture_routing.len - 1) * 4, (fixture_routing.len + 1) * 4 };
    for (sizes) |size| {
        var file_bytes: [fixture_routing.len * 4 + 4]u8 = @splat(0);
        const routing_bytes: []const u8 = file_bytes[0..size];
        var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var list_buffer: [1024]u8 = undefined;
        const list: []const u8 = routing_digest_list(
            &list_buffer,
            &residual_bytes,
            "7\n",
            routing_bytes,
            0,
        );
        try write_routing_capture(
            std.testing.io,
            &tmp,
            &residual_bytes,
            "7\n",
            routing_bytes,
            list,
            0,
        );

        var reference: Reference = try open_fixture(std.testing.io, &tmp);
        defer reference.deinit(std.testing.allocator);
        var ids: [fixture_routing.len]u32 = @splat(0xFFFF_FFFF);
        try std.testing.expectError(
            error.SizeMismatch,
            read_fixture_routing(std.testing.io, &reference, &ids),
        );
        try std.testing.expectEqualStrings("ffn_moe_topk-0.bin", reference.trace.name_of());
    }
}

test "a routing id that is negative is refused, naming the file" {
    // The reference writes `int32_t`, and every id of a real capture names an expert. One negative
    // value, with the file's digest written for the bytes as they are, so what is refused is the
    // id and not the checksum.
    const residual_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var file_bytes: [fixture_routing.len * 4]u8 = routing_fixture_bytes();
    file_bytes[4 * 5] = 0xFF; // the low byte of id 5, and its sign bit is set by the bytes above
    std.mem.writeInt(i32, file_bytes[4 * 5 ..][0..4], -1, .little);
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [1024]u8 = undefined;
    const list: []const u8 = routing_digest_list(
        &list_buffer,
        &residual_bytes,
        "7\n",
        &file_bytes,
        0,
    );
    try write_routing_capture(
        std.testing.io,
        &tmp,
        &residual_bytes,
        "7\n",
        &file_bytes,
        list,
        0,
    );

    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    var ids: [fixture_routing.len]u32 = @splat(0xFFFF_FFFF);
    try std.testing.expectError(
        error.BadRoutingId,
        read_fixture_routing(std.testing.io, &reference, &ids),
    );
    try std.testing.expectEqualStrings("ffn_moe_topk-0.bin", reference.trace.name_of());
    try std.testing.expectEqual(@as(u32, 71), ids[0]); // the ids before the refusal decoded as read
}

test "the PLE stage name bound is the length of the longest name it builds" {
    // The buffer's width is written here as the number the bound is set to, not as
    // `ple_stage_name_bytes_max`: a bound that grew would leave this fixture the wrong width, and
    // the builder refuses a buffer it was not priced for rather than print the name. The longest
    // stem at the last block of the reference's 48 fills those bytes exactly.
    var buffer: [23]u8 = undefined; // units: bytes, the width `ple_query_normed-47.bin` needs
    const longest: []const u8 = Reference.ple_stage_name(&buffer, 47, 4); // stage 4 is that stem
    try std.testing.expectEqualStrings("ple_query_normed-47.bin", longest);
    try std.testing.expectEqual(@as(u64, longest.len), ple_stage_name_bytes_max);
    // The one stage name the graph builds once for the whole model carries no block number, so the
    // widest block number still leaves it inside the same buffer.
    const gathered: []const u8 = Reference.ple_stage_name(&buffer, 47, 0);
    try std.testing.expectEqualStrings("ple_embd.bin", gathered);
    try std.testing.expectEqual(@as(u64, 12), @as(u64, gathered.len)); // units: bytes
}

test "the routing name bound is the length of the longest name it builds" {
    // `ffn_moe_topk-` is 13 bytes and `.bin` 4, so the block number of seven digits above fills
    // the caller's buffer exactly: the constant is that length, not a slack around it.
    var buffer: [routing_name_bytes_max]u8 = undefined;
    const name: []const u8 = Reference.routing_name(&buffer, 9_999_999);
    try std.testing.expectEqualStrings("ffn_moe_topk-9999999.bin", name);
    try std.testing.expectEqual(@as(u64, name.len), routing_name_bytes_max);
}

test "the routing file of a block is named by its block number" {
    var buffer: [routing_name_bytes_max]u8 = undefined;
    try std.testing.expectEqualStrings(
        "ffn_moe_topk-0.bin",
        Reference.routing_name(&buffer, 0),
    );
    try std.testing.expectEqualStrings(
        "ffn_moe_topk-47.bin",
        Reference.routing_name(&buffer, 47),
    );
}

/// Test helper: every read of a routing file, with the allocator under test.
fn read_routing_with_allocator(allocator: std.mem.Allocator, tmp: *std.testing.TmpDir) !void {
    var dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
    defer dir.close(std.testing.io);
    var reference: Reference = try open(std.testing.io, allocator, dir);
    defer reference.deinit(allocator);
    var name_buffer: [routing_name_bytes_max]u8 = undefined;
    const name: []const u8 = Reference.routing_name(&name_buffer, 3);
    var ids: [fixture_routing.len]u32 = @splat(0xFFFF_FFFF);
    try reference.routing(std.testing.io, allocator, name, &ids);
    const want = [_]u32{ 71, 215, 32, 286, 309, 130, 342, 160, 46, 226 };
    try std.testing.expectEqualSlices(u32, &want, &ids);
}

test "every allocation of a routing read is reported, and none of them leaks" {
    const residual_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    const routing_bytes: [fixture_routing.len * 4]u8 = routing_fixture_bytes();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var list_buffer: [1024]u8 = undefined;
    // The list names block 3's routing file, which is the one `read_routing_with_allocator` reads.
    const list: []const u8 = routing_digest_list(
        &list_buffer,
        &residual_bytes,
        "7\n",
        &routing_bytes,
        3,
    );
    try write_capture(std.testing.io, &tmp, &residual_bytes, "7\n", list);
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ffn_moe_topk-3.bin",
        .data = &routing_bytes,
    });
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        read_routing_with_allocator,
        .{&tmp},
    );
}

// --- A capture that recorded the nodes its graph computed -------------------------------------

/// Test helper: the two lists of `nodes/` and one node file. `index` is the whole body of
/// `nodes/index.tsv`, `node_sums` the whole body of `nodes/SHA256SUMS`, and `node_bytes` the file
/// `nodes/<bare>` -- which that list is written for, or against, as the test below wants it.
fn write_nodes(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    index: []const u8,
    node_sums: []const u8,
    bare: []const u8,
    node_bytes: []const u8,
) !void {
    assert(@as(u64, node_bytes.len) > 0); // a node file of no values holds no row
    assert(bare.len > 0); // a list row names a file, not the directory
    try tmp.dir.createDirPath(io, node_dir_name);
    try tmp.dir.writeFile(io, .{ .sub_path = node_index_name, .data = index });
    try tmp.dir.writeFile(io, .{ .sub_path = node_checksum_list_name, .data = node_sums });
    var buffer: [node_path_bytes_max]u8 = undefined;
    const sub_path: []const u8 = std.fmt.bufPrint(
        &buffer,
        "{s}/{s}",
        .{ node_dir_name, bare },
    ) catch unreachable; // the bound above prices the longest name the index holds
    try tmp.dir.writeFile(io, .{ .sub_path = sub_path, .data = node_bytes });
}

/// Test helper: one row of a digest list body -- the digest of `bytes`, two spaces, `./<bare>` --
/// written into `into` at `at`, which the call moves past the row.
fn append_sum(row: []u8, into: []u8, at: *u64, bare: []const u8, bytes: []const u8) void {
    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    const text: []const u8 = std.fmt.bufPrint(
        row,
        "{x}  ./{s}\n",
        .{ digest, bare },
    ) catch unreachable; // the names below are shorter than the row buffer
    assert(std.mem.count(u8, text, " ") == 2); // a digest row leaves two spaces before the path
    assert(at.* + text.len <= into.len); // the list body fits the buffer the test declares
    @memcpy(into[at.*..][0..text.len], text);
    at.* += text.len;
}

/// Test helper: one row of `nodes/index.tsv` -- the file's name, the ggml type `f32`, and the four
/// shape extents the graph wrote the tensor with -- written into `into` at `at`.
fn append_index(row: []u8, into: []u8, at: *u64, bare: []const u8, extent: u64) void {
    const text: []const u8 = std.fmt.bufPrint(
        row,
        "{s}\t{s}\t{d}\t1\t1\t1\n",
        .{ bare, node_type_f32, extent },
    ) catch unreachable; // a name of this length and four small extents
    assert(std.mem.count(u8, text, "\t") == 5); // a row of six fields carries five tabs
    assert(at.* + text.len <= into.len); // the index body fits the buffer the test declares
    @memcpy(into[at.*..][0..text.len], text);
    at.* += text.len;
}

/// The fixture's four node values.
const fixture_nodes = [_]f32{ 5, 6, 7, 8 };

/// Test helper: `values` as the file bytes ggml writes: little-endian f32, into `buffer`.
fn node_file_bytes(buffer: []u8, values: []const f32) []const u8 {
    assert(@as(u64, buffer.len) == values.len * f32_bytes); // one value per four bytes
    for (values, 0..) |value, at| {
        std.mem.writeInt(u32, buffer[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    assert(buffer[7] == 0x40); // 6.0's last byte, so a loop that stopped early fails here
    return buffer;
}

test "the capture's node index is read as one row per line, in the file's own order" {
    // Two rows of the shape the capture's own record spells. The second row's value count is the
    // product of its four extents, not the first of them.
    const index: []const u8 =
        "0000-hc_norm-0.bin\tf32\t1280\t1\t1\t1\n" ++
        "0026-hc_norm-0.bin\tf32\t1280\t8\t1\t1\n";
    const rows: []Node = try parse_index(std.testing.allocator, index);
    defer std.testing.allocator.free(rows); // the reader hands over a block of its own
    try std.testing.expectEqual(@as(u64, 2), rows.len);
    try std.testing.expectEqualStrings("0000-hc_norm-0.bin", rows[0].name);
    try std.testing.expectEqual(@as(u64, 1280), rows[0].elements);
    try std.testing.expectEqualStrings("0026-hc_norm-0.bin", rows[1].name);
    try std.testing.expectEqual(@as(u64, 10240), rows[1].elements);

    // Two rows at a bound, each one step inside it: a value count whose byte count is the largest
    // a length holds (the floor of `maxInt(u64)` over four), and a name whose path under `nodes/`
    // fills the node reader's buffer exactly (5 + 1 + 58).
    const bounds: []const u8 =
        "0000-hc_norm-0.bin\tf32\t3\t1537228672809129301\t1\t1\n" ++
        "0000-shared_expert_gate_sigmoid_shared_expert_gate_x-0.bin\tf32\t1\t1\t1\t1\n"; // 58
    const wide: []Node = try parse_index(std.testing.allocator, bounds);
    defer std.testing.allocator.free(wide);
    try std.testing.expectEqual(@as(u64, 2), wide.len);
    try std.testing.expectEqual(@as(u64, 4611686018427387903), wide[0].elements);
    try std.testing.expectEqual(@as(u64, 58), wide[1].name.len);
}

test "an index row that names no element count, or a type other than f32, is refused" {
    // Each row is a shape a reader of another tool hands over. None of them names a file this
    // reader could size, so the whole index is refused rather than the row dropped: a walk that
    // silently printed one line short would report a capture it never compared.
    const bad = [_][]const u8{
        "0000-hc_norm-0.bin\tf32\t1280\t1\t1\n", // five fields: one shape extent is missing
        "0000-hc_norm-0.bin\tf32\t1280\t1\t1\t1\t2\n", // a seventh field past the shape
        "0000-hc_norm-0.bin\tf16\t1280\t1\t1\t1\n", // a node of another type
        "0000-hc_norm-0.bin\tf32\t1280\tq\t1\t1\n", // a shape field that is no number
        "0000-hc_norm-0.bin\tf32\t1280\t\t1\t1\n", // an empty field names no extent
        "0000-hc_norm-0.bin\tf32\t0\t1\t1\t1\n", // a row of no values holds no file
        "nodes/0000-hc_norm-0.bin\tf32\t1280\t1\t1\t1\n", // a path, not a name of `nodes/`
        "0000-hc_norm-0.bin\tf32\t4\t1\t1\t1152921504606846976\n", // a byte count no length holds
        "\tf32\t1280\t1\t1\t1\n", // a field of no bytes names no file
    };
    for (bad) |line| {
        if (parse_index(std.testing.allocator, line)) |rows| {
            std.testing.allocator.free(rows);
            std.debug.print("index row accepted: {s}\n", .{line});
            return error.TheRowWasAccepted;
        } else |err| {
            if (err != error.BadIndexList) { // the index says no, and says it this way
                std.debug.print("index row refused another way: {s}: {t}\n", .{ line, err });
                return error.WrongRefusalReason;
            }
        }
    }
}

test "a node file is read whole, and one that does not match its list is refused by name" {
    // One capture, four index rows: a node its list records correctly, one whose recorded digest
    // is of other bytes, one whose file holds fewer values than its row counts, and one the node
    // list holds no row for. That last name is in the capture's top-level list, where a node read
    // has no business looking: each list is flat and covers its own directory only.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var good_bytes: [fixture_nodes.len * f32_bytes]u8 = undefined;
    const good: []const u8 = node_file_bytes(&good_bytes, &fixture_nodes);
    var other_bytes: [fixture_nodes.len * f32_bytes]u8 = undefined;
    const other: []const u8 = node_file_bytes(&other_bytes, &fixture_residual); // 1 2 3 4
    var short_bytes: [2 * f32_bytes]u8 = undefined; // two values where the row counts four
    const short: []const u8 = node_file_bytes(&short_bytes, fixture_nodes[0..2]);
    var top_bytes: [fixture_residual.len * f32_bytes]u8 = undefined;
    @memcpy(&top_bytes, &fixture_bytes()); // the capture's first checkpoint, unchanged

    var row: [256]u8 = undefined; // one list row at a time
    var index_body: [1024]u8 = undefined;
    var node_body: [1024]u8 = undefined;
    var top_body: [1024]u8 = undefined;
    var index_at: u64 = 0; // units: bytes of each body written so far
    var node_at: u64 = 0;
    var top_at: u64 = 0;
    // Every name of this capture's `nodes/`, in the order the index lists them.
    const names: [4][]const u8 = .{
        "0000-hc_norm-0.bin",
        "0001-hc_gate-0.bin",
        "0002-hc_mixed-0.bin",
        "0077-hc_down-0.bin",
    };
    for (names) |name| append_index(&row, &index_body, &index_at, name, fixture_nodes.len);
    append_sum(&row, &node_body, &node_at, names[0], good);
    append_sum(&row, &node_body, &node_at, names[1], other); // not the bytes of that file
    append_sum(&row, &node_body, &node_at, names[2], short);
    // The node list holds no row for the last name, and no row for anything else.
    assert(std.mem.indexOf(u8, node_body[0..node_at], names[3]) == null);

    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // The files: the first and last hold `good`, the second holds it under a digest of `other`, and
    // the third is short of the four values its index row counts.
    try write_nodes(io, &tmp, index_body[0..index_at], node_body[0..node_at], names[0], good);
    try tmp.dir.writeFile(io, .{ .sub_path = "nodes/0001-hc_gate-0.bin", .data = good });
    try tmp.dir.writeFile(io, .{ .sub_path = "nodes/0002-hc_mixed-0.bin", .data = short });
    try tmp.dir.writeFile(io, .{ .sub_path = "nodes/0077-hc_down-0.bin", .data = good });

    append_sum(&row, &top_body, &top_at, residual_first_name, &top_bytes);
    append_sum(&row, &top_body, &top_at, token_list_name, "7\n");
    append_sum(&row, &top_body, &top_at, names[3], good); // the node's right digest, wrong list
    try tmp.dir.writeFile(io, .{ .sub_path = residual_first_name, .data = &top_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = token_list_name, .data = "7\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = checksum_list_name, .data = top_body[0..top_at] });

    const dir: std.Io.Dir = try tmp.dir.openDir(io, ".", .{});
    var reference: Reference = try open(io, alloc, dir);
    defer reference.deinit(alloc);
    try std.testing.expectEqual(@as(u64, 4), reference.nodes.len); // one row per index line

    var values: [fixture_nodes.len]f32 = @splat(0);
    try reference.node_values(io, alloc, &reference.nodes[0], &values);
    try std.testing.expectEqualSlices(f32, &fixture_nodes, &values);

    try std.testing.expectError(
        error.ChecksumMismatch,
        reference.node_values(io, alloc, &reference.nodes[1], &values),
    );
    try std.testing.expectEqualStrings("nodes/0001-hc_gate-0.bin", reference.trace.name_of());
    try std.testing.expectError(
        error.SizeMismatch,
        reference.node_values(io, alloc, &reference.nodes[2], &values),
    );
    try std.testing.expectEqualStrings("nodes/0002-hc_mixed-0.bin", reference.trace.name_of());
    try std.testing.expectError(
        error.MissingChecksum,
        reference.node_values(io, alloc, &reference.nodes[3], &values),
    );
    // The list of `nodes/` records a file by bare name, so that is the name it refuses by.
    try std.testing.expectEqualStrings("0077-hc_down-0.bin", reference.trace.name_of());
    var residual: [fixture_residual.len]f32 = @splat(0);
    try reference.residual(io, alloc, residual_first_name, &residual); // the top-level list reads
    try std.testing.expectEqualSlices(f32, &fixture_residual, &residual);
}

test "a capture with one node list and not the other is refused" {
    // `nodes/index.tsv` alone would compare node files against nothing, and `nodes/SHA256SUMS`
    // alone names no order to print them in. Either half stops the walk before a line prints.
    for ([_][]const u8{ node_index_name, node_checksum_list_name }) |held| {
        var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var top_buffer: [512]u8 = undefined;
        const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
        const list: []const u8 = digest_list(&top_buffer, &file_bytes, "7\n");
        try write_capture(std.testing.io, &tmp, &file_bytes, "7\n", list);
        try tmp.dir.createDirPath(std.testing.io, node_dir_name);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = held, .data = "x\n" });

        const dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
        if (open(std.testing.io, std.testing.allocator, dir)) |_| {
            std.debug.print("half a node list opened: {s}\n", .{held});
            return error.HalfNodeListOpened;
        } else |err| {
            if (err != error.HalfNodeList) { // half a list is refused, and says so this way
                std.debug.print("half a node list refused another way: {t}\n", .{err});
                return error.WrongRefusalReason;
            }
        }
    }
}

/// Test helper: the three capture files above plus a `nodes/` directory holding `index_body` and
/// `sums_body` exactly as given and no node file, for a test that asks what the reader does with a
/// node list of its own.
fn write_node_lists(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    index_body: []const u8,
    sums_body: []const u8,
) !void {
    const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var list: [512]u8 = undefined;
    try write_capture(io, tmp, &file_bytes, "7\n", digest_list(&list, &file_bytes, "7\n"));
    try tmp.dir.createDirPath(io, node_dir_name);
    try tmp.dir.writeFile(io, .{ .sub_path = node_index_name, .data = index_body });
    try tmp.dir.writeFile(io, .{ .sub_path = node_checksum_list_name, .data = sums_body });
    assert(@as(u64, index_body.len) <= node_index_bytes_max); // a body the node read can reach
    assert(@as(u64, sums_body.len) <= checksum_list_bytes_max); // the same limit for that list
}

/// Test helper: the capture above with one node file `bare` holding `node_bytes` as well.
fn write_node_capture(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    index_body: []const u8,
    sums_body: []const u8,
    bare: []const u8,
    node_bytes: []const u8,
) !void {
    assert(@as(u64, node_bytes.len) > 0); // a node file of no values holds no row
    assert(bare.len > 0); // a list row names a file, not the directory
    try write_node_lists(io, tmp, index_body, sums_body);
    var path: [node_path_bytes_max]u8 = undefined;
    const sub_path: []const u8 = std.fmt.bufPrint(&path, "{s}/{s}", .{ node_dir_name, bare }) catch
        unreachable; // the caller names a path this helper's bound prices
    try tmp.dir.writeFile(io, .{ .sub_path = sub_path, .data = node_bytes });
}

test "a node index one byte past its bound is refused by name, and one at the bound is searched" {
    // `x` spells no index row, so the body one short of the bound is read and refused for what it
    // says, and the body at the bound never reaches a row. Both name the node index: the capture
    // above the node capture is whole, and a refusal that named it would send the reader elsewhere.
    var inside: [8191]u8 = @splat('x'); // units: bytes, one short of `node_index_bytes_max`
    var past: [8192]u8 = @splat('x'); // units: bytes, the bound itself: never searched
    const bodies: [2][]const u8 = .{ &inside, &past };
    const refused: [2]ReadError = .{ error.BadIndexList, error.SizeMismatch };
    for (bodies, refused) |body, expected| {
        var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        // A digest list with one row, read whole and left unsearched: the index stops the walk.
        try write_node_lists(std.testing.io, &tmp, body, "0000-hc_norm-0.bin\tf32\t4\t1\t1\t1\n");
        const dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
        var reference: Reference = .{ .dir = dir, .sums = undefined };
        try std.testing.expectError(
            expected,
            open_into(std.testing.io, std.testing.allocator, dir, &reference),
        );
        try std.testing.expectEqualStrings(node_index_name, reference.trace.name_of());
    }
}

test "the node digest list is read up to the top-level bound and refused past it, naming it" {
    // The same limit for both digest lists. At the bound the list is read and its rows searched for
    // the node the index names, and the missing row is what refuses; one byte more is refused by
    // name before a row is looked at.
    var row: [256]u8 = undefined;
    var index_body: [256]u8 = undefined;
    var index_at: u64 = 0;
    append_index(&row, &index_body, &index_at, "0000-hc_norm-0.bin", 4);
    var at_bound: [32767]u8 = @splat('x'); // units: bytes, one short of `checksum_list_bytes_max`
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_node_lists(std.testing.io, &tmp, index_body[0..index_at], &at_bound);
    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    var values: [fixture_nodes.len]f32 = @splat(0);
    try std.testing.expectError(
        error.BadChecksumList,
        reference.node_values(std.testing.io, std.testing.allocator, &reference.nodes[0], &values),
    );

    var past: [32768]u8 = @splat('x'); // units: bytes, the bound itself: never searched
    var over: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer over.cleanup();
    try write_node_lists(std.testing.io, &over, index_body[0..index_at], &past);
    const dir: std.Io.Dir = try over.dir.openDir(std.testing.io, ".", .{});
    var over_reference: Reference = .{ .dir = dir, .sums = undefined };
    try std.testing.expectError(
        error.SizeMismatch,
        open_into(std.testing.io, std.testing.allocator, dir, &over_reference),
    );
    try std.testing.expectEqualStrings(node_checksum_list_name, over_reference.trace.name_of());
}

test "a bad row after a good one leaves the rows and both node lists to the refusal" {
    // The good row is already in `parse_index`'s block of rows when the second row is refused, and
    // the index and its digest list are both allocated: `std.testing.allocator` reports whichever
    // of those three cleanups is gone.
    const index: []const u8 =
        "0000-hc_norm-0.bin\tf32\t4\t1\t1\t1\n" ++ "0001-hc_gate-0.bin\tf32\n"; // no shape fields
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_node_lists(std.testing.io, &tmp, index, "0000-hc_norm-0.bin\tf32\t4\t1\t1\t1\n");
    const dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
    var reference: Reference = .{ .dir = dir, .sums = undefined };
    try std.testing.expectError(
        error.BadIndexList,
        open_into(std.testing.io, std.testing.allocator, dir, &reference),
    );
    try std.testing.expectEqualStrings(node_index_name, reference.trace.name_of());
}

test "a node index that holds no row is refused at open, and a capture with no node capture reads" {
    // A capture written before the node capture holds neither list, and the walk over it prints no
    // node line at all: that reads. An `index.tsv` with no row -- no bytes, or a newline with
    // nothing before it -- is a capture whose node list a walk would claim to have compared.
    const bodies: [2][]const u8 = .{ "", "\n" }; // units: the whole index file, no row either way
    for (bodies) |body| {
        var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try write_node_lists(std.testing.io, &tmp, body, "");
        const dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
        var reference: Reference = .{ .dir = dir, .sums = undefined };
        try std.testing.expectError(
            error.BadIndexList,
            open_into(std.testing.io, std.testing.allocator, dir, &reference),
        );
        try std.testing.expectEqualStrings(node_index_name, reference.trace.name_of());
    }

    var none: std.testing.TmpDir = std.testing.tmpDir(.{}); // the capture with no `nodes/` at all
    defer none.cleanup();
    const file_bytes: [fixture_residual.len * 4]u8 = fixture_bytes();
    var list: [512]u8 = undefined;
    const top: []const u8 = digest_list(&list, &file_bytes, "7\n");
    try write_capture(std.testing.io, &none, &file_bytes, "7\n", top);
    var reference: Reference = try open_fixture(std.testing.io, &none);
    defer reference.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 0), reference.nodes.len); // no row, so nothing to compare
}

test "a node name as wide as the path the reader builds is read, and one wider is refused" {
    // `node_values` builds `nodes/<name>` in a buffer of `node_path_bytes_max`, so the widest name
    // it holds is that buffer less `nodes/` and the `/`. One byte wider is refused as a row, before
    // any path is built: a reader that took the name would not fit it in the buffer it declares.
    const wide: []const u8 = "0000-shared_expert_gate_sigmoid_shared_expert_gate_x-0.bin";
    const past: []const u8 = "0000-shared_expert_gate_sigmoid_shared_expert_gate_xy-0.bin";
    try std.testing.expectEqual(@as(u64, 58), @as(u64, wide.len)); // units: bytes
    try std.testing.expectEqual(@as(u64, 59), @as(u64, past.len)); // units: bytes, one wider
    var good_bytes: [fixture_nodes.len * f32_bytes]u8 = undefined;
    const good: []const u8 = node_file_bytes(&good_bytes, &fixture_nodes);
    var row: [256]u8 = undefined;
    var index_body: [512]u8 = undefined;
    var node_body: [512]u8 = undefined;

    var index_at: u64 = 0;
    var node_at: u64 = 0;
    append_index(&row, &index_body, &index_at, wide, 4);
    append_sum(&row, &node_body, &node_at, wide, good);
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path_bytes: u64 = node_dir_name.len + 1 + wide.len; // `nodes/` and the name
    try std.testing.expectEqual(@as(u64, node_path_bytes_max), path_bytes); // the widest it builds
    try write_node_capture(
        std.testing.io,
        &tmp,
        index_body[0..index_at],
        node_body[0..node_at],
        wide,
        good,
    );
    var reference: Reference = try open_fixture(std.testing.io, &tmp);
    defer reference.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 1), reference.nodes.len); // the row at that bound
    var values: [fixture_nodes.len]f32 = @splat(0);
    try reference.node_values(std.testing.io, std.testing.allocator, &reference.nodes[0], &values);
    try std.testing.expectEqualSlices(f32, &fixture_nodes, &values); // read back from that path

    var past_index_at: u64 = 0;
    var past_sum_at: u64 = 0;
    append_index(&row, &index_body, &past_index_at, past, 4);
    append_sum(&row, &node_body, &past_sum_at, past, good);
    var over: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer over.cleanup();
    // No node file: the row is refused before the reader builds the path it would open.
    try write_node_lists(
        std.testing.io,
        &over,
        index_body[0..past_index_at],
        node_body[0..past_sum_at],
    );
    const dir: std.Io.Dir = try over.dir.openDir(std.testing.io, ".", .{});
    var over_reference: Reference = .{ .dir = dir, .sums = undefined };
    try std.testing.expectError(
        error.BadIndexList,
        open_into(std.testing.io, std.testing.allocator, dir, &over_reference),
    );
    try std.testing.expectEqualStrings(node_index_name, over_reference.trace.name_of());
}

/// Test helper: every allocation of a capture that recorded one node, with the allocator under
/// test: the digest list, the two node lists, the index's rows and the node file.
fn read_node_capture_with_allocator(allocator: std.mem.Allocator, tmp: *std.testing.TmpDir) !void {
    var dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
    defer dir.close(std.testing.io);
    var reference: Reference = try open(std.testing.io, allocator, dir);
    defer reference.deinit(allocator);
    assert(reference.nodes[0].elements == fixture_nodes.len); // the row counts this row's values
    try std.testing.expectEqual(@as(u64, 1), reference.nodes.len); // the one row this capture holds
    var values: [fixture_nodes.len]f32 = @splat(0);
    try reference.node_values(std.testing.io, allocator, &reference.nodes[0], &values);
    try std.testing.expectEqualSlices(f32, &fixture_nodes, &values); // decoded at that allocation
}

test "every allocation of a node read is reported, and none of them leaks" {
    // The path the node walk takes: `open` reads both node lists and parses the index, and
    // `node_values` reads and decodes one node file. The checker fails one allocation at a time, so
    // a missing `errdefer` shows up as a leaked byte count and a swallowed refusal as a success.
    var row: [256]u8 = undefined;
    var index_body: [256]u8 = undefined;
    var node_body: [256]u8 = undefined;
    var index_at: u64 = 0;
    var node_at: u64 = 0;
    append_index(&row, &index_body, &index_at, "0000-hc_norm-0.bin", 4);
    var good_bytes: [fixture_nodes.len * f32_bytes]u8 = undefined;
    const good: []const u8 = node_file_bytes(&good_bytes, &fixture_nodes);
    append_sum(&row, &node_body, &node_at, "0000-hc_norm-0.bin", good);
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_node_capture(
        std.testing.io,
        &tmp,
        index_body[0..index_at],
        node_body[0..node_at],
        "0000-hc_norm-0.bin",
        good,
    );
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        read_node_capture_with_allocator,
        .{&tmp},
    );
}
