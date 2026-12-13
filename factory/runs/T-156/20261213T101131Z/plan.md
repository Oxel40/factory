PLAN
## T-156: Compare every node of blocks 0 and 1 with the capture

The round starts by applying the stopped attempt's product diff (`git diff 39207b2 bee8b63 -- src
tests build.zig | git apply`), as `factory/runs/T-156/guidance.md` instructs. That diff is the node
instrument: it already prints one line per row of `nodes/index.tsv` and holds the run's 30 approved
equivalence claims. This plan covers what that attempt left undone, item by item in the order the
guidance gives it.

## 1. Goal

Finish the node instrument so it is safe and honest to run: a reference the reader refuses names
the file and the error before the command exits 1, a node index that names no node is refused
instead of asserting, and the two node-list bounds that survived the last mutation pass are pinned
by tests.

## 2. Assumptions

1. The applied round-5 diff is the starting tree; its node table is measured again here rather than
   quoted from the stopped run.
2. `factory/runs/T-156/guidance.md` overrides `task.md`: the 6 feedback items are the work, and the
   cause of the block-1 divergence is out of scope.
3. `Io.Dir.readFileAlloc`'s limit is exclusive: `fitness`-irrelevant, but it decides the literals
   here. `/usr/lib/zig/std/Io/Dir.zig` says of `limit`: "If reached or exceeded,
   `error.StreamTooLong` is returned instead." So an index of exactly `node_index_bytes_max` bytes
   is refused, and the accepted case is one byte less. The existing top-level bound test
   (`src/model/reference.zig`, "the digest list is read up to its bound and refused over it") is
   built the same way, at 32 767 accepted and 32 768 refused.
4. `open`'s `Reference.trace` is unreachable by its caller: `refuse` fills the trace of the local
   `Reference` and returns only the error. The guidance's call site needs that name, so the reading
   goes into a caller-owned `Reference` (`open_into`); `open` keeps its signature as a two-line
   wrapper so the 13 existing test call sites do not move.
5. A node name whose `nodes/<name>` path does not fit `node_path_bytes_max` is refused at parse time
   (`BadIndexList`), not panicked at read time: `node_values` copies the name into a
   `node_path_bytes_max` buffer with `catch unreachable`.
6. The capture's own numbers, measured in this session over
   `/home/erik/.local/share/factory/reference/m3/nodes/index.tsv`: 106 rows, 4 028 bytes, longest row
   50 characters, widest name 38 (`0033-ffn_moe_weights_sum_clamped-0.bin`), longest path 44
   (`nodes/` + the name). `nodes/SHA256SUMS` is 9 770 bytes.

## 3. Files

| file | purpose |
|---|---|
| `src/model/reference.zig` | `open_into`, the caller-owned reference; the rowless-index refusal; the node-name length guard; the two restated comments and the constants' `comptime` relations; the tests of the node-list bounds |
| `src/cli/forward.zig` | `check_model` reads the capture through `open_into` and prints the refusal line the guidance dictates |
| `src/cli/forward_test.zig` | captures the whole command refuses: the printed line, the error, and that the report stayed empty |
| `tests/equivalent_mutants.jsonl` | only appended to, and only for a mutant no input can tell apart |

## 4. Design

`src/model/reference.zig`:

```zig
/// Bytes in the longest name `nodes/index.tsv` may hold: `node_values` builds the path
/// `nodes/<name>`, and that path fits `node_path_bytes_max`. Units: bytes.
const node_name_bytes_max: u64 = node_path_bytes_max - (node_dir_name.len + 1);

/// `open`, reading into the caller's `reference`. A refusal leaves the caller able to read
/// `reference.trace`: `refuse` names the file it stopped at, and a `Reference` the caller allocated
/// survives the error union `open` returns.
pub fn open_into(io: std.Io, gpa: std.mem.Allocator, dir: std.Io.Dir, reference: *Reference) ReadError!void {
    // the body of today's `open`, with `reference.` for `self.` and no return value;
    // it fills `dir`, `sums`, `index`, `node_sums`, `nodes` and `trace`.
}

/// `open_into` over a fresh `Reference`. Every caller that does not report a refusal uses this.
pub fn open(io: std.Io, gpa: std.mem.Allocator, dir: std.Io.Dir) ReadError!Reference {
    var reference: Reference = .{ .dir = dir, .sums = undefined };
    try open_into(io, gpa, dir, &reference);
    return reference;
}
```

* `parse_index` rejects a name over `node_name_bytes_max` with `error.BadIndexList`, beside the
  existing `/` and `..` guards, and its doc comment names the path bound it is protecting.
* `open_into`'s last step replaces the comptime-validity assert with a refusal: an index that named
  nodes and produced no row is a truncated capture.
  ```zig
  if (reference.nodes.len == 0) return reference.refuse(node_index_name, error.BadIndexList);
  assert(reference.index.len == 0 or reference.nodes.len != 0); // postcondition: a read index has rows
  ```
  The assert it replaces, `(nodes.len == 0) == (index.len == 0)`, holds for every capture the reader
  accepts today, and its negation is reachable only from a blank index file, which is exactly what
  the reader must refuse rather than reach.
* `comptime` blocks state the constants' relations: `node_path_bytes_max == node_dir_name.len + 1 +
  node_name_bytes_max`, and the widest name the capture holds, `"nodes/0033-ffn_moe_weights_sum_clamped-0.bin"`,
  fits `node_path_bytes_max`.
* Comments: `node_index_bytes_max` and `node_path_bytes_max` state the rule the constants hold
  (rows/bytes of the capture; the path `node_values` builds), not what the parser does with them.

`src/cli/forward.zig`, in `check_model`:

```zig
var reference: model_reference.Reference = .{ .dir = dir, .sums = undefined };
model_reference.open_into(io, gpa, dir, &reference) catch |err| {
    refused.print("forward: {s}: {t}\n", .{ reference.trace.name_of(), err }) catch return err;
    refused.flush() catch return err;
    return err;
};
defer reference.deinit(gpa);
```

Assertions this change adds or keeps, each pinning one edit: the rowless-index refusal fires when a
test writes an index of blank lines; the name guard fires on a 59-character name;
`node_values` never sees a name the path buffer cannot hold (the guard above is why its
`catch unreachable` stays reachable-free); the read bounds keep `index.len <= node_index_bytes_max`
and `sums.len <= checksum_list_bytes_max`.

## 5. Template

`src/model/reference.zig:open` — its own top-level digest-list reads, `refuse` calls and bound tests
are the shape every node-list case copies; `src/cli/forward.zig:check_model` already prints
`ChecksumMismatch` through `refused` in its `first_token` block, which is the print the `open` call
site copies.

## 6. Steps

1. Apply the round-5 diff. Check: `zig build test` exit 0.
2. Measure the tree as it now stands: `fitness/run.sh` (its `run.sh` JSON is §8's table), one
   `app forward --check` (129 s) whose node lines go in the report, and
   `awk -F'\t' ...` over the capture's `nodes/index.tsv` for the row/byte/name widths in §2.
3. `reference.zig`: add `open_into` and the `open` wrapper. Check: `zig build test` exit 0, every
   existing call site unchanged.
4. `reference.zig`: the rowless-index refusal in place of the assert. Check: the new refusal test
   fails before the change and passes after.
5. `reference.zig`: `node_name_bytes_max` and its guard. Check: the new name test fails before the
   change (the 59-character row is accepted and the read panics) and passes after.
6. `forward.zig`: the refusal print. Check: the three `forward_test.zig` refusals.
7. The bound and leak tests of §7 in `reference.zig`. Check: `zig fmt src build.zig` and
   `fitness/run.sh` green, including the mutation gates.
8. `mutate.sh` slices, one call per slice, until a pass reaches the last mutant; kill survivors or
   claim true equivalences.
9. Re-paste §8 from the last `run.sh` JSON and write the report with the node lines of blocks 0 and
   1.

## 7. Tests

In `src/model/reference.zig`:

1. **"the node index is read up to its bound and refused over it"** — an index padded with blank
   lines to `[8191]u8` is opened and holds 264 rows; one padded to `[8192]u8` answers
   `error.SizeMismatch` naming `nodes/index.tsv`. Both lengths literals, one below and one at
   `node_index_bytes_max`; the same padding body is valid, so a bound raised one byte turns the
   second capture into a successful open and the bound test fails.
2. **"an index row whose name would not fit the node path is refused"** — a row naming a 59-character
   name answers `error.BadIndexList` naming `nodes/index.tsv`; a row naming a 58-character name
   opens. Two rows in one table, so a guard dropped or a bound moved by one byte fails one side.
3. **"an index that names no node is refused"** — `nodes/index.tsv` of zero bytes, and of one newline,
   each answering `error.BadIndexList` naming `nodes/index.tsv`. Neither reaches an assertion: the
   run that gets here today panics in the comptime assert.
4. **"the node digest list is refused over its bound, and the index it already read leaves with it"**
   — `nodes/SHA256SUMS` padded to 32 768 bytes answers `error.SizeMismatch` naming
   `nodes/SHA256SUMS`. The index read before it is a real allocation: without the `free_read` beside
   that refusal `std.testing.allocator` reports the leak.
5. **"a bad row after a good one frees the rows and both lists"** — an index of a valid row and a row
   of two tab-separated fields answers `error.BadIndexList` naming `nodes/index.tsv`; the rows
   `errdefer` and the two list buffers are all live allocations on this path.
6. **"every allocation of a node read is reported, and none of them leaks"** —
   `checkAllAllocationFailures` over a context function that opens a capture with `nodes/`, reads the
   first token and `hc_init.bin`, and reads the first node's values. The context function succeeds
   with unlimited memory, so no refusal is confused with an induced failure.

In `src/cli/forward_test.zig`:

7. **"a capture whose digest list is over its bound names the file and stops the command"** — the
   walk's `refused` writer holds exactly `forward: SHA256SUMS: SizeMismatch\n`, the report writer
   holds nothing, and `check_model` returns `error.SizeMismatch`.
8. **"a capture whose digest list names a path names the file and stops the command"** — a top-level
   `SHA256SUMS` whose first row is `./sub/index.tsv`; the walk prints
   `forward: hc_init.bin: BadChecksumList\n` and returns `error.BadChecksumList`.
9. **"a capture whose node index names no node names the file and stops the command"** — a capture
   with a valid top-level list, `nodes/index.tsv` of one newline and a non-empty `nodes/SHA256SUMS`;
   the walk prints `forward: nodes/index.tsv: BadIndexList\n` and returns `error.BadIndexList`.
   Before this round the same three captures exit 1 with no output at all.

## 8. Fitness risks

| gate | threshold | this round |
|---|---|---|
| build / tests / tests-releasesafe / format | 1 | not run |
| function-length | <= 70 | `open_into` inherits `open`'s body, the longest function in the file; `open` becomes a 4-line wrapper. not run |
| line-length | <= 100 | not run |
| assertion-density | >= 2 | `open` is a new function; the rowless-index case keeps an assert and adds one in tests. not run |
| tests-never-shrink | no decrease | six new test blocks in `reference.zig`, three in `forward_test.zig`. not run |
| comment-ratio | <= 0.307 | not run |
| explicit-int-sizes | no increase | no `usize` added |
| no-history-comments / citations / symbols / line-citations | <= 0 | no `path:N` citation and no reference line number is added |
| real-model-inspect, forward-check-runs-gate, forward-layers-never-shrink | 1 / 1 / no decrease | the instrument's node lines do not change the layer or route reporting; the `--check` run is step 2 |
| mutation-runs / no-surviving-mutants | 1 / <= 0 | not run |

```fitness-prediction
{"files":87,"functions":710,"tests":778,"loc":42906,"fn_lines_max":65,"line_length_max":100,"asserts":1171,"assert_density":2.007029876977153,"density_asserts":1142,"density_functions":569,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":21,"vacuous_asserts":0,"guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":844,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.303,"pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":7.955551070242233E-8,"forward_routes_matched":3}
```

## 9. Out of scope

* The cause of block 1 leaving tolerance and any fix: no product change under `src/ops/`,
  `src/quant/` or `src/model/`, and no test that fails before such a fix. That is T-158, and the
  over-tolerance node lines are reported, not judged.
* The layer 1/2 judgement, `--tolerance`, and the missing per-expert nodes 0090-0094: the walk
  prints a line for every row of the capture's own index, and the index has no such row.
* `read_bytes_in`'s existing `limit_bytes + 1` room: unchanged here, and the capture's own lists are
  far under it.
