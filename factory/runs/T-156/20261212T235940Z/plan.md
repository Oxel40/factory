PLAN
## T-156: Find and fix where block 1 leaves the tolerance

## 1. Goal
Make `app forward --check` compare every named node of the capture's `nodes/` directory that the
walk computes, in capture order, and use that table to find the first node of block 1 over
`rel_l2 1e-3` whose inputs are within it, then fix the code that computes it.

## 2. Assumptions
- The capture's `nodes/index.tsv` (106 rows: file name, type, element count, three shape fields) is
  the capture order and the element count a comparison lines up. Only `f32` rows are compared; a
  row of another type prints `missing`.
- `nodes/SHA256SUMS` is a list of its own, flat inside `nodes/` (`sha256sum` wrote it with a `./`
  prefix). The top-level `SHA256SUMS` stays the flat list it is today and is not regenerated.
- A node name maps to a walk buffer by its stem, its block number and which occurrence of that stem
  in the index it is: `hc_norm`, `hc_gate`, `hc_mixed` and `hc_inject` each appear twice per block,
  the first from the mix before the mixer and the second from the mix before the FFN.
- Cause (one sentence): to be filled in from the node table.

## 3. Files
- `src/model/reference.zig`: read `nodes/index.tsv` and `nodes/SHA256SUMS`; a node read that
  verifies the file against the node list; the refusal of a bad digest list still names the file.
- `src/model/layer.zig`: `Buffers` keeps the first mix's four outputs (`attn_xn`, `attn_gate`,
  `attn_inject`, `attn_mixed`) so a caller can read them after the second mix overwrote the live
  views; `mix` takes a `keep` flag.
- `src/model/ffn.zig`: `Buffers.moe_out` holds the sum of the kept experts before the shared expert
  is added, which is the capture's `ffn_moe_out`.
- `src/cli/forward.zig`: record one diff per node of the index, in index order; map a node to the
  walk's buffer.
- `src/cli/report.zig`: print the node lines in text and in `--json`.
- `src/cli/forward_test.zig`, `src/model/reference.zig` tests, `src/model/layer.zig` /
  `src/model/ffn.zig` fixture counts: the tests named in §7.

## 4. Design
- `reference.Node = struct { name: []const u8, elements: u64 }` — a row of `index.tsv`; the name
  borrows the index bytes.
- `reference.nodes(io, gpa, dir) ReadError![]Node` parses the index: `<name>\tf32\t<elements>` and
  refuses `BadIndexList` on a row with no element count or a non-decimal one.
- `Reference.node(self, io, gpa, node, out: []f32) ReadError!void`: `nodes/<name>`, sized to
  `node.elements * 4` exactly, hashed against `nodes/SHA256SUMS`.
- Two digest lists: `Reference.sums` (top level, flat) and `Reference.node_sums` (the `nodes/`
  list). `row_of` takes the list it scans, so the flatness rule (a name with `/` in it is refused
  as `BadChecksumList`) applies to both.
- `cli/forward.zig`: `Node_lines` holds `?ops_compare.Diff` per index row; `record_node` reads the
  file into a scratch sized by the widest node row and stores the diff at the row's position.
- Invariants asserted: the index is read once and its row count equals the number of printed lines;
  a recorded buffer has exactly `node.elements` values; the node list and its digest list are read
  from the same directory handle; every covered name of block 0 has the same element count as block 1.

## 5. Template
`src/cli/report.zig:ple_stage_diffs` (a capture read of a named file, one diff per file) and
`src/cli/forward.zig:block_checkpoint` (the walk's per-block record).

## 6. Steps
1. `reference.zig`: index + node list + node read; tests compile and pass.
2. `layer.zig` / `ffn.zig` extra views; `zig build test` green with the fixture counts updated.
3. `forward.zig` recording + `report.zig` printing; run `app forward --check` and read the table.
4. Fill §2's cause sentence; fix the code; add the pinning test.
5. `zig fmt`, `zig build test`, `fitness/run.sh`, mutation pass; re-paste §8's fence.

## 7. Tests
- `a node file whose bytes hash to something else is refused by name` — `ChecksumMismatch` with
  `nodes/<name>` in the trace (negative space: a node file edited after the capture).
- `an index row with no element count is refused` — `BadIndexList`.
- `the node list is read as its own flat list` — a row of the node list naming the top-level file
  does not satisfy a node read, and vice versa (`MissingChecksum` for each).
- `the walk answers one line per node of the index, in index order` — count and order.
- `a node the walk has no buffer for prints missing` — one `missing` row for a per-expert node.
- the cause's pinning test: named in §2 once the table names it.

## 8. Fitness risks
- `tests-never-shrink`, `assertion-density`, `function-length` on the new CLI functions: split the
  node-name mapping into per-area helpers.
- `forward-check-layers`, `forward-check-routes`, `forward_layers`: the fix must not lose them.
- `real-model-inspect`, `forward_ok`: unchanged code path.

## 9. Out of scope
- Per-expert node files (`ffn_moe_gate`, `ffn_moe_up`, `ffn_moe_swiglu`, `ffn_moe_down`,
  `ffn_moe_weighted`): the FFN runs one expert at a time, so no buffer holds all ten slots.
- `conv_state_at`, `conv_output_raw`, `q_conv`, `k_conv`, `a_softplus`, `state_predelta`, `norm`,
  `ffn_moe_weights`, `ffn_moe_weights_sum`, `ffn_moe_weights_sum_clamped`: computed inside one op
  and not kept. Regenerating goldens, the real-model capture, the attention mixers.
