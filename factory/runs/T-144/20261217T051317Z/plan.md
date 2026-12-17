PLAN
## T-144: Run the attention mixer at any position, with a growing KV cache

Task base: `2a098a0869db049df3c614da1eaa87ee83843d33` (`git rev-parse --short HEAD` at plan time:
`2a098a0`). Every number below is measured on that tree in this session.

## 1. Goal

Run the attention mixer at any position `p`: mRoPE q and k by `p`, write this token's k and v into
row `p` of a KV cache allocated once for a fixed capacity, and attend over rows `0..p`. The cache
holds `max_positions` rows from the start; a capacity past 2051 and a position at or past it are
refused with named errors.

## 2. Assumptions

- **A row is a position.** `Cache.rows` is the capacity chosen at init and never changes; the row a
  token lands in is its position, so rows land in position order and `Cache.written` is "the next
  position the cache accepts". A step whose position is neither that one is refused: the rows it
  would attend include one nothing wrote.
- **One position per token.** `step` takes `position: u64` and splats it into mRoPE's four section
  positions (text carries the same position in every section), so the `[4]i32` parameter of today's
  `step` and `cache_token` goes away. The mRoPE op itself is unchanged.
- **Rows `0..p` are the rows the op reads.** `ops.attention` reads `mask.len` rows per KV head, so
  the mixer calls it once per KV head, over that head's first `position + 1` rows, with the first
  `position + 1` mask values. Per-query-head arithmetic in the op is independent, so splitting the
  call by KV head answers the same values, and no row past `position` is ever read.
- **Capacity 2051** is `top_k + r - 1` with the model's `indexer_top_k` 2048 (`app inspect`, the row
  `indexer_top_k = 2048` of `fitness/holistic/inspect.expected`) and a 4-token index block
  (`docs/ROADMAP.md`: "the index is scored per 4-token block", "keeps the top 2048").
- The mask keeps its contract of one value per cache row, capacity long; the mixer reads only its
  first `position + 1` entries, and `-inf` still hides a row inside that range.
- `CacheFull` stays the name of the at-or-past-capacity refusal; its doc comment is rewritten to
  say "no row of the cache at that index". The new refusal is `PositionOutOfOrder`.

## 3. Files

- `src/model/attention.zig` — the whole change: `cache_positions_max`, the two new guards in
  `Cache.from_slice` and `step`, `position: u64` in place of `positions: [4]i32`, the row index in
  `cache_token`, the per-KV-head attention call in `step`, and the doc comments that state the old
  single-row/`written`-row rule.
- `tests/` — nothing: this area's tests live in the file's own `test` blocks (T-093), so every new
  case is a block in `src/model/attention.zig`.

## 4. Design

```zig
/// The largest cache capacity this mixer accepts, in rows. At or below it the model keeps every
/// token: Strata's `qsa_parity.cpp` selection keeps `min(n_kv, top_k + REF_R - 1)` of them, 2048
/// with a 4-token block, so 2051 rows. Above it the indexer selects a subset, which arrives with
/// M7. Units: cache rows.
pub const cache_positions_max: u64 = 2051;
```

`Error` gains two members (doc comments state the refusal):

```zig
CapacityBeyondSelection, // `rows` for `Cache.from_slice` is past `cache_positions_max`: M7's indexer
                         // selects a subset above it, and this mixer reads every row it holds
PositionOutOfOrder,      // the position is not the next row `Cache.written` offers: a row inside
                         // the attended range would hold nothing any token wrote
```

`Cache.from_slice(memory: []f32, s: *const Shape, rows: u64) Error!Cache` — guard order, each guard
pinned on both sides of its comparison:

```zig
if (memory.len == 0) return Error.NoMemory;                     // unchanged
if (rows == 0) return Error.CacheLengthMismatch;                // unchanged: below the capacity
if (rows > cache_positions_max) return Error.CapacityBeyondSelection; // new: above it
const want: u64 = cache_elements(s, rows);
if (@as(u64, memory.len) != want) return Error.CacheLengthMismatch; // unchanged
```
Its three asserts (`cursor.at == memory.len`, `keys.len == values.len`, `scores.len == rows`) stay.

`cache_token(b, s, cache, position: u64, rope)` — one word of arithmetic: the row index is
`position`, not `cache.written`:
`const at: u64 = (head * cache.rows + position) * width;`
Its three asserts stay, the first reworded to the precondition it now checks:
`assert(cache.rows >= 1 and position < cache.rows);`

`step(b, s, mixer, cache, rope, position: u64, mask, scale, epsilon, input) !void` — parameter
order unchanged but for the type of `position`. Guards in this order:

```zig
if (@as(u64, mask.len) != cache.rows) return Error.MaskLengthMismatch; // unchanged, first
if (position >= cache.rows) return Error.CacheFull;                    // at or past capacity
if (position != cache.written) return Error.PositionOutOfOrder;        // not the next row
```

then the projections, norms, the query's mRoPE and `cache_token` as before, with
`const positions: [4]i32 = @splat(@intCast(position));` feeding both rope calls, and the attention
replacing the single call:

```zig
const width: u32 = @intCast(s.head_elements);            // unchanged
const group: u64 = s.query_heads / s.kv_heads;           // query heads that read one KV head
const rows_visible: u64 = position + 1;                  // rows 0..position
const head_block: u64 = cache.rows * s.head_elements;    // one KV head's rows inside the block
const visible: u64 = rows_visible * s.head_elements;     // the prefix of that block the op reads
assert(rows_visible <= cache.rows and visible <= cache.keys.len); // the prefix is inside the view
assert(@as(u64, cache.scores.len) == cache.rows);        // a scratch slot for every read row
for (0..s.kv_heads) |head| {
    const q_at: u64 = head * group * s.head_elements;    // this group's query heads
    const k_at: u64 = head * head_block;                 // this head's block
    try ops_attention.attention(
        b.attn[q_at .. q_at + group * s.head_elements],
        b.q_turned[q_at .. q_at + group * s.head_elements],
        b.gate[q_at .. q_at + group * s.head_elements],
        cache.keys[k_at .. k_at + visible],
        cache.values[k_at .. k_at + visible],
        mask[0..rows_visible],
        cache.scores[0..rows_visible],
        scale,
        width,
    );
}
```
`ops.attention` derives `kv_heads` from `k.len / (mask.len * head_elements)`, so each call sees one
KV head and `group` query heads, which its own `query_heads % kv_heads == 0` guard accepts. The
`out` postcondition assert stays.

Invariants the tests pin: row `p` of every KV head holds the mRoPE-turned key and the unturned value
of the token at position `p`; the mixer reads no row past its position; `cache.written == p + 1`
after the step at position `p`.

## 5. Template

`src/model/attention.zig:step` and `cache_token` (the existing mixer walk), and
`src/ops/attention.zig:attention` for the per-head view arithmetic the slices above reproduce.

## 6. Steps

1. `cache_positions_max` + the two new `Error` members + `Cache.from_slice`'s capacity guard.
   Check: `zig build test` green; the new capacity test refuses 2052 and accepts 2051 and 2050.
2. `cache_token`'s row index and `step`'s `position: u64` + the two position guards, with the
   attention call still reading the whole capacity. Check: `zig build test` green after the existing
   tests' position arguments are rewritten (position `0` keeps the 1-row fixtures working).
3. The per-KV-head attention call over rows `0..position`. Check: `zig build test` green -- the
   whole-capacity oracle of the existing two-row tests still matches, because there `position + 1`
   equals the capacity.
4. New tests 16-19 below; then the doc-comment sweep of the module header, `Cache`,
   `cache_elements`, `cache_token` and `step`, each claim re-checked against the finished code.
   Check: `zig fmt`, `zig build test`, `grep -c '^test ' src/model/attention.zig` up from 12.
5. `zig build`, `zig build test`, `zig fmt`, then
   `MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" 2a098a0869db049df3c614da1eaa87ee83843d33`,
   one slice per offset until the pass reaches the last mutant; then `fitness/run.sh`.
6. `app forward --check` before/after from this tree (150 s each; the before run took
   2m29.8s and wrote 214 lines, sha256 `d012c97036915f05a725676446d2d658ff70743ceb677022985f33a877e87b09`).

## 7. Tests

Existing blocks (12 today, counted with `grep -c '^test ' src/model/attention.zig` at the base) keep
their names and their oracles; only their position arguments and cache capacities change:

- "one token through one query head and one KV head" -- position `0`; every literal unchanged.
- "a position past zero turns the query and the key the cache holds" -- rewritten onto a 4-row cache
  walked to position 3, so the turned key lands in row 3 and the earlier rows hold written tokens;
  asserts the cache row 3 equals the hand `project -> rms_norm -> mrope` at position 3 and that both
  the turned query and turned key differ from their position-0 values.
- "four query heads and two KV heads, normed, turned, cached and attended" -- position `0` on a
  1-row cache; the whole-cache oracle (one call, 4 query heads, 2 KV heads) is kept as the
  independent path, so the per-head loop must answer the same 8 values.
  Revised during the build: at position `0` of a 1-row cache `head * cache.rows` and `head * width`
  differ by nothing that the answer can see, so that oracle alone leaves the per-head key offset
  unplanted. The shipped block keeps it and adds a second oracle at position `1`, one
  `ops.attention` per KV head over the two rows of that head alone, which is what pins
  `k_at = head * head_block` and `q_at`.
- "the mask reads the cache in row order, and -inf hides a row" -- positions `0` then `1`; the
  "-inf hides a row" oracle becomes attention over row 1 alone (the row the mask leaves visible).
  Revised during the build: the helper's cache holds the rows before `position` written by a filler
  token, because a step now refuses a position whose earlier rows are unwritten; and each filler
  carries a mask of its own (`0.0` up to its own position), because the mixer reads only rows
  `0..position` and `ops.attention` answers `AllKeysMasked` when every row it reads is `-inf`.
- "the turned query is the one the attention scores, over two visible rows" -- positions `0`, `1`;
  the hand attention over both rows stays, and the unturned-query comparison stays.
- "two tokens fill a two-head cache, one row per head" -- positions `0`, `1`; the same four key and
  four value slices pin `(head * rows + position) * width`.
- "a full cache, a mask of the wrong length and a short buffer refuse the token" -- the capacity
  guard takes the `CacheFull` case (position equal to the capacity), and the mask-first order is
  pinned by a call whose position is past the capacity *and* whose mask is one value too long.

New blocks:

16. `cache_positions_max` and `cache_elements` -- asserts `cache_positions_max == 2048 + 4 - 1` as
    literals, and that `Cache.from_slice` accepts 2050 and 2051 rows and refuses 2052 with
    `CapacityBeyondSelection` (the 2052 call is handed a buffer sized for 2051 rows, which pins the
    capacity guard ahead of the length guard), and 0 rows with `CacheLengthMismatch`.
17. "a token at each of four positions attends the rows written so far" -- a 4-row cache, four
    different tokens at positions 0, 1, 2, 3, each with the causal mask (0.0 up to the position,
    -inf past). After each step: `b.attn` equals a hand `ops.attention` over the first `p + 1` rows,
    whose keys and values are built by hand (project, norm, mRoPE at that token's position);
    `cache.keys` row `p` and `cache.values` row `p` equal those hand rows; `cache.written == p + 1`;
    the four answers differ from each other. This is the acceptance walk, and position 3 is the last
    the capacity allows.
    Revised during the build: "the four answers differ from each other" ships as two pairs,
    `answers[0]` against `answers[3]` and `answers[1]` against `answers[2]`, not all six pairs.
18. "the token attends rows 0 to its position and no further" -- a 2-row cache, one token at
    position 0, mask `.{ 0.0, 0.0 }` so the mask itself leaves row 1 visible. Asserts `b.attn`
    equals attention over row 0 alone, and differs from attention over both rows (row 1 zeroed):
    the negative space around `rows_visible = position + 1` in both directions.
    Revised during the build: the shipped name is "the token attends the rows up to its position and
    no further", and the both-rows attention differs from the answer by a magnitude as well as a
    `!std.mem.eql` (`@abs(both[0] - b.attn[0]) > 0.0001`).
19. "a position at the capacity, a position with a hole, and a rewind are refused" -- one fresh
    2-row cache per case: position 1 with nothing written -> `PositionOutOfOrder` (the hole, capacity
    not tripped); position 2 on a cache with nothing written -> `CacheFull` (capacity guard ahead of
    the order guard); position 2 with one row written -> `CacheFull`; position 0 after position 0 has
    been written -> `PositionOutOfOrder` (a rewind); each refusal leaves `cache.written` unchanged.
    Position 1 on a 2-row cache after one step is accepted (the boundary), pinned by test 11.
    Revised during the build: one 2-row cache is walked through the refusals rather than a fresh one
    per case, which is what lets the block assert `cache.written` unchanged across three refusals;
    and the mask-before-capacity order is pinned inside it too, a position 2 of a 2-row cache with a
    3-value mask answering `MaskLengthMismatch`.

## 8. Fitness risks

`assert_density` (gate `>= 2`) is at 2.0016835016835017 at the base (`density_asserts` 1189 over
`density_functions` 594, one assert of headroom), and `step` is where this change adds asserts: it
gains two (`rows_visible <= cache.rows and visible <= cache.keys.len`, and the score-scratch
assert). Measured after the change: `assert_density` 2.005050505050505, `density_asserts` 1191 over
`density_functions` 594. No assert was deleted.

`function-length` (gate `fn_lines_max <= 70`) is at 69 at the base, the longest function three lines
under the ceiling, and `step` is the function this change lengthens: 47 lines at the base, 66 lines
shipped, so the guard set and the per-KV-head loop stay inside the ceiling. Measured after the
change: `fn_lines_max` 69, unchanged.

`tests-never-shrink` (`tests`) 808 at the base; four new blocks in this file. Measured: 812.
`comment-ratio` 0.302 at the base against a ceiling of 0.307; the doc-comment sweep shortens rather
than adds. Measured: 0.301.
`pub-documented` 20 at the base: `cache_positions_max` is documented and `Error` members are not
`pub`, so the count cannot rise. Measured: 20.
`line-citations-never-grow` 100 at the base, and no `path:N` citation is added (the port cites file
and function only). Measured: 100. `explicit-int-sizes` (`usize_count`) 0: measured 0.
`forward-check-*`: no caller of `step` exists outside the tests, so the position-0 output bytes of
`app forward --check` cannot move. Measured: `forward_ok` 1, `forward_layers` 36,
`forward_rel_l2_layer0` unchanged at 7.8104485826178E-8, and the whole JSONL output sha256-equal to
the base run (`d012c97036915f05a725676446d2d658ff70743ceb677022985f33a877e87b09`, 214 lines both).
`golden-regen`, `citations-bad`, `symbols-bad`: `tests/golden/` untouched, every backticked name
with an underscore grepped in this tree or Strata's checkout. Measured: `golden_regen_ok` 1,
`citations_bad` 0, `symbols_bad` 0.
`mutation_ok`: 46 mutant lines changed since `2a098a0`; the two slices of
`fitness/mutate.sh` killed 44 and 2 did not compile, none survived. Every other gate of
`fitness/run.sh` passed; `loc` 44588 -> 44932, `files` 88, `functions` 737 unchanged.

```fitness-prediction
{
  "files": 88,
  "functions": 737,
  "tests": 812,
  "loc": 44932,
  "fn_lines_max": 69,
  "line_length_max": 100,
  "asserts": 1221,
  "assert_density": 2.005050505050505,
  "density_asserts": 1191,
  "density_functions": 594,
  "recursive_fns": 0,
  "usize_count": 0,
  "todo_count": 0,
  "history_refs": 0,
  "parse_errors": 0,
  "unbounded_loops": 0,
  "swallowed_errors": 0,
  "allocation_sites": 28,
  "vacuous_asserts": 0,
  "guarded_asserts": 0,
  "layer_violations": 0,
  "import_cycles": 0,
  "unlisted_areas": 0,
  "alloc_untested_files": 0,
  "fuzz_tests": 6,
  "unreferenced_files": 0,
  "unregistered_files": 0,
  "build_ok": 1,
  "test_ok": 1,
  "test_releasesafe_ok": 1,
  "doc_lines_deleted": null,
  "fmt_ok": 1,
  "dependencies": 0,
  "inspect_real_ok": 1,
  "mutation_ok": null,
  "fuzz_ok": 1,
  "fuzz_edges": 844,
  "golden_regen_ok": 1,
  "citations_bad": 0,
  "symbols_bad": 0,
  "line_citations": 100,
  "comment_ratio": 0.301,
  "pub_undocumented": 20,
  "forward_ok": 1,
  "forward_layers": 36,
  "forward_rel_l2_layer0": 7.8104485826178e-08,
  "forward_routes_matched": 3
}
```

## 9. Out of scope

No QSA indexer or selection (M7); no sliding-window or quantized cache; no paged `n_kv` growth --
the capacity is fixed at allocation. `src/ops/attention.zig` and the golden records are untouched.
`src/cli/forward.zig` stays a single-token walk and gains no cache. Multi-token batches, the
gate's own position handling, and the linear-attention state are untouched.
