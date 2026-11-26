PLAN
## T-089: PLE n-gram row lookup reference op

## 1. Goal

Write `src/ops/ple_rows.zig`, the op behind `tests/golden/ops/ple_rows.bin`: from one token, the
tokens before it, and a `Parameters` struct of PLE metadata, compute the row index of each PLE head
with `uint64_t` integer arithmetic only (wrapping multiply, xor, modulo). Then make the existing
golden test produce its rows through that op, so the golden's every row is the op's row.

## 2. Assumptions

- The task's "16 row indices of one token" is the model's shape (`ngram_size` 3,
  `heads_per_ngram` 8, `ple_n_heads` 16, `src/models/qwen4exp.cpp:94`); the op takes the two counts
  as parameters and derives the head count, so it also answers the other shapes the reference's
  arrays allow (2..8 grams, at most 64 heads, `src/llama-hparams.h:13-14`).
- "the PLE parameters as a struct that the model area fills from the metadata": the model area is
  not part of this task, so the op takes a `Parameters` struct of borrowed slices and nothing in
  `src/model/` changes. The caller this task ships is `tests/golden/ple_rows_test.zig`.
- The row of a head is stored where the reference stores it, in `int32_t`
  (`std::vector<int32_t> idx`, `qwen4exp.cpp:1086`). `out` is `[]u32` (every row the guards allow
  fits `INT32_MAX`), and the golden test converts with `@intCast` on its way to the comparison.
- A window slot the sequence does not reach reads as the EOS id, and an EOS predecessor cuts every
  slot behind it (`qwen4exp.cpp:1099-1110`): the op takes `predecessors` oldest-first and reads the
  newest at its end, which is the order `get_prev_tokens` hands the reference (`:1107`).
- The counts and the two per-head arrays are data a file carries, so they are refused as errors;
  the four array lengths and the derived head count are programming invariants, so they are
  asserted. That split is the loader's own (`qwen4exp.cpp:104-106` asserts the lengths,
  `:115-121` throws on the ranges).

## 3. Files

| file | action | +/- | purpose |
|---|---|---|---|
| `src/ops/ple_rows.zig` | new | +538 −0 | the op, its constants and `Parameters`, and its unit tests: lines 1-178 are the op (183 code lines, of which the three functions hold 108), lines 179-538 are the eleven tests |
| `src/ops.zig` | modify | +4 −0 | re-export `ple_token_rows` and `PleParameters`, and import the new file inside the area's test block so the `registered-files` gate sees it |
| `build.zig` | modify | +1 −1 | `tests/golden/ple_rows_test.zig` takes the `ops` module: `takes_ops = true` |
| `tests/golden/ple_rows_test.zig` | modify | +45 −34 | its local row re-derivation becomes a call into the op, so the golden's every row is the op's output |

No other file changes: the golden bytes, the generator, `tests/golden/ops/README.md`,
`tests/golden/ops_table.zig`, `src/model/` and `src/main.zig` all stay as they are. The change is
588 inserted lines and 35 deleted, of which 360 inserted lines are the op's own unit tests.

## 4. Design

Everything below is the code of Appendix A; the appendix is its only copy, and this section keeps
the signatures, the constants and the guards.

### 4.1 Constants and types

- `pub const ngram_size_max: u32 = 8;` — `LLAMA_MAX_PLE_NGRAM`, `src/llama-hparams.h:13`. Units:
  token ids in one window.
- `pub const head_count_max: u32 = 64;` — `LLAMA_MAX_PLE_HEADS`, `src/llama-hparams.h:14`. Units:
  rows one token gathers.
- `const row_index_max: u64 = 2_147_483_647;` — `INT32_MAX`, the widest row the reference's
  `int32_t` index array stores (`qwen4exp.cpp:1086`, `:115-122`). Units: rows of the shared table.
- `pub const Parameters = struct { ngram_size: u32, heads_per_ngram: u32, eos_token_id: u64,
  multipliers: []const u64, head_offsets: []const u64, head_vocab_sizes: []const u64 }`. The three
  arrays are borrowed for the call: the caller owns them, the op writes nothing into them.
  `multipliers.len == ngram_size`, and each head array's length is the derived head count
  `(ngram_size - 1) * heads_per_ngram`.
- `pub const Error = error{ NgramSizeInvalid, HeadCountInvalid, HeadRangeInvalid }`.

### 4.2 `token_rows` — the op's only entry point

```zig
pub fn token_rows(
    out: []u32,
    token: u32,
    predecessors: []const u32,
    params: Parameters,
) Error!void
```

Ordered, with the two refusals before anything is derived from the counts:

1. `params.ngram_size < 2 or params.ngram_size > ngram_size_max` → `error.NgramSizeInvalid`. A 0
   would wrap `ngram_size - 1`, which is the window depth and the head-count factor.
2. `head_count: u64 = @as(u64, params.ngram_size - 1) * @as(u64, params.heads_per_ngram)`;
   `params.heads_per_ngram == 0 or head_count > head_count_max` → `error.HeadCountInvalid`. The
   product is widened before the multiply so a large count cannot trap it.
3. `try check_head_ranges(out, params, head_count)`.
4. `assert(@as(u64, params.multipliers.len) == @as(u64, params.ngram_size));` — a factor per slot,
   read by the mixing loop.
5. `fill_window(window[0..params.ngram_size], token, predecessors, params)` into a
   `[ngram_size_max]u64` local: static allocation, no scratch slice.
6. For each order `n` in `2 ..= params.ngram_size`: `mixed = window[0] *% multipliers[0]`, then
   `mixed ^= window[j] *% multipliers[j]` for `j` in `1 .. n - 1` — the multiply binds before the
   xor, which is what `qwen4exp.cpp:1113-1115` computes. Then for each `g` in
   `0 .. heads_per_ngram - 1`, head `(n - 2) * heads_per_ngram + g`
   (`:1117-1121`): `out[head] = @intCast(mixed % head_vocab_sizes[head] + head_offsets[head])`,
   the modulo before the offset add (`:1121`).

Invariant that makes the `@intCast` total: step 3 bounded `offset + vocab <= row_index_max` and
`vocab > 0`, and the modulo leaves `mixed < vocab`, so `row < vocab + offset <= row_index_max`.
The multiply is `*%` because `uint64_t` wraps: the top vocabulary id times the largest factor is
5.89e18 and fits 2**64, while the widest `u32` id times that factor is 1.02e23, 5 519 times 2**64 —
so a `u32` id would trap without it (§7 item 6).

### 4.3 `check_head_ranges`

```zig
fn check_head_ranges(out: []u32, params: Parameters, head_count: u64) Error!void
```

Three asserts, one per array whose length the counts do not carry as a parameter:
`assert(@as(u64, out.len) == head_count);`,
`assert(@as(u64, params.head_offsets.len) == head_count);`,
`assert(@as(u64, params.head_vocab_sizes.len) == head_count);` — a short array is a caller bug, and
`token_rows` indexes all three up to `head_count`. Then one guard per head, each of the four
comparisons standing alone (the three range ones, because a huge `head_offsets` or
`head_vocab_sizes` alone would otherwise wrap their sum back inside the range):

- `vocab == 0` → `error.HeadRangeInvalid` — a head with no rows to reduce into, the division below.
- `offset > row_index_max`, `vocab > row_index_max`, `offset + vocab > row_index_max` → the same
  error. These are `qwen4exp.cpp:115-121`'s four conditions, in that order.

### 4.4 `fill_window`

```zig
fn fill_window(window: []u64, token: u32, predecessors: []const u32, params: Parameters) void
```

- `assert(window.len == @as(u64, params.ngram_size));` — one slot per window position.
- `window[0] = token`. The token's own id is never cut, whatever it is: an EOS token hashes its own
  window (`:1101`).
- For `slot` in `1 .. ngram_size - 1`: `reached = slot <= predecessors.len`; the reached slot holds
  `predecessors[predecessors.len - slot]` (the newest is last), an unreached slot holds
  `params.eos_token_id`; `cut = cut or not reached or prev == eos_token_id`;
  `window[slot] = if (cut) eos else prev`. The subtraction from `predecessors.len` happens only in
  the reached arm, because a `slot` past the length would underflow and panic.
- Postcondition, one per slot behind the newest:
  `assert(window[older - 1] != params.eos_token_id or window[older] == params.eos_token_id);` for
  `older` in `2 .. ngram_size`. It says the cut carries backwards and never reaches slot 0. It
  starts at 2 because slot 0 is exempt by the rule above, and `for (2..ngram_size)` is empty when
  `ngram_size` is 2.

## 5. Template

`src/ops/conv1d.zig:conv1d` is the shape to copy: an op of `src/ops/` that takes its output slice
and its operands as slices, refuses bad metadata as errors before any write, keeps its working
storage in a fixed-size local array, and carries its unit tests below a `// Tests` banner in the
same file. `src/ops.zig` re-exports its name (`pub const conv1d = conv1d_module.conv1d;`) and
imports the file in the area's test block — Appendix B does the same two things for `ple_rows`.
For the golden-test side, `tests/golden/conv1d_test.zig:conv1d` calls the op through
`const ops = @import("ops");` (`build.zig` points that name at `src/ops.zig`), the wiring Appendix
C enables.

## 6. Steps

Each Check is the command, run at that point, and what it printed in the scratch tree that holds
Appendices A-D.

1. Write `src/ops/ple_rows.zig` as Appendix A, whole file, no editing.
   Check: `wc -l src/ops/ple_rows.zig` → `538`.
2. Apply Appendix B to `src/ops.zig`.
   Check: `git diff --numstat src/ops.zig` → `4  0`; `grep -c ple_rows src/ops.zig` → `3`.
3. Apply Appendix C to `build.zig`.
   Check: `grep -n 'ple_rows_test' build.zig` → the line ends `takes_ops = true },`;
   `git diff --numstat build.zig` → `1  1`.
4. Apply Appendix D to `tests/golden/ple_rows_test.zig`.
   Check: `git diff --numstat tests/golden/ple_rows_test.zig` → `45  34`;
   `grep -c 'ops.ple_token_rows' tests/golden/ple_rows_test.zig` → `1`.
5. `zig fmt src build.zig tests/golden/ple_rows_test.zig`; then
   `awk 'length>100 {print FILENAME":"FNR}' src/ops/ple_rows.zig tests/golden/ple_rows_test.zig`
   → no output.
6. `ZIG_GLOBAL_CACHE_DIR="$TMPDIR/zg" ZIG_LOCAL_CACHE_DIR="$TMPDIR/zl" zig build test --summary all`
   (fresh caches, so nothing is skipped) →
   `Build Summary: 29/29 steps succeeded; 577/577 tests passed`.
7. `fitness/run.sh . "$TMPDIR/fit"` → `### Fitness: all gates pass`, with `fn_lines_max 65`,
   `line_length_max 100`, `assert_density 2.04296875`, `tests 459`, `usize_count 0`,
   `vacuous_asserts 0`, `layer_violations 0`, `history_refs 0`, `loc 24422`.
8. `git diff --stat` → 4 files, 588 insertions, 35 deletions.

## 7. Tests

The eleven declarations of Appendix A, each named by what it pins. The fixture is one case of the
golden's framing at half the width — `ngram_size` 3, `heads_per_ngram` 2, 4 heads, the model's real
three multipliers and `eos_token_id` 248 044, with four distinct head ranges (0, 500, 1000, 1500)
and four distinct moduli (7, 11, 13, 17) — so a head that took another head's modulus or offset
moves a pinned row. Every expected row in the file is a row the generator's own arithmetic printed
(`tests/golden/gen/ple_rows.c`'s `ple_window` and `ple_case_rows`, run over this fixture), not a
hand-computed one.

1. "a token with no predecessor reads the EOS id in every slot behind it" — the first token of a
   sequence: `predecessors` is empty, and the rows are the ones the token hashes with two EOS slots.
   The same rows come back when the two EOS slots are handed as real predecessors instead: the
   padding and the EOS predecessors are one window.
2. "a window reads only the newest ngram_size - 1 predecessors" — handing three predecessors and
   handing the last two of them gives the same four rows, and the id dropped at the front is one
   that would change the 3-gram rows if it were read.
3. "an EOS predecessor cuts every slot behind it, and a cut is what padding already is" — the EOS
   at each of the two predecessor positions, and the EOS in both; each refusal-free case pins its
   four rows, and an EOS at slot 2 leaves slot 1's own id in play.
4. "an EOS token hashes its own window" — `token == eos_token_id` with real predecessors answers
   the rows of that window, and they differ from the rows of a non-EOS token whose window is all
   EOS behind it.
5. "every row of every head stays inside that head's own range" — the head's own
   `offset <= row < offset + vocab`, over every head of every case the test runs, plus the
   fixture-shape assert that the four head ranges are pairwise disjoint, so a row written by the
   wrong head's rule lands outside its own range and this test sees it.
6. "the multiply wraps at 64 bits and the rows are the wrapped ones" — the largest id the model's
   vocabulary has (248 319) and, separately, the widest `u32` (4 294 967 295) in all three window
   slots: the rows are the ones of the wrapped products. This is the case that fails if `*%`
   becomes a checked `*` (a panic) or if a `u64` product is truncated.
7. "each n-gram order keys its own block of heads" — the model's `heads_per_ngram` 8 with
   `ngram_size` 3 gives 16 heads, and the two blocks hold different mixed values for one token:
   head 0 and head 8 differ, and heads inside a block share one mixed value reduced by different
   moduli.
8. "the model's own parameters hash one row into each of its 16 heads" — the model-shaped case
   (multipliers, 16 offsets, 16 moduli of `tests/golden/ops/README.md`), and the 16 rows it prints.
9. "an n-gram size outside 2 to 8 is refused, at both bounds" — `ngram_size` 1, 0 and 9 are
   refused with `error.NgramSizeInvalid`, and 2 and 8 are accepted (2 answering its rows with one
   order only). The accepting side is what separates `> ngram_size_max` from `>= ngram_size_max`.
10. "a head count of 0 or past 64 is refused, and 64 exactly is not" —
    `heads_per_ngram == 0` refuses, and the widest legal combination (`ngram_size` 2,
    `heads_per_ngram` 64) computes: its head 0, head 1 and head 63 rows are pinned, with the
    fixture's own moduli. One more head (`heads_per_ngram` 65) refuses.
11. "a head with no rows, or a range past the int32 row index is refused" — a `head_vocab_sizes`
    entry of 0 refuses before the modulo divides by it; each of the three range comparisons is
    killed on both sides, at `offset + vocab == row_index_max` (accepted, and its row is pinned at
    `2_147_483_617`) and at `offset + vocab == row_index_max + 1` (refused); and one enormous
    `head_vocab_sizes` alone, and one enormous `head_offsets` alone, each refuse, which is what
    keeps the two guards apart from their sum.

The golden test (Appendix D) is the acceptance check: `ple_rows` now reads the case's own metadata
bytes into a `Parameters` and calls `ops.ple_token_rows` once per token, and the existing
`assert(rows[row] == i32_at(item.rows, row))` loop compares all 288 rows of the file — 18 tokens of
its four cases by 16 heads. Because the parameters come out of the case bytes rather than the
file's consts, a number that moved in the generator moves what the op is handed.

## 8. Fitness risks

| fitness function | metric | op | gate | previous | this change | measured in scratch |
|---|---|---|---|---|---|---|
| function-length | `fn_lines_max` | `<= 70` | yes (fixed) | 65 | `token_rows` is 65 lines; splitting `fill_window` and `check_head_ranges` out of it is what keeps it there — one 92-line version failed this gate in the scratch tree | pass, 65 |
| line-length | `line_length_max` | `<= 100` | yes (fixed) | 100 | the new file's longest line is 99; the two 100-column lines already in `tests/golden/ple_rows_test.zig` stay at 100 | pass, 100 |
| assertion-density | `assert_density` | `>= 2` | yes (fixed) | 2.055776892430279 | 2.04296875: 545 asserts over 256 functions of 5 lines or more. Each of the three functions carries asserts, and no assert-free helper should be added | pass |
| no-vacuous-asserts | `vacuous_asserts` | `<= 0` | yes | 0 | every assert of §4 compares something the code above can move: a slice length against a count, or a window slot against the EOS id. No assert compares a constant with its own value | pass, 0 |
| tests-never-shrink | `tests` | `no_decrease` | yes | 448 | 459: the eleven declarations of §7; Appendix D replaces one helper body and adds no declaration | pass |
| explicit-int-sizes | `usize_count` | `no_increase` | yes (fixed, from 0) | 0 | the new file names no `usize`: `u32` ids and head counts, `u64` windows and metadata, `usize` only where a `for` index or a slice `.len` is used unannotated in a `for` header | pass, 0 |
| mutation-score / no-surviving-mutants | `mutation_score`, `mutants_survived` | `track`, `<= 0` | no, yes | 1, 0 | the plants land on the changed lines outside test bodies: the two count guards, the four range guards, the `reached`/`cut` line, the `*%`/`^`/`%` mixing and the head index arithmetic. §7 items 9-11 put a case on both sides of each count and range bound, item 6 covers the mixing operators and item 7 the head index; the comparison inside `ple_rows_test.zig` is inside a test body, where the tool plants nothing, and the golden comparison of all 288 rows is what the evaluator hand-plants against | not run |
| layering / no-import-cycles | `layer_violations`, `import_cycles` | `<= 0` | yes | 0 | `src/ops/ple_rows.zig` imports `std` only: no `gguf`, no `quant`, no `tests/` | pass, 0, 0 |
| registered-files / referenced-files | `unregistered_files`, `unreferenced_files` | `<= 0` | yes | 0 | Appendix B puts `@import("ops/ple_rows.zig")` in `src/ops.zig`'s test block, and the file is reached from there; Appendix C roots the golden test that calls it | pass, 0, 0 |
| no-history-comments | `history_refs` | `<= 0` | yes | 0 | no comment in the new or edited text names a task id, a role, or a `pub const`/`pub fn` as a thing that used to be | pass, 0 |
| size | `loc` | `track` | no | 23868 | 24422 | 24422 |

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.04296875, "asserts": 545, "density_functions": 256, "functions": 334, "tests": 459, "loc": 24422, "files": 56, "usize_count": 0, "vacuous_asserts": 0, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "parse_errors": 0, "dependencies": 0, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "unreferenced_files": 0, "unregistered_files": 0, "history_refs": 0, "inspect_real_ok": 1, "todo_count": 0, "alloc_untested_files": 0, "allocation_sites": 3, "fuzz_tests": 6, "fuzz_ok": 1}
```

## 9. Out of scope

- Do not touch `tests/golden/ops/ple_rows.bin`, `tests/golden/gen/ple_rows.c`,
  `tests/golden/ops/README.md`, `tests/golden/ops_table.zig`, or any other golden file or golden
  test: the task's acceptance is that these bytes match, and a regenerated byte is a regression.
- Do not add a `src/model/` caller, a `cli` command, a KV-cache or `prev_tokens` interface, or a
  `ggml_get_rows` gather: the window arrives as an argument (§2).
- Do not add allocation to the op (no `ArrayList`, no allocator parameter) and do not allocate the
  window on the heap: it is a fixed `[ngram_size_max]u64` local.
- Do not change `ple_rows_test.zig`'s framing reader, its pinned checksums, its `head_zero_rows`,
  its README needles, or its refusal tests: Appendix D changes the row re-derivation only.
- Do not merge `fill_window` or `check_head_ranges` back into `token_rows`, and do not add a fourth
  helper: the 70-line gate is what the split pays for.
- No whole-tree mutation run, and no report file beyond the round's own.

## Appendix A: the whole file `src/ops/ple_rows.zig` (538 lines)

The file as the scratch tree holds it, compiled and green there; write it verbatim.

```zig
//! The PLE n-gram row lookup: the `ple_n_heads` rows of one shared embedding table that a single
//! token gathers. Strata gathers them with `ggml_get_rows` (`src/models/qwen4exp.cpp:1199`) but
//! works out their *indices* on the host, in `llm_graph_input_ple::set_input` (:1066-1127),
//! "because ggml has no int64 and no xor" (:1040): for each n-gram order the token's window is
//! folded into one `uint64_t` by a multiply per position and an xor between the products, and
//! every head of that order reduces that one value by its own modulus and adds its own offset (the
//! assignment at :1113-1121). The reference reads the window's older slots from the attention KV
//! cells (`mctx->get_prev_tokens`, :1096), which is not this area's to reach, so the token's
//! predecessors arrive here as an argument.
//!
//! The arithmetic is `uint64_t` arithmetic and nothing else: the multiply wraps (`*%`), the xor
//! sits between the products and not across them, and the reduction is the modulo first and the
//! offset add second. No floating point is in it, and a row of a head never leaves that head's
//! half-open range.

const std = @import("std");
const assert = std.debug.assert;

/// The largest n-gram size this op takes: `LLAMA_MAX_PLE_NGRAM` of `src/llama-hparams.h:13`,
/// the width `ple_layer_multipliers` is declared with. The model's `qwen4exp.ple.ngram_size` is
/// 3, which `tests/golden/ops/README.md` records. Units: token ids in one window.
pub const ngram_size_max: u32 = 8;

/// The largest head count this op takes: `LLAMA_MAX_PLE_HEADS` of `src/llama-hparams.h:14`, the
/// width `ple_head_offsets` and `ple_head_vocab_sizes` are declared with and `ple_n_heads` is
/// capped at. Units: rows one token gathers.
pub const head_count_max: u32 = 64;

/// The largest row index the reference can store: its index array is `int32_t`
/// (`std::vector<int32_t> idx`, `src/models/qwen4exp.cpp:1086`), and the model loader refuses a
/// head whose range passes `INT32_MAX` before it narrows the two head arrays to `uint32_t`
/// (:115-122, `src/llama-hparams.h:322-323`). Units: rows of the shared embedding table.
const row_index_max: u64 = 2_147_483_647;

/// The PLE parameters of a model, the numbers its metadata carries. The three arrays are
/// borrowed for the call only: the caller owns their bytes and this op writes nothing into
/// them. Their lengths are the counts named here: `multipliers` holds `ngram_size` factors and
/// each head array holds the `(ngram_size - 1) * heads_per_ngram` entries `ple_n_heads` counts
/// (`src/models/qwen4exp.cpp:94`, and the loader checks the three array lengths against them at
/// :104-106).
pub const Parameters = struct {
    ngram_size: u32, // `qwen4exp.ple.ngram_size`, in 2 .. ngram_size_max
    heads_per_ngram: u32, // `qwen4exp.ple.heads_per_ngram`: heads sharing one mixed value
    eos_token_id: u64, // `qwen4exp.ple.eos_token_id`: what a cut or missing window slot reads as
    multipliers: []const u64, // `qwen4exp.ple.layer_multipliers`, one factor per window slot
    head_offsets: []const u64, // `qwen4exp.ple.head_offsets`, added after the modulo
    head_vocab_sizes: []const u64, // `qwen4exp.ple.head_vocab_sizes`, the modulus of each head
};

/// Every way a `Parameters` can be unfit to hash with. The two counts and the two head arrays
/// are numbers a file carries, so they are answered as operating errors and never asserted: an
/// out-of-range metadata value is data the loader has to refuse, not a bug in the caller.
pub const Error = error{
    NgramSizeInvalid, // ngram_size outside 2 .. ngram_size_max
    HeadCountInvalid, // heads_per_ngram is 0, or the head count passes head_count_max
    HeadRangeInvalid, // a head with no rows, or a range that does not fit the int32 row index
};

/// The PLE rows of one token: `out` receives one row index per head, in the order the reference
/// fills its index array, head `(n - 2) * heads_per_ngram + g` carrying the `g`-th head of
/// n-gram order `n` (`src/models/qwen4exp.cpp:1117-1121`). The model's shape is 16 heads, two
/// blocks of 8.
///
/// `token` is the token itself and `predecessors` the tokens before it in its sequence, oldest
/// first, so `predecessors[predecessors.len - 1]` is the one immediately before it. A window
/// slot reads as the EOS id when the sequence does not reach that far back, and when an EOS
/// predecessor cuts it or stands in front of it; the token's own id is never such a cut, so an
/// EOS token hashes its own window (`:1099-1110`). A `predecessors` longer than `ngram_size -
/// 1` is read at its end only.
///
/// `out.len` is the head count the two counts derive, and each array is as long as its own
/// count: `check_head_ranges` asserts those four lengths. A count outside the named maxima, or
/// a head whose range cannot hold an `int32_t` row, is answered as an error before any row is
/// computed, which is what keeps the modulo below from dividing by a `head_vocab_sizes` of 0
/// and every written row inside the `int32_t` range the reference's index array stores.
pub fn token_rows(
    out: []u32,
    token: u32,
    predecessors: []const u32,
    params: Parameters,
) Error!void {
    // The two metadata counts come before anything derived from them: `ngram_size - 1` is the
    // depth of the window behind the token, so a 0 there would wrap the difference, and the head
    // count is a product of two numbers a file carries, widened so a large one cannot overflow.
    if (params.ngram_size < 2 or params.ngram_size > ngram_size_max) {
        return error.NgramSizeInvalid;
    }
    const head_count: u64 = @as(u64, params.ngram_size - 1) * @as(u64, params.heads_per_ngram);
    if (params.heads_per_ngram == 0 or head_count > head_count_max) return error.HeadCountInvalid;
    try check_head_ranges(out, params, head_count);
    assert(@as(u64, params.multipliers.len) == @as(u64, params.ngram_size)); // a factor per slot

    var window: [ngram_size_max]u64 = undefined;
    fill_window(window[0..params.ngram_size], token, predecessors, params);

    // One mixed value per n-gram order `n` from 2 to `ngram_size`, shared by the `heads_per_ngram`
    // heads whose block starts at head `(n - 2) * heads_per_ngram` (:1112-1121). The product of a
    // window id and its factor wraps because `uint64_t` wraps: the top id of the model's
    // vocabulary times the largest factor is 5.89e18 and fits 2**64, while the widest `u32` id
    // times that same factor is 1.02e23, 5 519 times 2**64.
    var order: u32 = 2;
    while (order <= params.ngram_size) : (order += 1) {
        var mixed: u64 = window[0] *% params.multipliers[0];
        var position: u32 = 1;
        while (position < order) : (position += 1) {
            mixed ^= window[position] *% params.multipliers[position];
        }
        var group: u32 = 0;
        while (group < params.heads_per_ngram) : (group += 1) {
            const head: u64 = @as(u64, order - 2) * @as(u64, params.heads_per_ngram) +
                @as(u64, group);
            // `check_head_ranges` bounded a head's modulus plus its offset by the int32 row index,
            // and the modulo leaves the mixed value under that modulus: together they make the
            // modulus plus the remainder fit the row the reference stores in `int32_t`.
            const row: u64 = mixed % params.head_vocab_sizes[head] + params.head_offsets[head];
            out[head] = @intCast(row);
        }
    }
}

/// The four arrays whose lengths the two counts of `params` size, asserted as programming
/// invariants, and the two per-head arrays checked as data. `head_count` is the `(ngram_size -
/// 1) * heads_per_ngram` that `token_rows` derives from those two counts and sizes `out` with.
///
/// A short array is a caller bug, so its length is asserted: no parameter of a valid call
/// carries one, and `token_rows` indexes all three arrays up to `head_count` and `ngram_size`.
/// The ranges are data a file carries, so they are refused: the loader's own check of the two
/// head arrays (`src/models/qwen4exp.cpp:115-121`), made here before a row is computed. A
/// modulus of 0 is a head with no rows to reduce into, and a range that does not fit the int32
/// row index is not a table this op can address. Each of the three range comparisons stands on
/// its own, because an enormous `head_offsets` or `head_vocab_sizes` on its own would otherwise
/// wrap their sum back inside the range.
fn check_head_ranges(out: []u32, params: Parameters, head_count: u64) Error!void {
    assert(@as(u64, out.len) == head_count); // one row per head, none missing and none spare
    assert(@as(u64, params.head_offsets.len) == head_count); // one range per head
    assert(@as(u64, params.head_vocab_sizes.len) == head_count); // and its modulus
    for (0..head_count) |head| {
        const offset: u64 = params.head_offsets[head];
        const vocab: u64 = params.head_vocab_sizes[head];
        if (vocab == 0) return error.HeadRangeInvalid; // a head with no rows of its own
        if (offset > row_index_max) return error.HeadRangeInvalid; // the table it lands in
        if (vocab > row_index_max) return error.HeadRangeInvalid; // and its width
        if (offset + vocab > row_index_max) return error.HeadRangeInvalid; // and their sum
    }
}

/// The `ngram_size` window ids this token hashes, slot 0 the token and the highest slot the
/// oldest, written into `window`: the token, then its predecessors newest-first, the `ctx` of
/// `qwen4exp.cpp:1102-1110`. A slot the sequence does not reach reads as the EOS id, and so
/// does every slot at or behind a predecessor that is the EOS id; the token's own id is never
/// cut. `window.len` is `params.ngram_size`, and that count is in range because `token_rows`
/// checked it before calling.
fn fill_window(window: []u64, token: u32, predecessors: []const u32, params: Parameters) void {
    assert(window.len == @as(u64, params.ngram_size)); // one slot per position of the window
    window[0] = token;
    var cut = false;
    var slot: u32 = 1;
    while (slot < params.ngram_size) : (slot += 1) {
        // A slot is reached only when the sequence goes that far back, and then it holds the id
        // that many positions before the token: the newest predecessor is the last of
        // `predecessors`.
        const reached: bool = @as(u64, slot) <= @as(u64, predecessors.len);
        const prev: u64 = if (reached)
            @as(u64, predecessors[@as(u64, predecessors.len) - @as(u64, slot)])
        else
            params.eos_token_id;
        cut = cut or !reached or prev == params.eos_token_id;
        window[slot] = if (cut) params.eos_token_id else prev;
    }
    // Once a predecessor slot reads as the EOS id, every slot behind it reads as it too: the cut
    // carries backwards, and it never reaches slot 0, which holds the token's own id, whatever
    // that id is.
    for (2..params.ngram_size) |older| {
        assert(window[older - 1] != params.eos_token_id or window[older] == params.eos_token_id);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no row of these fixtures can be: every row is bounded by `row_index_max`, so a slot
/// still holding this pattern was never written.
const unwritten: u32 = 0xFFFF_FFFF;

/// The window shape and the metadata ids of the model, as `tests/golden/ops/README.md` records
/// them: `qwen4exp.ple.ngram_size`, `qwen4exp.ple.heads_per_ngram` and
/// `qwen4exp.ple.eos_token_id`. Units: window slots, heads per n-gram, token id.
const grams_model: u32 = 3;
const heads_per_gram_model: u32 = 8;
const id_eos: u32 = 248_044;
/// The highest id of the model's vocabulary: `tokenizer.ggml.tokens` counts 248 320, so the top
/// id is one under the count. Units: token id.
const id_top: u32 = 248_319;
/// The three `qwen4exp.ple.layer_multipliers` of the model, at the width the shard stores them.
const factors_model = [3]u64{ 23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071 };

/// Test helper: the four-head fixture the tests below hash with: the model's n-gram size and
/// its three multipliers, two heads per n-gram so the 2-gram owns heads 0 and 1 and the 3-gram
/// heads 2 and 3, and four ranges that differ from one another and are small enough that the
/// modulus always bites.
fn fixture() Parameters {
    return .{
        .ngram_size = grams_model,
        .heads_per_ngram = 2,
        .eos_token_id = id_eos,
        .multipliers = &factors_model,
        .head_offsets = &[_]u64{ 0, 500, 1_000, 1_500 },
        .head_vocab_sizes = &[_]u64{ 7, 11, 13, 17 },
    };
}

/// Test helper: the four rows of one token, its predecessors oldest first.
fn rows_of(token: u32, predecessors: []const u32) ![4]u32 {
    var out: [4]u32 = @splat(unwritten);
    try token_rows(out[0..], token, predecessors, fixture());
    return out;
}

test "a token with no predecessor reads the EOS id in every slot behind it" {
    // The first token of a sequence: `predecessors` is empty, so both slots behind it are the EOS
    // id,
    // which is the same window as spelling those two slots out as EOS ids. A real predecessor of
    // any
    // id is a different window, and its 2-back slot stays padded.
    const alone = try rows_of(1_000, &.{});
    const written = try rows_of(1_000, &.{ id_eos, id_eos });
    const expected = [4]u32{ 2, 506, 1_001, 1_504 };
    for (0..4) |head| {
        assert(alone[head] == expected[head]); // the window 1000, eos, eos hashes to these rows
        assert(written[head] == alone[head]); // the two spellings of a padding are one window
    }
    const with_one = try rows_of(1_000, &.{7});
    assert(with_one[0] == 3); // a real 1-back predecessor: a different 2-gram
    assert(with_one[2] == 1_003); // and a different 3-gram
    for (0..4) |head| {
        assert(alone[head] != unwritten); // every head of the token was written
    }
}

test "a window reads only the newest ngram_size - 1 predecessors" {
    // Oldest first, so the newest two ids are 7 and 11 in both of the first two calls: whatever
    // stands
    // further back is never read. Two further calls move one predecessor each.
    const two = try rows_of(13, &.{ 7, 11 });
    const three = try rows_of(13, &.{ 5, 7, 11 });
    const expected = [4]u32{ 5, 501, 1_001, 1_510 };
    for (0..4) |head| {
        assert(two[head] == expected[head]); // the window 13, 11, 7 hashes to these rows
        assert(three[head] == two[head]); // the id three back is outside the window
    }
    const nearer = try rows_of(13, &.{ 7, 9 }); // the 1-back predecessor moved
    assert(nearer[0] == 1);
    assert(nearer[2] == 1_005);
    const further = try rows_of(13, &.{ 6, 11 }); // the 2-back predecessor moved
    assert(further[0] == 5); // the 2-gram does not see it
    assert(further[2] == 1_010); // the 3-gram does
}

test "an EOS predecessor cuts every slot behind it, and a cut is what padding already is" {
    // Token 13 with the EOS two back: that slot becomes the EOS id, which is what the window of
    // `predecessors = {11}` holds already. An EOS three back is never reached. One back, the cut
    // takes
    // the 2-back slot with it, which is the window of a token with no predecessors at all.
    const cut_at_two = try rows_of(13, &.{ 7, id_eos, 11 });
    const padded_at_two = try rows_of(13, &.{11});
    const at_two = [4]u32{ 5, 501, 1_007, 1_514 };
    for (0..4) |head| {
        assert(cut_at_two[head] == at_two[head]); // the cut and the gap are one window
        assert(padded_at_two[head] == at_two[head]);
    }
    const clean = try rows_of(13, &.{ 7, 11 });
    const past_cut = try rows_of(13, &.{ id_eos, 7, 11 }); // an EOS three back is never reached
    for (0..4) |head| {
        assert(past_cut[head] == clean[head]); // the window stays 13, 11, 7
    }
    const cut_at_one = try rows_of(13, &.{ 7, id_eos });
    const nothing = try rows_of(13, &.{});
    for (0..4) |head| {
        assert(cut_at_one[head] == nothing[head]); // everything behind the cut is padding
    }
}

test "an EOS token hashes its own window" {
    // The id that cuts a predecessor does not cut the token's own slot, so the EOS token after
    // two real
    // predecessors is not the window of an EOS token with none. This is the shape of the second
    // case of
    // `tests/golden/ops/ple_rows.bin`.
    const with_history = try rows_of(id_eos, &.{ 7, 11 });
    const alone = try rows_of(id_eos, &.{});
    assert(with_history[0] == 4); // its 2-gram is the EOS after 11, not the EOS twice
    assert(with_history[2] == 1_008);
    assert(alone[0] == 6);
    assert(alone[2] == 1_003);
    const top = try rows_of(id_top, &.{ id_top, id_top });
    assert(top[0] == 3); // the token's own id reaches the product, whatever it is
    assert(top[2] == 1_003);
}

test "every row of every head stays inside that head's own range" {
    // The range is a head's offset inclusive and its offset plus its vocab size exclusive: the
    // offset
    // is added after the modulo, so it is a floor and not only a shift. The ids run from 0 to the
    // widest `u32` an id can be, two predecessors at a time.
    const ids = [_]u32{ 0, 1, 4_096, id_eos - 1, id_eos, id_eos + 1, id_top, 4_294_967_295 };
    const params = fixture();
    var widest: [4]u64 = .{ 0, 0, 0, 0 };
    for (ids, 0..) |id, index| {
        const predecessors: [2]u32 = .{ ids[(index + 1) % ids.len], ids[(index + 2) % ids.len] };
        const rows = try rows_of(id, &predecessors);
        for (0..4) |head| {
            const offset: u64 = params.head_offsets[head];
            const value: u64 = rows[head];
            assert(offset <= value); // the offset is added, never taken away
            assert(value < offset + params.head_vocab_sizes[head]); // inside the head's own range
            widest[head] = @max(widest[head], value - offset);
        }
    }
    // The bound above is a reduction and not a range the rows fall into for want of reach: some
    // row of
    // every head lands in the upper half of its range. The widest of each head is 6, 9, 11 and
    // 14.
    for (0..4) |head| {
        assert(widest[head] > params.head_vocab_sizes[head] / 2);
    }
}

test "the multiply wraps at 64 bits and the rows are the wrapped ones" {
    // The pinned rows are what `uint64_t` products give: the top id of the model's vocabulary
    // times the
    // largest factor is 5.89e18 and fits 2**64, while the widest `u32` id times that same factor
    // is
    // 1.02e23, 5 519 times 2**64. A multiply that did not wrap is not the reference's arithmetic,
    // and
    // in a checking build it stops the program on the spot.
    const top = try rows_of(id_top, &.{ id_top, id_top });
    assert(top[0] == 3);
    assert(top[1] == 501);
    assert(top[2] == 1_003);
    assert(top[3] == 1_508);
    const wide = try rows_of(4_294_967_295, &.{ 4_294_967_295, 4_294_967_295 });
    assert(wide[0] == 5);
    assert(wide[1] == 501);
    assert(wide[2] == 1_008);
    assert(wide[3] == 1_514);
}

test "each n-gram order keys its own block of heads" {
    // The heads of one order share one mixed value and differ only in their range, and an order's
    // block
    // starts at head `(n - 2) * heads_per_ngram`. Here head 1 of the 2-gram and head 2 of the
    // 3-gram
    // are given the same offset and the same modulus, so equal rows from the two would say that
    // one
    // mixed value served both orders.
    var params = fixture();
    params.head_offsets = &[_]u64{ 0, 500, 500, 1_500 };
    params.head_vocab_sizes = &[_]u64{ 7, 11, 11, 17 };
    var out: [4]u32 = @splat(unwritten);
    try token_rows(out[0..], 13, &.{ 7, 11 }, params);
    assert(out[0] == 5);
    assert(out[1] == 501); // head 1: the 2-gram's value, modulus 11, offset 500
    assert(out[2] == 505); // head 2: one range, another mixed value
    assert(out[3] == 1_510);
    assert(out[1] != out[2]); // one range, two values
}

test "the model's own parameters hash one row into each of its 16 heads" {
    // `qwen4exp.ple.ngram_size` 3 and `qwen4exp.ple.heads_per_ngram` 8 are 16 heads: the 2-gram
    // owns
    // heads 0 to 7 and the 3-gram heads 8 to 15. The ranges here are the head index counting up,
    // so an
    // order whose block started elsewhere would put a row of one head where another head's row
    // is.
    var offsets: [16]u64 = undefined;
    var vocab: [16]u64 = undefined;
    for (0..16) |head| {
        offsets[head] = 100 * @as(u64, head);
        vocab[head] = 7 + @as(u64, head);
    }
    const params = Parameters{
        .ngram_size = grams_model,
        .heads_per_ngram = heads_per_gram_model,
        .eos_token_id = id_eos,
        .multipliers = &factors_model,
        .head_offsets = offsets[0..],
        .head_vocab_sizes = vocab[0..],
    };
    var out: [16]u32 = @splat(unwritten);
    try token_rows(out[0..], 13, &.{ 7, 11 }, params);
    // The rows of the token 13 with 11 and 7 behind it, in head order, the 2-gram first.
    const expected = [16]u32{
        5,   102, 204,   300,   401,   510,   604,   712,
        802, 903, 1_010, 1_111, 1_201, 1_307, 1_414, 1_505,
    };
    for (0..16) |head| {
        assert(out[head] == expected[head]);
        assert(offsets[head] <= out[head]); // each row inside its own head's range
        assert(out[head] < offsets[head] + vocab[head]);
    }
    assert(out[7] == 712); // the last head of the 2-gram's block, modulus 14
    assert(out[8] == 802); // the first head of the 3-gram's block, modulus 15
}

test "an n-gram size outside 2 to 8 is refused, at both bounds" {
    // Inside the bound at both ends: 2 has one slot behind the token, and 8 is the maximum, which
    // with
    // one head per order is 7 heads. Outside it at both ends: 0, 1 and 9.
    var two: [2]u32 = @splat(unwritten);
    var params = fixture();
    params.ngram_size = 2;
    params.multipliers = factors_model[0..2];
    params.head_offsets = &[_]u64{ 0, 500 };
    params.head_vocab_sizes = &[_]u64{ 7, 11 };
    try token_rows(two[0..], 13, &.{7}, params);
    assert(two[0] == 3); // a two-slot window still hashes, its 1-back slot for real
    assert(two[1] == 507);
    const factors_wide = [8]u64{ 3, 5, 7, 11, 13, 17, 19, 23 };
    var offsets_wide = [7]u64{ 0, 0, 0, 0, 0, 0, 0 };
    var vocab_wide = [7]u64{ 9, 9, 9, 9, 9, 9, 9 };
    for (1..7) |head| offsets_wide[head] = 10 * @as(u64, head);
    params = fixture();
    params.ngram_size = 8;
    params.heads_per_ngram = 1;
    params.multipliers = factors_wide[0..];
    params.head_offsets = offsets_wide[0..];
    params.head_vocab_sizes = vocab_wide[0..];
    var wide: [7]u32 = @splat(unwritten);
    try token_rows(wide[0..], 13, &.{7}, params);
    assert(wide[0] == 4); // the largest window the named maximum allows still hashes
    assert(wide[6] == 66); // and hashes into all 7 of its heads
    var out: [4]u32 = @splat(unwritten);
    for ([_]u32{ 0, 1, 9 }) |grams| {
        var bad = fixture();
        bad.ngram_size = grams;
        try std.testing.expectError(error.NgramSizeInvalid, token_rows(out[0..], 13, &.{7}, bad));
    }
    // Both counts unfit at once: the n-gram size is answered first, because the head count is
    // derived
    // from it and a 0 there would wrap the difference the product takes.
    var both = fixture();
    both.ngram_size = 0;
    both.heads_per_ngram = 0;
    try std.testing.expectError(error.NgramSizeInvalid, token_rows(out[0..], 13, &.{7}, both));
    for (0..4) |head| {
        assert(out[head] == unwritten); // a refusal writes no row
    }
}

test "a head count of 0 or past 64 is refused, and 64 exactly is not" {
    var wide: [64]u32 = @splat(unwritten);
    var offsets: [64]u64 = @splat(0);
    var vocab: [64]u64 = undefined;
    for (0..64) |head| vocab[head] = 3 + @as(u64, head); // distinct moduli, none 0, ranges inside
    // n-gram size 2 with 64 heads per n-gram is head count 64: the named maximum exactly, and it
    // hashes into every head. 65 heads per n-gram is refused, so the bound is that number and not
    // a
    // larger one. 0 heads is refused too, which is an empty model rather than an over-large one.
    var params = fixture();
    params.ngram_size = 2;
    params.heads_per_ngram = 64;
    params.multipliers = factors_model[0..2];
    params.head_offsets = offsets[0..];
    params.head_vocab_sizes = vocab[0..];
    try token_rows(wide[0..], 13, &.{7}, params);
    assert(wide[0] == 2); // the first head of the widest block: its modulus is 3
    assert(wide[1] == 2); // the next modulus, 4, leaves the same row here
    assert(wide[63] == 62); // and the last head of it, whose modulus is 66
    var out: [4]u32 = @splat(unwritten);
    params.heads_per_ngram = 65; // (2 - 1) * 65 heads: one past the named maximum
    try std.testing.expectError(error.HeadCountInvalid, token_rows(out[0..], 13, &.{7}, params));
    var empty = fixture();
    empty.heads_per_ngram = 0; // an empty model, not an over-large one
    try std.testing.expectError(error.HeadCountInvalid, token_rows(out[0..], 13, &.{7}, empty));
    var both = fixture(); // two unfit counts at once: the n-gram size answers first
    both.ngram_size = 9;
    both.heads_per_ngram = 65;
    try std.testing.expectError(error.NgramSizeInvalid, token_rows(out[0..], 13, &.{7}, both));
    for (0..4) |head| {
        assert(out[head] == unwritten); // none of these refusals wrote a row
    }
}

test "a head with no rows, or a range past the int32 row index, is refused" {
    // The refusal comes before a row is computed, so an operand set that cannot hash never
    // reaches the
    // modulo, where a modulus of 0 would divide. Each of the four comparisons has an input that
    // trips
    // it and no other: an empty modulus, an offset that wraps the sum on its own, a modulus past
    // the
    // row index on its own, and a pair that each fits while their sum does not.
    var refusals: [4]u32 = @splat(unwritten);
    var params = fixture();
    params.head_vocab_sizes = &[_]u64{ 7, 0, 13, 17 };
    try std.testing.expectError(
        error.HeadRangeInvalid,
        token_rows(refusals[0..], 13, &.{7}, params),
    );
    params = fixture();
    params.head_offsets = &[_]u64{ 0, 500, 1_000, 18_446_744_073_709_551_615 };
    try std.testing.expectError(
        error.HeadRangeInvalid,
        token_rows(refusals[0..], 13, &.{7}, params),
    );
    params = fixture();
    params.head_vocab_sizes = &[_]u64{ 7, 11, 13, 18_446_744_073_709_551_615 };
    try std.testing.expectError(
        error.HeadRangeInvalid,
        token_rows(refusals[0..], 13, &.{7}, params),
    );
    params = fixture();
    params.head_offsets = &[_]u64{ 0, 500, 1_000, 2_147_483_640 }; // and its modulus is 17
    try std.testing.expectError(
        error.HeadRangeInvalid,
        token_rows(refusals[0..], 13, &.{7}, params),
    );
    // At the bound: an offset of 2_147_483_547 and a modulus of 100 sum to 2_147_483_647, the
    // largest
    // row index the reference stores, and one to the front of it is refused.
    var out: [4]u32 = @splat(unwritten);
    params = fixture();
    params.head_offsets = &[_]u64{ 0, 500, 1_000, 2_147_483_547 };
    params.head_vocab_sizes = &[_]u64{ 7, 11, 13, 100 };
    try token_rows(out[0..], 13, &.{7}, params);
    assert(out[3] == 2_147_483_617); // the row sits at the very top of the int32 range
    assert(out[0] == 3); // and the other heads hashed as usual
    params = fixture();
    params.head_offsets = &[_]u64{ 0, 500, 1_000, 2_147_483_548 };
    params.head_vocab_sizes = &[_]u64{ 7, 11, 13, 100 };
    try std.testing.expectError(
        error.HeadRangeInvalid,
        token_rows(refusals[0..], 13, &.{7}, params),
    );
    for (0..4) |head| {
        assert(refusals[head] == unwritten); // six refusals, and not one row written
    }
}
```

## Appendix B: the patch to `src/ops.zig` (27 lines)

Apply as a patch (`patch -p1`), against `src/ops.zig` as the task base holds it (63 lines): four added lines, no deleted line.

```diff
diff --git a/src/ops.zig b/src/ops.zig
index 1b32e17..d9b0371 100644
--- a/src/ops.zig
+++ b/src/ops.zig
@@ -29,6 +29,7 @@ const conv1d_module = @import("ops/conv1d.zig");
 const delta_net_module = @import("ops/delta_net.zig");
 const attention_module = @import("ops/attention.zig");
 const hyper_module = @import("ops/hyper.zig");
+const ple_rows_module = @import("ops/ple_rows.zig");
 
 pub const rms_norm = rms_norm_module.rms_norm;
 pub const swiglu = swiglu_module.swiglu;
@@ -45,6 +46,8 @@ pub const grouped_norm = hyper_module.grouped_norm; // one RMSNorm per stream
 pub const low_rank_activation = hyper_module.low_rank_activation; // silu of lo over hc
 pub const gate_and_mean = hyper_module.gate_and_mean; // gated mean of the streams
 pub const combine = hyper_module.combine; // a block's output back into every stream
+pub const ple_token_rows = ple_rows_module.token_rows; // one token's n-gram rows
+pub const PleParameters = ple_rows_module.Parameters; // the counts and arrays it hashes with
 
 test {
     _ = @import("ops/rms_norm.zig");
@@ -56,4 +59,5 @@ test {
     _ = @import("ops/delta_net.zig");
     _ = @import("ops/attention.zig");
     _ = @import("ops/hyper.zig");
+    _ = @import("ops/ple_rows.zig");
 }
```

## Appendix C: the patch to `build.zig` (13 lines)

Apply as a patch: one changed line, 1 deleted and 1 added. The `GoldenModule` table already carries the row; only its `takes_ops` value changes, and a module that takes them is given both the `ops` and the `quant` import at `build.zig:99-102`.

```diff
diff --git a/build.zig b/build.zig
index 9b908a8..61f7448 100644
--- a/build.zig
+++ b/build.zig
@@ -87,7 +87,7 @@ pub fn build(b: *std.Build) void {
         .{ .root = "tests/golden/gdn_step_test.zig", .takes_ops = true },
         .{ .root = "tests/golden/dense_attn_test.zig", .takes_ops = true },
         .{ .root = "tests/golden/hc_mix_test.zig", .takes_ops = true },
-        .{ .root = "tests/golden/ple_rows_test.zig", .takes_ops = false },
+        .{ .root = "tests/golden/ple_rows_test.zig", .takes_ops = true },
     };
     for (golden_modules) |module| {
         const golden_tests = b.addTest(.{
```

## Appendix D: the patch to `tests/golden/ple_rows_test.zig` (111 lines)

Apply as a patch (`patch -p1`), against the file as the task base holds it (528 lines): 45 added, 34 deleted. It changes one helper body, its one call site, the import list, and one sentence of the file header; the reader, the pinned checksums, the pinned rows and every other test stay exactly as they are. The helper now hands the op the case bytes: `heads_per_ngram` is derived as `head_count / (ngram_size - 1)`, which the existing test `"the 2-gram heads and the 3-gram heads of one token hold different mixed values"` already pins as `head_count == (ngram_size - 1) * heads_per_ngram`.

```diff
diff --git a/tests/golden/ple_rows_test.zig b/tests/golden/ple_rows_test.zig
index 344b05d..82e1b62 100644
--- a/tests/golden/ple_rows_test.zig
+++ b/tests/golden/ple_rows_test.zig
@@ -4,7 +4,8 @@
 //! `llm_graph_input_ple::set_input` (:1066-1127), "because ggml has no int64 and no xor"
 //! (:1038-1040). `tests/golden/gen/ple_rows.c` ports that loop and records its inputs; this file
 //! re-derives
-//! them in Zig from the metadata the file itself carries and compares every row.
+//! them in Zig from the metadata the file itself carries, hands them to the op of
+//! `src/ops/ple_rows.zig`, and compares every row that op writes.
 //!
 //! Four cases of one sequence each: one token, so both predecessors are missing; an EOS first and
 //! the token after it; a twelve-token sequence with an EOS in the middle and a repeated id; and one
@@ -22,6 +23,7 @@ const expectEqual = std.testing.expectEqual;
 const expectStringEqual = std.testing.expectEqualStrings;
 const sample = @import("sample.zig"); // the FNV-1a the other golden tests read their checksums with
 const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/
+const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`
 
 const ops_readme: []const u8 = @embedFile("ops/README.md");
 
@@ -208,38 +210,47 @@ fn i32_at(bytes: []const u8, index: u32) i32 {
     return std.mem.readInt(i32, bytes[index * 4 ..][0..4], .little);
 }
 
-/// The rows of `tokens`, in the order the reference writes its index array, `idx[i * n_heads +
-/// h_i]`
-/// of qwen4exp.cpp:1120. The window rule is :1099-1108 and the mixing and reduction are :1110-1122:
-/// the token itself, then its predecessors newest-first, everything at or before an EOS (and a
-/// predecessor the sequence does not have) reading as the EOS id; one mixed value per n-gram order,
-/// shared by `heads_per_ngram` heads; multiply before xor, and the modulo before the offset add.
-fn ple_rows(tokens: []const i32, rows: []i32) void {
-    assert(rows.len == tokens.len * head_count); // one row per head of every token
-    for (tokens, 0..) |token, index| {
-        var window: [ngram_size]i64 = undefined;
-        window[0] = token;
-        var cut = false;
-        var back: u32 = 1;
-        while (back < ngram_size) : (back += 1) {
-            const before: i64 = @as(i64, @intCast(index)) - @as(i64, back);
-            const prev: i64 = if (cut or before < 0) -1 else @intCast(tokens[@intCast(before)]);
-            cut = cut or prev < 0 or prev == @as(i64, @intCast(eos_token_id));
-            window[back] = if (cut) @intCast(eos_token_id) else prev;
-        }
-        var order: u32 = 2;
-        while (order <= ngram_size) : (order += 1) {
-            var mixed: u64 = @as(u64, @bitCast(window[0])) *% multipliers[0];
-            var j: u32 = 1;
-            while (j < order) : (j += 1) {
-                mixed ^= @as(u64, @bitCast(window[j])) *% multipliers[j];
-            }
-            var g: u32 = 0;
-            while (g < heads_per_ngram) : (g += 1) {
-                const head = (order - 2) * heads_per_ngram + g;
-                rows[index * head_count + head] = @intCast(mixed % head_vocab_sizes[head] +
-                    head_offsets[head]);
-            }
+/// The rows of `tokens` as the op of `src/ops/ple_rows.zig` makes them, in the order the reference
+/// writes its index array, `idx[i * n_heads + h_i]` of qwen4exp.cpp:1120. Every parameter is read
+/// out of the case's own metadata bytes, so a number that moved in the generator moves what the op
+/// is handed; the window rule (the token, then its predecessors newest-first, a missing one or an
+/// EOS and everything before it reading as the EOS id), the one mixed value per n-gram order shared
+/// by `heads_per_ngram` heads, the multiply before the xor and the modulo before the offset add are
+/// the op's, and what this file supplies is the case: the token at `index` is handed the `index`
+/// ids that stand before it, oldest first.
+fn ple_rows(item: PleCase, tokens: []const i32, rows: []i32) !void {
+    assert(rows.len == tokens.len * item.head_count); // one row per head of every token
+    var factors: [ple_ngram_size_max]u64 = undefined;
+    var offsets: [ple_head_count_max]u64 = undefined;
+    var vocab: [ple_head_count_max]u64 = undefined;
+    for (0..item.ngram_size) |n| factors[n] = u64_at(item.meta, @intCast(1 + n));
+    for (0..item.head_count) |head| {
+        const at: u32 = @intCast(1 + item.ngram_size + head);
+        offsets[head] = u64_at(item.meta, at); // the offsets, then the vocab sizes of the heads
+        vocab[head] = u64_at(item.meta, at + item.head_count);
+    }
+    const params = ops.PleParameters{
+        .ngram_size = item.ngram_size,
+        .heads_per_ngram = item.head_count / (item.ngram_size - 1), // the block the file prices
+        .eos_token_id = u64_at(item.meta, 0),
+        .multipliers = factors[0..item.ngram_size],
+        .head_offsets = offsets[0..item.head_count],
+        .head_vocab_sizes = vocab[0..item.head_count],
+    };
+    var made: [ple_head_count_max]u32 = undefined;
+    var ids: [case_token_max]u32 = undefined;
+    assert(tokens.len <= ids.len); // the file's longest case is what this array is sized for
+    for (tokens, 0..) |id, index| ids[index] = @bitCast(id); // the id pattern the generator wrote
+    for (0..tokens.len) |index| {
+        const before: u32 = @intCast(index); // the ids of the sequence that stand behind this one
+        try ops.ple_token_rows(
+            made[0..item.head_count],
+            ids[index],
+            ids[0..before],
+            params,
+        );
+        for (0..item.head_count) |head| {
+            rows[before * item.head_count + head] = @intCast(made[head]); // the row, as i32
         }
     }
 }
@@ -324,7 +335,7 @@ test "every row equals the row the Zig port of Strata's loop computes" {
         const count: u32 = token_counts[index];
         for (0..count) |token| tokens[token] = i32_at(item.tokens, @intCast(token));
         var rows: [case_token_max * head_count]i32 = undefined;
-        ple_rows(tokens[0..count], rows[0 .. count * head_count]);
+        try ple_rows(item, tokens[0..count], rows[0 .. count * head_count]);
         for (0..count * head_count) |row| {
             // The whole point of the golden: an M2 port measured bit-exact against these numbers.
             assert(rows[row] == i32_at(item.rows, @intCast(row)));
```
