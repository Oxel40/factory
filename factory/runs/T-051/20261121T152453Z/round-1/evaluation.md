VERDICT: APPROVE

Measured in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (`$TMPDIR/t051-eval`,
fresh `ZIG_GLOBAL_CACHE_DIR`/`ZIG_LOCAL_CACHE_DIR`): baseline `zig build test` exit 0,
`zig fmt --check src tests` exit 0. The worktree itself was not built.

## Plan conformance

§3's ten files are exactly the ten in the diff; `tests/golden/dequantize_test.zig`,
`src/model.zig`, `build.zig`, `build.zig.zon` and every golden `.bin` are untouched, as §9 requires.
§6 step 1's Check holds: `grep -c '^test ' src/gguf/model_files.zig` → `17`; the `tests` metric stays
251 and the three split tests are the only inputs that changed. Only one product-comment hunk sits
above line 869 (`model_files.zig:331`); `open`, `shard_path`, `close`, `split_count`, `find_tensor`
keep their base text, so "no product behaviour changes" is true.

The three Deviations are all defensible and each was re-measured here:

1. `src/quant.zig:4-6` — the plan's (and the T-052 nit's) wording "`main.zig` imports
   `quant/dequantize.zig` for its product code" is indeed false here: `src/main.zig` imports only
   `cli/run.zig` at line 13 plus four `_ = @import(...)` in its `test` block (lines 23-26), and the
   only product-scope importer of `quant/dequantize.zig` is `src/cli/dequantize.zig:17`. The shipped
   sentence is true; the dictated one would have shipped a new nit.
2. Re-wrapping only: longest added line in the whole diff is 98 columns (style limit 100),
   `zig fmt --check` clean.
3. The corrected `comptime` comment ("the first two residues put their data at 160") is true:
   147→160 (13 bytes), 139→160 (21), and the third's 112→128 (16).
4. Running `fitness/mutate.sh` against §9's prohibition is a process slip, not a product line; the
   worktree carries only the ten files.
5. Plan §2 item 3's `2^40 × 68 = 74 785 875 935 232` is wrong (74 766 790 688 768); the shipped
   comment says only "75 terabytes", which is true of both, so the error did not enter the tree.

Every other fact the change asserts was checked against the tree, not recalled:
`2^32 × 68 = 292 057 776 128` (292 GB) and the divide-first guard really is
`src/quant/dequantize.zig:115-117` (`rows_in_data = data_bytes / row_stride_bytes`, then the
compare, then the multiply); `iq3xxs_grid = [256]u32` / `iq3s_grid = [512]u32` with `grid_bytes = 4`
in `iq3_xxs.zig:47` and `iq3_s.zig:36`, `iq2s_grid = [1024]u64` with `grid_bytes = 8` at
`iq2_s.zig:49` — so "the u32 grids hold four … and `iq2s_grid`'s u64 entries eight" is right, and
the ggml citation lands: `dequantize_row_iq2_s` at `ggml-quants.c:2543`, the
`(const uint8_t *)` read at 2561; the matvec list matches `tests/golden/gen/ops.c:62`
(`matvec_format_count 5u`) and `tests/golden/ops/README.md:41-45` exactly (q4_K, q6_K, iq3_s,
iq4_xs, bf16); `25 344 − 23 040 = 2 304 = 144 × 16`; the third shard's 112 infos / 128 start /
196-byte file; and the two CLI banners — `src/cli/dequantize.zig:227` is the file's only
model-building test (its other `tmpDir` test, :280, writes a *row* file, not a model), and
`src/cli/inspect.zig:255` is that file's only one. The dropped T-037 nit was dropped correctly:
`grep -nE 'other (four|five|nine|[a-z]+) quantized files' src tests` prints nothing anywhere in the
tree, so there is no count to reconcile.

## Mutants (hand-planted; the tool planted nothing load-bearing)

The round's pass planted 1 mutant, which failed to compile, so
"0 of 0 mutants killed" and `mutants_survived 0` are structural, not evidence. Eight hand plants
in the scratch copy, one per bash call, against the shipped file:

| # | plant | result |
|---|---|---|
| 1 | `model_files.zig:294` `shard_path(…, number, count)` → `(…, count, number)` (the T-039 nit's own hand plant) | killed: 3 tests fail, the third with `expected error.FileNotFound, found error.InvalidShardIndex` |
| 2 | `:288` `for (1..count)` → `for (1..2)` | killed: the three-shard and close tests abort on `maps[2].?` |
| 3 | `:315` `close`'s `maps[0..shard_count]` → `[0..shard_count - 1]` | killed: `expectEqual(null, model.maps[2])` prints a live `'GGUF'` mapping |
| 4 | `:942` delete `add_tensor(bias_name, …)` in `build_split_third` | killed: the helper's `builder.position == 112` postcondition panics |
| 5 | `:296` `files.shard_count = number` → `= slot` (state over time, operators do not reach it) | killed |
| 6 | `:202` `find_tensor`'s `files[0..shard_count]` → `[0..(shard_count - 1)]` | killed at `model_files.zig:1057`, the new `bias_name` lookup |
| 7 | `:887` `split_third_data_start_bytes = 128` → `160` | killed by the new `comptime` assert (compile error) |
| 8 | `:907` delete `assert(split_third_data_bytes < split_third_data_start_bytes)` | **survived, all tests pass** — see nit 1 |

7/7 behavioural plants die, and plant 1's second failure is the one the plan promised: the negative
test answers a *different error* under the swap, so both `u16` arguments are pinned, not just "some
lookup happens". No golden `.bin` changed, so no `golden-byte` mutant applies. No new equivalent
mutant claim was made (`tests/equivalent_mutants.jsonl` absent), and none is needed.

## Metric gaming / vacuity

No test was added, renamed away, or split; no assertion restates a guard above it; the two helper
asserts are a precondition on a parameter and a postcondition on `builder.position`, both fireable
(plant 4 for the second). `assert_density` falling 2.1188811 → 2.1180556 is the honest arithmetic of
one more density-counting function with two asserts, not filler. Nothing in the new text names a
task id, mutant or round (`history_refs` 0).

## Nits (non-blocking)

- `src/gguf/model_files.zig:907` — `assert(split_third_data_bytes < split_third_data_start_bytes);
  // its tensor fits its file` does not check that. The tensor occupies `[128, 196)` of a
  196-byte file, so the fit is `data_start + data == 196`, already pinned by
  `expectEqual(@as(u64, 196), @as(u64, third_bytes.len))` at :996; what the assert really compares
  is 68 < 128, and deleting it changes nothing (plant 8: full suite green, exit 0). Either delete
  the assert, or restate it as the byte relation the block is mapping (e.g. compare against the
  file the writer builds: `assert(split_third_data_start_bytes + split_third_data_bytes == 196);`
  with a comment naming it as the third shard's whole file). A comment about a byte boundary that
  the line does not measure is the defect class this task exists to remove.
- `src/gguf/model_files.zig:883-885` — "…the third shard's infos are 112 bytes, so its own section
  starts at 128, after 16 bytes of padding: **the three files differ only in how much padding they
  carry**" is false as written: the three infos are 147/139/112 and the three data sections start at
  160/160/128, so they differ in more than padding. The clause is inherited from the two-shard text,
  where the two starts were both 160 and it held; adding the third shard broke it. Say what the
  numbers are, e.g. "the three data starts are 160, 160 and 128: the padding is what moves them",
  and keep the sentence's point (each file's own residue).

## Notes (for the retro, not for an implementer)

- `no-surviving-mutants` passed by construction again: 9 of the changed `src/` lines outside test
  blocks are comments, and the one real mutant the analyzer produced was `invalid` (compile
  failure), so the gate carried no information. The whole round's safety came from hand plants.
- The plan dictated two false facts (§2 item 3's `2^40 × 68` product, the `src/quant.zig` import
  clause) and one assert whose justification is wrong (§4.3 "that the tensor fits its file"); the
  implementer caught the first two and copied the third verbatim. Plan-authored assert comments are
  still the weak link, consistent with the existing planner lesson.
- `fitness/run.sh`'s mutation section is worth reading before judging any comment-only diff: the
  line "None of the 1 mutants compiled, so no test was checked" is the signal to plant by hand, and
  it is the second round in a row where a mostly-comment diff made `mutants_survived 0` meaningless.
