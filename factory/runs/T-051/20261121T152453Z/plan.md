PLAN
## T-051: Follow up the evaluator nits from T-037

## 1. Goal

Fix every nit that `task.md` lists and still holds at this base — four false comment
restatements, one over-claiming area-root sentence, two golden-test comment counts, and the
split-model fixture in `src/gguf/model_files.zig` whose two shards leave `open`'s sibling loop a
single iteration and leave `shard_path(&buffer, path, number, count)` swappable — and drop the one
nit that no longer holds with the measured reason. No product behaviour changes.

## 2. Assumptions

Status of each nit, decided against this tree at the task base (HEAD `beaf824 factory: start T-051`).
The exact replacement text for every one of them is in Appendix B; it is the text that compiled and
passed the suite in the scratch copy, so paste it rather than re-deriving it.

1. **T-037 nit 1** (`src/quant/iq_tables.zig:9`) — **holds**, fixed. At the base that line reads
   `//! The grid entries hold four element values packed little-endian into one integer: ggml reads`
   (measured: `grep -nE 'grid entries hold four' src/quant/iq_tables.zig` prints line 9), while
   `iq2s_grid` is `[1024]u64` and `src/quant/iq2_s.zig:49` declares
   `const grid_bytes: u32 = 8; // one u64 grid entry holds eight f32 values`. The rewrite scopes the
   four to the two `u32` grids and states eight for `iq2s_grid`, citing ggml
   (`dequantize_row_iq2_s` starts at `ggml-quants.c:2543`, the `(const uint8_t *)` read is at 2561 —
   measured by `grep -n 'void dequantize_row_iq2_s' .../ggml-quants.c`).
2. **T-037 nit 2** (`tests/golden/dequantize_test.zig:68` and `:71`) — **no longer holds; dropped,
   no edit.** The phrasing the nit quotes is gone from this tree. Measured at the base:
   `grep -nE 'the other (four|five|nine) quantized' tests/golden/dequantize_test.zig` prints nothing
   (exit 1), and `grep -nE 'quantized' tests/golden/dequantize_test.zig` prints exactly five lines —
   47 (`// Every quantized file's model samples hold 4_096 elements, so their value sections are all`),
   and 61, 64, 68, 71, each reading `as every other quantized file`. Four copies of one set, all four
   stating no number, so nothing prints "three different numbers". The nit's own alternative
   ("state the count once … and drop it from the other three") is already the shape of the text.
3. **T-038 nit** (`src/quant/dequantize.zig:683-686`) — **holds**, fixed. The base lines say
   `275 gigabytes` and `its product wraps to 92, well inside the tensor`; both are restated with
   measured arithmetic: 2^32 × 68 = 292 057 776 128 bytes = 292 GB, 2^40 × 68 = 74 785 875 935 232
   bytes ≈ 75 TB, and Zig 0.17's `*` traps on overflow instead of wrapping (AGENTS.md / lessons).
4. **T-052 nit 1** (`src/quant.zig:4`) — **holds**, fixed with the nit's own wording and no counts.
5. **T-052 nit 2** (`src/gguf.zig:4-5`) — **holds**, fixed by scoping the clause to "a file no other
   file names". The same over-claim sits in `src/cli.zig:4`, which is that nit's own class, so it is
   scoped the same way: measured importers are `cli/dequantize.zig` ← `src/cli.zig`,
   `src/cli/run.zig`; `cli/inspect.zig` ← `src/cli.zig`, `src/cli/run.zig`; `cli/run.zig` ←
   `src/cli.zig`, `src/main.zig`, so with `src/cli.zig`'s block deleted nothing disappears.
   `src/model.zig:4` is **left as it is**: `model/config.zig` is named by `src/model.zig` alone, so
   there the sentence is true, and the nit names it as the correct example.
6. **T-040 nit** (`src/cli/inspect.zig:188-190`, `src/cli/dequantize.zig:66-67`) — **holds in both
   files**, fixed in one edit each to "no test of this file reads one of the real model files under
   `models/`". Verified: `src/cli/dequantize.zig:225` writes a shard with `build_shard`
   (`gguf/builder.zig`) into a `std.testing.TmpDir` and calls `print_row`, which reaches
   `model_files.open`.
7. **T-050 nits** — **hold in both files**, fixed. `tests/golden/ops_test.zig:346` is restated to
   2 304 (measured: 2 816 elements × 16 rows = 176 q4_K blocks × 144 bytes = 25 344 bytes; the case
   holds 160 blocks = 23 040 bytes; 25 344 − 23 040 = 2 304 = 144 × 16). `tests/golden/sample.zig:157-158`
   names the five formats `matvec.bin` holds; measured from `tests/golden/ops/README.md` lines 41-45
   and `tests/golden/gen/ops.c:62` (`#define matvec_format_count 5u`): q4_K, q6_K, iq3_s, iq4_xs,
   bf16 — and the first case header of `matvec.bin` read with `struct.unpack_from('<IIII')` gives
   `type_id 12` (q4_K), `vec 2560`, `rows 16`, `out 32`.
- The third split shard holds the fixture tensor `bias_name` (`bias_dims`, `bias_bytes`,
  `bias_info_bytes` already exist in the file for the `find_tensor` fixtures) and no other split
  shard holds it, so finding it proves shard 3 was mapped.
- All three names move to the `-of-00003` count field, because `shard_path` derives a sibling name
  from the count field of the name it is given: a model that declares 3 has to be named `…-00001-of-00003…`.
- A test-name change is in scope and expected: the nit asks to add a shard to "the two-shard fixture",
  so `test "open maps a two-shard model…"` becomes `three-shard`. `test "a declared second shard
  that is not there is refused, and the first is released"` keeps its name — with three declared and
  only shard 1 on disk, the shard that is missing first is still shard 2.

## 3. Files

| path | purpose of the change |
|---|---|
| `src/gguf/model_files.zig` | T-039 nit: a third shard in the split fixture — three new constants, `third_shard_name`, `build_split_third`, four new `comptime` layout asserts, and the three split tests given the third file. Its `src/gguf/model_files.zig:331` banner also stops claiming that "every test below" builds two shards. Appendix A is the whole diff. |
| `src/quant/iq_tables.zig` | T-037 nit 1: file doc scopes "four element values" to the two `u32` grids and states eight for `iq2s_grid`. |
| `tests/golden/dequantize_test.zig` | T-037 nit 2: **unchanged** — see §2 item 2; the plan touches no line of it. |
| `src/quant/dequantize.zig` | T-038: the overflow-boundary comment in `test "…row index…"` restated with true arithmetic and the trap mechanism. |
| `src/quant.zig` | T-052 nit 1: the `main.zig` clause restated, no counts. |
| `src/gguf.zig` | T-052 nit 2: the root's claim scoped to "a file no other file names". |
| `src/cli.zig` | Same class as the line above; scoped identically (§2 item 5). |
| `src/model.zig` | **not touched** (§2 item 5). |
| `src/cli/inspect.zig` | T-040: test-section banner no longer denies its own command-level model test. |
| `src/cli/dequantize.zig` | T-040: same banner, same fix. |
| `tests/golden/ops_test.zig` | T-050 nit 1: `1 440` → `2 304 more than the file gives that case — one more block a row, 16 rows`. |
| `tests/golden/sample.zig` | T-050 nit 2: names the five matvec formats instead of "per format the product covers". |

No file is created, no `build.zig`/`build.zig.zon` change, no golden `.bin` change. Measured shape of
the whole change in the scratch copy — `git diff --shortstat` prints
` 10 files changed, 102 insertions(+), 38 deletions(-)`.

## 4. Design

Test-side only. `open`, `shard_path`, `close`, `split_count` and every product function keep their
base text; the change makes an input that reaches what they already guard.

### 4.1 New fixture constants (`src/gguf/model_files.zig`, the block at base 872-890, units: bytes)

```
const split_third_infos_bytes: u64 = 24 + entry_bytes + bias_info_bytes; // 24+48+40 = 112
const split_third_data_bytes: u64 = bias_bytes; // 68: the bias, held by no other shard
const split_third_data_start_bytes: u64 = 128; // the nearest 32-byte boundary past 112
const third_shard_name: []const u8 = "model-00003-of-00003.gguf"; // and the one after that
```

Arithmetic, spelled out: `entry_bytes` is 48 and `bias_info_bytes` is 40, so the third shard's infos
are 24 + 48 + 40 = **112** bytes; `gguf_file.alignment_default` is 32, and 112 / 32 = 3.5, so the
data section starts at 4 × 32 = **128**, after 128 − 112 = **16** bytes of padding; the file the
writer returns is therefore 128 + 68 = **196** bytes. The first two shards keep their numbers:
147 infos → 160 start → 448 and 232 bytes. `split_entry_bytes`'s comment changes from
`"split.count" = 2` to `"split.count" = 3`; its value stays 25 because the entry is still a `u16`.

### 4.2 New test helper

```
fn build_split_third(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8
```

Two asserts, both fireable: `assert(@as(u64, data.len) == split_third_data_bytes);`
(precondition — the caller's array must be this shard's data, and it is a value a wrong
`bias_bytes` breaks) and `assert(builder.position == split_third_infos_bytes);` placed after the
last `add_tensor` and before `finish` (postcondition on the bytes the writer itself built, not on a
hand sum). Its body copies `build_split_second` (§5).

### 4.3 `comptime` byte map (the block at base 888-900)

Four asserts added, none of them a restatement of another:

```
assert(split_third_infos_bytes == 112);
assert(split_third_infos_bytes % 32 == 16);
assert(split_third_data_start_bytes - split_third_infos_bytes == 16);
assert(split_third_data_bytes < split_third_data_start_bytes);
```

Appendix A's hunk at 897 also rewords the comment on the existing padding asserts now that three
residues share it. Each new assert pins a different fact: the infos' size, their residue class, the distance from infos
to the data start (so `split_third_data_start_bytes` is the *nearest* boundary and not any boundary),
and that the tensor fits its own file. The last two also fail if `bias_bytes` ever grows to 128.

### 4.4 The three split tests

* `test "open maps a three-shard model, and each tensor's bytes come from its own shard"` — three
  buffers, three data arrays, `write_data(&third_data, 400)` (a third pattern no other shard's bytes
  match), `build_split_first(&first_buffer, &first_data, 3)` (declares 3), three `writeFile` calls,
  then: `model.shard_count == 3`; `model.maps[2].?` unwrapped (a nil optional here panics, which is
  the point: an implementation that opened one sibling never fills slot 2); the three
  `memory.len` values 448, 232, 196; `files[k].bytes.ptr == maps[k].?.memory.ptr` for k = 0, 1, 2;
  `files[0].data_start == split_data_start_bytes`, `files[1].data_start == split_data_start_bytes`,
  `files[2].data_start == split_third_data_start_bytes`; and for each of `weight_name`, `embd_name`,
  `bias_name` an `expectEqualSlices(u8, &<own shard's data>, tensor.data)` plus the address
  `<that map>.memory.ptr + <that shard's own data start>`.
* `test "close unmaps every shard, and a second close unmaps nothing"` — same three files; after
  `close`: `shard_count == 0`, `maps[0]`, `maps[1]`, `maps[2]` all null, and `find_tensor` null for
  `weight_name`, `embd_name` **and** `bias_name`; the second `close` leaves the three slots null.
* `test "a declared second shard that is not there is refused, and the first is released"` — now
  declares 3 (`build_split_first(&first_buffer, &first_data, 3)`) and still writes only shard 1, so
  `open` answers `error.FileNotFound` for shard 2; its comment says "it declares three".

### 4.5 The invariant that makes the fixture pin the guard

`open`'s loop is `for (1..count) |slot_from_range|` at base line 288, so with `count = 3` it runs
twice: slot 1 with `number = 2`, slot 2 with `number = 3`. Line 294 is
`shard_path(&buffer, path, number, count)`. Swapping those two `u16` arguments — the mutant the nit
hand-planted — passes `index = 3, count = 2` at the **first** iteration, and `shard_path` answers
`error.InvalidShardIndex` (base line 136). With two shards, `number == count == 2` and the swap is
invisible. Measured in the scratch copy: `sed`-planting
`shard_path(&buffer, path, count, number)` and running `zig build test --summary failures` exits 1
with three failures — `open maps a three-shard model…`, `close unmaps every shard…` and
`a declared second shard that is not there…`, the last one printed as
`expected error.FileNotFound, found error.InvalidShardIndex`. That plant was a one-line scratch
experiment to size the fixture; it is not a step for the implementer, and the mutant is restored in
the same command.

## 5. Template

`src/gguf/model_files.zig:build_split_second` (base lines 927-936) is the structure for
`build_split_third`: `Builder.init(buffer, 1, 1)`, one `add_string("general.architecture", "qwen4exp")`,
one `add_tensor`, the `builder.position` assert, `builder.finish(gguf_file.alignment_default, data)`.
`test "close unmaps every shard, and a second close unmaps nothing"` is the structure for the third
shard's asserts. Do not write a second version of any of this: Appendix A is the whole diff, applied
and green in the scratch copy; §4 and §7 are enough to check it against.

## 6. Steps

1. Apply Appendix A to `src/gguf/model_files.zig` (constants and names, `comptime` asserts,
   `build_split_third`, the three tests, the 331 banner).
   Check: `grep -c '^test ' src/gguf/model_files.zig` → `17` (measured, before and after: no test
   declaration is added or removed).
2. Apply the eight comment-only diffs of Appendix B, one file at a time. Do not re-wrap them: each
   line of those `+` blocks is already ≤ 98 columns and `zig fmt` will not move it.
   Check: `grep -nE 'The u32 grids hold four' src/quant/iq_tables.zig` → line 9;
   `grep -n '2 304 more than the file gives' tests/golden/ops_test.zig` → one line;
   `grep -n 'five formats its goldens start with' tests/golden/sample.zig` → one line.
3. `zig fmt src tests` then `zig fmt --check src tests`.
   Check: the check prints nothing, exit 0 (measured).
4. `zig build` and `zig build test --summary failures`.
   Check: both exit 0 in the scratch copy; `zig build test` prints `usage: app inspect …` lines from
   the CLI tests on stderr while still exiting 0 — read the exit code, not that line.
5. `fitness/run.sh . "$TMPDIR/fitness"` (the orchestrator's own pass; do not run a whole-tree
   mutation pass yourself).
   Check: every gate passes; `assert_density` stays above the manifest minimum (§8).
6. Confirm the dropped nit is still dropped, in the report, with §2 item 2's two greps and their
   output.
7. In the report, list each nit with `fixed` (file, one line of the new text) or `dropped` (reason +
   the grep output that shows it).

## 7. Tests

No new `test` declaration is written (measured: 17 in `src/gguf/model_files.zig` before and after;
the whole-tree `tests` metric stays 251). The three split tests carry the new inputs.

1. `test "open maps a three-shard model, and each tensor's bytes come from its own shard"` asserts,
   in this order: the three writer-built sizes `448`, `232`, `196` (a byte size pinned on the bytes
   the writer built, so a moved constant shows up here and not only in `comptime`);
   `shard_count == 3` (kills a loop whose range is `1..count-1`, and the swapped `shard_path`
   arguments, which error before it); `maps[2].?` non-null with `memory.len == 196` (kills a loop
   that stops after one sibling — with `count = 3` a `for (1..count)` shortened to one iteration
   leaves slot 2 empty); `memory.len` 448 and 232 for slots 0 and 1 (kills a loop that starts at 0
   or opens the same shard twice); `files[k].bytes.ptr == maps[k].memory.ptr` for all three k (kills
   a copy instead of a view); `files[2].data_start == 128` against `files[0]`/`files[1]` at 160
   (kills reading one file's `data_start` for every file — the fixture breaks that symmetry by
   giving the third shard a *different* residue, 112 % 32 = 16); `bias.data` equal to `&third_data`
   (kills a lookup that only walks shard 0 and 1); `bias.data.ptr == maps[2].memory.ptr + 128`
   (kills a `data` view built off the wrong shard's base or the wrong start).
2. `test "close unmaps every shard, and a second close unmaps nothing"` asserts `maps[0..2]` all
   null and `find_tensor` null for all three names after `close`, and the three slots still null
   after a second `close`: an implementation that loops `0..shard_count-1`, or that zeroes the count
   before the loops, leaves slot 2 non-null or panics on freed pages.
3. `test "a declared second shard that is not there is refused, and the first is released"` now
   declares 3 and writes only shard 1: it asserts `error.FileNotFound` (the *missing-file* answer).
   This is the negative-space pair for item 1: the same fixture under the swapped `shard_path`
   arguments answers `error.InvalidShardIndex` instead (measured in §4.5), so the two tests together
   pin both `number` and `count` in that call rather than only that some shard lookup happens.
4. The `comptime` block asserts of §4.3 fire on an edit to any fixture constant: change
   `bias_info_bytes`, move `bias_bytes`, or set `split_third_data_start_bytes` to 160 (a boundary
   that is not the nearest one) and the block fails to compile.
5. `build_split_third`'s precondition assert fires when a caller hands it another shard's data array
   (its `data.len` is 72, not 68); its postcondition fires on `builder.position` when an entry or an
   info is dropped from the fixture.
6. Comment-only changes carry no test; the two golden-test comments and the four file banners are
   judged against the tree by the evaluator, which is why §2 quotes a distinguishing grep for each.

Expected mutation behaviour (for the round's pass, not for the implementer to run): the planted
argument swap and any shortened sibling range die on items 1-3; the `comptime` asserts of §4.3 die
on a moved fixture constant; comment edits plant nothing.

## 8. Fitness risks

* `tests` (gate `test_ok`) — the three split tests now build and open three files instead of two;
  the risk is a fixture whose padding arithmetic is off, which the `comptime` asserts catch at
  compile time rather than as a runtime failure. Measured in the scratch copy:
  `zig build test --summary failures` exit 0, `zig build` exit 0, `zig build test --summary all`
  prints `Build Summary: 9/9 steps succeeded`.
* `format` — the new comment lines are typed to ≤ 98 columns; measured `git diff -U0 | grep '^+[^+]'`
  with `length > 98` prints nothing after `zig fmt`.
* `line-length` (`line_length_max` ≤ 100) stays 100: the maximum comes from untouched lines
  (`src/cli/dequantize.zig:27` and friends).
* `function-length` — `build_split_third` is 8 body lines; `fn_lines_max` stays 48 (the maximum is
  in `dequantize_q5_k`/`dequantize_q6_k`, untouched).
* `no-vacuous-asserts` — the five new `assert`s are on fixture constants and on `builder.position`,
  none on a constant's own value or on a runtime twin of a `comptime` claim; measured
  `vacuous_asserts` stays 0 and the analyzer's `vacuous` list is empty in the scratch copy.
* `assert_density` — `build_split_third` has 2 asserts so `density_functions` goes 143 → 144 while
  `asserts` goes 305 → 307; the ratio moves 2.1188811 → 2.1180556, still above the manifest
  minimum, and no `no_decrease` gate applies to it (it is a fixed TigerStyle function). If the
  evaluator reads a decrease as a regression, the answer is the two asserts of §4.2, not a filler.
* `allocation-tests` / `fuzz` — untouched: no product file gains an allocation site
  (`allocation_sites` stays 3) and `src/gguf/fuzz.zig` is not edited (`fuzz_tests` stays 5).
* `layering`, `import_cycles` — nothing is imported differently; the analyzer's `layering` lists are
  empty in the scratch copy.
* Golden files: `tests/golden/ops/*.bin` and `tests/golden/quant/*.bin` are not touched, so the
  `golden-byte` mutants cannot appear; only the two comments beside them change.

```fitness-prediction
{"files": 32, "functions": 176, "tests": 251, "loc": 13282, "fn_lines_max": 48,
 "line_length_max": 100, "asserts": 307, "assert_density": 2.1180555555555554,
 "density_functions": 144, "vacuous_asserts": 0, "allocation_sites": 3,
 "alloc_untested_files": 0, "fuzz_tests": 5, "layer_violations": 0, "import_cycles": 0,
 "parse_errors": 0, "todo_count": 0, "usize_count": 0, "history_refs": 0,
 "unbounded_loops": 0, "swallowed_errors": 0, "recursive_fns": 0, "unlisted_areas": 0,
 "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "inspect_real_ok": 1, "fuzz_ok": 1, "mutation_ok": 1}
```

Every number above is measured in this session: the base tree (this worktree) gives `functions 175,
tests 251, loc 13218, asserts 305, assert_density 2.1188811188811187, density_functions 143,
vacuous_asserts 0`, and the scratch copy with Appendices A and B applied gives the values in the
block. `inspect_real_ok`, `fuzz_ok` and `mutation_ok` are the run's gates and are predicted, not
measured here: the change touches no product line the real-model `inspect` or the fuzz step reads, so
each stays at its base value of 1. The analyzer run was
`fitness/analyzer` (`$TMPDIR/an_final.json`); `fitness/run.sh`'s real-model inspect and 50 K-input
fuzz were **not run** in this session.

## 9. Out of scope

* Do not edit `tests/golden/dequantize_test.zig`. The T-037 nit 2 text is not in this tree (§2 item
  2); "fixing" it means inventing a count that the current text deliberately does not state.
* Do not change `open`, `shard_path`, `close`, `split_count`, `open_shard`, `find_tensor` or any
  other product function. The T-039 nit is killed by the fixture, and a guard added to product code
  for it would be a new behaviour.
* Do not touch `src/model.zig` (its claim is true), and do not reword the two roots beyond the one
  clause §2 item 5 names.
* Do not add, rename or delete a `test` declaration beyond the one rename in §4.4, and do not add a
  test file. `grep -c '^test ' src/gguf/model_files.zig` stays 17.
* Do not regenerate or edit anything under `tests/golden/ops/`, `tests/golden/quant/`,
  `tests/golden/gen/` or `fitness/`; only the two comment lines in `tests/golden/ops_test.zig` and
  `tests/golden/sample.zig` change.
* No mutation run of any kind by the implementer — not the whole tree, and not the one-line plant of
  §4.5: the round's own `fitness/run.sh` plants it. The scratch plant is the plan's measurement, not
  a step.
* No `build.zig`/`build.zig.zon` change, no new area, no new module import, no README or docs edit.
* Do not write a report file for the plan; `plan.md` is the only file the planner writes, and the
  implementer's own `round-N/implementer.md` carries the nit-by-nit verdict.

Appendix A is the whole `src/gguf/model_files.zig` diff; Appendix B is the nine comment-file diffs.
Both are pasted from the scratch copy that compiled and passed §6's checks.

## Appendix A: src/gguf/model_files.zig

Measured output of `git diff src/gguf/model_files.zig` in the scratch copy; `git diff --numstat src/gguf/model_files.zig` there prints `77	22	src/gguf/model_files.zig`.

```diff
diff --git a/src/gguf/model_files.zig b/src/gguf/model_files.zig
index f0a15df..7b0b1c5 100644
--- a/src/gguf/model_files.zig
+++ b/src/gguf/model_files.zig
@@ -328,7 +328,8 @@ pub fn close(files: *ModelFiles, io: std.Io) void {
     files.shard_count = 0; // last: the loops above had to see every shard
 }
 
-// The two shards every test below builds in memory with `gguf_builder`, both a complete GGUF with
+// The two shards the `find_tensor` fixtures below build in memory with `gguf_builder`, both a
+// complete GGUF with
 // their own header, one metadata entry and their own tensors, as `docs/GGUF.md` requires of a
 // split model. Units: bytes.
 const entry_bytes: u64 = 8 + 20 + 4 + (8 + 8); // "general.architecture" = "qwen4exp": 48
@@ -869,21 +870,26 @@ test "find_tensor returns null for a name no shard holds" {
     try std.testing.expectEqual(@as(u64, bias_bytes), @as(u64, bias.data.len));
 }
 
-// The two shards of a model that **declares** its shard count, written into a real directory by
+// The three shards of a model that **declares** its shard count, written into a real directory by
 // the tests below: the same tensors as the fixtures above and one metadata entry more, the
 // `split.count` that tells `open` how many siblings to look for. Units: bytes.
-const split_entry_bytes: u64 = 8 + 11 + 4 + 2; // "split.count" = 2: prefix, key, type id, u16
+const split_entry_bytes: u64 = 8 + 11 + 4 + 2; // "split.count" = 3: prefix, key, type id, u16
 const split_first_infos_bytes: u64 = 24 + entry_bytes + split_entry_bytes + weight_info_bytes;
-const split_second_infos_bytes: u64 = 24 + entry_bytes + embd_info_bytes; // 24+48+67
+const split_second_infos_bytes: u64 = 24 + entry_bytes + embd_info_bytes; // 24+48+67 = 139
+const split_third_infos_bytes: u64 = 24 + entry_bytes + bias_info_bytes; // 24+48+40 = 112
 const split_first_data_bytes: u64 = weight_bytes; // 288: "blk.weight" alone
 const split_second_data_bytes: u64 = embd_bytes; // 72: the embedding alone
-// Both data sections start at 160, the nearest multiple of the default 32-byte alignment past
-// each file's own infos: 147 and 139 bytes of header, entries and infos, 13 and 21 bytes of
-// padding. The two files therefore differ only in how much padding they carry.
+const split_third_data_bytes: u64 = bias_bytes; // 68: the bias, held by no other shard
+// The first two data sections start at 160, the nearest multiple of the default 32-byte alignment
+// past each file's own infos: 147 and 139 bytes of header, entries and infos, 13 and 21 bytes of
+// padding. The third shard's infos are 112 bytes, so its own section starts at 128, after 16
+// bytes of padding: the three files differ only in how much padding they carry.
 const split_data_start_bytes: u64 = 160;
+const split_third_data_start_bytes: u64 = 128; // the nearest 32-byte boundary past 112
 
-const first_shard_name: []const u8 = "model-00001-of-00002.gguf"; // the name `open` is given
-const second_shard_name: []const u8 = "model-00002-of-00002.gguf"; // the one `shard_path` derives
+const first_shard_name: []const u8 = "model-00001-of-00003.gguf"; // the name `open` is given
+const second_shard_name: []const u8 = "model-00002-of-00003.gguf"; // the one `shard_path` derives
+const third_shard_name: []const u8 = "model-00003-of-00003.gguf"; // and the one after that
 
 comptime {
     // The entry's four parts, counted: a GGUF string key is 8 length bytes plus its bytes, then a
@@ -891,16 +897,20 @@ comptime {
     assert(split_entry_bytes == 25);
     assert(split_first_infos_bytes == 147); // the two residues are what put the data at 160 ...
     assert(split_second_infos_bytes == 139);
+    assert(split_third_infos_bytes == 112); // ... and the third's residue puts its data at 128
     assert(split_first_infos_bytes % 32 == 19); // ... 13 bytes of padding after the first ...
-    assert(split_second_infos_bytes % 32 == 11); // ... and 21 after the second
+    assert(split_second_infos_bytes % 32 == 11); // ... 21 after the second ...
+    assert(split_third_infos_bytes % 32 == 16); // ... and 16 after the third
     assert(split_data_start_bytes % 32 == 0); // a multiple of the default alignment ...
     assert(split_data_start_bytes - split_first_infos_bytes < 32); // ... and the nearest one
     assert(split_data_start_bytes - split_second_infos_bytes < 32); // for the second file too
+    assert(split_third_data_start_bytes - split_third_infos_bytes == 16); // and for the third
+    assert(split_third_data_bytes < split_third_data_start_bytes); // its tensor fits its file
 }
 
 /// Test helper: the first shard of a split model: two metadata entries (the architecture and
 /// `split.count`, which declares `shards` shards) and one tensor info, then `data`. The declared
-/// count is what makes `open` go looking for a second file.
+/// count is what makes `open` go looking for the sibling files.
 fn build_split_first(buffer: []u8, data: []const u8, shards: u16) gguf_builder.Error![]const u8 {
     assert(@as(u64, data.len) == split_first_data_bytes); // Precondition: this shard's data.
     assert(shards >= 1); // Paired: `split_count` refuses a model of no shards.
@@ -923,6 +933,18 @@ fn build_split_second(buffer: []u8, data: []const u8) gguf_builder.Error![]const
     return builder.finish(gguf_file.alignment_default, data);
 }
 
+/// Test helper: the third shard of the same model: one entry, one tensor info, then `data`. Its
+/// tensor is in no other shard, so reading it back says this shard was opened too, which is what
+/// the second iteration of `open`'s sibling loop does.
+fn build_split_third(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
+    assert(@as(u64, data.len) == split_third_data_bytes); // Precondition: this shard's data.
+    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 1);
+    try builder.add_string("general.architecture", "qwen4exp");
+    try builder.add_tensor(bias_name, &bias_dims, .q8_0, 0);
+    assert(builder.position == split_third_infos_bytes); // Paired: the byte map counted above.
+    return builder.finish(gguf_file.alignment_default, data);
+}
+
 /// The directory `std.testing.tmpDir` makes, as a path: it opens `.zig-cache/tmp` under the
 /// process's own working directory and then a random sub-directory of it (`std/testing.zig`,
 /// `tmpDir`), and `open` resolves a path that does not start with `/` against that same working
@@ -950,7 +972,7 @@ fn tmp_path(buffer: []u8, tmp: *const std.testing.TmpDir, name: []const u8) []co
     return buffer[0..written];
 }
 
-test "open maps a two-shard model, and each tensor's bytes come from its own shard" {
+test "open maps a three-shard model, and each tensor's bytes come from its own shard" {
     var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
     defer threaded.deinit();
     const io: std.Io = threaded.io();
@@ -959,33 +981,45 @@ test "open maps a two-shard model, and each tensor's bytes come from its own sha
 
     var first_buffer: [split_first_infos_bytes + 32 + split_first_data_bytes]u8 = @splat(0xa5);
     var second_buffer: [split_second_infos_bytes + 32 + split_second_data_bytes]u8 = @splat(0xa5);
+    var third_buffer: [split_third_infos_bytes + 32 + split_third_data_bytes]u8 = @splat(0xa5);
     var first_data: [split_first_data_bytes]u8 = undefined;
     var second_data: [split_second_data_bytes]u8 = undefined;
+    var third_data: [split_third_data_bytes]u8 = undefined;
     write_data(&first_data, 1);
     write_data(&second_data, 200); // a different pattern from the first shard's bytes
-    const first_bytes: []const u8 = try build_split_first(&first_buffer, &first_data, 2);
+    write_data(&third_data, 400); // and different again from the second shard's
+    const first_bytes: []const u8 = try build_split_first(&first_buffer, &first_data, 3);
     const second_bytes: []const u8 = try build_split_second(&second_buffer, &second_data);
-    // The fixture's size, pinned on the bytes the writer built: 160 bytes of header, entries,
-    // infos and padding, then the tensor's own bytes.
+    const third_bytes: []const u8 = try build_split_third(&third_buffer, &third_data);
+    // Each fixture's size, pinned on the bytes the writer built: the data start named above plus
+    // that shard's own tensor bytes.
     try std.testing.expectEqual(@as(u64, 448), @as(u64, first_bytes.len));
     try std.testing.expectEqual(@as(u64, 232), @as(u64, second_bytes.len));
+    try std.testing.expectEqual(@as(u64, 196), @as(u64, third_bytes.len));
 
-    // The two names a two-shard model carries: `open` is given the first and derives the second.
+    // The three names a three-shard model carries: `open` is given the first and derives the
+    // other two, one per iteration of its sibling loop.
     try tmp.dir.writeFile(io, .{ .sub_path = first_shard_name, .data = first_bytes });
     try tmp.dir.writeFile(io, .{ .sub_path = second_shard_name, .data = second_bytes });
+    try tmp.dir.writeFile(io, .{ .sub_path = third_shard_name, .data = third_bytes });
 
     var path_buffer: [path_bytes_max]u8 = undefined;
     const path: []const u8 = tmp_path(&path_buffer, &tmp, first_shard_name);
     var model: ModelFiles = try open(io, std.testing.allocator, path);
     defer close(&model, io); // whatever the assertions below do, the shards get unmapped
 
-    try std.testing.expectEqual(@as(u16, 2), model.shard_count); // the declared count, opened
+    // Three shards registered means the sibling loop ran twice. Handing `shard_path` the count
+    // where it expects the shard number asks for shard 3 of a count of 2 and never reaches this
+    // line, and an implementation that opened only one sibling leaves `maps[2]` empty.
+    try std.testing.expectEqual(@as(u16, 3), model.shard_count); // the declared count, opened
     // Every registered shard owns a mapping, and its `bytes` are that whole mapping: not a copy,
-    // and not the other shard's. The two lengths are the two file sizes above.
+    // and not another shard's. The three lengths are the three file sizes above.
     const first_map: MemoryMap = model.maps[0].?;
     const second_map: MemoryMap = model.maps[1].?;
+    const third_map: MemoryMap = model.maps[2].?; // unwraps: a third map has to exist
     try std.testing.expectEqual(@as(u64, 448), @as(u64, first_map.memory.len));
     try std.testing.expectEqual(@as(u64, 232), @as(u64, second_map.memory.len));
+    try std.testing.expectEqual(@as(u64, 196), @as(u64, third_map.memory.len));
     try std.testing.expectEqual(
         @intFromPtr(first_map.memory.ptr),
         @intFromPtr(model.files[0].bytes.ptr),
@@ -994,10 +1028,15 @@ test "open maps a two-shard model, and each tensor's bytes come from its own sha
         @intFromPtr(second_map.memory.ptr),
         @intFromPtr(model.files[1].bytes.ptr),
     );
+    try std.testing.expectEqual(
+        @intFromPtr(third_map.memory.ptr),
+        @intFromPtr(model.files[2].bytes.ptr),
+    );
     // Each file's data section starts where *its own* infos end, padded out to the default
     // alignment, and each tensor's bytes sit at that start of the mapping of its own file.
     try std.testing.expectEqual(split_data_start_bytes, model.files[0].data_start);
     try std.testing.expectEqual(split_data_start_bytes, model.files[1].data_start);
+    try std.testing.expectEqual(split_third_data_start_bytes, model.files[2].data_start);
 
     const weight: Tensor = find_tensor(&model, weight_name) orelse
         return error.TestUnexpectedResult; // the first shard holds this one
@@ -1014,6 +1053,14 @@ test "open maps a two-shard model, and each tensor's bytes come from its own sha
         @intFromPtr(second_map.memory.ptr) + split_data_start_bytes,
         @intFromPtr(embd.data.ptr),
     );
+
+    const bias: Tensor = find_tensor(&model, bias_name) orelse
+        return error.TestUnexpectedResult; // and only the third shard holds this one
+    try std.testing.expectEqualSlices(u8, &third_data, bias.data); // all 68 bytes, likewise
+    try std.testing.expectEqual(
+        @intFromPtr(third_map.memory.ptr) + split_third_data_start_bytes,
+        @intFromPtr(bias.data.ptr),
+    );
 }
 
 test "close unmaps every shard, and a second close unmaps nothing" {
@@ -1024,14 +1071,19 @@ test "close unmaps every shard, and a second close unmaps nothing" {
     defer tmp.cleanup();
     var first_buffer: [split_first_infos_bytes + 32 + split_first_data_bytes]u8 = @splat(0xa5);
     var second_buffer: [split_second_infos_bytes + 32 + split_second_data_bytes]u8 = @splat(0xa5);
+    var third_buffer: [split_third_infos_bytes + 32 + split_third_data_bytes]u8 = @splat(0xa5);
     var first_data: [split_first_data_bytes]u8 = undefined;
     var second_data: [split_second_data_bytes]u8 = undefined;
+    var third_data: [split_third_data_bytes]u8 = undefined;
     write_data(&first_data, 1);
     write_data(&second_data, 200);
-    const first_bytes: []const u8 = try build_split_first(&first_buffer, &first_data, 2);
+    write_data(&third_data, 400);
+    const first_bytes: []const u8 = try build_split_first(&first_buffer, &first_data, 3);
     const second_bytes: []const u8 = try build_split_second(&second_buffer, &second_data);
+    const third_bytes: []const u8 = try build_split_third(&third_buffer, &third_data);
     try tmp.dir.writeFile(io, .{ .sub_path = first_shard_name, .data = first_bytes });
     try tmp.dir.writeFile(io, .{ .sub_path = second_shard_name, .data = second_bytes });
+    try tmp.dir.writeFile(io, .{ .sub_path = third_shard_name, .data = third_bytes });
     var path_buffer: [path_bytes_max]u8 = undefined;
     const path: []const u8 = tmp_path(&path_buffer, &tmp, first_shard_name);
 
@@ -1040,19 +1092,22 @@ test "close unmaps every shard, and a second close unmaps nothing" {
     close(&model, io);
 
     // Nothing is registered and no map is left: `close` zeroes the count last, so the loops above
-    // ran over both shards, and the slots they cleared are the ones the assertions read.
+    // ran over all three shards, and the slots they cleared are the ones the assertions read.
     try std.testing.expectEqual(@as(u16, 0), model.shard_count);
     try std.testing.expectEqual(null, model.maps[0]);
     try std.testing.expectEqual(null, model.maps[1]);
+    try std.testing.expectEqual(null, model.maps[2]);
     // A lookup after `close` walks the zero registered slots, so it answers null rather than
     // reading pages that are gone or arrays that were freed.
     try std.testing.expectEqual(null, find_tensor(&model, weight_name));
     try std.testing.expectEqual(null, find_tensor(&model, embd_name));
+    try std.testing.expectEqual(null, find_tensor(&model, bias_name));
 
     close(&model, io); // the second close: no slot holds a map, so nothing is released twice
     try std.testing.expectEqual(@as(u16, 0), model.shard_count);
     try std.testing.expectEqual(null, model.maps[0]);
     try std.testing.expectEqual(null, model.maps[1]);
+    try std.testing.expectEqual(null, model.maps[2]);
 }
 
 test "a declared second shard that is not there is refused, and the first is released" {
@@ -1067,9 +1122,9 @@ test "a declared second shard that is not there is refused, and the first is rel
     var second_data: [split_second_data_bytes]u8 = undefined;
     write_data(&first_data, 1);
     write_data(&second_data, 200);
-    const first_bytes: []const u8 = try build_split_first(&first_buffer, &first_data, 2);
+    const first_bytes: []const u8 = try build_split_first(&first_buffer, &first_data, 3);
     const second_bytes: []const u8 = try build_split_second(&second_buffer, &second_data);
-    // Only the first shard is on disk, and it declares two. `std.testing.allocator` fails this
+    // Only the first shard is on disk, and it declares three. `std.testing.allocator` fails this
     // test if an allocation is still live when it ends, which is what pins the release of the
     // first shard's two parsed arrays on the error path.
     try tmp.dir.writeFile(io, .{ .sub_path = first_shard_name, .data = first_bytes });
```

## Appendix B: the nine comment files

Measured output of `git diff` in the scratch copy over the nine files Appendix A does not cover; `git diff --numstat` over them prints

```
1	1	src/cli.zig
3	1	src/cli/dequantize.zig
2	1	src/cli/inspect.zig
2	2	src/gguf.zig
3	2	src/quant.zig
4	3	src/quant/dequantize.zig
6	3	src/quant/iq_tables.zig
1	1	tests/golden/ops_test.zig
3	2	tests/golden/sample.zig
```

```diff
diff --git a/src/cli.zig b/src/cli.zig
index a5530a7..5137c09 100644
--- a/src/cli.zig
+++ b/src/cli.zig
@@ -1,7 +1,7 @@
 //! The area root of `src/cli/`: `src/main.zig`'s test block names this file, and this file names
 //! every file of the area, so a file added under `src/cli/` is referenced here rather than in
 //! `src/main.zig`. Zig analyzes only what it references: a file no other file names reaches the
-//! build through the block below, and the tests of `src/cli/` run because of it. Nothing is
+//! build through the block below, and its tests run because of it. Nothing is
 //! re-exported; the area's files are imported by path from the files above them.
 
 test {
diff --git a/src/cli/dequantize.zig b/src/cli/dequantize.zig
index 556e5b3..96c37bf 100644
--- a/src/cli/dequantize.zig
+++ b/src/cli/dequantize.zig
@@ -64,7 +64,9 @@ fn write_row(out: *Writer, allocator: std.mem.Allocator, tensor: Tensor, row: u6
 
 // ---------------------------------------------------------------------------
 // Tests: every tensor here is hand-built — a `TensorInfo` and the bytes of its own data section —
-// because no test of this file reads a model file. Every fixture is F32, the one format whose
+// except the one command-level test, which writes a whole one-shard model with `gguf/builder.zig`
+// into a temporary directory and opens it. No test of this file reads one of the real model files
+// under `models/`. Every fixture is F32, the one format whose
 // decoded values are exact, so the printed lines are the row's own values: element `i` of the
 // tensor's bytes holds the value `i + 1`, and `{e}` prints those twelve values as `1e0` to `1.2e1`.
 // ---------------------------------------------------------------------------
diff --git a/src/cli/inspect.zig b/src/cli/inspect.zig
index a00f19c..3008fdf 100644
--- a/src/cli/inspect.zig
+++ b/src/cli/inspect.zig
@@ -187,7 +187,8 @@ pub fn inspect(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !void
 // Tests: every fixture here is hand-built — a `TensorInfo`, or a whole `ModelFiles` of
 // `gguf_file.File`s whose `bytes` are empty — except the one command-level call, which opens a
 // whole one-shard model that `gguf/builder.zig` wrote into a temporary directory. No test of this
-// file reads a model.
+// file reads one of the real model files under `models/`: the only model file any test of this
+// file opens is the one this repository wrote.
 // The byte counts are `row_bytes(type, n) = ceil(n / block_elements) × block_bytes`, from
 // `gguf/tensor_type.zig`: Q4_K 256 elements / 144 bytes, Q8_0 32 / 34, IQ3_S 256 / 110,
 // Q6_K 256 / 210, F16 and BF16 1 / 2, F32 1 / 4.
diff --git a/src/gguf.zig b/src/gguf.zig
index f495147..18949db 100644
--- a/src/gguf.zig
+++ b/src/gguf.zig
@@ -1,8 +1,8 @@
 //! The area root of `src/gguf/`: `src/main.zig`'s test block names this file, and this file
 //! names every file of the area, so a file added under `src/gguf/` is referenced here rather
 //! than in `src/main.zig`. Zig analyzes only what it references: a file no other file names
-//! reaches the build through one of the blocks below, and the tests of `src/gguf/` run because
-//! of them. Nothing is re-exported: the area's files are imported by path from the files above
+//! reaches the build through one of the blocks below, and its tests run because of them. Nothing
+//! is re-exported: the area's files are imported by path from the files above
 //! them, and `build.zig` hands `src/gguf/tensor_type.zig` to `tests/golden/` as a module of its
 //! own.
 
diff --git a/src/quant.zig b/src/quant.zig
index 6eaa852..a2c41c6 100644
--- a/src/quant.zig
+++ b/src/quant.zig
@@ -1,8 +1,9 @@
 //! The module root at `src/` for a test module that lives outside this directory. Zig resolves a
 //! module's relative `@import` inside the directory of that module's root file, so a test rooted
 //! in `tests/golden/` cannot name `src/quant/dequantize.zig` as a path; it imports this root
-//! instead. Only names are re-exported here: `main.zig` imports the same files directly, and
-//! nothing below re-declares a type, a function or a table of entries. It is also the area root
+//! instead. Only names are re-exported here: `main.zig` imports `quant/dequantize.zig` for its
+//! product code and this root for the tests of the area, and nothing below re-declares a type, a
+//! function or a table of entries. It is also the area root
 //! of `src/quant/`: the block at the end names every file of the area, so a file no other file
 //! imports still reaches the build and its tests run.
 
diff --git a/src/quant/dequantize.zig b/src/quant/dequantize.zig
index c53ef43..fbb8e1c 100644
--- a/src/quant/dequantize.zig
+++ b/src/quant/dequantize.zig
@@ -681,9 +681,10 @@ test "rows past the tensor's last row are refused, and leave out untouched" {
     try expect_untouched(&norm_three);
 
     // A row index so far past the tensor that a byte offset worked out before the comparison would
-    // wrap or overflow: 2^32 rows of 68 bytes is 275 gigabytes past a 204-byte tensor, 2^40 is 75
-    // terabytes, and `maxInt(u64)` is the case a multiply before the guard dies on — its product
-    // wraps to 92, well inside the tensor. Both formats, and `out` untouched in every case.
+    // overflow: 2^32 rows of 68 bytes is 292 gigabytes, far past a 204-byte tensor, and 2^40 rows
+    // of it is 75 terabytes. `maxInt(u64)` names the case a multiply before the guard dies on:
+    // Zig's `*` traps on overflow ("integer overflow") instead of wrapping, and the guard divides
+    // first, so that product is never formed. Both formats, and `out` untouched in every case.
     for ([_]u64{ 1 << 32, 1 << 40, std.math.maxInt(u64) }) |far| {
         @memset(&row, unwritten);
         try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, far, &row));
diff --git a/src/quant/iq_tables.zig b/src/quant/iq_tables.zig
index 893e6a2..73e8a5c 100644
--- a/src/quant/iq_tables.zig
+++ b/src/quant/iq_tables.zig
@@ -6,9 +6,12 @@
 //! every table with the file that `tests/golden/gen/run.sh` writes out of ggml's own arrays, so a
 //! typo in any of the 1792 grid entries below fails there whatever else the model does.
 //!
-//! The grid entries hold four element values packed little-endian into one integer: ggml reads
-//! them back as a `const uint8_t *`, and `quant/iq3_xxs.zig` does the same with shifts, so entry
-//! `n` of `iq3xxs_grid` gives the values of elements 0..3 of its group in bytes 0, 1, 2 and 3.
+//! The u32 grids hold four element values each, packed little-endian into one integer, and
+//! `iq2s_grid`'s u64 entries hold eight: ggml reads them back as a `const uint8_t *`
+//! (`dequantize_row_iq2_s`, `ggml/src/ggml-quants.c:2561`), and `quant/iq2_s.zig` reads them as
+//! eight bytes of its own, so entry `n` of `iq3xxs_grid` gives the values of elements 0..3 of its
+//! group in bytes 0, 1, 2 and 3, and entry `n` of `iq2s_grid` the eight values of its own group
+//! in bytes 0..7.
 
 const std = @import("std");
 const assert = std.debug.assert;
diff --git a/tests/golden/ops_test.zig b/tests/golden/ops_test.zig
index 31d41db..0ca00e1 100644
--- a/tests/golden/ops_test.zig
+++ b/tests/golden/ops_test.zig
@@ -343,7 +343,7 @@ test "a case header field used as a section length is refused" {
     try std.testing.expectError(error.TruncatedCase, first_case(&rms, .f32));
     // A q4_K case whose vector is one whole q4_K block wider, in a buffer the size of the 33 424
     // bytes the first matvec case really takes: 2 816 elements over 16 rows costs 25 344 bytes of
-    // operand a, 1 440 more than the file gives that case.
+    // operand a, 2 304 more than the file gives that case — one more block a row, 16 rows.
     var wide_a: [33_424]u8 = undefined;
     @memcpy(&wide_a, matvec_bin[0..33_424]);
     @memcpy(wide_a[0..16], &header(12, 2_816, 16, 32));
diff --git a/tests/golden/sample.zig b/tests/golden/sample.zig
index 9193013..7b8d2a3 100644
--- a/tests/golden/sample.zig
+++ b/tests/golden/sample.zig
@@ -154,8 +154,9 @@ pub const case_vector_elements_max: u32 = element_count_max;
 /// Most rows of operand `a` one case may declare. Units: rows. The matvec cases were generated
 /// with 16 rows of one model tensor each, and that is the most any case declares.
 pub const case_row_count_max: u32 = 16;
-/// Most cases one op file may hold. Units: cases. `matvec.bin` holds one case per format the
-/// product covers, which is more than the single-case files hold.
+/// Most cases one op file may hold. Units: cases. `matvec.bin` holds one case for each of the
+/// five formats its goldens start with — q4_K, q6_K, iq3_s, iq4_xs and bf16 — which is more than
+/// the single-case files hold.
 pub const case_count_max: u32 = 5;
 
 /// One op case: what its header declares, and the three section lengths derived from that.
```
