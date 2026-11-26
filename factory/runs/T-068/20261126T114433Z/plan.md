PLAN
## T-068: Kill or claim every surviving mutant in the GGUF cursor, header and tensor types

## 1. Goal

The named mutation run over `src/gguf/cursor.zig`, `src/gguf/header.zig` and
`src/gguf/tensor_type.zig` is measured at **46 of 46 mutants killed, 0 survivors, 0 equivalents**
at this base (Appendix B), so there is nothing to kill and nothing to claim; what the task still
needs is the fixture pin `factory/proposals` asked for and this task restates: one test that opens
the shared GGUF fixture through `model_files.open` and asserts the tensor's element type and byte
length, so that changing `.f32` to `.f16` at `src/gguf/testing.zig:34` can no longer pass the suite.

## 2. Assumptions

1. **"Kill or claim" is already answered by the measurement.** The run was executed in this
   session at the task base `34e9379` and at the changed tree; both print the same numbers
   (Appendix B). No test is added for a mutant that is already killed, and
   `tests/equivalent_mutants.jsonl` gains no line: a claim for a mutant the tests kill is a false
   claim, and the evaluator judges each claim. The report's job is to quote the run and state the
   zero.
2. **Where the new test goes.** It goes into the `test` block at the end of
   `src/gguf/model_files.zig` — not into `src/gguf/testing.zig`, which is the file the acceptance
   names. Reason, measured: `src/gguf/model_files.zig:28` already has
   `const gguf_testing = @import("testing.zig");`, so any `@import("model_files.zig")` written
   inside `testing.zig` puts those two files on an import cycle, and the analyzer then answers
   `"cycle_files": ["src/gguf/model_files.zig", "src/gguf/testing.zig"]` (Appendix B), which is
   `import_cycles = 2` against the `no-import-cycles` gate `<= 0` (gate, `fitness/manifest.json`).
   The alternative — a new file under `tests/` — needs a root in `build.zig` (the `referenced-files`
   gate `<= 0`, "Every Zig file under `src/`, `tests/` and `bench/` is reached through .zig imports
   from a root that build.zig names") and would re-run every test of every `src/gguf/` file it
   imports inside a second module. Both widen the diff beyond what the task's own file list allows;
   one `test` block in the file that owns `open` is the smallest placement that keeps every gate
   green. **Deviation from the acceptance's file list: one added `test` block in
   `src/gguf/model_files.zig`.** No product line of any file changes.
3. **The data buffer's owner.** `build_shard(buffer, data)` finishes with the caller's `data`
   (`src/gguf/testing.zig:35`), so the test owns that array and fills it. It fills it with a
   pattern, not `@splat(0)`: the builder writes zero padding (the comment at
   `src/gguf/builder.zig:35`, "Bytes of zero padding copied at a time", above `zeros_chunk_bytes`
   at line 36), so a zero-filled `data` would
   let a byte comparison agree with the file's padding by luck.
4. **Spelling.** `@backingInt(x)`, not `@intFromEnum(x)`: Zig 0.17's `zig fmt` rewrites the second
   into the first (measured: `zig fmt --check` failed on a line spelling `@intFromEnum`, and `zig
   fmt` changed only that line).
5. **The report quotes its own run.** The implementer runs the named command and quotes *its*
   output. Appendix B's numbers are this session's measurements at the task base, for comparison;
   if they differ, the report says so rather than copying the plan.

## 3. Files

| path | change | purpose |
| --- | --- | --- |
| `src/gguf/model_files.zig` | `+39 −0` (`git diff --numstat`), `wc -l` 1134 → 1173; Appendix A (47 lines, one `diff` fence) | one new `test` block appended after the file's last test (`:1121 test "open on a directory is refused before anything is mapped"`): the fixture pin |
| `src/gguf/cursor.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig` | unchanged, `+0 −0` | the mutation run's three named files. Every mutant of each is killed (Appendix B), and no product bug was found, so no line moves — the task says the product should not change unless a real bug turns up, and none did |
| `src/gguf/testing.zig` | unchanged | the fixture keeps `.f32` at line 34. Editing it is the *probe* of §7 item 7, never the change |
| `tests/equivalent_mutants.jsonl` | unchanged | 0 survivors measured, so no claim line to append |
| `build.zig`, `build.zig.zon`, `tests/**`, `bench/**`, `fitness/**` | unchanged | see §2 item 2; `fitness/` is not an implementer path at all |

## 4. Design

This is a tests-only change: no new product type, function, constant or error set. §4.1 is the new
test and what each of its checks holds, §4.2 is why each check can fire, §4.3 is what the mutation
run says and what the report must state.

### 4.1 The new test

`test "the fixture this area shares opens, and its one tensor is the F32 row it is built as"`,
Appendix A in full. Its checks, with the arithmetic spelled out:

* Precondition, before any assertion: `find_tensor(&model, gguf_testing.fixture_tensor_name) orelse
  return error.TestUnexpectedResult`. The name is `fixture_tensor_name = "t"`
  (`src/gguf/testing.zig:16`), the same name `build_shard` writes at `src/gguf/testing.zig:34`.
* `expectEqual(@as(u16, 1), model.shard_count)` — postcondition on `open` over a name with no
  `-NNNNN-of-NNNNN-` field: exactly one shard is registered. `build_shard` builds a file with no
  `split.count` entry (`src/gguf/testing.zig:28-29` in the doc comment; `gguf_builder.Builder.init
  (buffer, 1, 0)` at line 33, where that `1` is the file count).
* `expectEqualStrings(gguf_testing.fixture_tensor_name, tensor.info.name)` — the name round-trips
  through the file's length-prefixed string field.
* `expectEqual(@as(u32, 0), @backingInt(tensor.info.tensor_type))` — the id the bytes carry. `0` is
  `f32` in `src/gguf/tensor_type.zig:20`, and `docs/GGUF.md:62` is the table row
  `| 0 | F32 | 1 | 4 |`.
* `expectEqual(@as(u64, 48), tensor.data.len)` — 12 elements (`fixture_row_elements`,
  `src/gguf/testing.zig:17`) times 4 bytes an element (`element_bytes_max`,
  `src/gguf/tensor_type.zig:47`: "Widest element in the table: F32") = 48.
* `expectEqualSlices(u8, &data, tensor.data)` — invariant: the mapped bytes the tensor view points
  at are the 48 bytes the caller wrote, in the order written. `model_files.zig`'s header comment
  states the borrowing rule this pins: each `File` **borrows** its `bytes`, "for one that `open`
  builds, those bytes are the mapping stored beside it in `maps`".

No `assert(` call is added: the analyzer counts only tokens named `assert`
(`fitness/analyzer/src/main.zig:400`), and these are `std.testing.expect*` calls, so
`asserts`, `density_functions` and `assert_density` are unchanged (§8).

### 4.2 Why each check can fire

* Element type: `.f16` at `src/gguf/testing.zig:34` writes id 1, so the `@backingInt` check fails.
  Measured probe in §7 item 7. Any other type in the 13-type table moves the id and the byte length
  together; the two checks are independent, so a wrong id with a right length (or the reverse) still
  fails one of them.
* Byte length: `tensor.data.len` comes from `tensor_info.byte_count` →
  `tensor_type.row_bytes` (`src/gguf/file.zig:153`), so `f16`'s 2 bytes an element prices 24 and
  the `48` check fails as well. The number 48 is a literal, not `fixture_row_elements * 4`: a
  constant-vs-constant comparison would restate the fixture instead of pinning the file.
* Name and bytes: the `expectEqualStrings` and `expectEqualSlices` checks fail if `open`,
  `check_data` or `find_tensor` points the view at the wrong offset or length; the padding before
  the data section is zero and the pattern is not, so a slice that started 32 or 64 bytes early
  cannot match.
* The fixture is asymmetric where endianness matters: its dimensions are
  `&.{ fixture_row_elements, 1, 1, 1 }` = `{12, 1, 1, 1}`, read as four `u64`. Read big-endian,
  the 12 becomes `0x0C00000000000000` = 864_691_128_455_135_232, which passes
  `read_dimensions`' cap `element_count_max = 1 << 45` = 35_184_372_088_832
  (`src/gguf/tensor_info.zig:45,133`) and so fails the `try` on `open`. A type id of `0` read
  either way stays `0`, so it is the dimensions and the priced length that carry that half.
* Every check is reached by a real file: `tmp.dir.writeFile` then `open`, which memory-maps and
  parses it. Nothing hand-assembles a `File`.

### 4.3 What the mutation run says, and what the report states

Measured twice in this session (Appendix B), at the task base and on a copy carrying Appendix A:

```
### Mutation: 46 of 46 mutants killed (all of `src/gguf/cursor.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig`)
7 did not compile and count for nothing; 410 s.
No mutant survived.
```

`mutants_generated: 53`, `mutants_planted: 46`, `mutants_killed: 46`, `mutants_survived: 0`,
`mutants_equivalent: 0`, `mutants_invalid: 7`, `mutants_truncated: false`. The 53 split
`cursor.zig` 28, `header.zig` 16, `tensor_type.zig` 9; the operators and their counts are in
Appendix B. The report states these numbers, states that no mutant survived and therefore that
`tests/equivalent_mutants.jsonl` gains nothing, and states that the seven non-compiling mutants
are counted separately by `fitness/mutate.sh` and need no claim.

## 5. Template

* `src/gguf/model_files.zig:1039 test "close unmaps every shard, and a second close unmaps nothing"`
  — the in-file shape to copy: `std.Io.Threaded` + `defer deinit`, `std.testing.tmpDir` +
  `defer cleanup`, `tmp.dir.writeFile(io, .{ .sub_path = …, .data = … })`,
  `gguf_testing.tmp_path(&path_buffer, &tmp, …)`, `open`, `defer close(&model, io)`,
  `find_tensor(...) orelse return error.TestUnexpectedResult`, `expectEqualSlices`.
* `src/cli/dequantize.zig:202 test "the command refuses through a shard this repository wrote,
  mapped and parsed whole"` and `src/cli/inspect.zig:231 test "the shard a report is read from is
  unregistered even when the config is refused"` — the two existing users of
  `gguf_testing.build_shard`: where the `[1024]u8` shard buffer, the
  `[gguf_testing.fixture_row_elements * 4]u8` data array and the `[128]u8` path buffer come from.
  Neither opens the fixture for its tensors (they drive refusals), which is why neither pins the
  element type.

Appendix A is that shape plus the type and length checks; no other file's shape is used.

## 6. Steps

The change is small enough that the whole thing is Appendix A; everything else is verification.

1. Appendix A's `diff` fence is in the tree already (the orchestrator applies it with `git apply`
   when the plan passes; it was checked against a pristine copy of `34e9379` with
   `git apply --check -p1` → `APPLY_OK`). Check the file grew as planned:
   `wc -l src/gguf/model_files.zig` → `1173`, and
   `git diff --numstat 34e9379 -- src/gguf/model_files.zig` → `39	0	src/gguf/model_files.zig`.
   Do **not** use `git diff HEAD` or `git show HEAD:src/gguf/model_files.zig` as the "before" text:
   `HEAD` (`34e9379 factory: start T-068`, plus the applied commit) already contains the change.
2. `zig build && zig build test; echo $?` → `0`. The `failed command: … --listen=-` lines some test
   binaries print are stderr noise from the golden tests; the exit code is the verdict.
3. `zig build test --summary all | grep 'Build Summary'` →
   `Build Summary: 29/29 steps succeeded; 578/578 tests passed`. Measured on the tree with
   Appendix A; the same command at the base prints `29/29 steps succeeded; 577/577 tests passed`.
   (In a *read-only* tree the `std.testing.tmpDir` tests fail and this line reads differently; the
   implementer's worktree is writable.)
4. `zig fmt --check src tests build.zig` → no output, exit 0. Appendix A already spells
   `@backingInt` (§2 item 4); if a hand edit changes it, `zig fmt` will change it back.
5. `fitness/run.sh . "$TMPDIR/fitness"` → every gate passes. The rows are in §8.
6. The task's own run, with the change in place (about 410-560 s measured; give it a `timeout` of
   its own):

   ```sh
   fitness/mutate.sh . "$TMPDIR/m" HEAD src/gguf/cursor.zig src/gguf/header.zig src/gguf/tensor_type.zig
   ```

   Expected: the three lines of §4.3 — `46 of 46 mutants killed`,
   `7 did not compile and count for nothing`, `No mutant survived.` `HEAD` is only a label here:
   the three named files are mutated whole, not by diff.
7. Report in `round-N/implementer.md`: quote step 6's own summary lines and the JSON counters, say
   explicitly that `mutants_survived` is 0 and `tests/equivalent_mutants.jsonl` is therefore
   unchanged, and give the two probes of §7 item 7 with where each was run. Write no other file.

## 7. Tests

One new test declaration; the rest of the list is what the change does *not* need, and the probes
that show the new test is not decorative.

1. `test "the fixture this area shares opens, and its one tensor is the F32 row it is built as"`
   (Appendix A) pins, in order: `shard_count == 1`, the name `"t"` round-tripping, the type id
   `@backingInt(tensor.info.tensor_type) == 0`, `tensor.data.len == 48`, and the 48 bytes being
   exactly the pattern the caller wrote.
2. `shard_count == 1` is the single-shard half: the same `open` over a name carrying
   `-00001-of-00002-` is pinned by `:948 test "open maps a three-shard model, …"`, and this check
   fails if the single-name path registers a different number of slots.
3. The name check fails if the length-prefixed name field is read at the wrong place: the expected
   value is the constant `fixture_tensor_name` and the actual is the bytes the file carries, which
   is the direction that can disagree.
4. The type id and the length are the two pins the T-060 proposal asked for, and they are separate
   checks: id 0 with length 24, or id 1 with length 48, each fails exactly one of them.
5. The byte comparison pins the view, not just the size: 48 bytes of zeros elsewhere in the file
   (header padding, the gap to the default alignment) would match a zero-filled `data`; the pattern
   `@truncate(index *% 251)` makes only the tensor's own 48 bytes match.
6. Boundary note, not a new case: the type id 0 reads the same in either byte order, so this test
   is not what pins byte order; §4.2's last bullet names the values that do. The endianness mutants
   in `cursor.zig` (2 of them, Appendix B) are killed by that file's own tests.
7. Negative space, run as probes (Appendix B): with `.f16` at `src/gguf/testing.zig:34`,
   **the base tree is green** — `zig build test` exits `0`, 577 declarations, which is the hole the
   task describes — while the tree carrying Appendix A fails:
   `expected 0, found 1` inside
   `test 'the fixture this area shares opens, and its one tensor is the F32 row it is built as'`,
   `298 pass, 1 fail (299 total)` for that step, `27/29 steps succeeded (1 failed);
   577/578 tests passed (1 failed)` overall. Both probes were run in writable scratch copies; the
   implementer does not need to re-run them, but naming them in the report is how the pin's value
   is evidenced.
8. Nothing is added for the three named files: each of their 53 mutants is killed or
   non-compiling (Appendix B), so a test for any of them would be a test of a killed mutant. If the
   implementer's run in §6 step 6 reports a survivor, the plan's answer is to name the input that
   kills it in the report and add that test; the survivor tables of Appendix B are the place to look
   first.
9. Limits this test deliberately does not touch: `tensor_count_max = 4096`,
   `metadata_count_max = 1024`, `tensor_type_id_max`, `row_elements_max`. Those are pinned by the
   `limit` mutants Appendix B lists (4 in `header.zig`, 4 in `tensor_type.zig`), all killed; a
   fixture at 1 tensor and 0 entries sits far inside them and adds nothing.

## 8. Fitness risks

Row = manifest id, metric, `op`, gate, and the two measured values (base tree, tree with
Appendix A). The base column is the run.sh table of the read-only planner worktree plus the
analyzer's `.summary` of both trees; the full run.sh table was not re-run for the changed tree in
this session; the full table for the changed tree is Appendix B.6, where every gate
passes.

| id | metric | op | gate | base | with Appendix A |
| --- | --- | --- | --- | --- | --- |
| tests | `test_ok` | `== 1` | yes | 0 in the read-only worktree (`std.testing.tmpDir` cannot write `.zig-cache/tmp`); `0 → 29/29 steps succeeded; 577/577 tests passed` in a writable copy | writable copy: `29/29 steps succeeded; 578/578 tests passed`, exit 0 |
| tests-never-shrink | `tests` | `no_decrease` | yes | 459 | 460 |
| assertion-density | `assert_density` | `>= 2` (fixed) | yes | 2.04296875 (`asserts` 545, `density_functions` 256) | unchanged: 2.04296875, 545, 256 — `test` blocks are not functions, and no `assert(` is added |
| no-vacuous-asserts | `vacuous_asserts` | `<= 0` | yes | 0 | 0 |
| explicit-int-sizes | `usize_count` | `no_increase` | yes | 0 | 0 — the new block spells every literal `@as(u16, …)`, `@as(u32, …)`, `@as(u64, …)` and declares no `usize`; `tensor.data.len` is a `usize` *expression* at the std boundary but adds no token |
| no-import-cycles | `import_cycles` | `<= 0` | yes | 0 | 0 — this is the gate that rules out putting the test in `src/gguf/testing.zig` (§2 item 2, measured 2 there) |
| referenced-files | `unreferenced_files` | `<= 0` | yes | 0 | 0 — no file is added, so no `build.zig` root is needed |
| registered-files | `unregistered_files` | `<= 0` | yes | 0 | 0 |
| layering | `layer_violations` | `<= 0` | yes | 0 | 0 — no import is added anywhere |
| line-length | `line_length_max` | `<= 100` | yes | 100 | 100 — Appendix A's longest line is 98 columns |
| fn-lines | `fn_lines_max` | track | no | 65 | 65 |
| allocation-failure-tests | `alloc_untested_files` | `<= 0` | yes | 0 | 0 — `allocation_sites` stays 3 |
| no-surviving-mutants | `mutants_survived` | `<= 0` | yes | not applicable (no run at plan time for the diff) | the round's gate run plants nothing: the only changed lines are inside a `test` block, and `fitness/mutate.sh` skips `test` bodies. The evidence for the acceptance is the named run of §6 step 6, measured 0 survivors |
| mutation-runs | `mutation_ok` | `== 1` | yes | pass | the round's run finishes (0 planted is a finished run) |
| format | `fmt_ok` | `== 1` | yes | 1 | 1 — Appendix A is `zig fmt --check` clean as pasted |

`fuzz_edges` is not predicted: it is Zig's own edge count and moves between runs of one tree.

```fitness-prediction
{"tests": 460, "loc": 24490, "functions": 334, "density_functions": 256, "asserts": 545, "assert_density": 2.04296875, "fn_lines_max": 65, "line_length_max": 100, "usize_count": 0, "vacuous_asserts": 0, "todo_count": 0, "history_refs": 0, "parse_errors": 0, "unbounded_loops": 0, "swallowed_errors": 0, "recursive_fns": 0, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "unreferenced_files": 0, "unregistered_files": 0, "allocation_sites": 3, "alloc_untested_files": 0, "fuzz_tests": 6, "files": 57, "test_ok": 1, "build_ok": 1, "fmt_ok": 1, "fuzz_ok": 1, "mutation_ok": 1, "mutants_survived": 0}
```

## 9. Out of scope

* No product line changes anywhere: not in `src/gguf/cursor.zig`, `src/gguf/header.zig`,
  `src/gguf/tensor_type.zig`, `src/gguf/testing.zig`, `src/gguf/file.zig`, `src/gguf/builder.zig`
  or `src/gguf/tensor_info.zig`. No bug was found (§4.3), so the task's product-fix branch does not
  apply.
* Do not edit `src/gguf/testing.zig`. Changing `.f32` there is §7 item 7's probe; the change under
  review keeps it.
* Do not add lines to `tests/equivalent_mutants.jsonl`. It has 12 claims from earlier tasks, all
  for survivors those tasks measured; adding a claim for a mutant the run kills is a false claim.
* Do not create a file under `tests/`, and do not touch `build.zig`, `build.zig.zon`, `bench/`,
  `fitness/**`, `docs/**`, `BACKLOG.md` or `factory/**` (§2 item 2 explains why the new test is not
  a `tests/` file; adding one would also need a `build.zig` root).
* Do not move the new test into `src/gguf/testing.zig` "to match the acceptance list": that is the
  import cycle of §2 item 2, and it fails the `no-import-cycles` gate.
* No mutation run over all of `src/`, and no mutation run except the one command of §6 step 6 (one
  whole-tree pass runs about 500 s with the diff unchanged, which is the stall the watchdog stops).
  Do not run mutation probes on the new test (no plant, no `@truncate` tweak): the evaluator plants
  what it wants.
* Write no report file other than `round-N/implementer.md`, and do not restate Appendix A in it.

## Appendix A — the change, as one `diff` fence (47 lines)

`git apply -p1` of this block onto a pristine copy of `34e9379` was checked in this session
(`git apply --check -p1` prints nothing, exit 0). It is the whole product-side change; the
implementer writes nothing here.

```diff
diff --git a/src/gguf/model_files.zig b/src/gguf/model_files.zig
index 2b820e4..5f6672e 100644
--- a/src/gguf/model_files.zig
+++ b/src/gguf/model_files.zig
@@ -1132,3 +1132,42 @@ test "open on a directory is refused before anything is mapped" {
         open(io, std.testing.allocator, gguf_testing.tmp_subdirectory),
     );
 }
+
+test "the fixture this area shares opens, and its one tensor is the F32 row it is built as" {
+    // `gguf_testing.build_shard` writes the shard this area's `open` tests share, and it picks
+    // the tensor's element type itself: `.f32`, `fixture_row_elements` of them. No other test
+    // reads that choice back; with `.f16` at `testing.zig:34` the whole suite still passes. So
+    // the type id and the byte length it prices are pinned here and nowhere else in the tree.
+    var data: [gguf_testing.fixture_row_elements * 4]u8 = undefined; // four bytes in an F32
+    for (&data, 0..) |*byte, index| byte.* = @truncate(index *% 251); // a pattern, never zeros
+    var shard_buffer: [1024]u8 = undefined;
+    const shard_bytes: []const u8 = try gguf_testing.build_shard(&shard_buffer, &data);
+    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
+    defer threaded.deinit();
+    const io: std.Io = threaded.io();
+    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{}); // a real directory, as `open` needs
+    defer tmp.cleanup();
+    try tmp.dir.writeFile(io, .{
+        .sub_path = gguf_testing.fixture_shard_name,
+        .data = shard_bytes,
+    });
+    var path_buffer: [128]u8 = undefined;
+    const path: []const u8 = gguf_testing.tmp_path(
+        &path_buffer,
+        &tmp,
+        gguf_testing.fixture_shard_name,
+    );
+
+    var model: ModelFiles = try open(io, std.testing.allocator, path);
+    defer close(&model, io);
+    try std.testing.expectEqual(@as(u16, 1), model.shard_count); // one file: no "-of-" in a name
+
+    const tensor: Tensor = find_tensor(&model, gguf_testing.fixture_tensor_name) orelse
+        return error.TestUnexpectedResult; // the fixture's only tensor is the name it shares
+    try std.testing.expectEqualStrings(gguf_testing.fixture_tensor_name, tensor.info.name);
+    // The id this file carries is 0, and `docs/GGUF.md`'s table row `| 0 | F32 | 1 | 4 |` prices
+    // that at four bytes an element: twelve elements, so 48 bytes of the mapping are this row's.
+    try std.testing.expectEqual(@as(u32, 0), @backingInt(tensor.info.tensor_type));
+    try std.testing.expectEqual(@as(u64, 48), tensor.data.len);
+    try std.testing.expectEqualSlices(u8, &data, tensor.data); // and they are the bytes written
+}
```

## Appendix B — what was measured, and where

Every block below is command output from this session. The scratch trees are copies of
`34e9379` under `$TMPDIR`: `s3` is the base, `s2` carries Appendix A, `s1` is the rejected
placement of §2 item 2.

### B.1 the named run, at the base and with Appendix A (53 lines)

```text
### Mutation: 46 of 46 mutants killed (all of `src/gguf/cursor.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig`)

7 did not compile and count for nothing; 410 s.

No mutant survived.
---
{
  "base": "HEAD",
  "files": [
    "src/gguf/cursor.zig",
    "src/gguf/header.zig",
    "src/gguf/tensor_type.zig"
  ],
  "zig_files_changed": 3,
  "mutants_generated": 53,
  "mutants_truncated": false,
  "mutants_planted": 46,
  "mutants_killed": 46,
  "mutants_survived": 0,
  "mutants_equivalent": 0,
  "mutants_invalid": 7,
  "seconds": 410,
  "survivors": [],
  "equivalents": [],
  "mutation_score": 1
}
---
### Mutation: 46 of 46 mutants killed (all of `src/gguf/cursor.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig`)

7 did not compile and count for nothing; 561 s.

No mutant survived.
---
{
  "base": "HEAD",
  "files": [
    "src/gguf/cursor.zig",
    "src/gguf/header.zig",
    "src/gguf/tensor_type.zig"
  ],
  "zig_files_changed": 3,
  "mutants_generated": 53,
  "mutants_truncated": false,
  "mutants_planted": 46,
  "mutants_killed": 46,
  "mutants_survived": 0,
  "mutants_equivalent": 0,
  "mutants_invalid": 7,
  "seconds": 561,
  "survivors": [],
  "equivalents": [],
  "mutation_score": 1
}
```

### B.2 the 53 mutants by file and operator (14 lines)

```text
$ jq -r ".file" mutants.txt | sort | uniq -c
     28 src/gguf/cursor.zig
     16 src/gguf/header.zig
      9 src/gguf/tensor_type.zig
$ jq -r ".operator" mutants.txt | sort | uniq -c
      6 arithmetic
      8 boundary
      2 endian
     11 guard-delete
      3 guard-swap
      8 limit
      4 negate
      5 operand
      6 statement-delete
```

### B.3 the import cycle of the rejected placement (12 lines)

```text
$ cd "$TMPDIR/s1"   # the same test written in src/gguf/testing.zig, importing model_files.zig
$ analyzer --build build.zig $(find src tests -name "*.zig" | sort) | jq .layering
{
  "violations": [],
  "cycle_files": [
    "src/gguf/model_files.zig",
    "src/gguf/testing.zig"
  ],
  "unlisted_areas": []
}
$ cd "$TMPDIR/s2"   # Appendix A in place
{"violations":[],"cycle_files":[],"unlisted_areas":[]}
```

### B.4 the `.f16` probes (11 lines)

```text
$ sed -i "s/\\.f32, 0);/.f16, 0);/" src/gguf/testing.zig   # build_shard, line 34
# base tree, no new test (s3):
PROBE2 exit=0
# tree with Appendix A (s2):
PROBE1 exit=1
+- run test 298 pass, 1 fail (299 total)
Build Summary: 27/29 steps succeeded (1 failed); 577/578 tests passed (1 failed)
error: 'gguf.model_files.test.the fixture this area shares opens, and its one tensor is the F32 row it is built as' failed:
       expected 0, found 1
# the same tree with .f32 restored:
Build Summary: 29/29 steps succeeded; 578/578 tests passed
```

### B.5 the two analyzer summaries (5 lines)

```text
$ analyzer --build build.zig $(find src tests -name "*.zig" | sort) | jq -c .summary
# base (34e9379, worktree):
{"files":57,"functions":334,"tests":459,"loc":24451,"fn_lines_max":65,"line_length_max":100,"asserts":545,"assert_density":2.04296875,"density_functions":256,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":3,"vacuous_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0}
# with Appendix A (scratch s2):
{"files":57,"functions":334,"tests":460,"loc":24490,"fn_lines_max":65,"line_length_max":100,"asserts":545,"assert_density":2.04296875,"density_functions":256,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":3,"vacuous_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0}
```


### B.6 the full fitness table with Appendix A applied (8 lines)

```text
$ cd "$TMPDIR/s2" && fitness/run.sh . "$TMPDIR/fit-s2"    # exit 0, every gate pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.04296875 | >= 2 | 2.04296875 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
```

The `fuzz_edges` row moves between runs of one tree (846 then 836 in the two full runs of this
session), which is why it is not in the `fitness-prediction` block of §8. `zig fmt` also rewrote
one line of the draft from `@intFromEnum(tensor.info.tensor_type)` to
`@backingInt(tensor.info.tensor_type)`, which is where §2 item 4 comes from.
