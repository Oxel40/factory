PLAN
## T-068: Kill or claim every surviving mutant in the GGUF cursor, header and tensor types

## 1. Goal

Run the named-file mutation pass over `src/gguf/cursor.zig`, `src/gguf/header.zig` and
`src/gguf/tensor_type.zig` and settle every mutant it produces: this plan measured that run and it
kills all 46 planted mutants, so the claim list in `tests/equivalent_mutants.jsonl` stays empty and
the only code added is the pin T-060 proposal 1 asks for — one test that opens
`src/gguf/testing.zig`'s shared fixture through `model_files.open` and asserts the tensor's element
type and byte length.

## 2. Assumptions (every number measured in this session, base `f486024`)

- **The named run leaves no survivor, so there is nothing to claim.** The task's own command line,
  one run over the three named files (`Appendix B` holds its report verbatim):

  ```
  ### Mutation: 46 of 46 mutants killed (all of `src/gguf/cursor.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig`)
  7 did not compile and count for nothing; 564 s.
  No mutant survived.
  ```

  `survivors` is `[]` in the run's JSON, so acceptance 1 holds with an empty claim list, and the
  report's "every claim with its reason" is the sentence *there are none*. Split across three
  single-file runs (Appendix B) the same mutants are 28/28 killed in 512 s, 15/15 in 37 s (1 invalid)
  and 3/3 in 20 s (6 invalid) — 46 planted of 53 generated, 7 invalid.
- **The 7 invalid mutants are the tool's, not survivors, and nothing goes to the claim file for
  them.** They are `limit` mutants of container constants that the same file pins by equality at
  comptime (`src/gguf/tensor_type.zig:60` holds `assert(block_elements_max == block_elements(.q4_k));`,
  so `block_elements_max: u32 = 258` cannot compile; the same for `block_bytes_max`,
  `element_bytes_max` and `tensor_type_id_max`, and for `magic_gguf` in `src/gguf/header.zig`, whose
  comptime block equates it to `std.mem.readInt(u32, "GGUF"[0..4], .little)`), plus the two
  `guard-delete` mutants of `row_bytes`, which leave an inferred error set that
  `std.testing.expectError(error.TooManyElements, …)` cannot be built from. They "count for nothing"
  in the tool's words and appear in neither `survivors` nor `equivalents`.
- **The pin goes in `src/gguf/model_files.zig`, not `src/gguf/testing.zig`.** T-060's retro offers
  either. A test block in `testing.zig` that imports `model_files.zig` makes that file read a higher
  layer, and the `no-import-cycles` gate fails: the probe in `Appendix C` prints `"import_cycles": 2`
  with `"cycle_files": [ "src/gguf/model_files.zig", "src/gguf/testing.zig" ]`. `model_files.zig` is
  the lowest module that already calls `open`, and it already imports `testing.zig` (its line 28),
  so the test lands there with `import_cycles` still 0 (measured, §8).
- **No product bug is exposed, so no product line changes.** No survivor was found.
- `tests/equivalent_mutants.jsonl` stays at its 12 lines; its matcher and `fitness/mutate.sh` are
  not touched.

## 3. Files

| path | action | measured size |
|---|---|---|
| `src/gguf/model_files.zig` | append one `test` block after the last one (base file ends at line 1134) | `1134 -> 1182` lines, `+48 -0` from `git diff --numstat HEAD` after `git apply` of Appendix A |
| `tests/equivalent_mutants.jsonl` | **unchanged**, no line added | 12 lines |

Nothing else changes: not `build.zig`, not the three named files, not `src/gguf/testing.zig`, not
`src/cli/inspect.zig`, not `docs/`, not the goldens. Appendix A is the whole edit, in `git apply`
form (56 lines of diff text; it applied byte-identically to the scratch tree §8 measured).

## 4. Design

No new function, type, constant or limit. One test declaration appended to
`src/gguf/model_files.zig`; Appendix A is the code, and the line numbers below are those of the
patched file, copied from `awk` over it.

```
test "the shared fixture shard is opened as the one-shard F32 model it is"   // :1136
```

1. `:1143-1146` build the shared fixture: `data` of `gguf_testing.fixture_row_elements * 4` bytes
   filled by this file's existing `/// Test helper: write_data` (`:392`) with salt 40 — a pattern, so
   the byte comparison at `:1181` is not a match between two `undefined` buffers — written through
   `gguf_testing.build_shard` (`src/gguf/testing.zig:30`, whose tensor is added at `:34`).
2. `:1151` `try std.testing.expectEqual(@as(u64, 144), @as(u64, shard_bytes.len));` — the fixture's
   size pinned on the bytes the writer built: 24 of header, one tensor info of four dimensions
   (8 + 1 + 4 + 4 * 8 + 4 + 8 = 57) = 81, padded out to the 96th byte for
   `gguf_file.alignment_default` (`src/gguf/file.zig:56`, 32), then the tensor's 48 bytes.
   `src/cli/inspect.zig:245` reads the same 144 from the other side of the same fixture; the comment
   at `:1147-1150` says so, and the two files cannot drift unnoticed.
3. `:1153-1167` write those bytes into a `std.testing.TmpDir` and build the path with
   `gguf_testing.tmp_path` — the shape of the shard tests at `:1086` and `:1121`.
4. `:1169-1170` `try open(io, std.testing.allocator, path);` then `defer close(&model, io);`.
   `std.testing.allocator` fails the test by itself if `parse`'s two arrays are still live at the
   end, the way `:1039` pins it.
5. `:1171-1172` `find_tensor` answers the fixture's own name; `null` is reported as
   `error.TestUnexpectedResult` rather than passing silently.
6. The three pins, each with a literal on the left so none of them restates
   `src/gguf/testing.zig:34`:
   - `:1176` `try std.testing.expectEqual(@as(u32, 0), @backingInt(tensor.info.tensor_type));` — id
     0 is F32 in the table of `docs/GGUF.md:62`; F16 is id 1 at `:63`.
   - `:1177` `try std.testing.expectEqual(@as(u64, 48), @as(u64, tensor.data.len));` — the length
     `open` hands back is priced by `gguf_tensor_info.byte_count` at `src/gguf/file.zig:202` inside
     `tensor_data` (`:200`), so it comes from the type id and the 12 elements. 48 is a literal, not
     `fixture_row_elements * 4`.
   - `:1181` `try std.testing.expectEqualSlices(u8, &data, tensor.data);` — the 48 bytes written and
     the returned view are equal byte for byte, so the view starts at the padded data start.
   Invariant the test states in prose (`:1173-1175`): type id and byte length together pin the
   element type, which is the single constant `src/gguf/testing.zig:34` chooses for every GGUF test.

Nothing here uses `assert(`: `assert_density` therefore cannot move (test blocks are not density
functions — `fitness/analyzer/src/main.zig:859-872` counts named functions of `density_lines_min` 5
lines or more, and the tree measures 256 of 334). The block is 47 lines, and `fn_lines_max` counts
named functions, so 65 stands. Every line is at most 99 columns, measured in Appendix C.

## 5. Template

`src/cli/inspect.zig:238-250` — the same fixture built and its 144-byte layout stated, then
`tmpDir` + `writeFile` + `open`; and `src/gguf/model_files.zig:1086` ("a declared second shard that
is not there is refused, and the first is released") for `writeFile` + `tmp_path` + `open` + the
testing allocator. Both are read at the base; Appendix A is the finished block as compiled in the
scratch tree, not a sketch.

## 6. Steps

1. Reproduce the acceptance run on the unmodified tree, with its own timeout:
   `FACTORY_STATE="$TMPDIR/state" timeout 1500 fitness/mutate.sh . "$TMPDIR/m" HEAD src/gguf/cursor.zig src/gguf/header.zig src/gguf/tensor_type.zig`.
   Check: `tail -3 "$TMPDIR/m.md"` prints `No mutant survived.` and
   `jq '.mutants_killed, .mutants_survived, .mutants_invalid' "$TMPDIR/m.json"` prints `46`, `0`, `7`.
2. Apply Appendix A with `git apply`. Check: `git diff --numstat HEAD` prints exactly
   `48	0	src/gguf/model_files.zig`, and `wc -l src/gguf/model_files.zig` prints `1182`.
3. `zig fmt --check src tests build.zig` exits 0, and
   `awk 'length > 100 {print FILENAME":"FNR": "length}' src tests` prints nothing.
4. `ZIG_LOCAL_CACHE_DIR="$TMPDIR/zig-local" timeout 900 zig build test` exits 0. A passing run
   prints no test counts; read the exit code.
5. Probe, then revert. In `src/gguf/testing.zig:34` change the fixture's element type `.f32` to
   `.f16`. Check: `zig build test` exits 1, exactly one test fails, and the log names
   `gguf.model_files.test.the shared fixture shard is opened as the one-shard F32 model it is`
   with `expected 0, found 1` at `src/gguf/model_files.zig:1176`. Then
   `git checkout src/gguf/testing.zig` and re-run step 4 for exit 0.
6. Re-run step 1's command on the changed tree (the named files are untouched, so the same 46
   mutants are planted and killed). Check: `jq '.mutants_killed, .mutants_survived' "$TMPDIR/m.json"`
   prints `46` and `0`, and `jq '.survivors | length'` prints `0`.
7. Run the diff-shaped pass the round itself runs:
   `FACTORY_STATE="$TMPDIR/state" timeout 600 fitness/mutate.sh . "$TMPDIR/m-diff" HEAD`.
   Check: `$TMPDIR/m-diff.md` prints exactly the `not applicable` line quoted in Appendix C — this
   diff changes no mutable line.
8. `FACTORY_STATE="$TMPDIR/state2" timeout 1700 fitness/run.sh . "$TMPDIR/fitness"` exits 0 and its
   table matches §8.
9. Write `round-N/implementer.md`: quote step 1's summary line, step 6's two counts, step 5's failure
   line, and the sentence that `tests/equivalent_mutants.jsonl` gains no line because no mutant
   survived. Do not start a whole-tree mutation pass, and do not background one.

## 7. Tests

One new declaration: `the shared fixture shard is opened as the one-shard F32 model it is`
(460 in the tree where the analyzer counted 459). Every line below names a reachable edit to the
line it cites and the measured failure; `Appendix C` holds the logs.

1. `:1176` separates `.f32` from `.f16` at `src/gguf/testing.zig:34`: the run measured
   `expected 0, found 1`, and it is the **only** failing test out of 460.
2. `:1177` prices that same `.f16` fixture at 24 bytes, not 48: with the two assertions swapped so
   the length is checked first, the measured failure is `expected 48, found 24`. The same line moves
   if `fixture_row_elements` (`src/gguf/testing.zig:17`) moves off 12.
3. `:1181` catches a returned view of the right length taken from the wrong end of the file: with
   `src/gguf/file.zig:211` reading `file.bytes[0 .. size]` instead of
   `file.bytes[first .. first + size]`, `:1177` still passes and `:1181` fails with
   `slices differ. first difference occurs at index 0` (measured; 17 tests fail in total, so this is
   not unique coverage — it is the pin for *this* fixture, whose bytes every GGUF test reads).
   The shifted variant `const first: u64 = info.offset;` at `:209` never reaches `:1181`: the
   product's own `assert(first >= file.data_start)` at `:210` panics first (measured).
4. `:1151` pins the fixture's own size: with `fixture_row_elements` set to 10 the run measured
   `expected 144, found 136` at this line. It repeats `src/cli/inspect.zig:245`'s literal on the
   file that `open`es the same bytes, deliberately.
5. `:1171-1172` — a `find_tensor` that answers `null` for `fixture_tensor_name` fails the test as
   `error.TestUnexpectedResult` instead of passing on the three pins that follow it.
6. No negative-space case is added for the three named product files: the task asks for their
   mutants to be killed or claimed and all 46 already die, and §9 forbids inventing new refusal
   tests for them.

## 8. Fitness risks

`fitness/run.sh . "$TMPDIR/fitness"` on the scratch tree with Appendix A applied
(`$TMPDIR/fit-final`, "all gates pass", exit 0); the `previous` column is that run's own:

| fitness function | metric | threshold | gate | previous | this run |
|---|---|---|---|---|---|
| tests | `test_ok` | == 1 | yes | 1 | 1 |
| format | `fmt_ok` | == 1 | yes | 1 | 1 |
| function-length | `fn_lines_max` | <= 70 | yes | 65 | 65 |
| line-length | `line_length_max` | <= 100 | yes | 100 | 100 |
| assertion-density | `assert_density` | >= 2 | yes | 2.04296875 | 2.04296875 |
| no-vacuous-asserts | `vacuous_asserts` | <= 0 | yes | 0 | 0 |
| tests-never-shrink | `tests` | no_decrease | yes | 459 | 460 |
| explicit-int-sizes | `usize_count` | no_increase | yes | 0 | 0 |
| layering | `layer_violations` | <= 0 | yes | 0 | 0 |
| no-import-cycles | `import_cycles` | <= 0 | yes | 0 | 0 |
| referenced-files | `unreferenced_files` | <= 0 | yes | 0 | 0 |
| registered-files | `unregistered_files` | <= 0 | yes | 0 | 0 |
| no-history-comments | `history_refs` | <= 0 | yes | 0 | 0 |
| real-model-inspect | `inspect_real_ok` | == 1 | yes | 1 | 1 |
| golden-regen | `golden_regen_ok` | == 1 | yes | 1 | 1 |
| fuzz | `fuzz_ok` | == 1 | yes | 1 | 1 |
| fuzz-tests-never-shrink | `fuzz_tests` | no_decrease | yes | 6 | 6 |
| size | `loc` | track | no | 24451 | 24499 |
| fuzz-coverage | `fuzz_edges` | track | no | 846 | 845 |

The three mutation rows of that run are `-` because the scratch tree has no checkout of the base, so
the round's numbers come from step 7's measured run instead: `mutants_survived` 0 (nothing is
planted), `mutation_ok` 1 (`mutate.sh` exits 0 on the `not applicable` path), `mutants_equivalent` 0
(no line added).

- `line_length_max` sits exactly on its gate of 100. The longest line the block adds is 99 columns
  (`awk 'FNR>=1135 {print FNR": "length}' src/gguf/model_files.zig | sort -t: -k2 -n | tail -3`);
  `zig fmt` wraps nothing, so Appendix A's line breaks must be copied, not re-flowed.
- `usize_count` is a `no_increase` gate at 0: every length in the block is spelled `@as(u64, …)` and
  the word `usize` appears nowhere in it.
- `assert_density` sits 0.043 above its gate; the block adds no `assert(`, so the ratio cannot move.
  Do not add assertions to reach a number, and do not delete existing ones.
- `no-vacuous-asserts`: the block uses `std.testing.*`, which `vacuous.zig` does not read, and §7
  items 1-4 name the input that makes each pin fail rather than restating the line above it.
- The round's own diff-shaped pass plants nothing (step 7), so `mutants_survived` passes *vacuously*
  for this diff. The evidence for acceptance 1 is step 1 and step 6 — the named-file runs — and the
  report must say so rather than quoting the empty pass. This is the T-055 shape.
- `inspect_real_ok` and `golden_regen_ok` read the real model and regenerate the goldens; a test-only
  diff leaves both at 1, measured above.
- `fuzz_edges` moves on its own (846 recorded, 823 and 845 in this session's two scratch runs) and is
  tracked, not gated: it is left out of the prediction below.
- Time: step 1 and step 6 are 564 s each, so give each its own `timeout 1500`; the watchdog stall
  threshold is 900 s of silence, and the run prints nothing while it works.

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.04296875, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "vacuous_asserts": 0, "dependencies": 0, "parse_errors": 0, "tests": 460, "usize_count": 0, "allocation_sites": 3, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "unreferenced_files": 0, "unregistered_files": 0, "history_refs": 0, "inspect_real_ok": 1, "todo_count": 0, "alloc_untested_files": 0, "fuzz_tests": 6, "fuzz_ok": 1, "mutation_ok": 1, "mutants_survived": 0, "mutants_equivalent": 0, "loc": 24499}
```

## 9. Out of scope

- No edit to `src/gguf/cursor.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig` or
  `src/gguf/testing.zig` — not one comment, not one test block. No survivor was found, so the
  "unless a survivor reveals a real bug" clause stays closed. Step 5 edits one line of
  `src/gguf/testing.zig` as a probe and reverts it; nothing of it may remain.
- No line added to `tests/equivalent_mutants.jsonl`, and no edit of `fitness/mutate.sh` or its
  matcher. Claiming an already-killed mutant is a false claim.
- No new tests for the three named files ("give `header.zig:82` a fixture that reaches it" is not
  asked for): their 46 mutants die today, and adding tests there would change the diff the round's
  mutation pass reads.
- No change to `src/cli/inspect.zig`, `build.zig`, `build.zig.zon`, `docs/`, anything under
  `tests/golden/`, or the shared constants of `src/gguf/testing.zig`.
- No whole-tree mutation pass (`fitness/mutate.sh . … HEAD` with no named files over all of `src/`),
  and nothing backgrounded with `nohup … &` plus `sleep` polling. Only the runs of steps 1, 6 and 7.

## Appendix A: the whole edit, in `git apply` form (56 lines)

One file, one hunk: the test block appended after line 1134 of `src/gguf/model_files.zig`,
which is the last line of the base file. Apply it with `git apply` from the top of the repo
(§6 step 2); item C.9 of Appendix C shows the same bytes replayed onto a fresh copy of
the base, printing `48 0 src/gguf/model_files.zig`.

```diff
diff --git a/src/gguf/model_files.zig b/src/gguf/model_files.zig
index 2b820e4..e6bc8e4 100644
--- a/src/gguf/model_files.zig
+++ b/src/gguf/model_files.zig
@@ -1132,3 +1132,51 @@ test "open on a directory is refused before anything is mapped" {
         open(io, std.testing.allocator, gguf_testing.tmp_subdirectory),
     );
 }
+
+test "the shared fixture shard is opened as the one-shard F32 model it is" {
+    // The shared fixture of `src/gguf/testing.zig`, opened instead of refused: every other test
+    // that builds it asks `open` or a caller of it for an error (`MissingKey`, `FileNotFound`,
+    // `TensorOutOfBounds`), so nothing pinned what the shard itself holds. The type id and the
+    // byte count are literals here, not `build_shard`'s `.f32` nor `fixture_row_elements * 4`:
+    // rewrite that element type as `.f16` and the id below reads 1 while the same 12 elements come
+    // back as 24 bytes.
+    var data: [gguf_testing.fixture_row_elements * 4]u8 = undefined;
+    write_data(&data, 40); // a pattern, so the byte comparison below is not an empty match
+    var shard_buffer: [1024]u8 = undefined;
+    const shard_bytes: []const u8 = try gguf_testing.build_shard(&shard_buffer, &data);
+    // The fixture's own size, pinned on the bytes the writer built: 24 of header plus one info
+    // of four dimensions (8 + 1 + 4 + 4 * 8 + 4 + 8 = 57), padded out to the 96th byte for the
+    // default 32-byte alignment, then the tensor's 48 bytes. `src/cli/inspect.zig:245` reads the
+    // same 144 from the other side of the fixture; the two cannot drift apart unnoticed.
+    try std.testing.expectEqual(@as(u64, 144), @as(u64, shard_bytes.len));
+
+    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
+    defer threaded.deinit();
+    const io: std.Io = threaded.io();
+    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{}); // a real directory, as `open` needs
+    defer tmp.cleanup();
+    try tmp.dir.writeFile(io, .{
+        .sub_path = gguf_testing.fixture_shard_name,
+        .data = shard_bytes,
+    });
+    var path_buffer: [path_bytes_max]u8 = undefined;
+    const path: []const u8 = gguf_testing.tmp_path(
+        &path_buffer,
+        &tmp,
+        gguf_testing.fixture_shard_name,
+    );
+
+    var model: ModelFiles = try open(io, std.testing.allocator, path);
+    defer close(&model, io); // the two arrays `parse` allocated inside it
+    const tensor: Tensor = find_tensor(&model, gguf_testing.fixture_tensor_name) orelse
+        return error.TestUnexpectedResult; // this shard holds exactly this one tensor
+    // The type id 0 is F32 in the table of `docs/GGUF.md:62`, and F16 is id 1 at :63. The length
+    // is what that id prices the fixture's 12 elements at, so the two lines together pin the
+    // element type, which is the constant `src/gguf/testing.zig:34` chooses for every test.
+    try std.testing.expectEqual(@as(u32, 0), @backingInt(tensor.info.tensor_type));
+    try std.testing.expectEqual(@as(u64, 48), @as(u64, tensor.data.len));
+    // The 48 bytes written and the view `find_tensor` hands back, equal byte for byte: the view
+    // starts at the padded data start, so a 48-byte view taken from the front of the file (the
+    // header's own bytes) fails on this line while the length line above still passes.
+    try std.testing.expectEqualSlices(u8, &data, tensor.data);
+}
```

## Appendix B: the mutation reports behind §2 and §6 step 1 (24 lines)

The first report is the task's command over all three named files in one run; the three after
it are the same mutants run one file at a time, kept because each names its own counts. `survivors`
is `[]` in all four JSON reports, so no line is added to
`tests/equivalent_mutants.jsonl`.

```text
Task command, one run over the three named files (564 s):

### Mutation: 46 of 46 mutants killed (all of `src/gguf/cursor.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig`)

7 did not compile and count for nothing; 564 s.

No mutant survived.
Same mutants, one run per file:

### Mutation: 28 of 28 mutants killed (all of `src/gguf/cursor.zig`)

0 did not compile and count for nothing; 512 s.

No mutant survived.
### Mutation: 15 of 15 mutants killed (all of `src/gguf/header.zig`)

1 did not compile and count for nothing; 37 s.

No mutant survived.
### Mutation: 3 of 3 mutants killed (all of `src/gguf/tensor_type.zig`)

6 did not compile and count for nothing; 20 s.

No mutant survived.
```

## Appendix C: the probes behind §4 and §7 (105 lines)

Each block is the `zig build test` log of one reachable edit to the line its heading names,
run in the scratch tree §8 measured, or the output of the command quoted above it. Scratch paths are
shown relative to that tree.

```text
C.1  element type .f32 -> .f16 at src/gguf/testing.zig:34; one test fails out of 460.
    try builder.add_tensor(fixture_tensor_name, &.{ fixture_row_elements, 1, 1, 1 }, .f32, 0);
error: 'gguf.model_files.test.the shared fixture shard is opened as the one-shard F32 model it is' failed:
       expected 0, found 1
       /usr/lib/zig/std/testing.zig:93:17: 0x1259604 in expectEqualInner__func_963 (std.zig)
                       return error.TestExpectedEqual;
                       ^
       /usr/lib/zig/std/testing.zig:57:5: 0x1300fe1 in expectEqual (main.zig)
           return expectEqualInner(T, expected, actual);
           ^
       s6/src/gguf/model_files.zig:1176:5: 0x130107f in test.the shared fixture shard is opened as the one-shard F32 model it is (main.zig)

C.2  the same .f16 fixture with the two assertions swapped, so the length is priced first:
error: 'gguf.model_files.test.the shared fixture shard is opened as the one-shard F32 model it is' failed:
       expected 48, found 24
       /usr/lib/zig/std/testing.zig:93:17: 0x1280c73 in expectEqualInner__func_1012 (std.zig)
                       return error.TestExpectedEqual;
                       ^
       /usr/lib/zig/std/testing.zig:57:5: 0x1300f28 in expectEqual (main.zig)
           return expectEqualInner(T, expected, actual);
           ^
       s6/src/gguf/model_files.zig:1176:5: 0x1300fc6 in test.the shared fixture shard is opened as the one-shard F32 model it is (main.zig)

C.3  src/gguf/file.zig:211 slices from the front of the file instead of from `first`:
    const data: []const u8 = file.bytes[0 .. size];
error: 'gguf.model_files.test.the shared fixture shard is opened as the one-shard F32 model it is' failed:
       slices differ. first difference occurs at index 0 (0x0)
       
       ============ expected this output: =============  len: 48 (0x30)
       
       28 29 2A 2B 2C 2D 2E 2F  30 31 32 33 34 35 36 37  ()*+,-./01234567
       38 39 3A 3B 3C 3D 3E 3F  40 41 42 43 44 45 46 47  89:;<=>?@ABCDEFG
       48 49 4A 4B 4C 4D 4E 4F  50 51 52 53 54 55 56 57  HIJKLMNOPQRSTUVW
       
       ============= instead found this: ==============  len: 48 (0x30)
       
       47 47 55 46 03 00 00 00  01 00 00 00 00 00 00 00  GGUF............
       00 00 00 00 00 00 00 00  01 00 00 00 00 00 00 00  ................
       74 04 00 00 00 0C 00 00  00 00 00 00 00 01 00 00  t...............
       
       ================================================
       
       /usr/lib/zig/std/testing.zig:346:5: 0x12c0f4d in expectEqualSlices__func_1206 (std.zig)
           return error.TestExpectedEqual;
           ^
       s6/src/gguf/model_files.zig:1181:5: 0x13011b9 in test.the shared fixture shard is opened as the one-shard F32 model it is (main.zig)
That run fails 17 tests in total; this test's length pin at :1177 passes and :1181 fails.

C.4  fixture_row_elements 12 -> 10 at src/gguf/testing.zig:17; the size pin at :1151 fires:
pub const fixture_row_elements: u64 = 12;
error: 'gguf.model_files.test.the shared fixture shard is opened as the one-shard F32 model it is' failed:
       expected 144, found 136
       /usr/lib/zig/std/testing.zig:93:17: 0x1280c73 in expectEqualInner__func_1012 (std.zig)
                       return error.TestExpectedEqual;
                       ^
       /usr/lib/zig/std/testing.zig:57:5: 0x13009b1 in expectEqual (main.zig)
           return expectEqualInner(T, expected, actual);
           ^
       s6/src/gguf/model_files.zig:1151:5: 0x1300a0a in test.the shared fixture shard is opened as the one-shard F32 model it is (main.zig)
19 tests fail in that run: the two other readers of this fixture see the same 136 bytes.

C.5  the shifted variant at src/gguf/file.zig:209. The product's own assert at :210 panics,
so :1181 of the test is never reached; 22 tests fail in that run.
    const first: u64 = file.data_start + info.offset;
    assert(first >= file.data_start); // Offsets add to a later byte, never wrap or precede.
error: 'gguf.model_files.test.the shared fixture shard is opened as the one-shard F32 model it is' terminated with signal ABRT with stderr:
       thread 1641861 panic: reached unreachable code
       /usr/lib/zig/std/debug.zig:442:14: 0x104ee99 in assert (std.zig)
           if (!ok) unreachable; // assertion failure
                    ^
       s6/src/gguf/file.zig:210:11: 0x12750ea in tensor_data (main.zig)

C.6  a test block appended to src/gguf/testing.zig that imports model_files.zig, and the two
analyzer runs: the base tree, then the tree with that block.
test {
    const gguf_model_files = @import("model_files.zig"); // probe only: does this make a cycle?
    _ = gguf_model_files;
}
22:    "import_cycles": 0,
3734:    "cycle_files": [
3735-      "src/gguf/model_files.zig",
3736-      "src/gguf/testing.zig"
3737-    ],

C.7  the diff-shaped pass the round itself runs, on the tree with Appendix A applied
(fitness/mutate.sh . "$TMPDIR/m-finaldiff" HEAD, exit 0):
### Mutation: not applicable (no src/ or tests/ line changed since `HEAD` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
C.8  the new block's line lengths and the patched file's length, in the scratch tree:
$ awk 'FNR>=1135 {print FNR": "length}' src/gguf/model_files.zig | sort -t: -k2 -n | tail -3
1149: 97
1173: 97
1141: 99
$ wc -l src/gguf/model_files.zig
1182
C.9  Appendix A replayed onto a fresh pristine copy of the base (`git init`, one commit of the
base tree, then git apply): check and apply both exit 0, and the file matches the scratch tree
that §8 measured, byte for byte.
check exit=0
apply exit=0
48	0	src/gguf/model_files.zig
diff -q: identical
diff --git a/src/gguf/model_files.zig b/src/gguf/model_files.zig
index 2b820e4..e6bc8e4 100644
--- a/src/gguf/model_files.zig
+++ b/src/gguf/model_files.zig
```
