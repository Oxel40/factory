PLAN
## T-039: Test opening a two-shard model from a temporary directory

## 1. Goal

Give `src/gguf/model_files.zig` the four tests `task.md` asks for — opening a real two-shard model
out of a temporary directory, closing it twice, the path-length refusal, and a missing second shard
that must leave the first shard released — so that `fitness/mutate.sh` over that file leaves **no
survivor in `open`, `open_shard` or `close`**. Only tests change; no product behaviour does.

## 2. Assumptions

- "Temporary directory" is `std.testing.tmpDir(.{})`. Measured in this session: it opens
  `.zig-cache/tmp` under `std.Io.Dir.cwd()` and then a random 16-byte sub-directory of it, so a path
  of the shape `.zig-cache/tmp/<sub>/<name>` is the path `open` resolves, because `open` hands
  relative paths to `Dir.cwd().openFile` (the existing tests at HEAD never needed such a path).
- The model on disk is written with the same `gguf_builder` the file's tests already use, with one
  extra metadata entry, `split.count`, written as `add_int("split.count", u16, 2)` — `split_count`
  decodes a `uint16` (`src/gguf/metadata.zig`, `Value.uint16`), and a count stored any other way
  would not be read at all.
- The fixture is a **new** pair of builder helpers, not an edit of `build_first_shard` /
  `build_second_shard`: adding an entry to those would move `data_start` (224, 192) and break the
  six tests that pin those numbers. The existing fixtures are left byte-identical.
- The shards are written with `tmp.dir.writeFile(io, .{ .sub_path = name, .data = bytes })` and
  read back through `open`'s own mmap; no test reads the 83.6 GB model files.
- `tests/equivalent_mutants.jsonl` is created (it does not exist at HEAD) with four claims. It is
  needed because `no-surviving-mutants` covers **every** changed file, and four of the 49 compiling
  mutants in `src/gguf/model_files.zig` cannot be told apart by any test (§8, §11).

## 3. Files

| path | purpose |
|---|---|
| `src/gguf/model_files.zig` | append 233 lines at the end: the split fixture's byte-map constants, three `/// Test helper:` functions, and four `test` blocks. 0 lines removed; not one product line above line 870 changes, so every product line number in §4 stays valid. |
| `tests/equivalent_mutants.jsonl` | new file, 4 lines: the two `boolean` mutants of `open_shard`'s mmap options and the two `guard-swap` mutants of `shard_path`/`split_count`, each with its reason. |

Nothing else: `build.zig` needs no change (the file is already compiled through `src/gguf.zig`),
and no other test file, golden file or product file is touched.

Measured size of the edit — `git diff --numstat --no-index "$TMPDIR/head_mf.zig" src/gguf/model_files.zig`
in the scratch copy prints `233	0	…`, and `wc -l src/gguf/model_files.zig` goes 870 → 1103.

## 4. Design

Product code is unchanged, so `§4` describes the new test fixture and what each test asserts. All
constants are `u64` unless stated; all units are bytes. Names follow the file's existing fixture
(`entry_bytes`, `weight_info_bytes`, `weight_bytes`, `write_data`, `weight_name`, `embd_name`,
`first_weight_offset`).

Fixture constants (values measured by compiling the scratch copy, not hand-added):

| constant | value | how it is derived |
|---|---|---|
| `split_entry_bytes` | 25 | `8 + 11 + 4 + 2`: the length prefix, `split.count`, the type id, a `u16` value |
| `split_first_infos_bytes` | 147 | `24 + entry_bytes + split_entry_bytes + weight_info_bytes` |
| `split_second_infos_bytes` | 139 | `24 + entry_bytes + embd_info_bytes` |
| `split_first_data_bytes` | 288 | `weight_bytes` (the `q4_k` block of 2×256 elements) |
| `split_second_data_bytes` | 72 | `embd_bytes` (the `iq4_nl` block of 4×32) |
| `split_data_start_bytes` | 160 | the nearest multiple of `alignment_default` (32) past **both** 147 and 139 |
| `first_shard_name` | `model-00001-of-00002.gguf` | the path `open` is given |
| `second_shard_name` | `model-00002-of-00002.gguf` | the name `shard_path` derives for index 2 |
| `tmp_subdirectory` | `.zig-cache/tmp` | the directory `std.testing.tmpDir` opens (`std/testing.zig`, `tmpDir`) |

File sizes then follow: 160 + 288 = 448 bytes for shard 1, 160 + 72 = 232 for shard 2. The tests
pin those two numbers on the **bytes the writer built** (`first_bytes.len`, `second_bytes.len`), and
`split_data_start_bytes` on `model.files[i].data_start` as `parse` derived it — never on the
addition that defines them.

New functions (all three are test helpers; the `/// Test helper:` doc comment is what keeps
`fitness/analyzer/src/mutants.zig` from planting mutants in them, so it is load-bearing):

```zig
fn build_split_first(buffer: []u8, data: []const u8, shards: u16) gguf_builder.Error![]const u8
fn build_split_second(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8
fn tmp_path(buffer: []u8, tmp: *const std.testing.TmpDir, name: []const u8) []const u8
```

- `build_split_first` — asserts `@as(u64, data.len) == split_first_data_bytes` (precondition: this
  shard's data size) and `shards >= 1` (precondition, paired; `split_count` at line 259 refuses a
  model of no shards), then posts `builder.position == split_first_infos_bytes` on the bytes the
  builder wrote. `shards` is a parameter, not a constant, so the missing-shard test can declare two
  shards while only one file exists.
- `build_split_second` — asserts `@as(u64, data.len) == split_second_data_bytes` and
  `builder.position == split_second_infos_bytes`. Its tensor (`embd_name`) is in no other shard, so
  finding it proves shard 2 was opened.
- `tmp_path` — joins `tmp_subdirectory`, `tmp.sub_path` and `name` with two slashes into the
  caller's buffer and answers a view of it (the buffer is the caller's; the answer must not
  outlive it — the same ownership rule the file states for `shard_path`). Preconditions
  `@as(u64, buffer.len) >= path_bytes_max` and `@as(u64, name.len) > 0`; postconditions
  `written == @as(u64, tmp_subdirectory.len) + @as(u64, tmp.sub_path.len) + name.len + 2` and
  `buffer[written - 1] == shard_extension[shard_extension.len - 1]` (the join really ends with the
  name it was given).

The four tests, and the product lines their assertions reach (`open` at line 276, `open_shard` at
225, `close` at 313 of `src/gguf/model_files.zig` at HEAD — unchanged by this task):

1. **both shards** — `model.shard_count == 2`; `model.maps[0]`/`maps[1]` are non-null and their
   `memory.len` are 448 and 232; `model.files[i].bytes.ptr` equals that map's `memory.ptr` (the
   `File` views the mapping, it does not copy it); both `data_start` are 160; `find_tensor` returns
   `weight_name`'s bytes equal to the first shard's 288 data bytes at
   `first_map.memory.ptr + 160`, and `embd_name`'s equal to the second shard's 72 at
   `second_map.memory.ptr + 160`. These two byte comparisons are what kill `slot + 1` → `slot - 1`
   and `slot` at line 290: with the wrong shard number the second name is not the file that exists,
   or shard 2's contents are shard 1's.
2. **close twice** — after the first `close`: `shard_count == 0`, `model.maps[0] == null`,
   `model.maps[1] == null`, and `find_tensor` answers null for both names (it walks zero slots, so
   nothing reads a destroyed mapping or a freed array); a second `close` leaves the same state and
   frees nothing twice. A `defer close(&model, io)` runs a third time on the way out, which is the
   third proof of idempotence and keeps the allocator leak-check honest if an assertion fails.
3. **missing sibling** — only shard 1 is on disk and it declares two:
   `expectError(error.FileNotFound, open(…))`. Then the *same* path with the sibling present but cut
   32 bytes short of the data its info prices: `expectError(error.TensorOutOfBounds, open(…))`. The
   second, different error is what pins that the first came from the **sibling's** name and not
   from the path itself. `std.testing.allocator` fails the test if any allocation is live when it
   ends — that is the check that `open_shard`'s `errdefer` (destroy + close, lines 246-252) and
   `files.deinit` ran for shard 1 on the error path.
4. **directory** — `expectError(error.IsDir, open(io, alloc, tmp_subdirectory))`: a directory is
   refused by `open_shard`'s `OpenFileOptions{ .allow_directory = false }` (line 237) before a
   mapping is made.

§10 pastes the whole appended region, verified to compile and pass; §11 pastes the claims file.

## 5. Template

- `src/gguf/model_files.zig:build_first_shard` (line 400) and `build_second_shard` (line 414):
  the builder call shape (`Builder.init(buffer, tensor_count, metadata_count)`, entries,
  `add_tensor`, `assert(builder.position == …)`, `finish(alignment_default, data)`) that
  `build_split_first`/`build_split_second` copy.
- `src/gguf/model_files.zig:find_tensor finds a tensor in each of two shards and its data is that
  shard's bytes` (line 718): the `write_data(&buffer, salt)` + `expectEqualSlices(u8, …)` shape the
  new byte comparisons follow.
- `src/gguf/model_files.zig:open refuses a path longer than path_bytes_max before it opens anything`
  (line 629): the refusal test shape the directory test follows.

No new template is needed for the temporary directory: nothing in the tree uses `std.testing.tmpDir`
yet, so §10 is the sketch, compiled in the scratch copy.

## 6. Steps

Every `Check:` line below was run in the scratch copy of this tree with §10 and §11 applied, and
the text after it is what the command printed.

1. Append §10.1 (constants and the three test helpers) to the **end** of
   `src/gguf/model_files.zig` — after the last existing test. Nothing above it moves.
   Check: `wc -l src/gguf/model_files.zig` → `951` after this step (870 + 81).
2. Append §10.2, §10.3 and §10.4 (the four tests).
   Check: `wc -l src/gguf/model_files.zig` → `1103`; `grep -c '^test ' src/gguf/model_files.zig`
   → `17`.
3. Write §11 to `tests/equivalent_mutants.jsonl` (new file, 4 lines).
   Check: `wc -l tests/equivalent_mutants.jsonl` → `4`.
4. `zig fmt src/gguf/model_files.zig`, then `zig fmt --check src/gguf/model_files.zig`.
   Check: the check prints nothing, and `awk '{print length}' src/gguf/model_files.zig | sort -n |
   tail -1` → `98` (no line of this file reaches the 100-column gate).
5. `zig build test`.
   Check: exit status 0, no output. (Run with a fresh `ZIG_LOCAL_CACHE_DIR` so an empty log cannot
   come from a cache hit.)
6. `fitness/analyzer/run.sh`-equivalent: the analyzer over `$(find src tests -name '*.zig')`.
   Check: `tests` 215, `loc` 11466, `assert_density` 2.1707, `vacuous_asserts` 0,
   `line_length_max` 100, `fn_lines_max` 48 — see §12.
7. `bash fitness/mutate.sh . "$TMPDIR/mut" HEAD` (from a scratch git repo whose only changed file
   is `src/gguf/model_files.zig`, with §11 in place).
   Check: the report line is `### Mutation: 45 of 49 mutants killed (lines changed since \`HEAD\`)`,
   then `No mutant survived.`, then four `Claimed equivalent` bullets. `mutants_planted` 49,
   `mutants_killed` 45, `mutants_survived` 0, `mutants_equivalent` 4; 9 of the 58 generated did not
   compile and count for nothing.
8. `grep -nE 'T-[0-9]{3}|TODO|FIXME' src/gguf/model_files.zig tests/equivalent_mutants.jsonl`.
   Check: prints nothing.

`fitness/run.sh` as a whole: **not run** in this session — its whole-tree mutation pass alone costs
about 555 s and its per-gate results are the numbers in §12, each measured with the gate's own tool.

## 7. Tests

New test declarations (names as §10 writes them), what each pins, and the negative space:

1. `test "open maps a two-shard model, and each tensor's bytes come from its own shard"` —
   pins `shard_count == 2`, one live `MemoryMap` per registered slot, `bytes.len` equal to each
   file's own length (448, 232 — so the whole file is mapped and no more), `bytes.ptr == maps[i].?
   .memory.ptr` (the `File` borrows the mapping: a copy would differ), both `data_start == 160`, and
   the exact 288 and 72 data bytes of each shard at `map.ptr + 160`. Negative space: the two
   tensors' byte patterns are different salts (`write_data(&first_data, 1)` and
   `write_data(&second_data, 200)`), so a `find_tensor` that read the wrong shard, or `open` that
   mapped both names into slot 0, fails on bytes rather than passing by luck.
2. `test "close unmaps every shard, and a second close unmaps nothing"` — pins the postcondition of
   `close` (`shard_count == 0`, both map slots null) and that a lookup afterwards is null; the
   second and (deferred) third `close` must not double-free, which `std.testing.allocator` would
   report as a leak/panic. Kills the `guard`/`boundary` mutants on the two `close` loops
   (`for (0..files.shard_count)`, lines 315-320) and on `shard_count = 0`.
3. `test "a declared second shard that is not there is refused, and the first is released"` —
   `error.FileNotFound` for the missing sibling, then `error.TensorOutOfBounds` for a sibling that
   exists but is 32 bytes short: the pair separates "the sibling name was missing" from "the path
   was bad", and the allocator's leak check is the assertion that shard 1's arrays and mapping were
   released. Kills the `errdefer`-deletion and the sibling-loop mutants.
4. `test "open on a directory is refused before anything is mapped"` — `error.IsDir` for
   `.zig-cache/tmp`, the directory the test itself made. Negative space for the mmap options: with
   `allow_directory = false` the refusal happens at `openFile`; §11 claims the flipped mutant and
   gives the measurement that makes the two answers identical.
5. Already at HEAD, unchanged, and counted by §6 step 7: `open refuses a path longer than
   path_bytes_max before it opens anything` (line 629) is what kills the `path_bytes_max` guard in
   `open` (line 280) — 4096 bytes is refused with `NameTooLong`, a 4095-byte path is not, so both
   sides of the bound are exercised. The plan leaves this test byte-identical.

Mutant accounting the implementer should expect (measured, §6 step 7): 58 generated in this file,
9 do not compile, 49 planted, 45 killed, 4 claimed equivalent, **0 survivors**. `open`, `open_shard`
and `close` therefore have no survivor, which is the task's acceptance.

## 8. Fitness risks

- **`no-surviving-mutants` (changed files)** — the biggest risk: this task makes
  `src/gguf/model_files.zig` a changed file, so four pre-existing equivalent mutants in it now fail
  the gate unless claimed. Two are in `open_shard`'s mmap options (`.allow_directory = false`,
  `.populate = false`) and two are `guard-swap` pairs in `shard_path` (lines 135-136) and
  `split_count` (lines 263-264), where both guards answer the *same* error code, so no input can
  tell the orders apart. §11 is the claim file; the reasons are measured, not asserted. Do not
  "fix" this by editing product code.
- **Whole-tree survivors elsewhere** (`src/gguf/builder.zig`, `src/gguf/file.zig`,
  `src/gguf/metadata.zig` had them in a whole-tree pass at HEAD) are not this gate: only changed
  files are covered. Chasing them is out of scope (§9).
- **`no-vacuous-asserts`** — every new assert is a precondition on a parameter, a postcondition on
  bytes the builder wrote (`builder.position`), or a shape claim on the fixture's literals.
  Measured: `vacuous_asserts` stays 0 (§12).
- **`assertion-density`** — rises from 2.15 to 2.1707 (267 asserts over 123 functions). The gate is
  `no_decrease` off 2.0: safe.
- **`function-length` / `line-length`** — the longest function in the tree stays 48 lines (the new
  helpers are shorter), and this file's longest line is 98 columns.
- **`tests`** — 211 → 215: four real `test` declarations. No `_ = &fn;` anchor is added anywhere:
  every new function is called by a test in the same file, so nothing is unreferenced.
- **`allocation-sites-tested`** — unchanged at 3 sites / 2 untested files: the new helpers allocate
  nothing (`bufPrint`-free, fixed-size buffers, `writeFile` takes a slice).
- **Test environment** — the tests write under `.zig-cache/tmp`, the directory `std.testing.tmpDir`
  itself uses, so any tree where `zig build test` runs at all can run them, including the mutation
  harness's copy of the tree. `defer tmp.cleanup()` keeps them from leaving files behind; random
  sub-directory names make them collision-free when the suite runs twice.
- **`inspect_real` / `fuzz` steps** — untouched; no golden file, no real model file is read.

```fitness-prediction
{"files": 25, "functions": 144, "tests": 215, "loc": 11466, "asserts": 267, "assert_density": 2.1707, "density_functions": 123, "fn_lines_max": 48, "line_length_max": 100, "vacuous_asserts": 0, "allocation_sites": 3, "alloc_untested_files": 2, "usize_count": 0, "todo_count": 0, "history_refs": 0, "mutants_planted": 49, "mutants_killed": 45, "mutants_survived": 0, "mutants_equivalent": 4}
```

## 9. Out of scope

- **No product change at all**: not one line of `open`, `open_shard`, `close`, `shard_path`,
  `split_count`, `find_tensor`, `Error`, `shard_count_max`, `path_bytes_max` or `key_split_count`
  may be edited, reordered, renamed or re-commented. The task says only tests change.
- Do not touch `src/gguf/builder.zig`, `src/gguf/file.zig`, `src/gguf/metadata.zig`,
  `src/gguf/tensor.zig`, `src/gguf.zig`, `build.zig`, `build.zig.zon`, `tests/golden/**`, or any
  other test file. Do not change the existing fixtures `build_first_shard`/`build_second_shard`,
  `write_data`, or any of their constants (`first_infos_bytes`, `first_data_start`, …): six tests
  pin those numbers.
- Do not add tests for `shard_path`, `split_count`, `find_tensor` or the `path_bytes_max` guard —
  they already exist at HEAD and are counted in §6 step 7.
- Do not chase the survivors in *other* files that a whole-tree `fitness/mutate.sh` run reports,
  and do not run a whole-tree mutation pass: the acceptance is the changed-file pass over
  `src/gguf/model_files.zig`.
- Do not add more entries to `tests/equivalent_mutants.jsonl` than §11's four, and do not claim a
  mutant without the measurement that shows no test can tell it apart.
- No `T-NNN` reference, `TODO` or `FIXME` in any added line; no new file other than
  `tests/equivalent_mutants.jsonl`; no report file.
- Do not read or copy the real model files under `/home/erik/Documents/gits/Strata-data`.

## 10. The code to append (whole region, verbatim from the scratch copy)

The 233 appended lines, split into the four blocks §6 appends in order. `src/gguf/model_files.zig`
in the scratch copy after all four is 1103 lines; the region is lines 871-1103 of that file. Each
fence is the output of `sed -n` over the scratch file, so it is the code that compiled and passed.

### 10.1 Constants and the three test helpers (scratch lines 871-951, 81 lines)

Appended first: the byte-map constants, the `comptime` block that pins them, and the three `/// Test helper:` functions the four tests call. Nothing above line 870 of `src/gguf/model_files.zig` changes.

```zig

// The two shards of a model that **declares** its shard count, written into a real directory by
// the tests below: the same tensors as the fixtures above and one metadata entry more, the
// `split.count` that tells `open` how many siblings to look for. Units: bytes.
const split_entry_bytes: u64 = 8 + 11 + 4 + 2; // "split.count" = 2: prefix, key, type id, u16
const split_first_infos_bytes: u64 = 24 + entry_bytes + split_entry_bytes + weight_info_bytes;
const split_second_infos_bytes: u64 = 24 + entry_bytes + embd_info_bytes; // 24+48+67
const split_first_data_bytes: u64 = weight_bytes; // 288: "blk.weight" alone
const split_second_data_bytes: u64 = embd_bytes; // 72: the embedding alone
// Both data sections start at 160, the nearest multiple of the default 32-byte alignment past
// each file's own infos: 147 and 139 bytes of header, entries and infos, 13 and 21 bytes of
// padding. The two files therefore differ only in how much padding they carry.
const split_data_start_bytes: u64 = 160;

const first_shard_name: []const u8 = "model-00001-of-00002.gguf"; // the name `open` is given
const second_shard_name: []const u8 = "model-00002-of-00002.gguf"; // the one `shard_path` derives

comptime {
    // The entry's four parts, counted: a GGUF string key is 8 length bytes plus its bytes, then a
    // 4-byte type id, then the value's own width.
    assert(split_entry_bytes == 25);
    assert(split_first_infos_bytes == 147); // the two residues are what put the data at 160 ...
    assert(split_second_infos_bytes == 139);
    assert(split_first_infos_bytes % 32 == 19); // ... 13 bytes of padding after the first ...
    assert(split_second_infos_bytes % 32 == 11); // ... and 21 after the second
    assert(split_data_start_bytes % 32 == 0); // a multiple of the default alignment ...
    assert(split_data_start_bytes - split_first_infos_bytes < 32); // ... and the nearest one
    assert(split_data_start_bytes - split_second_infos_bytes < 32); // for the second file too
}

/// Test helper: the first shard of a split model: two metadata entries (the architecture and
/// `split.count`, which declares `shards` shards) and one tensor info, then `data`. The declared
/// count is what makes `open` go looking for a second file.
fn build_split_first(buffer: []u8, data: []const u8, shards: u16) gguf_builder.Error![]const u8 {
    assert(@as(u64, data.len) == split_first_data_bytes); // Precondition: this shard's data.
    assert(shards >= 1); // Paired: `split_count` refuses a model of no shards.
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 2);
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_int("split.count", u16, shards);
    try builder.add_tensor(weight_name, &weight_dims, .q4_k, first_weight_offset);
    assert(builder.position == split_first_infos_bytes); // Paired: the byte map counted above.
    return builder.finish(gguf_file.alignment_default, data);
}

/// Test helper: the second shard of the same model: one entry, one tensor info, then `data`. Its
/// tensor is in no other shard, so finding it says this shard was really opened.
fn build_split_second(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
    assert(@as(u64, data.len) == split_second_data_bytes); // Precondition: this shard's data.
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 1);
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_tensor(embd_name, &embd_dims, .iq4_nl, 0);
    assert(builder.position == split_second_infos_bytes); // Paired: the byte map counted above.
    return builder.finish(gguf_file.alignment_default, data);
}

/// The directory `std.testing.tmpDir` makes, as a path: it opens `.zig-cache/tmp` under the
/// process's own working directory and then a random sub-directory of it (`std/testing.zig`,
/// `tmpDir`), and `open` resolves a path that does not start with `/` against that same working
/// directory (`std.Io.Dir.cwd`, `openFile`). So joining these names the file a test just wrote.
const tmp_subdirectory: []const u8 = ".zig-cache/tmp";

/// Test helper: `buffer` filled with the path of `name` inside `tmp`, answered as a view into it.
/// The three parts are joined by two slashes, and nothing else is written.
fn tmp_path(buffer: []u8, tmp: *const std.testing.TmpDir, name: []const u8) []const u8 {
    assert(@as(u64, buffer.len) >= path_bytes_max); // Precondition: a path buffer of this file's.
    assert(@as(u64, name.len) > 0); // Paired: an empty name would end in a slash.
    var written: u64 = 0; // units: bytes of `buffer` used
    for ([_][]const u8{ tmp_subdirectory, &tmp.sub_path, name }) |part| {
        if (written > 0) { // a slash between the parts, never before the first
            buffer[written] = '/';
            written += 1;
        }
        @memcpy(buffer[written .. written + part.len], part);
        written += @as(u64, part.len);
    }
    // Postconditions on the bytes just written: the join is the three parts and two slashes, and
    // the last byte is the extension's, so a part dropped or reordered answers a different path.
    assert(written == @as(u64, tmp_subdirectory.len) + @as(u64, tmp.sub_path.len) + name.len + 2);
    assert(buffer[written - 1] == shard_extension[shard_extension.len - 1]);
    return buffer[0..written];
}
```

### 10.2 The two-shard open test (scratch lines 952-1017, 66 lines)

The two-shard fixture is written to the temporary directory and opened by `open`; every claim of §7 test 1 is an assertion below.

```zig

test "open maps a two-shard model, and each tensor's bytes come from its own shard" {
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{}); // a real directory, as `open` needs
    defer tmp.cleanup();

    var first_buffer: [split_first_infos_bytes + 32 + split_first_data_bytes]u8 = @splat(0xa5);
    var second_buffer: [split_second_infos_bytes + 32 + split_second_data_bytes]u8 = @splat(0xa5);
    var first_data: [split_first_data_bytes]u8 = undefined;
    var second_data: [split_second_data_bytes]u8 = undefined;
    write_data(&first_data, 1);
    write_data(&second_data, 200); // a different pattern from the first shard's bytes
    const first_bytes: []const u8 = try build_split_first(&first_buffer, &first_data, 2);
    const second_bytes: []const u8 = try build_split_second(&second_buffer, &second_data);
    // The fixture's size, pinned on the bytes the writer built: 160 bytes of header, entries,
    // infos and padding, then the tensor's own bytes.
    try std.testing.expectEqual(@as(u64, 448), @as(u64, first_bytes.len));
    try std.testing.expectEqual(@as(u64, 232), @as(u64, second_bytes.len));

    // The two names a two-shard model carries: `open` is given the first and derives the second.
    try tmp.dir.writeFile(io, .{ .sub_path = first_shard_name, .data = first_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = second_shard_name, .data = second_bytes });

    var path_buffer: [path_bytes_max]u8 = undefined;
    const path: []const u8 = tmp_path(&path_buffer, &tmp, first_shard_name);
    var model: ModelFiles = try open(io, std.testing.allocator, path);
    defer close(&model, io); // whatever the assertions below do, the shards get unmapped

    try std.testing.expectEqual(@as(u16, 2), model.shard_count); // the declared count, opened
    // Every registered shard owns a mapping, and its `bytes` are that whole mapping: not a copy,
    // and not the other shard's. The two lengths are the two file sizes above.
    const first_map: MemoryMap = model.maps[0].?;
    const second_map: MemoryMap = model.maps[1].?;
    try std.testing.expectEqual(@as(u64, 448), @as(u64, first_map.memory.len));
    try std.testing.expectEqual(@as(u64, 232), @as(u64, second_map.memory.len));
    try std.testing.expectEqual(
        @intFromPtr(first_map.memory.ptr),
        @intFromPtr(model.files[0].bytes.ptr),
    );
    try std.testing.expectEqual(
        @intFromPtr(second_map.memory.ptr),
        @intFromPtr(model.files[1].bytes.ptr),
    );
    // Each file's data section starts where *its own* infos end, padded out to the default
    // alignment, and each tensor's bytes sit at that start of the mapping of its own file.
    try std.testing.expectEqual(split_data_start_bytes, model.files[0].data_start);
    try std.testing.expectEqual(split_data_start_bytes, model.files[1].data_start);

    const weight: Tensor = find_tensor(&model, weight_name) orelse
        return error.TestUnexpectedResult; // the first shard holds this one
    try std.testing.expectEqualSlices(u8, &first_data, weight.data); // all 288 bytes
    try std.testing.expectEqual(
        @intFromPtr(first_map.memory.ptr) + split_data_start_bytes,
        @intFromPtr(weight.data.ptr),
    );

    const embd: Tensor = find_tensor(&model, embd_name) orelse
        return error.TestUnexpectedResult; // and only the second shard holds this one
    try std.testing.expectEqualSlices(u8, &second_data, embd.data); // all 72 bytes, likewise
    try std.testing.expectEqual(
        @intFromPtr(second_map.memory.ptr) + split_data_start_bytes,
        @intFromPtr(embd.data.ptr),
    );
}
```

### 10.3 The close-twice test (scratch lines 1018-1056, 39 lines)

Opens the same pair, closes it twice in the body and a third time from the `defer`, and asserts the state `close` leaves behind.

```zig

test "close unmaps every shard, and a second close unmaps nothing" {
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var first_buffer: [split_first_infos_bytes + 32 + split_first_data_bytes]u8 = @splat(0xa5);
    var second_buffer: [split_second_infos_bytes + 32 + split_second_data_bytes]u8 = @splat(0xa5);
    var first_data: [split_first_data_bytes]u8 = undefined;
    var second_data: [split_second_data_bytes]u8 = undefined;
    write_data(&first_data, 1);
    write_data(&second_data, 200);
    const first_bytes: []const u8 = try build_split_first(&first_buffer, &first_data, 2);
    const second_bytes: []const u8 = try build_split_second(&second_buffer, &second_data);
    try tmp.dir.writeFile(io, .{ .sub_path = first_shard_name, .data = first_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = second_shard_name, .data = second_bytes });
    var path_buffer: [path_bytes_max]u8 = undefined;
    const path: []const u8 = tmp_path(&path_buffer, &tmp, first_shard_name);

    var model: ModelFiles = try open(io, std.testing.allocator, path);
    defer close(&model, io); // the third close, on the way out of the test
    close(&model, io);

    // Nothing is registered and no map is left: `close` zeroes the count last, so the loops above
    // ran over both shards, and the slots they cleared are the ones the assertions read.
    try std.testing.expectEqual(@as(u16, 0), model.shard_count);
    try std.testing.expectEqual(null, model.maps[0]);
    try std.testing.expectEqual(null, model.maps[1]);
    // A lookup after `close` walks the zero registered slots, so it answers null rather than
    // reading pages that are gone or arrays that were freed.
    try std.testing.expectEqual(null, find_tensor(&model, weight_name));
    try std.testing.expectEqual(null, find_tensor(&model, embd_name));

    close(&model, io); // the second close: no slot holds a map, so nothing is released twice
    try std.testing.expectEqual(@as(u16, 0), model.shard_count);
    try std.testing.expectEqual(null, model.maps[0]);
    try std.testing.expectEqual(null, model.maps[1]);
}
```

### 10.4 The missing-sibling and directory tests (scratch lines 1057-1103, 47 lines)

The two refusal tests: `FileNotFound` then `TensorOutOfBounds` on the same path, and `IsDir` for the temporary directory itself.

```zig

test "a declared second shard that is not there is refused, and the first is released" {
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var first_buffer: [split_first_infos_bytes + 32 + split_first_data_bytes]u8 = @splat(0xa5);
    var second_buffer: [split_second_infos_bytes + 32 + split_second_data_bytes]u8 = @splat(0xa5);
    var first_data: [split_first_data_bytes]u8 = undefined;
    var second_data: [split_second_data_bytes]u8 = undefined;
    write_data(&first_data, 1);
    write_data(&second_data, 200);
    const first_bytes: []const u8 = try build_split_first(&first_buffer, &first_data, 2);
    const second_bytes: []const u8 = try build_split_second(&second_buffer, &second_data);
    // Only the first shard is on disk, and it declares two. `std.testing.allocator` fails this
    // test if an allocation is still live when it ends, which is what pins the release of the
    // first shard's two parsed arrays on the error path.
    try tmp.dir.writeFile(io, .{ .sub_path = first_shard_name, .data = first_bytes });
    var path_buffer: [path_bytes_max]u8 = undefined;
    const path: []const u8 = tmp_path(&path_buffer, &tmp, first_shard_name);
    try std.testing.expectError(error.FileNotFound, open(io, std.testing.allocator, path));

    // The same path again, now that the second shard exists but stops 32 bytes short of the data
    // its info prices: a different error, from a different shard. It is the *sibling's* name that
    // was missing above, and `open` got far enough to map and parse that sibling here.
    try tmp.dir.writeFile(io, .{
        .sub_path = second_shard_name,
        .data = second_bytes[0 .. second_bytes.len - 32],
    });
    try std.testing.expectError(
        error.TensorOutOfBounds,
        open(io, std.testing.allocator, path),
    );
}

test "open on a directory is refused before anything is mapped" {
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // `tmpDir` made this directory, and nothing was written into it. Its own path needs no join:
    // it is the one constant above, relative to the working directory this process has.
    try std.testing.expectError(error.IsDir, open(io, std.testing.allocator, tmp_subdirectory));
}
```

## 11. `tests/equivalent_mutants.jsonl` (§6 step 3)

Four lines, verbatim. Each `original`/`mutated` pair is copied out of `mutation.json`'s own report,
so the claim matches by construction; `fitness/mutate.sh` normalises whitespace before comparing.

```jsonl
{"file":"src/gguf/model_files.zig","operator":"boolean","original":"const mode: std.Io.Dir.OpenFileOptions = .{ .allow_directory = false };","mutated":"const mode: std.Io.Dir.OpenFileOptions = .{ .allow_directory = true };","reason":"std refuses a directory in `createMemoryMap` as well, so `open` answers error.IsDir either way: measured on this tree, opening the path of `.zig-cache/tmp` with `allow_directory = true` succeeds (size 4096) and the map itself fails with error.IsDir. The option decides only which of the two calls refuses, and IsDir is in both error sets, so no test can tell them apart."}
{"file":"src/gguf/model_files.zig","operator":"boolean","original":".populate = false,","mutated":".populate = true,","reason":"MAP_POPULATE only decides whether the pages fault in before the first read or during it: the mapped bytes, the parsed File, every error code and every assertion in this file are identical either way. It is a performance option, and on an 83.6 GB model std's own default of true would fault in every byte at open."}
{"file":"src/gguf/model_files.zig","operator":"guard-swap","original":"if (index < 1) return error.InvalidShardIndex; // shard numbers in names are 1-based\nif (index > count) return error.InvalidShardIndex; // not a shard of this many shards","mutated":"if (index > count) return error.InvalidShardIndex; // not a shard of this many shards\nif (index < 1) return error.InvalidShardIndex; // shard numbers in names are 1-based","reason":"Both guards return the same error, `InvalidShardIndex`, with no assert, print or allocation between them, so no input can tell the two orders apart: an index below 1 and an index above `count` answer identically in either order. The pair is only reachable together at `count == 0, index == 0`, which answers `InvalidShardIndex` both ways."}
{"file":"src/gguf/model_files.zig","operator":"guard-swap","original":"if (count < 1) return error.InvalidSplitCount; // a model of no shards cannot be opened\nif (count > shard_count_max) return error.TooManyShards; // the ceiling `shard_path` enforces","mutated":"if (count > shard_count_max) return error.TooManyShards; // the ceiling `shard_path` enforces\nif (count < 1) return error.InvalidSplitCount; // a model of no shards cannot be opened","reason":"No value of `count` trips both guards: a count below 1 is never above `shard_count_max`, and a count above the ceiling is never below 1. So the two orders answer the same error for every input, and swapping them changes nothing observable."}
```

## 12. Measurements (scratch copy `$TMPDIR/t039`, this session)

Baseline `HEAD` tree, `fitness/analyzer` over `$(find src tests -name '*.zig')`:
`files 25, functions 141, tests 211, loc 11233, fn_lines_max 48, line_length_max 100, asserts 258,
assert_density 2.15, density_functions 120, usize_count 0, todo_count 0, history_refs 0,
allocation_sites 3, vacuous_asserts 0, alloc_untested_files 2, fuzz_tests 0`.

After §10 and §11 (same command):
`files 25, tests 215, loc 11466, assert_density 2.1707317073170733, density_functions 123,
fn_lines_max 48, line_length_max 100, vacuous_asserts 0, allocation_sites 3,
alloc_untested_files 2, usize_count 0, todo_count 0, history_refs 0`.

`zig build test` → exit 0. `zig fmt --check src/gguf/model_files.zig` → silent.
`bash fitness/mutate.sh . "$TMPDIR/mut3-run" HEAD` (base = the task's `HEAD`, one changed file,
65 s) → generated 58, invalid 9, planted 49, killed 45, survived 0, equivalent 4, truncated false,
`mutation_score` 1. `grep -c '^test ' src/gguf/model_files.zig` → 17.
