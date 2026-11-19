PLAN

# T-024 plan — follow up the T-022 nits

## 1. Goal

Kill the three T-022 survivors the evaluator says cost one call (a `std.Io` and a path, no file
on disk), and drop the four small style faults it named: an unpinned fixture number, two
restated `position == 0` checks, a verbatim-duplicated comment, and a noise `@as` cast pair.

## 2. Assumptions

- **The nits' line numbers are T-022's tree; the anchors below are this tree's.** T-023 shifted
  them (measured with `grep -n` on the current `src/`): `model_files.zig:288 → :277`,
  `:65 → :59`; `metadata.zig:492,500 → :493,:501`; `config.zig:408,425 → :409,:426`;
  `file.zig:494,497 → :492,:495`. The anchors in §4 quote the line's text so a further shift
  cannot misdirect.
- **Nit 1 is fixed, not reword.** T-022's report is in `factory/runs/…`, which no role of this
  task may write. The honest way to make "these three cost one call" true is to spend the call:
  one test, no file. `model_files.zig`'s remaining file-I/O survivors keep their existing reason
  (§9), and the implementer's own report says which three are now dead.
- **Nit 4: delete the second copy** (the one on the `parse_fixture` condition), keep the first.
  The duplicate is the second occurrence; `build_fixture`'s copy is the first place the byte-map
  condition appears.
- **Nit 5's suggested text does not compile.** `expectEqual(@as(u64, 288), @intCast(x))` fails with
  `error: @intCast must have a known result type … result type is unknown due to anytype
  parameter` (measured, `zig run` of a two-line probe). The nit's intent — drop the noise cast —
  is served by the shorter `expectEqual(@as(u64, 288), empty.bytes.len)`; that compiles and runs
  (`u64` vs `usize` compares), measured in the same probe and in the full suite.
- The 4096-byte case answers **`error.NameTooLong`**, produced by std's own path conversion
  (`pathToPosix`: `if (file_path.len >= buffer.len) return error.NameTooLong`, `buffer` is
  `[posix.PATH_MAX]u8`, and it runs before `openat`), not by this file. Measured in a scratch
  copy: expecting `FileNotFound` there fails with `TestUnexpectedError` naming `dirOpenFile`.
  Linux-only, as everywhere in this repository.
- The two path literals in the new test are `4097` and `4096` bytes, spelled as literals. Sized
  from `path_bytes_max` they move with the constant and pin nothing (measured: the first draft of
  the test, sized `[path_bytes_max + 1]`/`[path_bytes_max]`, **survived** both `limit` mutants).

## 3. Files

| file | change |
|---|---|
| `src/gguf/model_files.zig` | one new `test` block (17 lines) in the test section: the `open` path-length pair. No product line moves. |
| `src/gguf/metadata.zig` | inside the existing test "a nested array is refused before its element count is read": delete two restated `position == 0` checks and the sentence tail that described them. |
| `src/model/config.zig` | one new `expectEqual` in the "two broken relations…" test, its comment reworded to name the number it pins; delete the duplicated inline comment on `parse_fixture`'s `plain_bytes`. |
| `src/gguf/file.zig` | drop the two `@as(u64, …)` casts on the second argument of two `expectEqual` calls. |

Nothing else. No `build.zig`, `build.zig.zon`, `bench/`, `tests/`, `fitness/`, `docs/`, `BACKLOG.md`.

## 4. Design

**No product behaviour, signature, constant or doc comment changes.** Every edit sits in a `test`
block or in a comment. The only line outside a `test` block is the comment on the `plain_bytes`
condition of `parse_fixture` — a private fixture helper below the `// Tests:` banner at
`config.zig:262`, i.e. test scaffolding, not product code. The analyzer counts the token `assert`
toward `assert_density` (`fitness/analyzer/src/main.zig:332`) and `.test_decl` spans toward
`tests` (`:236,241`), so the `std.testing.expect*` edits move neither metric: both were measured
unchanged except `tests` +1 (§8).

### 4.1 `src/gguf/model_files.zig` — the one new test

Insert **after** the test that ends at `:627` (`"a buffer shorter than the path is PathTooLong,
before the name is read"` — the sibling claim, on the same limit) and **before** `:629`
`test "the count field of a shard name only has to be digits" {`:

```zig
test "open refuses a path longer than path_bytes_max before it opens anything" {
    // Neither path is opened: over the limit this file's length guard answers, and at the limit's
    // own length it is std's path conversion that refuses, before any syscall. No file named by
    // either path has to exist, and none is created.
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();

    // Literal lengths, never `path_bytes_max + 1` and `path_bytes_max`: a pair sized from the
    // constant moves with it and pins nothing, so these two are what pin the limit itself.
    var over_limit: [4097]u8 = @splat('a'); // one past the limit: this file refuses it
    try std.testing.expectError(error.PathTooLong, open(io, std.testing.allocator, &over_limit));

    var at_limit: [4096]u8 = @splat('a'); // the limit itself: this file takes it, std does not
    try std.testing.expectError(error.NameTooLong, open(io, std.testing.allocator, &at_limit));
}
```

This is the whole of nit 1. It is the code as compiled and run in the scratch copy; do not
re-derive it. The guard it pins is `:277`

```zig
    if (@as(u64, path.len) > path_bytes_max) return error.PathTooLong; // nothing opened yet
```

and the limit is `:59` `pub const path_bytes_max: u64 = 4096;`. Neither line is edited.
`std.testing.allocator` stays because `open` records it for `close` and the guard returns before
anything is allocated (no leak-check failure measured).

### 4.2 `src/gguf/metadata.zig` — delete, in the test at `:481`

- `:490` the tail of a sentence: `never looked at. And it consumes nothing, guard or no guard.`
  → `never looked at.`
- `:493` `    try std.testing.expectEqual(@as(u64, 0), cut.position);` — delete the line.
- `:501` `    try std.testing.expectEqual(@as(u64, 0), flat.position);` — delete the line.

The ordering claim of that test is the **error name** (`NestedArray` on a buffer that cannot hold
the count, versus `Truncated` on the same buffer with a flat element id); both remain. "Consumes
nothing" is already pinned by three sibling tests over the same rewind — `:441`
(`InvalidValueType`, `position == 0`), `:455` (`NestedArray`, `position == 0`, plus the shifted
cursor at `:478`), and `:504` (`ArrayTooLong`, `position == 0`) — so deleting these two loses no
killing power over `parse_entry`'s rewind at `:121-126`.

### 4.3 `src/model/config.zig`

- `:426` `        fixture.replaced_key2 == null; // the third key a test may rewrite, in a file of
  its own` → `        fixture.replaced_key2 == null;` (the `parse_fixture` copy; the `:409` copy
  in `build_fixture` stays).
- In the test at `:838` "two broken relations report the first one: head count before experts",
  after `try std.testing.expectEqual(@as(u32, 10), model.expert_used_count);` (`:846`) add:

```zig
    try std.testing.expectEqual(@as(u32, 512), model.expert_count);
```

  and reword the comment two lines above (`:839-840`) to

```zig
    // The fixture's own numbers, from the untouched file: 24 attention heads, and 10 of its 512
    // experts used. They are what the two replacements below break, one per guard of `validate`.
```

  so the pinned number is the one the comment already claims. `512` is the fixture's own spec
  (`config.zig:292` `.{ .key = "qwen4exp.expert_count", .value = .{ .uint32 = 512 } }`) and is
  already asserted at `:517`; here it is the number the *second* replacement (`:856-857`,
  `expert_count → 1`) breaks against the fixture's 10, which is what the nit asks to be visible.

### 4.4 `src/gguf/file.zig` — inside the boundary test

- `:492` `… expectEqual(@as(u64, 288), @as(u64, empty.bytes.len)); // the fixture's map` →
  `… expectEqual(@as(u64, 288), empty.bytes.len); // the fixture's map`
- `:495` `… expectEqual(@as(u64, 0), @as(u64, slice.len)); // and it holds no bytes` →
  `… expectEqual(@as(u64, 0), slice.len); // and it holds no bytes`

The trailing comments stay. The literal `288` still pins the fixture's byte map; the first
argument's `@as(u64, …)` stays (it fixes the comparison type). `@intCast(…)` must **not** be
written here (§2).

## 5. Template

`src/gguf/model_files.zig:"a buffer shorter than the path is PathTooLong, before the name is
read"` (`:600-627`): same limit, same shape — fixture, `expectError`, one comment naming the
input that separates the two answers. The new test copies that structure; it adds no helper and
no product call beyond `open`.

## 6. Steps

1. `src/gguf/metadata.zig`: the three deletions of §4.2. Check: `grep -n "position"
   src/gguf/metadata.zig` still shows a rewind check in each of the tests at `:441`, `:455`
   (two: the zero-position one and the shifted-cursor one) and `:504`; the test at `:481` keeps
   both `expectError` lines and holds no `position` check of its own.
2. `src/gguf/file.zig`: the two cast drops of §4.4. Check:
   `grep -n "@as(u64, empty.bytes.len)\|@as(u64, slice.len)" src/gguf/file.zig` prints nothing.
3. `src/model/config.zig`: delete the second copy of the comment (§4.3). Check:
   `grep -c "the third key a test may rewrite" src/model/config.zig` → `1`.
4. `src/model/config.zig`: add the `expert_count` pin and reword the comment. Check:
   `grep -c "expectEqual(@as(u32, 512), model.expert_count)" src/model/config.zig` → `1`.
5. `src/gguf/model_files.zig`: paste the test of §4.1 between `:627` and `:629`, verbatim.
6. `zig fmt src`, then `zig build test`: **124 tests pass** (123 today, +1).
7. `fitness/run.sh . "$TMPDIR/final"`: every gate passes; `tests 124`, `loc 6019`,
   `vacuous_asserts 0`, `assert_density 2.4643…`, `fn_lines_max 40`, `line_length_max 98`.
8. `git diff -U0 -- src`: every `+`/`-` line is inside a `test` block or is a comment, apart from
   the two `expectEqual` lines of §4.4 and the `plain_bytes` line of §4.3. No `pub` line, no
   constant, no doc comment appears in the diff.
9. Report in `round-N/implementer.md`: the three `path_bytes_max` survivors are now killed by the
   new test (with the two inputs), and the remaining `open`-side survivors —
   `model_files.zig:235` `allow_directory`, `:243` `read`/`write`, `:244` `populate`, `:288-290`
   the sibling-shard loop, `main.zig:70` `argv.len == 0` — keep the reason that is actually true
   of them: they need a real file, a real mapping or a real command line, not merely a `std.Io`.
   Do not repeat "needs real GGUF files on disk" for the three that are dead.
10. Stop. Do not run a mutation pass; the evaluator runs it.

## 7. Tests

- **T1 `open refuses a path longer than path_bytes_max before it opens anything`** (new,
  `src/gguf/model_files.zig`). Asserts: a 4097-byte path → `error.PathTooLong` (the product's own
  error, so the guard ran and std's path conversion did not answer); a 4096-byte path →
  `error.NameTooLong` (std's answer, reached only when the product guard *accepts*). The pair is
  the negative space: each case is the other's off-by-one. Measured in a scratch copy
  (`zig build test`, 4/4 killed, the suite otherwise green): guard-delete at `:277` (std answers
  `NameTooLong`), `>` → `>=` at `:277` (the 4096-byte path answers `PathTooLong`),
  `path_bytes_max` 4096 → 4097 (the 4097-byte path answers `NameTooLong`), and 4096 → 4095 (the
  4096-byte path answers `PathTooLong`). Nothing is opened: both refusals happen before `openat`,
  and no file or directory is created by the test.
- **T2 (edit in place) `two broken relations report the first one: head count before experts`**
  (`src/model/config.zig:838`): now pins all three fixture numbers the two replacements break —
  `head_count == 24`, `expert_used_count == 10`, `expert_count == 512` — so the second
  replacement (`expert_count → 1`) is visibly what puts 10 used experts above the count, rather
  than only the byte-map test proving it indirectly.
- **T3 (deletions) `a nested array is refused before its element count is read`**
  (`src/gguf/metadata.zig:481`): keeps `NestedArray` for the count-less buffer and `Truncated` for
  the same buffer with a flat element id; drops the two "consumes nothing" checks that the tests
  at `:441`, `:455` and `:504` already make.
- **No new test is written for the remaining `open`-side survivors** (§9): naming them here is
  enough, and writing a test that creates a real `.gguf` on disk is the backlog task's job.

## 8. Fitness risks

- `tests-never-shrink` (gate): 123 → **124**. No test block is deleted; T3 removes assertions
  *inside* a test, which the counter does not count.
- `no-vacuous-asserts` (gate, `no_increase` from 0): the plan adds **no** `assert(` at all, and
  the new test's numbers are compared against `open`'s answer, never against the constant that
  defines them (that is the whole reason for the literal `4097`/`4096` — the draft sized from
  `path_bytes_max` measured as a *surviving* mutant). `vacuous_asserts` measured at 0.
- `line-length` (gate, ≤100): `zig fmt` does not wrap, so the new lines are sized by hand. The
  longest new line is the 98-column comment `// Neither path is opened: over the limit this
  file's length guard answers, and at the limit's`; the longest call is 97 (`open(io,
  std.testing.allocator, &over_limit)`). Measured `line_length_max 98` over the patched tree,
  unchanged.
- `assertion-density` (gate, ≥2): unchanged at 2.4642857142857144, measured — no `assert` added
  or removed, so no restated assert is needed to hold the gate.
- `function-length`, `no-recursion`, `bounded-loops`, `handled-errors`, `parse-errors`,
  `zero-dependencies`, `todo-markers`: untouched (no product function changes; the new test
  `defer`s `threaded.deinit()` and handles every error).
- `build`/`tests`/`format`: green in the scratch copy, including the new test's
  `std.Io.Threaded` (it spawns worker threads in the test binary; no leak-check or flake seen in
  the runs of §7). If the runner ever reports a leak here, the cause is `Threaded`'s own
  allocations — report it, do not silence it with a different allocator without saying so.
- `mutation-score` (advisory): the diff-scoped run can plant on `config.zig:426` only
  (`fixture.replaced_key2 == null;` — `negate`). Measured killed: with `!=`, a fixture with one
  replacement takes the `plain_bytes` branch and panics on
  `assert(@as(u64, bytes.len) == fixture_bytes)`.
- Comments: the new test's comments say what the code does now, with no task id, mutant or round
  history (TigerStyle, `docs/TIGER_STYLE.md`).

```fitness-prediction
{"loc": 6019, "fn_lines_max": 40, "line_length_max": 98, "assert_density": 2.4642857142857144, "tests": 124, "vacuous_asserts": 0, "usize_count": 0, "allocation_sites": 2, "todo_count": 0, "parse_errors": 0, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "dependencies": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1}
```


All 17 numbers are measured, from `fitness/run.sh` over the patched scratch copy in this session
(`$TMPDIR/scratch`, "all gates pass"), against a baseline of the same `run.sh` on the current
tree (`loc 6003`, `tests 123`, the rest identical except the two above).

## 9. Out of scope

- **No product change**: not one line of `open`, `open_shard`, `split_count`, `shard_path`,
  `close`, `parse_entry`, `tensor_data`, `validate`, `build_fixture`, `parse_fixture`, or of any
  constant, error set or doc comment. If a test needs a product change to pass, the test is
  wrong; report it instead.
- **No further `open` tests**: no temporary `.gguf` file, no real path that exists, no directory,
  no mapping, no sibling-shard loop test, no `main`/argv test. The `model_files.zig:235`/`:243`/
  `:244`/`:288-290` and `main.zig:70` survivors stay explained — they are the file-I/O backlog
  task's, and this plan does not pre-empt it. Exactly one new test.
- **No new `std.Io` use anywhere else** — no test writes, creates, maps or closes a real file,
  and nothing outside `src/` is touched.
- Do not delete or edit the three rewind tests named in §4.2, the fixture spec at
  `config.zig:292`, or the `288`/`1_202`/`1_216` byte-map asserts.
- Do not add a `comptime assert(path_bytes_max == 4096)` or any assert comparing a constant with
  its own literal — that is the vacuous shape the gate fails, and it was T-022's stated reason
  for leaving the limit untested; the pair of paths in T1 replaces it.
- **Do not reword the pre-existing "the acceptance file" phrasing** in `file.zig`, `builder.zig`
  or `tensor_info.zig` (nine lines, all measured as pre-existing, none added by this plan). That
  wording is not one of the five nits, and `file.zig` is being edited anyway — leave it alone.
- Do not touch `fitness/`, `factory/`, `docs/`, `BACKLOG.md`, `build.zig`, `build.zig.zon`, or
  another run's journal; do not run a mutation pass (the evaluator's job), and do not write a
  report file anywhere but `round-N/implementer.md`.
