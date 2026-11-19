PLAN

## 1. Goal

Clear the six non-blocking nits the evaluator left on T-023: fix the four comments that say
something false or point at an external document by a veiled noun, replace the two stray `192`
literals in `file.zig`'s duplicate-keys test with the constant that already names that number, and
record why `alignment_max`'s own value is pinned nowhere but the refused literals. Nits 4 and the
"record it" half of 6 are dropped/answered with prose, not code. No behaviour changes; no test is
added, renamed or removed.

## 2. Assumptions

- **Every nit still holds in the current tree** — verified this session by grep, quoted in §4. The
  line numbers in the task text drift by one in two places (`file.zig`'s two `192`s are 736 and 751,
  not 735 and 752). Anchor on the quoted text, not the number.
- **Nit 2's class is the veiled noun, not the word "acceptance".** The class grep
  `grep -rnE 'T-[0-9]{3}|\bmutants?\b|\btask\b|\bthe acceptance\b' src` returns 11 lines today. Eight
  of them say "the acceptance file", which is this tree's own fixture name (`acceptance_data_bytes`,
  `build_acceptance`, the test names in `file.zig` and `builder.zig`; `file.zig:231-233` says it is
  "`builder.zig`'s own tests'" file, not an outside document). Those stay. Three say "the
  acceptance" as an outside authority — those are rewritten.
- **Borderline instance ruled in:** `src/gguf/model_files.zig:606` — `// One byte short, the
  acceptance case: refused, ...` also names an outside authority ("the acceptance case"), and the
  test itself already calls the boundary "an exact fit" two lines above. Rewrite it in the same
  change; it is one comment line and it makes the class grep return only the fixture's own name.
- **Borderline instances ruled out** (do not touch): `src/gguf/builder.zig:269`
  (`// the acceptance file's header counts`), `file.zig:231/242/253/379/413`, and the two test names
  containing "the acceptance file". Renaming them touches ~63 lines of `file.zig` for no gain, and
  the task text itself says the plan forbids renaming them.
- **Nit 4 is dropped with a reason, and the backlog entry is not written.** `deinit`'s two
  preconditions cannot be tested: they are `assert`s, so firing one panics and a test cannot observe
  a panic; and `open`/`close` need real files on disk, which `AGENTS.md` forbids for tests ("Tests
  never read the real model… synthetic inputs in memory, or golden files"). `BACKLOG.md` is owned by
  humans and is outside the implementer's paths, so the suggestion goes into the round report only.
- **Nit 6 is answered by a comment, not an assert.** Adding `assert(alignment_max == 4_096);` is the
  exact shape the `no-vacuous-asserts` gate fails on (a constant against its own definition), and
  that gate is a hard zero.
- No new asserts anywhere in the change. `assertion-density`, `tests`, `vacuous_asserts` and
  `usize_count` therefore cannot move.

## 3. Files

| file | change |
|---|---|
| `src/gguf/model_files.zig` | nit 1: the comptime comment above `assert(shard_suffix_bytes == 20)` says "20" is the length of the `-00001-of-00002.gguf` **suffix**, not of a shard name. Nit 2 (borderline): the "the acceptance case" comment in the PathTooLong test. |
| `src/gguf/tensor_type.zig` | nit 3: `tensor_type_id_max`'s comptime comment: "widest tag" → "highest tag". |
| `src/gguf/builder.zig` | nit 2: two comments in the acceptance-file round-trip test stop citing "the acceptance" and state what the line below them checks. |
| `src/gguf/tensor_info.zig` | nit 2: one comment in the `data_start` test, same shape. |
| `src/gguf/file.zig` | nit 5: new `dup_data_start` constant names 192; the buffer size and the `data_start` check use it. Nit 6: the `isPowerOfTwo(alignment_max)` comptime block gains the record of why the ceiling's value is not asserted here. |

Nothing else may change: not `build.zig`, `build.zig.zon`, `docs/`, `fitness/`, `BACKLOG.md`, not
`src/main.zig`, `src/model/config.zig`, `src/gguf/cursor.zig`, `header.zig`, `metadata.zig`.

## 4. Design

Five edits, each given as the exact final text. All were applied and compiled in a scratch copy this
session (§8). No signature, constant or error set changes anywhere; **no assert is added, moved or
deleted** — a new assert on `alignment_max`'s literal value is the flagged shape, and every other
claim here is a comment.

### 4.1 `src/gguf/model_files.zig`, the suffix-length comment (nit 1)

`docs/GGUF.md:81` writes a shard as `<prefix>-00001-of-00002.gguf`; 20 is the length of the suffix,
not of a name. In the `comptime` block (currently line 113-115) the third comment line becomes:

```zig
    // The offsets above are the shape `docs/GGUF.md` writes down, and they are what the guards
    // slice by: a part moved in one of the literals moves the length with it, and the 20 below is
    // the whole length of the `-00001-of-00002.gguf` suffix that document spells out.
    assert(shard_suffix_bytes == 20);
```

The `assert` itself is untouched (it compares the constant with an independent literal, not with the
`extension_offset + shard_extension.len` that defines it, which is why it is not flagged today).

### 4.2 `src/gguf/model_files.zig:606` (nit 2, borderline)

```zig
    var short: [first.len - 1]u8 = @splat(0xa5);
    try std.testing.expectError(error.PathTooLong, shard_path(&short, first, 2, 2));
```

The comment one line above becomes `// One byte short of an exact fit: refused, and the refused call
copied nothing.` — "an exact fit" is the words the same test uses for `fits` two lines earlier
(`// an exact fit works`), so the pair still names the boundary from both sides.

### 4.3 `src/gguf/tensor_type.zig:56` (nit 3)

All 13 tags are `u32`, so "widest" is wrong; `q2_0 = 42` is the highest. One word:

```zig
    // The table has exactly the 13 types of `docs/GGUF.md`, and its id limit is the table's own
    // highest tag rather than a number copied out of the document: Q2_0 is the last type.
```

The other four uses of "widest" in `src/` are about byte widths and stay (`tensor_type.zig:38, 42,
45`, `metadata.zig:59`); the reader told them apart from this one by "Units:".

### 4.4 Nit 2: the three comments that cite an outside authority

Each rewritten comment says what the line under it proves, so nothing is lost.

`src/gguf/builder.zig:307`, above `expectEqual(example_file_bytes, @as(u64, file.len))` where the
buffer was declared `[example_file_bytes]u8`:

```zig
    // An exact fit must succeed: the buffer is sized to the built file, not a byte larger.
    const file: []const u8 = try build_example(&buffer, example_alignment, &data);
    try std.testing.expectEqual(example_file_bytes, @as(u64, file.len));
```

`src/gguf/builder.zig:372`, above `expectEqual(example_data_bytes, @as(u64, file.len) -
expected_start)`:

```zig
    // On the returned length: the data section starts at that multiple and fills the rest.
    try std.testing.expectEqual(example_data_bytes, @as(u64, file.len) - expected_start);
```

"that multiple" is the `expected_start % example_alignment == 0` check two lines above, which the
comment already refers to by name; do not restate the residue rule here.

`src/gguf/tensor_info.zig:690`, the `data_start` test's first comment (the three cases are spelled
out by the trailing comments on the next three lines, `// exactly on one`, `// one below`, `// one
above, the *next* one`):

```zig
    // The three boundary cases of a round-up, for the default alignment of 32.
```

### 4.5 `src/gguf/file.zig`: one name for 192 (nit 5)

In `test "duplicate keys: the first entry wins, for lookups and for the alignment"`, the fixture
deliberately puts the second tensor exactly where the data section starts (`dup_infos_end` is 190,
which rounds up to 192 for **both** 64 and 32). Name the layout and derive the offset from it:

```zig
test "duplicate keys: the first entry wins, for lookups and for the alignment" {
    // Two `general.alignment` entries (64 then 32), two "d" entries (1 then 2), and two tensors
    // both named "t". Both 64 and 32 round the infos' end to the same data start, which is why
    // the alignment itself, and not `data_start`, is what shows which entry won.
    const dup_data_start: u64 = 192; // the infos' end (190) rounded up: the same for 64 and 32
    const second_offset: u64 = dup_data_start; // the second tensor sits exactly at that start
    const dup_infos_end: u64 = 24 + 33 + 33 + 17 + 17 + 33 + 33; // header, 4 entries, 2 infos
```

and the two places that spelled the literal:

```zig
    var buffer: [dup_data_start + data.len]u8 = @splat(0xa5);
...
    try std.testing.expectEqual(dup_data_start, file.data_start);
```

Ordering matters: `dup_data_start` is declared **before** `second_offset`, because
`var data: [second_offset + aligned_tensor_bytes]u8` on the next lines reads the latter. Every other
use of `second_offset` in the test (the two `add_tensor` calls, `data[second_offset..]`,
`expectEqual(second_offset, later.offset)`) is unchanged. Both types are `u64`, so `expectEqual`
needs no `@as`; `data.len` is comptime-known, so the array length still compiles. Sizes are
unchanged: the buffer stays 192 + 336 = 528 bytes.

Postcondition check that the rename did not change the fixture: the test still passes, and
`grep -n '\b192\b' src/gguf/file.zig` returns the `const dup_data_start: u64 = 192;` line only
(today it returns 725, 727, 736, 751).

Why the constant is still test-visible: measured this session, changing it to `193` fails
`test "duplicate keys: …"` at the `expectEqual(dup_data_start, file.data_start)` line. So pinning
the literal to a name does not hide it from the mutation tool.

### 4.6 `src/gguf/file.zig`: record the `alignment_max` decision (nit 6)

In `test "every power-of-two alignment up to alignment_max parses at its own data start"`, the
`comptime` block becomes (the assert line itself is unchanged):

```zig
    comptime {
        // Diagnostic: the loop below would also fail on a bad ceiling, because `read_alignment`
        // refuses what is not a power of two or is over the ceiling. What pins the ceiling's own
        // value is the refused literals in the negative-space test; an assert here of
        // `alignment_max == 4_096` would restate that definition and could never fire.
        // Being a power of two is what makes every alignment the loop walks an accepted one.
        assert(std.math.isPowerOfTwo(alignment_max));
    }
```

The "negative-space test" is `test "a declared alignment that is zero, odd, or over alignment_max is
InvalidAlignment"`, whose table holds `4_095` (largest odd under the ceiling) and `4_097` (smallest
over it) — those, not an assert, are what move if the ceiling changes. Do not touch that test.

### 4.7 Nit 4 — dropped, reason for the round report

The report is to carry two sentences, one per half of the nit:

- `deinit`'s two limits (`entries.len <= gguf_header.metadata_count_max`,
  `file.tensors.len <= gguf_header.tensor_count_max`) are `assert`s, so the only way to make one
  fire is to hand-build a `File` whose array is longer than any `parse` produces and let the program
  panic; no test in this tree can observe a panic, and a swap of the two constants is unobservable
  on the tiny fixtures (`tensors.len <= 2`) exactly as the evaluator said.
- `model_files.open`/`close` need a file on disk; `AGENTS.md` allows only in-memory fixtures and
  `tests/golden/` files, so the loop rewrite and `slot.* = null` stay covered by the real-model CLI
  run. Suggested for the humans to add to `BACKLOG.md`: a CLI-level holistic check.

## 5. Template

- Comment voice and the "named constant, units in the trailing comment" shape:
  `src/gguf/file.zig:508-510` (`aligned_infos_end`, `aligned_tensor_bytes`) and
  `src/gguf/model_files.zig:38-46` (`shard_digits` … `shard_suffix_bytes`). Copy that: name, `u64`,
  one trailing comment saying where the number comes from.
- A `comptime` block that explains why its assert exists and what else would catch the same bug:
  `src/gguf/model_files.zig:72-76` (`// New constants only, and each fires on a wrong literal
  rather than on its own definition: …`). §4.6 copies that shape.
- No code sketch is needed: every final text is written out in §4.

## 6. Steps

1. `sed -n '111,116p' src/gguf/model_files.zig` and apply §4.1; check
   `grep -c 'suffix that document spells out' src/gguf/model_files.zig` is `1`.
2. Apply §4.2 in the same file; `grep -n 'the acceptance case' src` returns nothing.
3. Apply §4.3; `grep -n 'widest tag' src` returns nothing; `grep -n 'highest tag'
   src/gguf/tensor_type.zig` returns one line.
4. Apply §4.4 (three comments in two files); `grep -rnE '\bthe acceptance\b' src` returns only the
   eight "the acceptance file" lines listed in §2, none of them in `builder.zig:307/372` or
   `tensor_info.zig:690`.
5. Apply §4.5 in the order written (constant first). Check
   `grep -n '\b192\b' src/gguf/file.zig` shows exactly one hit, the `dup_data_start` line.
6. Apply §4.6.
7. `zig fmt --check src build.zig` (must be clean; if `zig fmt` wants to change anything, the edit
   is wrong — `zig fmt` never re-wraps comments).
8. `zig build -p "$TMPDIR/zig-out"` then `zig build test`: both must exit 0, 124 tests still run.
9. `fitness/run.sh . "$TMPDIR/fitness"` — every gate passes, `vacuous_asserts` 0, `tests` 124,
   `line_length_max` ≤ 98.
10. Write the round report: the two drop reasons of §4.7, and the grep outputs of steps 2, 3, 4, 5
    as evidence. Do not write anything outside `src/` and that report.

## 7. Tests

No test is added, renamed or deleted — the change touches no behaviour and the task's acceptance
criterion is "every nit fixed or dropped with a reason". What must keep holding, with the check
that shows it (all run in step 9-10):

- `tests` stays **124** and `test_ok` is 1: the whole existing suite still passes, so the
  `dup_data_start` rename and the constant-then-offset order in §4.5 did not change the fixture. If
  the second tensor's offset drifted from the data start, `expectEqual(dup_data_start,
  file.data_start)` is the line that fails.
- Negative space for nit 5 (the literal is not lost, only named): `grep -n '\b192\b'
  src/gguf/file.zig` returns 1 line, the `const dup_data_start: u64 = 192;` declaration. Two hits
  mean a place was missed; zero hits mean the constant was inlined somewhere and the fixture lost
  its anchor.
- Negative space for nit 2: `grep -rnE '\bthe acceptance\b' src` returns 8 lines, all containing
  "the acceptance file". Nine means a veiled noun survived; fewer than 8 means a fixture name was
  renamed against §Out of scope.
- Negative space for nit 3: `grep -rn 'widest' src/gguf/tensor_type.zig` returns 3 lines
  (`:38`, `:42`, `:45`), all with "Units:" — the byte widths the word is correct for.
- Negative space for nit 6: `grep -n 'alignment_max == 4_096' src` returns nothing (the flagged
  assert was not re-added), and the alignment tests
  (`every power-of-two alignment up to alignment_max…`, `a declared alignment that is zero, odd, or
  over alignment_max…`) still pass with `4_095` and `4_097` in their tables.
- Boundary of the change itself: `alignment_max`, `dup_data_start`, `shard_suffix_bytes` and every
  error name keep their values, so no test's expected number moves. Measured: 124/124 pass.

## 8. Fitness risks

- **`no-vacuous-asserts` (gate, hard zero)** — the real risk. The only assert the task invites is
  `assert(alignment_max == 4_096)`, a constant against its own definition; §4.6 forbids it and
  records why. No assert is added anywhere, so the count stays 0. Measured in the scratch copy: 0.
- **`tests-never-shrink` (gate)** — deleting or renaming a test would fail it. Nothing is renamed:
  the two test names containing "the acceptance file" stay exactly as they are. Measured: 124.
- **`line-length` (gate, fixed)** — `zig fmt` does not wrap comments, so the new comment lines are
  written under 99 columns by hand. Measured: `line_length_max` 98 (unchanged).
- **`assertion-density` (gate, fixed)** — adding comment lines never lowers it, and no assert is
  removed. Measured: 2.4642857142857144 (unchanged).
- **`function-length`, `no-recursion`, `bounded-loops`, `handled-errors`, `parse-errors`,
  `zero-dependencies`, `todo-markers`, `explicit-int-sizes`** — untouched; §4 adds no control flow,
  no call, no `usize`, no marker. Measured: 40 / 0 / 0 / 0 / 0 / 0 / 0 / 0.
- **`size` (advisory)** — +4 lines of comments and one constant. Measured: 6019 → 6023.
- **`mutation-score` (advisory)** — the only non-comment lines are inside a test: the two new
  constants, the buffer length, and the `data_start` check. Probed in the scratch copy: setting
  `dup_data_start` to 193 fails `test "duplicate keys: …"`, so a mutant on that line is killed
  rather than surviving as an untestable line. Comment-only lines plant no mutants.
- Measured in `$TMPDIR/plan-t025` (scratch copy with §4 applied): all gates pass, `zig fmt
  --check`, `zig build`, `zig build test` clean.

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fn_lines_max": 40, "line_length_max": 98, "assert_density": 2.4642857142857144, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "vacuous_asserts": 0, "dependencies": 0, "parse_errors": 0, "tests": 124, "usize_count": 0, "allocation_sites": 2, "todo_count": 0, "loc": 6023}
```

## 9. Out of scope

- **Do not add any assert.** In particular not `assert(alignment_max == 4_096);` (nit 6 asks for a
  comment recording the decision, not for the assert), and not an assert on `dup_data_start`,
  `second_offset` or `shard_suffix_bytes`'s parts.
- **Do not rename anything `acceptance*`**, and do not rename the two tests named "the acceptance
  file …". Those are the fixture's own vocabulary; only the three veiled "the acceptance" comments
  in §4.4 (plus §4.2) change.
- **Do not add tests**, and do not touch `tests/`, `bench/`, `build.zig`, `build.zig.zon`. In
  particular no test that opens a file (nit 4) — `AGENTS.md` forbids it, and the evaluator already
  accepted the gap.
- **Do not edit `BACKLOG.md`**, `docs/`, `fitness/` or `factory/`. The holistic-CLI-check idea from
  nit 4 goes in the round report as a sentence for the humans.
- **Do not delete `deinit`'s two preconditions** in `src/gguf/file.zig` or `find_tensor`'s invariant
  asserts — the evaluator accepted their shape; dropping them would be scope creep and would move
  `assert_density`.
- **Do not touch `src/model/config.zig` or `src/main.zig`**, and do not run a mutation pass; the
  evaluator runs it.
- No behaviour change: no limit, error name, byte offset or expected test number moves anywhere.
