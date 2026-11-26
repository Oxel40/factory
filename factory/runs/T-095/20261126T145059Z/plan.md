PLAN
## T-095: One list of golden test modules, and one case-record prefix

## 1. Goal

The golden test area stops needing a hand edit in two places per new golden op: `build.zig` lists
the golden test modules once, as one list of roots with no per-file module-graph flag, and the
`first_byte`/`last_byte` case-record prefix and its byte-range walk live in
`tests/golden/compare.zig`, which already owns them, instead of being re-declared and re-walked by
each op test file.

## 2. Assumptions

- **`compare.zig` owns the byte ranges, not `sample.zig`.** Measured at the task base: `grep -c
  first_byte tests/golden/compare.zig` is 8 and `grep -c first_byte tests/golden/sample.zig` is 0.
  `sample.zig` owns the *framing* walk (`sample.zig:241 Cases`, `:250 Cases.init`, `:401
  OpCases.init`), which hands out cases as it consumes bytes and records no range; `compare.Case`
  records the ranges, and `tests/golden/ops_test.zig:133` (`expectEqual(want.first_byte, position)`)
  is where the two meet. So the shared record goes into `compare.zig` and stays data plus one walk.
- **"One row next to the op's own table entry" is read as one row in `build.zig`.** `build.zig`
  cannot read `tests/golden/ops_table.zig`: a value that comes out of a `const` array in a runtime
  `for` is not comptime-known, so `b.path("tests/golden/" ++ root[13..])` fails with
  `error: unable to resolve comptime value` / `note: slice being concatenated must be
  comptime-known` (measured in a scratch copy; the comment inside Appendix A's loop states the reason). A table in `ops_table.zig` would therefore have to
  be read as *text* by `build.zig`, and the analyzer takes its roots from the `.zig` paths
  `build.zig` spells out (`fitness/analyzer/src/reach.zig`), so no golden test file would be
  reachable from a root and `referenced-files` would either fail on all thirteen or stop meaning
  anything. The task's first suggested shape, "every golden test module may get the `ops` module",
  is what Appendix A does; the new-op row then sits in `build.zig`, which the acceptance allows
  ("no edit to `build.zig` beyond at most one row").
- **One module for both names.** `ops_module` (`src/ops.zig`) is handed to every golden test module
  under both names they import, `ops` and `quant`. That is a module-graph fact: `src/ops/matvec.zig`
  imports `src/quant/dequantize.zig` by path, so `ops_module` already roots every file the quant
  area roots, and Zig keeps one file in one module. Measured: with `quant_module` still passed
  beside it, the build fails `error: root source file struct 'ops' has no member named
  'dequantize'` for the only file that needs the quant names, and with both modules passed it is
  `error: file exists in modules 'quant' and 'ops'` (the message `build.zig` already documents at
  its old `takes_ops` flag). `src/ops.zig` therefore re-exports the seven quant names
  `tests/golden/dequantize_test.zig` reads (Appendix B); the other twelve modules need nothing new.
- The op test files keep their own op-specific fields; only the two `u64` range fields and the
  range-walking asserts move. No compared byte changes, no golden file is touched, and
  `tests/golden/sample.zig` is not modified.
- `mrope_test.zig` is in scope: it declares the same private `first_byte: u64, last_byte: u64`
  prefix (measured: `first_byte: u64` appears at `dense_attn_test.zig:144`,
  `gdn_step_test.zig:73`, `hc_mix_test.zig:104`, `mrope_test.zig:54`), so leaving it out would keep
  a fourth copy of the prefix and a fourth walk.

## 3. Files

Before is `git show 273ea46:<path> | wc -l`, after is `wc -l` in the measured scratch tree; `+`/`−`
are `git diff --numstat` of that tree. Every diff is Appendix A–I, in that order, and every one
applies cleanly to the task base, on its own and concatenated (`git apply --check` over the nine:
no output, exit 0).

| path | purpose | before | + | − | after |
|---|---|---:|---:|---:|---:|
| `build.zig` | one `golden_roots` list, one module for both names, no `takes_ops` flag | 108 | 40 | 49 | 99 |
| `src/ops.zig` | re-exports the seven quant names the golden tests read, so one module serves all thirteen | 63 | 14 | 0 | 77 |
| `tests/golden/compare.zig` | owns `CaseRange`, the `Cover` verdicts and the shared walk `cover_of`; its own `Case` now holds a `range` | 328 | 130 | 16 | 442 |
| `tests/golden/dense_attn_test.zig` | `range` field, one `cover_of` call, no walk of its own | 1021 | 27 | 15 | 1033 |
| `tests/golden/gdn_step_test.zig` | same | 703 | 10 | 14 | 699 |
| `tests/golden/hc_mix_test.zig` | same | 827 | 9 | 12 | 824 |
| `tests/golden/mrope_test.zig` | same | 735 | 13 | 16 | 732 |
| `tests/golden/ops_test.zig` | reads `compare.Case.range`; nothing else changes | 590 | 5 | 5 | 590 |
| `tests/golden/ops_table.zig` | its header sentence names the list Appendix A deletes | 154 | 1 | 1 | 154 |

No other file changes. Product code moves by 14 added lines (`src/ops.zig`, all aliases); the rest
of the change is `build.zig` and `tests/`.

## 4. Design

### 4.1 `build.zig`: the module list (Appendix A)

- Deleted: `const quant_module = b.createModule(... .root_source_file = b.path("src/quant.zig") ...)`
  and `golden_modules`, the array of `.{ "name", takes_ops: bool }` rows. Nothing else uses
  `quant_module`, and an unused container-scope `const` in `build.zig` is a compile error.
- Added, in its place:

  ```zig
  const golden_roots = [_][]const u8{ /* thirteen full paths */ };
  for (golden_roots) |root| {
      const golden_tests = b.addTest(.{
          .root_module = b.createModule(.{
              .root_source_file = b.path(root),
              .target = target,
              .optimize = optimize,
          }),
      });
      golden_tests.root_module.addImport("ops", ops_module);
      golden_tests.root_module.addImport("quant", ops_module);
      test_step.dependOn(&b.addRunArtifact(golden_tests).step);
  }
  ```

- Invariant 1: the list has exactly one row per `tests/golden/*_test.zig`, and its paths are the
  analyzer's roots, so `unreferenced_files` stays 0 while the list is complete and 1 the moment a
  test file is missing from it. Proven both ways in §6 step 7 and Appendix I.
- Invariant 2: both names `ops` and `quant` resolve to `ops_module` in every golden test module, so
  the row carries no flag and the loop has no branch.
- The thirteen paths stay spelled out in full (the measured `++` failure above is the reason, and
  the comment in Appendix A states it).

### 4.2 `src/ops.zig`: the names one module must carry (Appendix B)

Two new module-scope imports and seven aliases, in the file's existing alias style:

```zig
const dequantize_module = @import("quant/dequantize.zig");
const iq_tables_module = @import("quant/iq_tables.zig");

pub const dequantize = dequantize_module.dequantize;
pub const kmask_iq2xs = iq_tables_module.kmask_iq2xs;
pub const ksigns_iq2xs = iq_tables_module.ksigns_iq2xs;
pub const iq3xxs_grid = iq_tables_module.iq3xxs_grid;
pub const iq3s_grid = iq_tables_module.iq3s_grid;
pub const iq2s_grid = iq_tables_module.iq2s_grid;
pub const first_difference = iq_tables_module.first_difference;
```

The seven names are exactly what `tests/golden/dequantize_test.zig` reads through `quant`
(measured: it is the only golden test the uniform wiring rejected, and it names `dequantize`,
`first_difference`, `iq2s_grid`, `iq3s_grid`, `iq3xxs_grid`, `kmask_iq2xs`, `ksigns_iq2xs`).
Direction `ops` → `quant` is downward, so `layer_violations` stays 0 (§8). Invariant: no alias is
inert — every one is read in `tests/golden/dequantize_test.zig` (`grep -c "quant\." …` = 12 uses of
these seven names there).

### 4.3 `tests/golden/compare.zig`: the shared record and walk (Appendix C)

```zig
pub const CaseRange = struct {
    first_byte: u64,
    last_byte: u64,
};

pub const Cover = enum {
    ok,                 // the cases tile the file
    no_cases,           // an empty list covers nothing
    first_not_at_start, // the first case does not begin at byte 0
    empty_case,         // one case claims no byte: its end is at or before its start
    gap,                // a byte between two cases belongs to neither
    overlap,            // a byte belongs to two cases
    ends_early,         // the last case stops before the file does
    past_file_end,      // the last case runs past the end of the file
};

pub fn cover_of(cases: anytype, file_bytes: u64) Cover;
```

- `cases` is any list of records that each carry the field `range: CaseRange`; callers pass
  `&cases`. `file_bytes` is the length of the file the list claims to map. Both `u64`: a golden
  file's length is a `u64` (`ops_table.Entry.file_bytes`), and the largest is `gdn_step.bin` at
  1 589 376 bytes (measured: `assert(gdn_step_bin.len == 1_589_376)` at `gdn_step_test.zig:98`).
- Order of the checks is part of the contract: empty list, first range, first range empty, then per
  following element overlap, gap, own emptiness, then the two end comparisons. The walk stops at
  the first verdict, which is why every fixture in §7 has a verdict of its own.
- `compare.Case` changes only in that its `first_byte`/`last_byte` fields become one
  `range: CaseRange` field; its other six fields, `compare.File`, the checksum helper and the three
  case tables (rms_norm, matvec, swiglu) keep their values.
- Doc comment: `cover_of` is introduced by a plain `///` comment, **not** `/// Test helper:`. The
  marker makes `fitness/analyzer/src/mutants.zig` skip the body (`test_helper`, line 474, tests the
  doc comment for the prefix `/// Test helper`), and the walk is a guard of the harness, so it must
  stay mutation-eligible: with the marker the pass reports `not applicable`, without it it planted
  (measured both ways, §8).
- Assertions added for `cover_of` — it holds none in its body, because every way the list can be
  wrong is a verdict a caller asserts against, and an in-body assert would restate a verdict the
  §7 fixtures already name:
  - postcondition, seven `comptime` callers, one per case table: `assert(compare.cover_of(&cases,
    <file>.len) == .ok);` — three in `compare.zig` (its own three tables, Appendix C) and one each
    in `dense_attn_test.zig`, `gdn_step_test.zig`, `hc_mix_test.zig`, `mrope_test.zig`
    (Appendices D–G). Each can fire: §7 hands the same function a list for each of the seven other
    verdicts, and 12 of the 13 mutants the tool planted in the body are these asserts refusing at
    compile time (§8).
  - invariant, in §7's three verdict tests: twelve `expectEqual(Cover.<verdict>, cover_of(...))`
    comparisons, two per bound.

### 4.4 The four op test files (Appendices D–G)

Each private `const Case` drops `first_byte: u64,` and `last_byte: u64,` and gains

```zig
    range: compare.CaseRange,
```

each table literal writes one `.range = .{ .first_byte = A, .last_byte = B },` entry, and each
`comptime` block replaces its two-to-four range asserts with one walk call:

```zig
    // One walk over the ranges: no empty case, no gap, no overlap, no tail, none past the end.
    assert(compare.cover_of(&cases, gdn_step_bin.len) == .ok);
```

Every other assert in those blocks stays, and so does every field read elsewhere in the file: the
only edits are `X.first_byte` → `X.range.first_byte` and `X.last_byte` → `X.range.last_byte`
(`dense_attn_test.zig` has nine such reads in its offset helpers, `hc_mix_test.zig` two,
`mrope_test.zig` two, `ops_test.zig` five). `hc_mix_test.zig:587`'s
`assert(finite <= item.last_byte - item.first_byte);` keeps its two operands and its comment and
moves to its own line, because the longer field path puts the line at 107 columns (§6 step 5).

The 12 asserts that go away are these, and each is a conjunct of the walk that `== .ok` re-checks
with a strictly larger guard set (no empty case, no gap, no overlap, no tail, nothing past the end):

| file | asserts replaced |
|---|---|
| `dense_attn_test.zig` | `cases[0].first_byte == 0`, `cases[1].first_byte == cases[0].last_byte`, `cases[2].first_byte == cases[1].last_byte`, `cases[2].last_byte == attn_bin.len` |
| `gdn_step_test.zig` | `cases[0].first_byte == 0`, `cases[1].first_byte == cases[0].last_byte`, `cases[1].last_byte == gdn_step_bin.len` |
| `hc_mix_test.zig` | `cases[0].first_byte == 0`, `cases[1].first_byte == cases[0].last_byte`, `cases[1].last_byte == hc_mix_bin.len` |
| `mrope_test.zig` | `cases[1].first_byte == cases[0].last_byte`, `cases[1].last_byte == mrope_bin.len` |

`mrope_test.zig`'s `cases[0].last_byte - cases[0].first_byte == …` price assert and the fixed-size
asserts of the other files (`mix_case_bytes`, `case_bytes`, `attn`'s
`case_bytes * cases.len == attn_bin.len`) all stay: they compare a range against arithmetic the
walk never computes.

## 5. Template

- The record: `tests/golden/compare.zig:Case` (base lines 136-145) — a case as data with the two
  range fields; `CaseRange` is those two fields cut out, and `Case` gains them back as one field.
- The walk: `tests/golden/sample.zig:Cases.init` and `sample.zig:next` (base lines 247-262), the
  house shape for "walk a golden file and refuse the first way it is wrong" — one guard per line,
  each with a trailing comment naming what it refuses, the empty input refused first
  (`if (all.len == 0) return error.TruncatedCase;`). `cover_of` copies that order and that comment
  shape, and answers a `Cover` verdict instead of an error because its callers assert at comptime
  and a comptime refusal would lose the reason.
- The alias block: `src/ops.zig`'s existing `pub const TensorType = tensor_type_module.TensorType;`
  group (base lines 15-24); Appendix B copies its import-then-alias layout.
- The new-op row and the gate probe: Appendix J.

## 6. Steps

Every Check line was run in the scratch tree that has all of Appendices A–H applied; run them in the
tree under construction, in this order.

1. Apply Appendix A (`build.zig`) and Appendix B (`src/ops.zig`).
   Check: `zig build test > /dev/null; echo $?` prints `0`, and
   `zig build test --summary all 2>&1 | tail -1` prints `Build Summary: 29/29 steps succeeded`.
2. Apply Appendix C (`tests/golden/compare.zig`).
   Check: `zig build test --summary all 2>&1 | tail -1` prints
   `Build Summary: 29/29 steps succeeded`; the three tables of `compare.zig` are now walked at
   comptime, so a table that drifted from its `.bin` would stop the build here.
3. Apply Appendices D–H (`dense_attn`, `gdn_step`, `hc_mix`, `mrope`, `ops_test`).
   Check: `zig build test --summary all 2>&1 | tail -1` prints
   `Build Summary: 29/29 steps succeeded`.
4. Acceptance grep, the fields: `grep -rn "first_byte: u64" tests/golden/*_test.zig | wc -l`
   prints `0` (at the task base the same command prints `4`: `dense_attn_test.zig:144`,
   `gdn_step_test.zig:73`, `hc_mix_test.zig:104`, `mrope_test.zig:54`).
5. Apply Appendix I (`tests/golden/ops_table.zig`), then the acceptance grep for the walk: `grep -rc "cover_of" tests/golden/*_test.zig | grep -v ":0"` prints
   the four files with `:1` each, and
   `grep -rn "cases\[1\].*== cases\[0\]" tests/golden/*_test.zig | wc -l` prints `0` (base: `4`).
   `awk 'length > 100 {print FILENAME":"FNR}' tests/golden/*.zig src/ops.zig` prints nothing, and
   `grep -rn "golden_modules" --include=*.zig . | wc -l` prints `0` (base: `2`, both in files
   Appendices A and I rewrite).
   `git diff --stat` lists the nine paths of §3 and nothing else.
7. Probe the gate (Appendix J.2): add the new test file *without* its `golden_roots` row and
   run the analyzer the way `fitness/run.sh` does —
   `"$analyzer" --build build.zig $(find src tests -name '*.zig' -type f | sort)` — then read
   `jq '.summary.unreferenced_files, .reach'`: `1` and
   `{"unreferenced":["tests/golden/newop_test.zig"],"unregistered":[]}` (measured). Add the row, re-run:
   `0` and `{"unreferenced":[],"unregistered":[]}`. Then delete both the probe file and its row.
8. `fitness/run.sh . "$TMPDIR/final"`: `### Fitness: all gates pass`, with
   `tests 463` (base 460, measured this session), `assert_density 2.035019455252918`,
   `vacuous_asserts 0`, `usize_count 0`, `layer_violations 0`, `import_cycles 0`,
   `unreferenced_files 0`, `unregistered_files 0`, `golden_regen_ok 1`, `inspect_real_ok 1`,
   `loc 24629` (base 24499).
9. The mutation pass the round prompt shows, over the task base (no extra files named):
   `13` mutants generated, `1` planted, `1` killed, `0` survived, `12` did not compile, in about
   12 s (measured, §8). Do not run a whole-tree pass.

## 7. Tests

Three new tests in `tests/golden/compare.zig` (Appendix C, at the end of the file), against two new
container-scope fixtures — `const Fixture = struct { range: CaseRange };` and
`const tiling = [_]Fixture{ .{ .range = .{ .first_byte = 0, .last_byte = 100 } }, .{ .range =
.{ .first_byte = 100, .last_byte = 180 } } };`, two cases of a 180-byte file. Every fixture is a
range and nothing else, because `cover_of` reads only `range`.

1. `the shared walk accepts a table that tiles its file and names the two ways its end is off` —
   `expectEqual(Cover.ok, cover_of(&tiling, 180))`; `Cover.ends_early` at `181`; `Cover.past_file_end`
   at `179`. The three share one fixture and move only `file_bytes`, so the pair sits on both sides
   of the end comparisons *at the bound* (180 is the tiling's own end): a bound moved by one byte is
   a different verdict, not a passed table.
2. same test, the empty list: `expectEqual(Cover.no_cases, cover_of(&[_]Fixture{}, 180))` and the
   empty input at zero length, `cover_of(&[_]Fixture{}, 0)`. The guard is `cases.len == 0`, so the
   empty list is its own case, at a non-zero file length and at zero.
3. `the shared walk refuses a table that starts late, leaves a byte out, or claims one twice` —
   `Cover.first_not_at_start` for a first range of `[1, 100)`; `Cover.gap` for the seam at 101;
   `Cover.overlap` for the seam at 99. `tiling` itself, starting at 0 and meeting at 100, is the
   other side of all three bounds.
4. `the shared walk refuses a case that claims no byte, at the head of the list and in it` — the
   emptiness guard is written twice (once for element 0, once per following element), so each
   position gets its own empty case: `[0, 0)` at the head, and `[60, 60)` between `[0, 60)` and
   `[60, 180)`. The second is the one the mutation pass kills: the only mutant of the thirteen that
   compiles is `<=` → `<` on that guard, and it fails `expected .empty_case, found .ok` (measured).
5. The seven `comptime` callers are the positive fixture of every real table: three in
   `compare.zig` (`rms_norm_cases`/`matvec_cases`/`swiglu_cases` against their `@embedFile`
   lengths) and one per op test file (`dense_attn` 3 cases over 307 380, `gdn_step` 2 over
   1 589 376, `hc_mix` 2 over 445 528, `mrope` 2 over 213 152). Each asserts `.ok`, and the walk
   answers the seven other verdicts for the §7 fixtures, so none of them is inert.
6. Nothing that checked bytes was removed: §4.4's table lists the 12 range asserts that go and the
   walk call that replaces them, and every other assert in those five files is untouched —
   `git diff` of Appendices D–H shows no other changed line. `zig build test` still runs 29 steps,
   and `tests` goes 460 → 463, the three new tests (the walk's own tests run once per module that
   imports `compare.zig`, and the metric counts a declaration once).
7. The uniform wiring is negative-tested by the build itself: `dequantize_test.zig` is the file
   that needs the seven `src/ops.zig` aliases, and dropping any one of them is
   `error: root source file struct 'ops' has no member named '<name>'` (measured for `dequantize`,
   `first_difference`, `iq2s_grid`). No new test is needed for it, and no test of §7 touches the
   golden bytes, so no `.bin` needle changes.

## 8. Fitness risks

| fitness function | metric | op | gate | threshold | base (previous column) | after (measured) |
|---|---|---|---|---|---:|---:|
| tests-never-shrink | tests | no_decrease | yes | – | 460 | 463 |
| assertion-density | assert_density | >= | yes | 2 | 2.04296875 | 2.035019455252918 |
| line-length | line_length_max | <= | yes | 100 | 100 | 100 |
| function-length | fn_lines_max | <= | yes | 70 | 65 | 65 |
| no-vacuous-asserts | vacuous_asserts | <= | yes | 0 | 0 | 0 |
| explicit-int-sizes | usize_count | no_increase | yes | – | 0 | 0 |
| referenced-files | unreferenced_files | <= | yes | 0 | 0 | 0 |
| registered-files | unregistered_files | <= | yes | 0 | 0 | 0 |
| layering | layer_violations | <= | yes | 0 | 0 | 0 |
| no-import-cycles | import_cycles | <= | yes | 0 | 0 | 0 |
| golden-regen | golden_regen_ok | == | yes | 1 | 1 | 1 |
| real-model-inspect | inspect_real_ok | == | yes | 1 | 1 | 1 |
| no-history-comments | history_refs | <= | yes | 0 | 0 | 0 |
| size | loc | track | no | – | 24499 | 24629 |

- `assertion-density` is the tight one: `cover_of` is a counted function (14 body lines, 0 asserts)
  so the denominator `density_functions` goes 256 → 257 and the mean falls to 2.035019455252918,
  still 0.035 above the gate (measured). Do not add a restatement assert inside `cover_of` to push
  it back: the gate that would catch it, `no-vacuous-asserts`, is at 0 and the §7 fixtures already
  fire the walk from outside.
- `referenced-files` is the one this change could silently break. It stayed 0 for the thirteen
  listed roots, and the probe of §6 step 7 raises it to 1 for a test file the list omits — the gate
  is still a gate. `registered-files` only looks at `src/<area>/`, and the only `src/` file that
  changed is `src/ops.zig`, whose registrar (`src/main.zig`'s test block) is untouched.
- `golden-regen_ok` and `inspect_real_ok` are untouched by design: no `tests/golden/gen/*.c`, no
  `.bin`, no `tests/golden/ops/README.md`, and `src/` gains only aliases. Both measured 1 on the
  scratch tree.
- `layering`/`import_cycles`: `src/ops.zig` → `src/quant/dequantize.zig` and
  `src/quant/iq_tables.zig` is downward (ops above quant) and neither file imports back. Measured
  0 and 0.
- Mutation: the pass over the task base reports `13 generated, 1 planted, 1 killed, 0 survived, 12
  did not compile, 12 s`. The 12 are refused at compile time by the seven `comptime` callers, which
  is the same protection seen from the other side; the one that compiles is the emptiness guard's
  `<=`, killed by §7 item 4. If the implementer marks `cover_of` with `/// Test helper:` the pass
  prints `not applicable (no src/ or tests/ line changed … is mutable)` and plants nothing — the
  marker is a skip switch (`fitness/analyzer/src/mutants.zig:474`), measured both ways, so §9
  forbids it. The evaluator's hand plants remain the coverage for the other twelve verdicts; the
  §7 fixtures name an input for every verdict.
- `fuzz_edges` and `fuzz_ok` are untouched (no fuzz step changed); `fuzz_edges` is cache-dependent,
  so it is left out of the block below.

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fn_lines_max": 65, "line_length_max": 100,
 "assert_density": 2.035019455252918, "density_functions": 257, "asserts": 546,
 "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "vacuous_asserts": 0,
 "parse_errors": 0, "tests": 463, "usize_count": 0, "layer_violations": 0, "import_cycles": 0,
 "unreferenced_files": 0, "unregistered_files": 0, "history_refs": 0, "todo_count": 0,
 "golden_regen_ok": 1, "inspect_real_ok": 1, "loc": 24629, "mutants_generated": 13,
 "mutants_planted": 1, "mutants_killed": 1, "mutants_survived": 0, "mutants_invalid": 12,
 "mutation_ok": 1}
```

## 9. Out of scope

- No new golden op, no new `.bin`, no `tests/golden/gen/*.c` or `run.sh` edit, no edit of
  `tests/golden/ops/README.md` or `tests/golden/sample.zig`. `tests/golden/ops_table.zig` changes
  only by Appendix I's one sentence: add no row to it, change no length in it. Appendix J's new-op
  file and rows are an illustration and a probe, in `text` fences: they are **not** to be applied.
- No `build.zig`-imported table (see §2), no `@embedFile` of a list, no code generation, no reading
  of `ops_table.zig` from `build.zig`, and no change to any other `build.zig` step (`exe`, `run`,
  `test`, `fuzz`, the `src/` unit-test modules).
- Do not rename the `ops` or `quant` import names used by the golden test files, and do not delete
  the `quant` import from any test file: the change is one module behind two names, not fewer names.
- Do not touch `tests/golden/conv1d_test.zig`, `router_test.zig`, `ple_rows_test.zig`,
  `matvec_test.zig`, `rms_norm_test.zig`, `swiglu_test.zig`, `framing_test.zig`,
  `dequantize_test.zig`: their fixtures derive their offsets from `case_bytes` arithmetic or from
  `sample`'s framing walk, and none declares the two-field prefix (measured by §6 step 4's grep at
  the base, which lists four files and not eight).
- Do not change what any existing test compares, and do not renumber or reorder the thirteen
  `golden_roots` rows beyond adding one at the end of the list.
- No whole-tree mutation pass (`fitness/mutate.sh . <out> HEAD` with files named), and no
  `/// Test helper:` doc comment on `cover_of` (§4.3, §8).

## Appendix A: `build.zig` (115 lines)

Apply with `git apply`. Deletes `quant_module`, `golden_modules` and the `takes_ops` flag; adds `golden_roots` and the loop of §4.1.

```diff
diff --git a/build.zig b/build.zig
index 61f7448..b40654d 100644
--- a/build.zig
+++ b/build.zig
@@ -39,70 +39,61 @@ pub fn build(b: *std.Build) void {
     const fuzz_step = b.step("fuzz", "Fuzz the GGUF parser with generated inputs");
     fuzz_step.dependOn(&b.addRunArtifact(fuzz_tests).step);
 
-    // The golden samples of `tests/golden/quant/` are embedded by test modules rooted in
-    // `tests/golden/`, which need the size table of the format each sample declares handed to
-    // them. It comes in as part of `src/quant.zig`, the area root that re-exports the table's
-    // names: `src/quant.zig` imports the table file by path, so a second module rooted there
-    // would put one file in two modules and no test that takes both would compile. Both test
-    // modules read their samples through the shared `tests/golden/sample.zig`, whose guards name a
-    // format with `from_u32` and price its block section with `row_bytes`, both re-exported by
-    // this root.
-    const quant_module = b.createModule(.{
-        .root_source_file = b.path("src/quant.zig"),
-        .target = target,
-        .optimize = optimize,
-    });
-
-    // The ops of `src/ops/`, handed to the module that reads the CPU op goldens: the RMSNorm case
-    // of `tests/golden/ops/rms_norm.bin` holds its two input vectors as f32 operands, and the test
+    // The ops of `src/ops/`, handed to every module that reads a golden: the RMSNorm case of
+    // `tests/golden/ops/rms_norm.bin` holds its two input vectors as f32 operands, and the test
     // runs `src/ops/rms_norm.zig` on them. It comes in as `src/ops.zig`, the area root that
-    // re-exports the op's name, for the same reason `quant_module` does: a second module rooted at
-    // `src/ops/rms_norm.zig` would put one file in two modules.
+    // re-exports the op's name, for the reason `golden_roots` spells out: a second module rooted at
+    // `src/ops/rms_norm.zig` would put one file in two modules. It re-exports the size table's and
+    // the dequantizer's names too, so this one module is all a golden test needs and the wiring
+    // below has no per-file choice to make.
     const ops_module = b.createModule(.{
         .root_source_file = b.path("src/ops.zig"),
         .target = target,
         .optimize = optimize,
     });
 
-    // One entry per test module rooted in `tests/golden/`, in the order of the golden set: the
+    // One path per test module rooted in `tests/golden/`, in the order of the golden set: the
     // framing of the samples and of the op files (`framing_test.zig`, `ops_test.zig`), and one file
-    // per golden op, which hands that op the operands of its own case. `takes_ops` is the
-    // module-graph fact, not a preference: a test file that imports the name `ops` must take the
-    // name `quant` from `ops_module`, because `src/ops/matvec.zig` imports
-    // `src/quant/dequantize.zig` by path, so the `ops` module already roots every file the quant
-    // module roots, and Zig keeps one file in one module. The paths are spelled out in full because
-    // a value read out of a `const` array by a runtime `for` is not comptime-known, and
-    // `"tests/golden/" ++ root` would need it to be.
-    const GoldenModule = struct { root: []const u8, takes_ops: bool };
-    const golden_modules = [_]GoldenModule{
-        .{ .root = "tests/golden/framing_test.zig", .takes_ops = false },
-        .{ .root = "tests/golden/dequantize_test.zig", .takes_ops = false },
-        .{ .root = "tests/golden/ops_test.zig", .takes_ops = false },
-        .{ .root = "tests/golden/rms_norm_test.zig", .takes_ops = true },
-        .{ .root = "tests/golden/swiglu_test.zig", .takes_ops = true },
-        .{ .root = "tests/golden/matvec_test.zig", .takes_ops = true },
-        .{ .root = "tests/golden/mrope_test.zig", .takes_ops = true },
-        .{ .root = "tests/golden/router_test.zig", .takes_ops = true },
-        .{ .root = "tests/golden/conv1d_test.zig", .takes_ops = true },
-        .{ .root = "tests/golden/gdn_step_test.zig", .takes_ops = true },
-        .{ .root = "tests/golden/dense_attn_test.zig", .takes_ops = true },
-        .{ .root = "tests/golden/hc_mix_test.zig", .takes_ops = true },
-        .{ .root = "tests/golden/ple_rows_test.zig", .takes_ops = true },
+    // per golden op, which hands that op the operands of its own case. This list is the only owner
+    // of the golden test modules, and the `referenced-files` gate reads it: its roots are exactly
+    // the `.zig` paths `build.zig` spells out, so a golden test file named nowhere is a file no
+    // root reaches and the gate fails on it. A new golden test is one new file and one row here.
+    //
+    // Both names the test files import, `ops` and `quant`, name this one module, and no row
+    // carries a flag saying which wiring it wants. That is a module-graph fact, not a preference:
+    // `src/ops/matvec.zig` imports `src/quant/dequantize.zig` by path, so `ops_module` already roots
+    // every file the quant area roots, and Zig keeps one file in one module. Handing a test module a
+    // second module rooted at `src/quant.zig` alongside it reads `error: file exists in modules
+    // 'quant' and 'ops'`, which is why the area root re-exports the names of both areas and this
+    // one module serves all thirteen golden tests.
+    //
+    // The paths are spelled out in full because a value read out of a `const` array by a runtime
+    // `for` is not comptime-known, and `"tests/golden/" ++ root` would need it to be.
+    const golden_roots = [_][]const u8{
+        "tests/golden/framing_test.zig",
+        "tests/golden/dequantize_test.zig",
+        "tests/golden/ops_test.zig",
+        "tests/golden/rms_norm_test.zig",
+        "tests/golden/swiglu_test.zig",
+        "tests/golden/matvec_test.zig",
+        "tests/golden/mrope_test.zig",
+        "tests/golden/router_test.zig",
+        "tests/golden/conv1d_test.zig",
+        "tests/golden/gdn_step_test.zig",
+        "tests/golden/dense_attn_test.zig",
+        "tests/golden/hc_mix_test.zig",
+        "tests/golden/ple_rows_test.zig",
     };
-    for (golden_modules) |module| {
+    for (golden_roots) |root| {
         const golden_tests = b.addTest(.{
             .root_module = b.createModule(.{
-                .root_source_file = b.path(module.root),
+                .root_source_file = b.path(root),
                 .target = target,
                 .optimize = optimize,
             }),
         });
-        if (module.takes_ops) {
-            golden_tests.root_module.addImport("ops", ops_module);
-            golden_tests.root_module.addImport("quant", ops_module);
-        } else {
-            golden_tests.root_module.addImport("quant", quant_module);
-        }
+        golden_tests.root_module.addImport("ops", ops_module);
+        golden_tests.root_module.addImport("quant", ops_module);
         test_step.dependOn(&b.addRunArtifact(golden_tests).step);
     }
 }
```

## Appendix B: `src/ops.zig` (32 lines)

Apply with `git apply`. The two module imports and the seven aliases of §4.2, appended to the existing alias group.

```diff
diff --git a/src/ops.zig b/src/ops.zig
index d9b0371..e06845b 100644
--- a/src/ops.zig
+++ b/src/ops.zig
@@ -20,6 +20,13 @@ pub const TensorType = tensor_type_module.TensorType;
 pub const row_bytes = tensor_type_module.row_bytes;
 pub const from_u32 = tensor_type_module.from_u32;
 
+// The dequantizer and the tables its golden tests read. `build.zig` hands this one module to every
+// golden test module, under both names they import, because the ops already root the files of the
+// area below and Zig keeps one file in one module: no second module rooted at `src/quant.zig` can
+// join a golden test module alongside this one.
+const dequantize_module = @import("quant/dequantize.zig");
+const iq_tables_module = @import("quant/iq_tables.zig");
+
 const rms_norm_module = @import("ops/rms_norm.zig");
 const swiglu_module = @import("ops/swiglu.zig");
 const matvec_module = @import("ops/matvec.zig");
@@ -49,6 +56,13 @@ pub const combine = hyper_module.combine; // a block's output back into every st
 pub const ple_token_rows = ple_rows_module.token_rows; // one token's n-gram rows
 pub const PleParameters = ple_rows_module.Parameters; // the counts and arrays it hashes with
 
+pub const dequantize = dequantize_module.dequantize;
+pub const kmask_iq2xs = iq_tables_module.kmask_iq2xs;
+pub const ksigns_iq2xs = iq_tables_module.ksigns_iq2xs;
+pub const iq3xxs_grid = iq_tables_module.iq3xxs_grid;
+pub const iq3s_grid = iq_tables_module.iq3s_grid;
+pub const iq2s_grid = iq_tables_module.iq2s_grid;
+pub const first_difference = iq_tables_module.first_difference;
 test {
     _ = @import("ops/rms_norm.zig");
     _ = @import("ops/swiglu.zig");
```

## Appendix C: `tests/golden/compare.zig` (217 lines)

Apply with `git apply`. `CaseRange`, `Cover`, `cover_of`, the three verdict tests and the `range` field of the existing `Case` and its three tables.

```diff
diff --git a/tests/golden/compare.zig b/tests/golden/compare.zig
index 0dd54a1..49d1288 100644
--- a/tests/golden/compare.zig
+++ b/tests/golden/compare.zig
@@ -22,6 +22,66 @@ pub const rms_norm_bin = @embedFile("ops/rms_norm.bin");
 pub const matvec_bin = @embedFile("ops/matvec.bin");
 pub const swiglu_bin = @embedFile("ops/swiglu.bin");
 
+/// The half-open byte range one case of a generated op file occupies: `[first_byte, last_byte)`.
+/// Every case record of this area and of the golden op tests declares these two fields under the
+/// field name `range` and nowhere else, so `cover_of` below can walk any of their tables, and a
+/// test file has no byte range of its own to keep in step with the generated file. Both are `u64`
+/// because a generated file's length is a `u64` (`ops_table.Entry.file_bytes`) and the largest
+/// golden file, `gdn_step.bin`, is 1 589 376 bytes.
+pub const CaseRange = struct {
+    first_byte: u64,
+    last_byte: u64,
+};
+
+/// What `cover_of` answers about a list of case ranges: `.ok` when the list is exactly the file,
+/// and otherwise the first way it is not. One verdict per way, so the test below can name the
+/// refusal it means and a changed comparison in `cover_of` shows up as the wrong verdict rather
+/// than as a build that quietly accepts the table.
+pub const Cover = enum {
+    ok, // the cases tile the file: none empty, none missing, none claiming a byte twice
+    no_cases, // an empty list covers nothing, whatever the file costs
+    first_not_at_start, // the first case does not begin at byte 0
+    empty_case, // one case claims no byte: its end is at or before its start
+    gap, // a byte between two cases belongs to neither of them
+    overlap, // a byte belongs to two cases
+    ends_early, // the last case stops before the file does
+    past_file_end, // the last case runs past the end of the file
+};
+
+/// The one byte-range walk of the golden op tests. Every case table of this area and
+/// every `cases` table of an op test file is checked by this call, in a `comptime` block, so a
+/// table that drifted from the generated file is a build error and not a test that reads the wrong
+/// bytes. The caller hands the list and the length of the file it is the map of; each element
+/// carries the range in its `range` field. Verdicts rather than asserts, so the verdict tests
+/// below can hand this helper a broken list and read which reason it answers, and so the comptime
+/// callers assert `.ok` and nothing else.
+pub fn cover_of(cases: anytype, file_bytes: u64) Cover {
+    if (cases.len == 0) return .no_cases; // covers nothing, so no file is covered
+    if (cases[0].range.first_byte != 0) return .first_not_at_start; // a head the file does not hold
+    if (cases[0].range.last_byte == 0) return .empty_case; // its first byte at its first byte
+    var index: u32 = 1;
+    while (index < cases.len) : (index += 1) {
+        const previous_end: u64 = cases[index - 1].range.last_byte;
+        const first: u64 = cases[index].range.first_byte;
+        if (first < previous_end) return .overlap; // one byte claimed by two cases
+        if (first > previous_end) return .gap; // a byte claimed by neither case
+        if (cases[index].range.last_byte <= first) return .empty_case;
+    }
+    const end: u64 = cases[cases.len - 1].range.last_byte;
+    if (end < file_bytes) return .ends_early; // a tail of the file no case claims
+    if (end > file_bytes) return .past_file_end; // a case longer than the file that holds it
+    return .ok;
+}
+
+comptime {
+    // The three case tables tile the three files of the case framing, each at the length the row
+    // of `ops_table.zig` records for it. These are the `ok` verdicts the walk of the op test files
+    // and the verdict tests below are written against.
+    assert(cover_of(&rms_norm_cases, rms_norm_bin.len) == .ok);
+    assert(cover_of(&matvec_cases, matvec_bin.len) == .ok);
+    assert(cover_of(&swiglu_cases, swiglu_bin.len) == .ok);
+}
+
 /// One case of an op file: the four fields its header declares, the operand width the size
 /// table prices for that format, the half-open byte range the generated file gives it, and the
 /// FNV-1a of its output section. Every number was read off the generated file.
@@ -31,8 +91,7 @@ pub const Case = struct {
     row_count: u32,
     output_values: u32,
     tensor_bytes: u64,
-    first_byte: u64,
-    last_byte: u64,
+    range: CaseRange,
     output_checksum: u64, // over the `output_values` f32 values, in order
 };
 
@@ -53,8 +112,7 @@ pub const rms_norm_cases = [_]Case{
         .row_count = 1,
         .output_values = 2_560,
         .tensor_bytes = 10_240,
-        .first_byte = 0,
-        .last_byte = 30_736,
+        .range = .{ .first_byte = 0, .last_byte = 30_736 },
         .output_checksum = 0x69d3_cda7_f73a_effc,
     },
 };
@@ -66,8 +124,7 @@ pub const matvec_cases = [_]Case{
         .row_count = 16,
         .output_values = 32,
         .tensor_bytes = 23_040,
-        .first_byte = 0,
-        .last_byte = 33_424,
+        .range = .{ .first_byte = 0, .last_byte = 33_424 },
         .output_checksum = 0x58fd_81d9_6a1a_91b8,
     },
     .{
@@ -76,8 +133,7 @@ pub const matvec_cases = [_]Case{
         .row_count = 16,
         .output_values = 32,
         .tensor_bytes = 33_600,
-        .first_byte = 33_424,
-        .last_byte = 77_408,
+        .range = .{ .first_byte = 33_424, .last_byte = 77_408 },
         .output_checksum = 0x29be_53ae_1bec_ae10,
     },
     .{
@@ -86,8 +142,7 @@ pub const matvec_cases = [_]Case{
         .row_count = 16,
         .output_values = 32,
         .tensor_bytes = 17_600,
-        .first_byte = 77_408,
-        .last_byte = 105_392,
+        .range = .{ .first_byte = 77_408, .last_byte = 105_392 },
         .output_checksum = 0xcde4_d728_6ae4_7d68,
     },
     .{
@@ -96,8 +151,7 @@ pub const matvec_cases = [_]Case{
         .row_count = 16,
         .output_values = 32,
         .tensor_bytes = 21_760,
-        .first_byte = 105_392,
-        .last_byte = 137_536,
+        .range = .{ .first_byte = 105_392, .last_byte = 137_536 },
         .output_checksum = 0xaec1_30be_7ae4_5f83,
     },
     .{
@@ -106,8 +160,7 @@ pub const matvec_cases = [_]Case{
         .row_count = 16,
         .output_values = 32,
         .tensor_bytes = 81_920,
-        .first_byte = 137_536,
-        .last_byte = 229_840,
+        .range = .{ .first_byte = 137_536, .last_byte = 229_840 },
         .output_checksum = 0xe0a1_f86a_3edf_0391,
     },
 };
@@ -119,8 +172,7 @@ pub const swiglu_cases = [_]Case{
         .row_count = 1,
         .output_values = 640,
         .tensor_bytes = 2_560,
-        .first_byte = 0,
-        .last_byte = 7_696,
+        .range = .{ .first_byte = 0, .last_byte = 7_696 },
         .output_checksum = 0x5be0_ca43_6a50_86a5,
     },
 };
@@ -326,3 +378,65 @@ test "the report returns a difference no bound holds instead of asserting it awa
     try expectEqual(@as(u32, 0), report.worst_index); // and it is the one the print names
     try expectEqual(@as(u32, 3_212_836_864), report.worst_ulp); // over two billion ulps
 }
+
+/// Test helper: a case of the byte-range walk and nothing else. `cover_of` reads the `range` field
+/// of every element and no other field, so these fixtures are ranges: each one below is the input
+/// that trips one verdict, and the pair of them sits on both sides of the comparison it names.
+const Fixture = struct {
+    range: CaseRange,
+};
+
+/// Test helper: the tiling every fixture below is built from, two cases of a 180-byte file.
+const tiling = [_]Fixture{
+    .{ .range = .{ .first_byte = 0, .last_byte = 100 } },
+    .{ .range = .{ .first_byte = 100, .last_byte = 180 } },
+};
+
+test "the shared walk accepts a table that tiles its file and names the two ways its end is off" {
+    try expectEqual(Cover.ok, cover_of(&tiling, 180)); // the tiling at the file's own length
+    // One byte more and one byte less than the tiling's end: the pair separates `<` from `>` at the
+    // bound itself, so a comparison moved by one byte is a different verdict, not a passed table.
+    try expectEqual(Cover.ends_early, cover_of(&tiling, 181)); // a tail of the file no case claims
+    try expectEqual(Cover.past_file_end, cover_of(&tiling, 179)); // a case longer than its file
+    // The empty list, at a non-zero file length and at zero: it claims nothing either way, and the
+    // framing refuses a `case_count` of 0, so no file of this area is covered by no case.
+    try expectEqual(Cover.no_cases, cover_of(&[_]Fixture{}, 180));
+    try expectEqual(Cover.no_cases, cover_of(&[_]Fixture{}, 0));
+}
+
+test "the shared walk refuses a table that starts late, leaves a byte out, or claims one twice" {
+    // The first case one byte into the file, and one byte of gap at the seam where the two cases
+    // meet at byte 100: `tiling` itself, starting at 0 and meeting at 100, is the other side.
+    const late = [_]Fixture{
+        .{ .range = .{ .first_byte = 1, .last_byte = 100 } },
+        tiling[1],
+    };
+    try expectEqual(Cover.first_not_at_start, cover_of(&late, 180));
+    const gap = [_]Fixture{
+        tiling[0],
+        .{ .range = .{ .first_byte = 101, .last_byte = 180 } },
+    };
+    try expectEqual(Cover.gap, cover_of(&gap, 180));
+    const overlap = [_]Fixture{
+        tiling[0],
+        .{ .range = .{ .first_byte = 99, .last_byte = 180 } },
+    };
+    try expectEqual(Cover.overlap, cover_of(&overlap, 180));
+}
+
+test "the shared walk refuses a case that claims no byte, at the head of the list and in it" {
+    // The guard runs twice, once for the first element and once for each element that follows the
+    // one before it, so each position gets its own empty case: `[0, 0)` at the head and `[60, 60)`
+    // between two cases that would otherwise tile a 180-byte file.
+    const head = [_]Fixture{
+        .{ .range = .{ .first_byte = 0, .last_byte = 0 } },
+        .{ .range = .{ .first_byte = 0, .last_byte = 180 } },
+    };
+    try expectEqual(Cover.empty_case, cover_of(&head, 180));
+    const middle = [_]Fixture{
+        .{ .range = .{ .first_byte = 0, .last_byte = 60 } },
+        .{ .range = .{ .first_byte = 60, .last_byte = 60 } },
+        .{ .range = .{ .first_byte = 60, .last_byte = 180 } },
+    };
+    try expectEqual(Cover.empty_case, cover_of(&middle, 180));
+}
```

## Appendix D: `tests/golden/dense_attn_test.zig` (102 lines)

Apply with `git apply`. §4.4: the `range` field, the one `cover_of` call, and the `range.` prefix on every existing field read.

```diff
diff --git a/tests/golden/dense_attn_test.zig b/tests/golden/dense_attn_test.zig
index b0030fd..699e7bd 100644
--- a/tests/golden/dense_attn_test.zig
+++ b/tests/golden/dense_attn_test.zig
@@ -141,8 +141,7 @@ const readme_worst_ulp: u32 = 3984;
 
 /// One case of the file, measured from the generated bytes.
 const Case = struct {
-    first_byte: u64,
-    last_byte: u64,
+    range: compare.CaseRange,
     n_kv: u32,
     query_pos: u32,
     hidden_rows: u32,
@@ -151,9 +150,24 @@ const Case = struct {
 /// The three cases in file order: one key at position 0, seven keys at position 6, and seven keys
 /// at position 3 with the last three hidden behind `-inf`.
 const cases = [_]Case{
-    .{ .first_byte = 0, .last_byte = 102_460, .n_kv = 1, .query_pos = 0, .hidden_rows = 0 },
-    .{ .first_byte = 102_460, .last_byte = 204_920, .n_kv = 7, .query_pos = 6, .hidden_rows = 0 },
-    .{ .first_byte = 204_920, .last_byte = 307_380, .n_kv = 7, .query_pos = 3, .hidden_rows = 3 },
+    .{
+        .range = .{ .first_byte = 0, .last_byte = 102_460 },
+        .n_kv = 1,
+        .query_pos = 0,
+        .hidden_rows = 0,
+    },
+    .{
+        .range = .{ .first_byte = 102_460, .last_byte = 204_920 },
+        .n_kv = 7,
+        .query_pos = 6,
+        .hidden_rows = 0,
+    },
+    .{
+        .range = .{ .first_byte = 204_920, .last_byte = 307_380 },
+        .n_kv = 7,
+        .query_pos = 3,
+        .hidden_rows = 3,
+    },
 };
 
 comptime {
@@ -164,10 +178,8 @@ comptime {
     assert(std.mem.readInt(u32, attn_bin[0..4], .little) == 4); // the fifth kind, by its own header
     assert(cases.len == case_count);
     assert(cases.len == sample.op_case_count_max); // the widest walk the framing allows
-    assert(cases[0].first_byte == 0);
-    assert(cases[1].first_byte == cases[0].last_byte);
-    assert(cases[2].first_byte == cases[1].last_byte);
-    assert(cases[2].last_byte == attn_bin.len); // the three cases cover the file exactly
+    // One walk over the ranges: no empty case, no gap, no overlap, no tail, none past the end.
+    assert(compare.cover_of(&cases, attn_bin.len) == .ok);
     assert(case_bytes * cases.len == attn_bin.len);
     assert(ratio == 12);
     assert(head_count == ratio * kv_head_count); // the broadcast is exact, with no remainder head
@@ -213,19 +225,19 @@ fn at(section: []const u8, index: u32) f32 {
 /// Test helper: the `index`th f32 of the `case_index`th case's input section.
 fn input_at(case_index: u32, index: u32) f32 {
     assert(index < element_count); // the input section, not the aux section next to it
-    return at(attn_bin[cases[case_index].first_byte + 16 ..], index);
+    return at(attn_bin[cases[case_index].range.first_byte + 16 ..], index);
 }
 
 /// Test helper: the `index`th f32 of the `case_index`th case's aux section, the four counts first.
 fn aux_at(case_index: u32, index: u32) f32 {
     assert(index < aux_values); // the aux section, not the output section next to it
-    return at(attn_bin[cases[case_index].first_byte + 16 + element_count * 4 ..], index);
+    return at(attn_bin[cases[case_index].range.first_byte + 16 + element_count * 4 ..], index);
 }
 
 /// Test helper: the `index`th f32 of the `case_index`th case's output section.
 fn output_at(case_index: u32, index: u32) f32 {
     assert(index < output_values); // the output section, the last of the case
-    const first = cases[case_index].first_byte + 16 + (element_count + aux_values) * 4;
+    const first = cases[case_index].range.first_byte + 16 + (element_count + aux_values) * 4;
     return at(attn_bin[first..], index);
 }
 
@@ -233,20 +245,20 @@ fn output_at(case_index: u32, index: u32) f32 {
 /// the bytes the file holds. One call names one whole operand of the byte map.
 fn input_part(case_index: u32, start: u32, count: u32) []const u8 {
     assert(start + count <= element_count); // inside the input section, not past its end
-    const first = cases[case_index].first_byte + 16 + start * 4;
+    const first = cases[case_index].range.first_byte + 16 + start * 4;
     return attn_bin[first .. first + count * 4];
 }
 
 /// Test helper: the aux section of the `case_index`th case, as the bytes the file holds.
 fn aux_section(case_index: u32) []const u8 {
-    const first = cases[case_index].first_byte + 16 + element_count * 4;
+    const first = cases[case_index].range.first_byte + 16 + element_count * 4;
     assert(first + aux_values * 4 <= attn_bin.len); // the section lies inside the file
     return attn_bin[first .. first + aux_values * 4];
 }
 
 /// Test helper: the output section of the `case_index`th case, as the bytes the file holds.
 fn output_section(case_index: u32) []const u8 {
-    const first = cases[case_index].first_byte + 16 + (element_count + aux_values) * 4;
+    const first = cases[case_index].range.first_byte + 16 + (element_count + aux_values) * 4;
     assert(first + output_values * 4 <= attn_bin.len); // the section lies inside the file
     return attn_bin[first .. first + output_values * 4];
 }
```

## Appendix E: `tests/golden/gdn_step_test.zig` (87 lines)

Apply with `git apply`. §4.4, same shape.

```diff
diff --git a/tests/golden/gdn_step_test.zig b/tests/golden/gdn_step_test.zig
index bffd8e1..e03626b 100644
--- a/tests/golden/gdn_step_test.zig
+++ b/tests/golden/gdn_step_test.zig
@@ -70,8 +70,7 @@ const file_checksum: u64 = 1_611_768_748_236_928_866;
 
 /// One case of the file, measured from the generated bytes.
 const Case = struct {
-    first_byte: u64,
-    last_byte: u64,
+    range: compare.CaseRange,
     input_checksum: u64,
     aux_checksum: u64,
     output_checksum: u64,
@@ -80,15 +79,13 @@ const Case = struct {
 /// The two cases in file order: the zero starting state, then the drawn one.
 const cases = [_]Case{
     .{
-        .first_byte = 0,
-        .last_byte = 794_688,
+        .range = .{ .first_byte = 0, .last_byte = 794_688 },
         .input_checksum = 4_347_292_151_835_290_458,
         .aux_checksum = 17_477_501_570_045_302_309,
         .output_checksum = 17_454_572_458_904_762_286,
     },
     .{
-        .first_byte = 794_688,
-        .last_byte = 1_589_376,
+        .range = .{ .first_byte = 794_688, .last_byte = 1_589_376 },
         .input_checksum = 1_023_390_746_090_915_823,
         .aux_checksum = 15_315_034_086_238_217_227,
         .output_checksum = 17_256_858_895_895_098_954,
@@ -100,9 +97,8 @@ comptime {
     // every range and checksum below agree with the wrong bytes.
     assert(gdn_step_bin.len == 1_589_376);
     assert(cases.len == sample.op_case_count);
-    assert(cases[0].first_byte == 0);
-    assert(cases[1].first_byte == cases[0].last_byte);
-    assert(cases[1].last_byte == gdn_step_bin.len); // the two cases cover the file exactly
+    // One walk over the ranges: no empty case, no gap, no overlap, no tail, none past the end.
+    assert(compare.cover_of(&cases, gdn_step_bin.len) == .ok);
     // This is the file that sits exactly at the two count limits of the framing, which is what
     // makes a header one value wider an input the walk refuses rather than reads.
     assert(input_elements == sample.op_element_count_max);
@@ -118,7 +114,7 @@ comptime {
     assert(input_elements == state_at + state_elements);
     assert(v_elements < state_out_at + state_elements);
     assert(output_elements == state_out_at + state_elements);
-    assert(cases[0].last_byte == case_bytes);
+    assert(cases[0].range.last_byte == case_bytes);
     assert(case_bytes * cases.len == gdn_step_bin.len);
     // The two cases are not the same bytes, and neither section of one case is the other's.
     assert(cases[0].input_checksum != cases[1].input_checksum);
@@ -135,13 +131,13 @@ fn at(section: []const u8, index: u32) f32 {
 /// Test helper: the `index`th f32 of the `case_index`th case's input section.
 fn input_at(case_index: u32, index: u32) f32 {
     assert(index < input_elements); // the input section, not the aux section next to it
-    return at(gdn_step_bin[cases[case_index].first_byte + 16 ..], index);
+    return at(gdn_step_bin[cases[case_index].range.first_byte + 16 ..], index);
 }
 
 /// Test helper: the `index`th f32 of the `case_index`th case's aux section, `g` first.
 fn aux_at(case_index: u32, index: u32) f32 {
     assert(index < aux_elements); // the aux section, not the output section next to it
-    return at(gdn_step_bin[cases[case_index].first_byte + 16 + input_elements * 4 ..], index);
+    return at(gdn_step_bin[cases[case_index].range.first_byte + 16 + input_elements * 4 ..], index);
 }
 
 /// Test helper: the `index`th value of the `case_index`th case's output section.
@@ -227,7 +223,7 @@ fn key_head_recorded(head: u32) u32 {
 
 /// Test helper: the output section of the `case_index`th case, as the bytes the file holds.
 fn output_section(case_index: u32) []const u8 {
-    const first = cases[case_index].first_byte + 16 + (input_elements + aux_elements) * 4;
+    const first = cases[case_index].range.first_byte + 16 + (input_elements + aux_elements) * 4;
     assert(first + output_elements * 4 <= gdn_step_bin.len); // the section lies inside the file
     return gdn_step_bin[first .. first + output_elements * 4];
 }
@@ -246,7 +242,7 @@ test "the second framing's fourth kind walks two cases that cover the file exact
         assert(found.input.len == input_elements * 4);
         assert(found.aux.len == aux_elements * 4);
         assert(found.output.len == output_elements * 4);
-        const first = cases[index].first_byte + 16;
+        const first = cases[index].range.first_byte + 16;
         assert(first == found.input.ptr - gdn_step_bin.ptr);
         const aux_first = first + input_elements * 4;
         assert(aux_first == found.aux.ptr - gdn_step_bin.ptr);
```

## Appendix F: `tests/golden/hc_mix_test.zig` (74 lines)

Apply with `git apply`. §4.4, same shape; `assert(finite <= …)` moves to its own line (§4.4).

```diff
diff --git a/tests/golden/hc_mix_test.zig b/tests/golden/hc_mix_test.zig
index bf3641f..80874e3 100644
--- a/tests/golden/hc_mix_test.zig
+++ b/tests/golden/hc_mix_test.zig
@@ -101,8 +101,7 @@ const combine_weight_differing: u32 = 10_240;
 
 /// One case of the file, measured from the generated bytes.
 const Case = struct {
-    first_byte: u64,
-    last_byte: u64,
+    range: compare.CaseRange,
     input_elements: u32,
     output_elements: u32,
     input_checksum: u64,
@@ -113,8 +112,7 @@ const Case = struct {
 /// The two cases in file order: the attn mix with its combine, then the final mixer.
 const cases = [_]Case{
     .{
-        .first_byte = 0,
-        .last_byte = mix_case_bytes,
+        .range = .{ .first_byte = 0, .last_byte = mix_case_bytes },
         .input_elements = mix_input_elements,
         .output_elements = mix_output_elements,
         .input_checksum = 11_266_661_621_738_895_672,
@@ -122,8 +120,7 @@ const cases = [_]Case{
         .output_checksum = 14_793_593_696_044_912_927,
     },
     .{
-        .first_byte = mix_case_bytes,
-        .last_byte = file_bytes,
+        .range = .{ .first_byte = mix_case_bytes, .last_byte = file_bytes },
         .input_elements = head_input_elements,
         .output_elements = head_output_elements,
         .input_checksum = 15_005_831_111_181_495_619,
@@ -141,9 +138,8 @@ comptime {
     // every range and checksum below agree with the wrong bytes.
     assert(hc_mix_bin.len == file_bytes);
     assert(cases.len == sample.op_case_count);
-    assert(cases[0].first_byte == 0);
-    assert(cases[1].first_byte == cases[0].last_byte);
-    assert(cases[1].last_byte == hc_mix_bin.len); // the two cases cover the file exactly
+    // One walk over the ranges: no empty case, no gap, no overlap, no tail, none past the end.
+    assert(compare.cover_of(&cases, hc_mix_bin.len) == .ok);
     assert(mix_case_bytes == 268_852);
     // The four section counts as the generated headers declare them: a section moved or resized
     // in either case moves one of these four numbers.
@@ -221,7 +217,7 @@ const Section = enum { input, aux, output };
 fn section_of(case_index: u32, which: Section) []const u8 {
     assert(case_index < case_count);
     const input = cases[case_index].input_elements * 4;
-    const first = cases[case_index].first_byte + 16 + switch (which) {
+    const first = cases[case_index].range.first_byte + 16 + switch (which) {
         .input => @as(u32, 0),
         .aux => input,
         .output => input + aux_elements * 4,
@@ -360,7 +356,7 @@ test "the second framing's sixth kind walks two cases that cover the file exactl
         assert(found.input.len == expect_case.input_elements * 4);
         assert(found.aux.len == aux_elements * 4);
         assert(found.output.len == expect_case.output_elements * 4);
-        const first = expect_case.first_byte + 16;
+        const first = expect_case.range.first_byte + 16;
         assert(first == found.input.ptr - hc_mix_bin.ptr);
         const aux_first = first + found.input.len;
         assert(aux_first == found.aux.ptr - hc_mix_bin.ptr);
@@ -587,7 +583,8 @@ test "every recorded value of both cases is finite and inside the ranges the REA
                 const value = at(section, @intCast(index));
                 assert(std.math.isFinite(value)); // no NaN and no infinity anywhere in the file
                 finite += 1;
-                assert(finite <= item.last_byte - item.first_byte); // one value per four bytes
+                // one f32 value per four bytes of the case the loop is inside
+                assert(finite <= item.range.last_byte - item.range.first_byte);
             }
         }
     }
```

## Appendix G: `tests/golden/mrope_test.zig` (95 lines)

Apply with `git apply`. §4.4, same shape; the fixed-size price asserts stay.

```diff
diff --git a/tests/golden/mrope_test.zig b/tests/golden/mrope_test.zig
index 3a45fd2..b1dfdbc 100644
--- a/tests/golden/mrope_test.zig
+++ b/tests/golden/mrope_test.zig
@@ -51,8 +51,7 @@ const Case = struct {
     input_bytes: u64,
     aux_bytes: u64,
     output_bytes: u64,
-    first_byte: u64,
-    last_byte: u64,
+    range: compare.CaseRange,
     input_checksum: u64,
     aux_checksum: u64,
     output_checksum: u64,
@@ -68,8 +67,7 @@ const cases = [_]Case{
         .input_bytes = 98_304,
         .aux_bytes = 64,
         .output_bytes = 98_304,
-        .first_byte = 0,
-        .last_byte = 196_688,
+        .range = .{ .first_byte = 0, .last_byte = 196_688 },
         .input_checksum = 2_995_375_256_648_771_191,
         .aux_checksum = 18_247_613_259_166_133_391,
         .output_checksum = 15_884_707_872_895_860_203,
@@ -82,8 +80,7 @@ const cases = [_]Case{
         .input_bytes = 8_192,
         .aux_bytes = 64,
         .output_bytes = 8_192,
-        .first_byte = 196_688,
-        .last_byte = 213_152,
+        .range = .{ .first_byte = 196_688, .last_byte = 213_152 },
         .input_checksum = 927_373_564_612_484_734,
         .aux_checksum = 18_247_613_259_166_133_391,
         .output_checksum = 6_860_540_002_307_379_228,
@@ -108,10 +105,10 @@ comptime {
     assert(mrope_bin.len == 213_152);
     assert(cases.len == sample.op_case_count);
     // The two cases cost what their headers price, and the second starts where the first ends.
-    assert(cases[0].last_byte - cases[0].first_byte ==
+    assert(cases[0].range.last_byte - cases[0].range.first_byte ==
         sample.op_header_bytes + cases[0].input_bytes + cases[0].aux_bytes + cases[0].output_bytes);
-    assert(cases[1].first_byte == cases[0].last_byte);
-    assert(cases[1].last_byte == mrope_bin.len); // the two cases cover the file exactly
+    // One walk over the ranges: no empty case, no gap, no overlap, no tail, none past the end.
+    assert(compare.cover_of(&cases, mrope_bin.len) == .ok);
     // The widest of the two rope cases holds 24 576 elements and as many outputs, under both
     // limits; the file that sits exactly at the two counts is `gdn_step.bin`, pinned there by
     // `gdn_step_test.zig`, and the guards are reachable at the bound by that file's own header.
@@ -180,13 +177,13 @@ test "the two mRoPE cases are framed as their header says and sit where the byte
         try std.testing.expectEqual(@as(u64, got.aux.len), got.aux_bytes);
         try std.testing.expectEqual(@as(u64, got.output.len), got.output_bytes);
         // The case sits where the measured byte map says, and is as long as that map prices it.
-        try std.testing.expectEqual(want.first_byte, position);
+        try std.testing.expectEqual(want.range.first_byte, position);
         const consumed: u64 =
             sample.op_header_bytes + got.input_bytes + got.aux_bytes + got.output_bytes;
-        try std.testing.expectEqual(want.last_byte, position + consumed);
+        try std.testing.expectEqual(want.range.last_byte, position + consumed);
         position += consumed;
         // The three slices are the file's own bytes at that range, back to back.
-        const header_end: u64 = want.first_byte + sample.op_header_bytes;
+        const header_end: u64 = want.range.first_byte + sample.op_header_bytes;
         const input_section = mrope_bin[@intCast(header_end)..][0..got.input_bytes];
         try std.testing.expect(std.mem.eql(u8, got.input, input_section));
         const aux_start: u64 = header_end + got.input_bytes;
@@ -201,7 +198,7 @@ test "the two mRoPE cases are framed as their header says and sit where the byte
     try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the walk ends at the file's end
     // The sections are back to back: the walk ended at the second case's last byte, having landed
     // on its first.
-    assert(position == cases[1].last_byte);
+    assert(position == cases[1].range.last_byte);
 }
 
 test "the mRoPE file holds one case for the query and one for the key" {
@@ -512,7 +509,7 @@ test "a file cut inside a section is refused" {
     assert(one != null);
     const first_case_bytes: u64 = sample.op_header_bytes + one.?.input_bytes + one.?.aux_bytes +
         one.?.output_bytes;
-    try std.testing.expectEqual(@as(u64, cases[0].last_byte), first_case_bytes);
+    try std.testing.expectEqual(@as(u64, cases[0].range.last_byte), first_case_bytes);
     try std.testing.expectError(error.TruncatedOpCase, walk.next());
 }
 
@@ -532,9 +529,9 @@ test "a case after the last one is refused, not walked" {
     // A guard of `walked == op_case_count_max - 1` refuses this input on its third case, which is
     // what the two lines below say, and one of `walked == op_case_count_max + 1` walks the four
     // cases above instead.
-    var three: [mrope_bin.len + cases[0].last_byte]u8 = undefined;
+    var three: [mrope_bin.len + cases[0].range.last_byte]u8 = undefined;
     @memcpy(three[0..mrope_bin.len], mrope_bin);
-    @memcpy(three[mrope_bin.len..], mrope_bin[0..cases[0].last_byte]);
+    @memcpy(three[mrope_bin.len..], mrope_bin[0..cases[0].range.last_byte]);
     assert(three.len == 409_840); // 213 152 + 196 688: both cases of the file, then the first again
     var at_limit = try sample.OpCases.init(&three, sample.op_id_mrope);
     var handed: u32 = 0;
```

## Appendix H: `tests/golden/ops_test.zig` (37 lines)

Apply with `git apply`. Only the five `range.` field reads change.

```diff
diff --git a/tests/golden/ops_test.zig b/tests/golden/ops_test.zig
index 9cc1823..999b5e9 100644
--- a/tests/golden/ops_test.zig
+++ b/tests/golden/ops_test.zig
@@ -130,11 +130,11 @@ test "every case is framed as its op and shaped as its header says" {
                 got.output_bytes;
             // The case sits where the measured byte map says it does, and is as long as that map
             // says it is, so the output section ends where the next case begins.
-            try std.testing.expectEqual(want.first_byte, position);
-            try std.testing.expectEqual(want.last_byte, position + consumed);
+            try std.testing.expectEqual(want.range.first_byte, position);
+            try std.testing.expectEqual(want.range.last_byte, position + consumed);
             const output_start: u64 = position + sample.case_header_bytes + got.tensor_bytes +
                 got.vector_bytes;
-            assert(output_start + got.output_bytes == want.last_byte);
+            assert(output_start + got.output_bytes == want.range.last_byte);
             position += consumed;
         }
         // The walk handed out exactly the table's cases, and the file holds no case the table
@@ -183,7 +183,7 @@ test "the op files fit their budget and each holds what its name says" {
     try std.testing.expectEqual(
         sample.case_header_bytes + rms.tensor_bytes + rms.vector_elements * 4 +
             rms.output_values * 4,
-        rms.last_byte - rms.first_byte,
+        rms.range.last_byte - rms.range.first_byte,
     );
 }
 
@@ -496,7 +496,7 @@ test "the output sections of the op goldens are pinned bit for bit" {
             const want: u64 = file.cases[index].output_checksum;
             try std.testing.expectEqual(want, sample.checksum(output));
             index += 1;
-            position = file.cases[index - 1].last_byte;
+            position = file.cases[index - 1].range.last_byte;
         }
         try std.testing.expectEqual(@as(u32, @intCast(file.cases.len)), index);
     }
```

## Appendix I: `tests/golden/ops_table.zig` (13 lines)

Apply with `git apply`. Its header comment names the list that Appendix A deletes; the one sentence that names it changes, and nothing else in the file does. Measured: at the task base, `grep -rn "golden_modules" --include=*.zig --include=*.md --include=*.sh .` (excluding `factory/`) hits only `build.zig`, which Appendix A rewrites, and this line.

```diff
diff --git a/tests/golden/ops_table.zig b/tests/golden/ops_table.zig
index 90163ec..5d38b04 100644
--- a/tests/golden/ops_table.zig
+++ b/tests/golden/ops_table.zig
@@ -2,7 +2,7 @@
 //! the generated README gives that file, the case kind its cases declare (null for a file of the
 //! case framing, whose header names a tensor format instead), the file's bytes and the length they
 //! were measured at. A new golden op is a row here and a name in `tests/golden/gen/run.sh`'s
-//! `ops_gen` list -- a row in `build.zig`'s `golden_modules` once the op has a test file of its
+//! `ops_gen` list -- a row in `build.zig`'s `golden_roots` once the op has a test file of its
 //! own -- and no edit to `ops_test.zig` or `sample.zig`: that test file walks this table for the
 //! lengths, the byte budget and the README needles, and `sample.zig` reads from it every case
 //! kind a reader asks a file for. A row moves this file's own two pins, the byte total and the
```

## Appendix J: adding a golden test for a new op, and the gate probe (not applied)

Illustration and measurement, never to be applied: the two fences below are `text`, not `diff`, so the orchestrator writes nothing from them. §6 step 7 runs the probe of J.2; §2 says why the alternative list is not taken.

### J.1 The whole of a new golden test, for a hypothetical op `ple_gate`

```text
# 1. one new test file, tests/golden/ple_gate_test.zig, which imports the names it wants:
#      const ops = @import("ops");        // the product's op functions
#      const quant = @import("quant");    // the quant area's names
#      const compare = @import("compare.zig");
#      const sample = @import("sample.zig");
#      const ops_table = @import("ops_table.zig");
#    and holds its case table with `range: compare.CaseRange` fields, then
#      assert(compare.cover_of(&cases, ple_gate_bin.len) == .ok);
#    No `takes_ops` flag exists any more, and the file needs no module of its own.

# 2. build.zig, one row at the end of golden_roots (Appendix A's list):
         "tests/golden/ple_rows_test.zig",
+        "tests/golden/ple_gate_test.zig",
     };

# 3. the op's own table entry, tests/golden/ops_table.zig, one row (this row is required by the
#    existing pattern too -- it is the op, not the test module -- and it is the "one row next to
#    the op's own table entry" the task asks for):
         .{ .file = "ple_rows.bin", .op_id = 6, .file_bytes = 2_440 },
+        .{ .file = "ple_gate.bin", .op_id = 7, .file_bytes = <measured length> },

# 4. the generator's name, tests/golden/gen/run.sh:124 (again the op, not the test module):
-ops_gen=( rms_norm matvec swiglu mrope router conv1d gdn_step dense_attn hc_mix ple_rows )
+ops_gen=( rms_norm matvec swiglu mrope router conv1d gdn_step dense_attn hc_mix ple_rows ple_gate )
```

That is the whole change: one new file, one `build.zig` row, and the two rows the op already needed before this task. `build.zig` needs nothing else, because the loop hands every golden test module both names it can import.

### J.2 The probe: an unlisted test file still fails `referenced-files`

```text
# the analyzer exactly as fitness/run.sh calls it, on the tree of Appendices A-I plus a new file
# tests/golden/newop_test.zig that golden_roots does not list (measured in this session):
analyzer --build build.zig $(find src tests -name '*.zig' -type f | sort)
  summary.unreferenced_files -> 1
  reach -> {"unreferenced":["tests/golden/newop_test.zig"],"unregistered":[]}
# and with the one row added to golden_roots:
  summary.unreferenced_files -> 0
  reach -> {"unreferenced":[],"unregistered":[]}
# measured on the base of this plan, where all thirteen roots are listed: unreferenced 0,
# unregistered 0. The gate is unchanged in kind: it counts test files no listed root reaches.
```
