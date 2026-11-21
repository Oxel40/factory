# T-054 round 2 — implementer

## Summary

Round 1's fuzz harness was structurally right but asserted nothing that mattered: `std.testing.Smith`
replays a corpus entry as *its own encoding* (a little-endian `u32` length, then that many payload
bytes), so the raw seed entry handed every parser `seed.bytes[4..644]` — a GGUF file without its
magic — and no input ever reached a parser's success path. All five feedback items are fixed in one
file, `src/gguf/fuzz.zig` (+117 / −17; `build.zig` and `src/gguf.zig` are untouched, round 1's
`fuzz` step and reference block stand).

- The seed is now encoded into three corpus entries behind Smith's 4-byte length prefix
  (`SmithEntry`, `write_smith_entry`), sliced three ways from the one builder-written file: the
  whole file (`header.parse`, `gguf_file.parse`), the file from `gguf_header.header_size_bytes` on
  (a metadata-entry stream for `metadata.parse_entry` and for the cursor's `read_string`), and the
  file from `seed.infos_start` on (a tensor-info stream for `tensor_info.parse`). `Seed` gained
  `infos_start`, recorded from `builder.position` before the first `add_tensor` — the writer's own
  offset, never a number counted by hand.
- Measured entry lengths (compiler-printed, scratch copy: `@compileError("lengths " ++
  std.fmt.comptimePrint(...))`): `lengths 648 624 465 644 183 24` — file 648, metadata 624,
  tensor-info 465 bytes; seed 644, `infos_start` 183, `header_size_bytes` 24. No probe remains in
  the tree (`grep -n "lengths" src/gguf/fuzz.zig` prints nothing).
- Five container-scope counters (`cursor_string_hits`, `header_parse_hits`, `metadata_entry_hits`,
  `tensor_info_parse_hits`, `file_parse_hits`), one bumped on each helper's value path, and each
  fuzz test ends with `try std.testing.expect(<its counter> > 0)` right after its `fuzz` call.
- `fuzz_cursor` now starts every input with one read of each `Operation` at offset 0
  (`for (std.enums.values(Operation))`, `std.enums.values` — `std.meta.values` does not exist in
  Zig 0.17), because a corpus replay's drawn operations come out of the entry's bytes and cover
  nothing by construction.
- Comptime anchors on the corpus itself: the file entry's payload starts with `"GGUF"`, the
  metadata entry's with a key length of 20, the tensor-info entry's with a name length of 10.
- Doc comments rewritten (module header, `fuzz_file`) and the 13-byte comment fixed.

## Files changed

- `src/gguf/fuzz.zig` — the only file changed (`git diff --numstat`: `117 17 src/gguf/fuzz.zig`).

## Deviations from the plan

1. The plan's corpus is the raw seed file passed straight to `.corpus`, and it says that file is
   "the corpus of **all five** tests" (`plan.md:21-23`, §4.6 line 179:
   `try std.testing.fuzz({}, fuzz_cursor, .{ .corpus = &.{seed.bytes[0..seed.len]} });`). That is
   round 1's defect (feedback item 1): Smith does not replay an entry verbatim. I kept the plan's
   *one* builder-written seed and its compile-time `write_seed`, and changed only what is handed to
   `fuzz`: each entry carries Smith's 4-byte length prefix and the three parser tests get their own
   slice of the same file. This is feedback item 1's and item 2's stated remedy ("each entry needs
   the same 4-byte length prefix"; "a payload of 616 bytes sliced out of the same seed file" — the
   feedback's payload numbers are the payload only: 620 and 461 here, 624 and 465 with the prefix).
2. The plan's §5 cursor driver drew every read from the input only. I added the deterministic
   13-operation sweep at offset 0 before the fuzzer's sequence, per feedback item 2's requirement
   that the cursor's `.string` arm be reachable — under corpus replay alone a drawn `.string` needs
   the entry's bytes to encode that operation.
3. `plan.md` cites "Appendix A"/"Appendix B" eight times and the file has no appendices, so §6
   steps 1 and 3 and the 265-line/22-assert counts are unexecutable as written (the feedback's
   Notes flag the same). Nothing new this round; the file was written from §4's signatures.

## Feedback addressed

1. *Corpus unusable (Smith's encoding).* `SmithEntry` + `write_smith_entry` + `corpus_file` /
   `corpus_metadata` / `corpus_tensor_info` + `file_input` / `metadata_input` / `tensor_info_input`
   build each entry at compile time behind the length prefix. Teeth, run in a scratch copy of the
   final file: replacing the three views with round 1's raw slices
   (`seed.bytes[0..seed.len]` etc.) makes `zig build test` exit 1 —
   `error: 'gguf.fuzz.test.fuzz the cursor's reads on arbitrary bytes' failed:`, and the same for
   the `header.parse`, `metadata.parse_entry` and `tensor_info.parse` tests (`error.TestUnexpectedResult`).
2. *Pin that the corpus reaches the code.* One counter per helper, bumped in its value branch, each
   asserted by its own test with `try std.testing.expect(hits_x > 0)` immediately after the
   `fuzz` call. With the fix all five pass under `zig build test` (corpus replay only, no `--fuzz`).
   Two more plants in the scratch copy: deleting the cursor's operation sweep →
   `error: 'gguf.fuzz.test.fuzz the cursor's reads on arbitrary bytes' failed:`; slicing the
   tensor-info entry from `header_size_bytes` instead of `seed.infos_start` →
   `assert(info_name_len == 10); // the first tensor info's name, "blk.weight"` fails at compile
   time (`error: reached unreachable code`, `1 compilation errors`).
3. *False doc comment about the replay.* The module doc comment now states what the corpus is, that
   it is sliced three ways, which unit each entry is shaped for, and that Smith takes a 4-byte
   length from the entry's front. It also states why the counters exist.
4. *False leak-guard comment.* The `defer gguf_file.deinit(&file, std.testing.allocator);` stays and
   the comment now reads "the corpus file parses, so it pays for them". Plant: delete the `defer` →
   `zig build test` exits 1 with
   `error: 'gguf.fuzz.test.fuzz gguf file.parse on arbitrary bytes' leaked 2 allocations:`
   (`[SafeAllocator] (err): leaked … len: 128` and `len: 168`).
5. *13-byte example wrong.* The comment now says: "A key prefix, a key, a type id and a value: 13
   bytes is the shortest entry that can parse at all, an empty key holding a one-byte value
   (`uint8`, `int8` or `bool`)." Cross-checked against `src/gguf/metadata.zig:63`
   (`const entry_size_min_bytes: u64 = 8 + 4 + 1;`).

## Fitness

`zig fmt --check src build.zig` → clean; `awk 'length > 98'` on `src/gguf/fuzz.zig` → no lines
(the `line_length_max 100` in the table comes from pre-existing lines in `src/cli/*`).

```
zig build                                   # ok
zig build test        → TEST_EXIT=0  panics=0
zig build fuzz --fuzz=50K → FUZZ_EXIT=0
    Runs: 1751730 -> 2001886
    Coverage: 695/13929 -> 695/13929 (4.99%)
```

(The `Runs:` figure is cumulative: this tree's fuzz corpus is cached under
`.../zig/local-T-054/f/`, so the totals carry across runs; today's cold run was
`Runs: 0 -> 250581`. Round 1's baseline was `Runs: 251223`, `Coverage: 162/13922 (1.16%)`, so
edge coverage is 162 → 695.)

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fin"` → `### Fitness: all gates pass`, exit 0. Rows:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.1285714285714286 | >= 2 | 2.0930232558139537 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 237 | no_decrease - | 231 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 5 | no_decrease - | 0 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | - | yes | pass |
| size | loc | 12472 | track - | 12056 | no | pass |
```

Mutation pass, `FITNESS_MUTATION_BASE=d6da07c3de02a1c3a173605ce9ee7103eec36f2c
/home/erik/factory/fitness/run.sh . "$TMPDIR/finmut"` → exit 0, `### Fitness: all gates pass`
(every gate above plus `mutation_ok 1`, `mutants_survived 0`), and its Mutation section:

```
### Mutation: not applicable (no mutable src/ line changed since `d6da07c3de02`)
```

with `summary.json`'s mutation object `"mutants_generated": 0, "mutants_truncated": false,
"mutants_planted": 0, "mutants_killed": 0, "mutants_survived": 0, "mutants_equivalent": 0,
"mutants_invalid": 0`. Nothing is claimed in `tests/equivalent_mutants.jsonl` (no such file, and no
mutant to claim). The tool plants no mutants here because every changed `src/` line falls in a
`/// Test helper` function, a test block or a `comptime` block, which its policy excludes; so
`no-surviving-mutants` is vacuous for this diff and the real evidence of teeth is the plants below.

Plants run this round (one bash call each, in a scratch copy of `src tests build.zig build.zig.zon`
with a fresh `ZIG_LOCAL_CACHE_DIR`, never in the worktree):

| plant | result |
|---|---|
| corpus views = raw seed slices (round 1's bug) | killed: 4 fuzz tests `failed: error.TestUnexpectedResult`, exit 1 |
| `defer gguf_file.deinit` in `fuzz_file` deleted | killed: `leaked 2 allocations`, exit 1 |
| cursor's 13-operation sweep deleted | killed: cursor fuzz test `failed`, exit 1 |
| tensor-info entry sliced from `header_size_bytes` | killed at compile time: `assert(info_name_len == 10)` unreachable |
| `errdefer { … cursor.position = before; }` in `header.parse` deleted | killed: `error: 'gguf.fuzz.test.fuzz header.parse on arbitrary bytes' terminated with signal ABRT` at `fuzz.zig:306` → `check_refused` (`fuzz.zig:223`), plus 6 header unit tests |
| `if (count > self.available()) return error.Truncated;` in `Cursor.view` deleted | acceptance item 2: `zig build fuzz --fuzz=50K` exits 1 and **all five** fuzz tests `terminated with signal ABRT` (`panic: index out of bounds: index 8, len 0`) |

## Concerns

- The `no-surviving-mutants` gate cannot see this diff (0 planted, see above). If the retro wants a
  mechanical signal for "the corpus reaches the parser", the feedback's note is right that
  `Coverage: …` in the `zig build fuzz` log is the number; this round's in-test counters are the
  per-unit anchor.
- `fuzz_cursor` writes `cursor.position = 0` between sweep arms. The test owns that cursor, and
  offset 0 is the one offset every corpus entry has known content; a purist reading is that a fuzz
  driver should not write `position` at all.
- `fuzz_file`'s `gguf_file.tensor_data(&file, &info) catch unreachable` is deliberate: the parse ran
  `check_data` over those same infos, so an error there means the check and the reader disagree, and
  aborting is the finding. It is reachable now that the corpus parses.
- The fuzz corpus cache is shared per test-hash under the build cache, so `Runs:` in a log is not a
  per-run count; compare `Coverage:` instead.
</content>
