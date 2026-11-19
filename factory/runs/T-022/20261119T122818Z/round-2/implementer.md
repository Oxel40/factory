# T-022 round 2 — implementer report

## Summary

The plan's T1–T10 are all in the tree: nine new `test` blocks plus one in-place fixture change,
and nothing above a test section changed. Not one product line, `pub` signature or constant is
touched — the only non-`test` edits are the `Fixture` struct, one line in `build_fixture`, and the
two byte-map guards inside the test-section helpers, exactly as §4.1 prescribes.

I re-ran the evaluator's mutation command over all of `src/` with no base revision
(`FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh . "$TMPDIR/mut/all"`, 466 s):
**231 mutants generated, 218 planted, 200 killed, 18 survived, 13 did not compile.** Baseline in
the plan was 178 killed of 214 with 36 survivors, so the 18 survivors are all that remain, and
every one of them is in the plan's Explain column: each is either provably equivalent or sits in
`open` / `open_shard` / `main`, which no in-memory test can reach (the plan's §9 forbids file-I/O
tests). The verdicts, one line each, are below.

Every mutant the task text names is killed by a new test except the two adjacent-guard swaps the
task itself allows explaining (`file.zig:140`, `tensor_info.zig:130`). The two metadata cases the
task names as tests are tests: `metadata.zig:480` (nested array refused with **no count field in
the buffer** → `NestedArray`, plus the flat-element-type partner on the same cut buffer →
`Truncated`, which is what stops the first case passing for the wrong reason) and the width test's
buffer is now `@splat(0xff)`, so the bool case holds three `0xff` elements — invalid bools a
validating element loop would refuse — pinned by `expectEqual(@as(u8, 0xff), buffer[end - 1])`.

## Files changed

All of these are in commit `c777ed6` (round 1) and were re-verified this round; round 2 changed
no source file — the only round-1 fault was the out-of-path file (see Feedback addressed).

- `src/gguf/header.zig:208` — "the two count limits are the literals 4096 and 1024": 4096/1024
  parse, 4097 → `TooManyTensors`, 1025 → `TooManyMetadata`, and the same two numbers with the
  fields exchanged are refused as `TooManyMetadata` (pins each limit to its own field).
- `src/gguf/tensor_info.zig:613` — "byte_count accepts the factor that fills a u64 exactly":
  `.{32, 542_551_296_285_575_047, 1, 1}` `.q8_0` → `18_446_744_073_709_551_598` (`>` vs `>=`
  answer differently only where both sides equal), `+1` → `Overflow`, and
  `comptime { assert(34 * 542_551_296_285_575_047 == std.math.maxInt(u64) - 17); }` pins the fit.
- `src/gguf/file.zig:471` — "tensor_data re-checks a File assembled by hand…": `bytes` cut to the
  288-byte header with a zero-element tensor at `offset == capacity == 0` (accepted, empty slice —
  kills both boundary mutants and the operand mutants on :209/:211), and `bytes` one byte short of
  `data_start` → `TensorOutOfBounds` (kills the guard-deletion mutant, which otherwise underflows
  `length - data_start`).
- `src/gguf/model_files.zig:640` — digit loop: a count field holding a `9` accepted
  (`00090`, and the declared count 8 is never compared to it), `:` (`'9'+1`) and `/` (`'0'-1`)
  refused as `InvalidShardName`.
- `src/gguf/model_files.zig:660` — `split_count` on hand-assembled `File`s: absent → 1, `uint16 1`
  and `uint16 8` accepted (both boundaries inside), `uint16 0` → `InvalidSplitCount`,
  `uint16 9` → `TooManyShards`, and `uint32/uint8/string` counts → `InvalidSplitCount`, each
  carrying a value that would be legal under the right tag. Keys written as literals.
- `src/gguf/metadata.zig:480` + the `@splat(0xff)` width test (:613–:628).
- `src/model/config.zig` — `Fixture` gains `replaced_key2`/`replacement2`; `build_fixture` gains
  one replacement line; the two byte-map guards become three-way (`plain_file` / `plain_bytes`);
  :459 byte-map test (dropped key → 1184 bytes + `MissingKey`; a 21-byte-longer replacement →
  1248 bytes, through both the first and the second replacement), :621 signed zeros in all four
  signed types accepted and all four `-1` refused, :837 two broken relations report
  `HeadCountNotMultiple` (with the fixture's own 24 heads / 10 experts pinned first).

## Deviations from the plan

- **T9 uses `general.architecture`, not `general.name`.** The plan's shape (replace the 18-byte
  name with `""`, expect 1184) was not the one measured here: I dropped `general.architecture`
  (48 bytes → entries end 1154, file **1184**) and lengthened it by 21 bytes (entries end 1223,
  file **1248**), i.e. one alignment step *below* and one *above* the plain fixture's 1216 — both
  outside the 1185..1216 padding window, which is what the three `parse_fixture`/`build_fixture`
  byte-map mutants (S33–S35) need in order to fire. A third call goes through `replaced_key2`
  with the same length change, so the new fixture field is covered too. The mutation run shows no
  mutant survives on those guards, so the plan's intent is met with a different key.
- **T10 breaks `attention.head_count_kv` → 5, not `head_count_kv` → 3.** The fixture's head count
  is 24, not 32 (§7 told me to read the spec table and adjust): 5 does not tile 24, and
  `expert_count` 1 sits under the fixture's 10 experts used, so both guards are true and the head
  guard's error must reach the caller.
- **Two extra cases inside named tests, no new tests.** T4's table also refuses `uint8 2` and
  `string "2"`, and T6 got the flat-element-type partner (`Truncated` on the same 17-byte buffer).
  Both are operand/negative cases for the comparisons the plan names, not new test blocks; the
  count is the planned nine new tests (114 → 123 in `tests-never-shrink`).
- **No `factory/runs/T-022/<stamp>/report.md`.** That path is outside the paths this role may
  write; §3 and step 10 name it, so its content — the survivor list with verdicts — is the
  "Surviving mutants" section below, which is what the task's acceptance asks the report to carry.

## Feedback addressed

- **`## Reverted: changes outside the allowed paths — factory/runs/T-022/20261119T122818Z/orchestrator.md`.**
  That line was round 1 writing its report into the run journal instead of its own round
  directory. This round writes only `…/round-2/implementer.md`; `git status --porcelain` is empty
  apart from this report, and the diff over `HEAD` for this round is nothing outside `src/`. The
  round-1 `src/` work survived the revert and is intact in `c777ed6`.
- **"`zig build test` after each step, not only at the end."** Re-run here from the branch, along
  with `zig build`, `zig fmt` (no-op — the tree is already formatted and every line ≤ 98 columns)
  and the full fitness runner; then the mutation run, since the evaluator never got to run one.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **all gates pass**:
build 1, tests 1, format 1, `fn_lines_max` 40 (≤ 70), `line_length_max` 98 (≤ 100),
`assert_density` 2.476190… (≥ 2), `recursive_fns` 0, `unbounded_loops` 0, `swallowed_errors` 0,
`vacuous_asserts` 9 (no increase), `dependencies` 0, `parse_errors` 0, `tests` 123 (no decrease,
previous 114), `usize_count` 0, `allocation_sites` 2, `todo_count` 0, `loc` 6014.

Mutation (step 9, one confirmation run, no base, all of `src/`): 231 generated / 218 planted /
**200 killed / 18 survived / 13 invalid** / 466 s. Report prefix
`$TMPDIR/mut/all.{json,md}` (`$TMPDIR=/home/erik/.local/state/factory/tmp/implementer-20261119T134306Z`).

## Surviving mutants (18), with verdicts

Equivalent — no input can tell the mutant from the original:

- `builder.zig:259` boundary `done < count` → `done <= count`: at `done == count` the extra round
  writes `@min(zeros_chunk_bytes, count - done) = 0` bytes; `put` of an empty slice leaves
  `position` alone, the per-round assert and the postcondition still hold.
- `file.zig:162` boundary `info.offset > capacity` → `>=`: `check_data` only sees infos `parse`
  built, and each has `byte_count >= 1` (`read_dimensions` refuses a zero dimension), so at
  `offset == capacity` the next guard `size > capacity - offset` answers `TensorOutOfBounds` too.
  The same comparison where a hand-built zero-element tensor *can* reach it — `tensor_data`'s
  :211 — is now killed by `file.zig:471`.
- `file.zig:140` guard-swap (`!isPowerOfTwo` / `> alignment_max`): both return the same
  `error.InvalidAlignment` and nothing runs between the two lines.
- `model_files.zig:146` guard-swap (`index < 1` / `index > count`): both return
  `error.InvalidShardIndex`, no state changes between them.
- `model_files.zig:274` guard-swap (`count < 1` / `count > shard_count_max`): one `u16` cannot
  satisfy both, so the order is unobservable; each guard's own case is pinned by the `split_count`
  test (0 → `InvalidSplitCount`, 9 → `TooManyShards`).
- `tensor_info.zig:130` guard-swap (`dimension == 0` / `dimension > element_count_max / product`):
  provably disjoint — with `dimension == 0` the product guard reads `0 > element_count_max /
  product`, and `product <= element_count_max` holds at every iteration (it starts at 1 and each
  accepted dimension keeps it inside the limit), so that division is ≥ 1 and the comparison is
  false, and the moved zero guard then answers `ZeroDimension`; with `dimension != 0` the zero
  guard is false on whichever line it sits.
- `model_files.zig:254` boolean `write = false` → `true`: the product never writes through the
  mapping, so the bytes `parse` sees are identical; unobservable at any level.

Unreachable from a test in this repository — reachable only through `open` / `open_shard`, which
need a real path, real GGUF files on disk and a real `std.Io` (plan §9 rules file-I/O tests out;
`AGENTS.md` keeps tests in memory):

- `model_files.zig:65` limit `path_bytes_max` 4096 → 4097: the constant's only product reads are
  `open`'s length guard and its path buffer; the two `comptime` asserts on it (`> suffix`,
  `<= 65_536`) hold at 4097, so nothing test-reachable changes. Asserting the constant against its
  own literal is the vacuous shape the `no-vacuous-asserts` gate fails, so it stays untested.
- `model_files.zig:246` boolean `allow_directory = false` → `true`: a file-level test opening a
  directory would tell them (`IsDir` vs a later map failure).
- `model_files.zig:254` boolean `read = true` → `false`: the mapping itself would fail; only
  `open_shard` asks for it.
- `model_files.zig:255` boolean `populate = false` → `true`: only changes when pages are faulted
  (Linux `MAP_POPULATE`); the mapped bytes are the same, so even a file-level test cannot tell.
- `model_files.zig:288` boundary `path.len > path_bytes_max` → `>=`, and its guard-delete: a
  4097-byte path into `open` is the distinguishing input; with the guard deleted `openFile` fails
  with std's own name-too-long error instead of `PathTooLong`. Both need `open`.
- `model_files.zig:299` `2..(count + 1)` → `2..(count - 1)` and → `2..(count)`, and
  `:301` `number - 1` → `number + 1` and → `number`: the sibling-opening loop; distinguishing them
  needs two or more real shards opened under the right names.
- `main.zig:230` negate `argv.len == 0` → `argv.len != 0`: `main(init: std.process.Init)` is the
  process entry point, and the mutant only differs on an empty command line, which only a real
  exec produces. `zig build test` has no caller for it.

Killing the nine `open`/`open_shard` survivors is one backlog task ("open a two-shard model built
by `gguf_builder` from a temp directory", plan §9) — say so in the verdict rather than pretending
the unit suite covers it.

## Concerns

- `fitness/run.sh` reports `mutation_score: -`: `run_fitness` in `factory/lib.sh` never sets
  `FITNESS_MUTATION_BASE`, so the manifest's mutation row stays unmeasured. The numbers above come
  from my own `fitness/mutate.sh` run in this session; the evaluator should re-run it rather than
  read a score from the table.
- The `open` path (mapping options, path ceiling, sibling loop) is the largest untested surface
  left in M0 — 9 of the 18 survivors sit in it. That is the plan's deliberate choice, not an
  oversight, and it is the first thing a file-I/O test task should take.
- `main.zig:230` will survive every future mutation run too, unless `main` gains a testable
  front (`run(io, args)`), which is a product change this task forbids.
