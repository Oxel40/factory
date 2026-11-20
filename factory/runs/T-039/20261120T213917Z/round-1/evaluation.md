# Evaluation: T-039, round 1

VERDICT: APPROVE

Base `ae0d423f589c5d76e81436f049d5dba95db60c0e`. Diff under review: `src/gguf/model_files.zig`
+233/-0 (appended at line 871; file now 1103 lines) and `tests/equivalent_mutants.jsonl` +4.
All measurements below ran in this session, in a writable copy at `$TMPDIR/evalscratch` (the
worktree is read-only: there the four new tests crash — see Notes).

## 1. Plan conformance

- §10 is applied **byte-identically**: concatenating the four ```zig fences of §10.1–§10.4 and
  comparing against `src/gguf/model_files.zig` lines 871–1103 gives `identical: True` (233 fence
  lines = 233 insertions, 0 deletions). §10's line ranges check out: 81 + 66 + 39 + 47 = 233.
- §11's four claims are present; exactly one field differs from the plan, and the deviation is
  the correct one (Deviation 1). Plan §11 claim 3 ends "The pair is only reachable together at
  `count == 0, index == 0`, which answers `InvalidShardIndex` both ways" — false: at `index == 0`
  the sibling guard is `0 > count`, never true of a `u16`. The file's replacement says that. The
  `file`/`operator`/`original`/`mutated` fields are unchanged and match what the tool prints.
- Nothing was added beyond the plan: `git diff --stat` touches only those two paths; no product
  line moved (§9 "No product change at all" holds — the appended region is all below the code);
  `grep -nE 'T-[0-9]{3}|TODO|FIXME'` over the two files prints nothing; no new file besides the
  claims file.
- Metrics match §12's predictions exactly: `tests 215` (was 211), `loc 11466`, `files 25`,
  `functions 144`, `assert_density 2.1707`, `vacuous_asserts 0`, `fn_lines_max 48`,
  `usize_count 0`, `history_refs 0`, `todo_count 0`. `model_files.zig` itself: 1104 analyzer
  lines, `line_length_max 98`, 17 `test` declarations.
- Task bullets: two-shard model built with the §5 builder and `split.count = 2` (904, 917); both
  shards written into `std.testing.tmpDir`'s directory and opened by path (958–980); a tensor
  from **each** shard with its exact bytes (1002–1014, all 288 and all 72 bytes plus pointer
  arithmetic); `close` twice safe (1045–1053, plus the deferred third); over-long path refused
  before any file is touched — the pre-existing test at 629, which §9 keeps and which dies under
  a guard mutant at 277; missing sibling → `error.FileNotFound`, then `TensorOutOfBounds` from
  the truncated sibling, with `std.testing.allocator` failing on a leak (1071–1086).

## 2. Correctness

- The fixture arithmetic is right and is pinned twice over: `split_first_infos_bytes = 147`,
  `split_second_infos_bytes = 139`, both under `split_data_start_bytes = 160`, so the padding is
  13 and 21 (the `comptime` block asserts the residues 19 and 11, the 32-divisibility, and that
  each residue needs less than one pad — all true). The test then pins the *writer's* output on
  bytes: `first_bytes.len == 448` (160 + 288) and `second_bytes.len == 232` (160 + 72), as
  literals, not derived from the constants.
- The truncated-sibling case does fail where the comment says it does: 200 bytes with
  `data_start == 160` leaves 40 bytes of capacity against `embd_bytes == 72`, and the first shard
  is complete (448 = 160 + 288), so `TensorOutOfBounds` can only come from the sibling.
- `tmp_path`'s bounds are safe: `buffer.len >= path_bytes_max` (4096) is asserted and the joined
  path is 14 + 16 + 25 + 2 = 57 bytes; `written` is `u64`, not `usize`.
- `tmp_subdirectory = ".zig-cache/tmp"` is not a guess about std's layout: `std.testing.tmpDir`
  creates its random sub-directory under `<cwd>/.zig-cache` and `open` resolves a relative path
  against `std.Io.Dir.cwd()`, so the join names the written file whatever the working directory
  is. `tmp.cleanup()` deletes only its own sub-directory, so the four tests cannot collide under
  Zig's parallel test runner.
- Defer order in the success test is right: `close` runs first, then `tmp.cleanup()`, then
  `threaded.deinit()` — the unmap happens before the allocator is torn down.
- `second_bytes[0 .. second_bytes.len - 32]` cannot underflow because the same test asserts
  `second_bytes.len == 232` two statements earlier.

## 3. TigerStyle

Helpers carry `/// Test helper:` (which is also what keeps them out of the mutation set,
`fitness/analyzer/src/mutants.zig:383-390`); names are `snake_case` with `_bytes` last; the added
comments say why and describe the code as it is (no history, no mutants, no task ids); loops are
bounded by literals or by `shard_count_max`; assertions are pairs (fixture size before, writer's
output after) rather than restatements — the `expectEqual(split_data_start_bytes, …)` at 1001 is
not a guard restatement, and moving its expected value by 32 makes the test fail (hand plant N,
"expected 192, found 160"). The two-shard test's provenance assertions are pointers, not just
bytes, so they survive identical payloads (hand plant K survived and that is expected: the
comment at 965 claims the pointer assertions do that work, and they do).

## 4. Mutants (this session only)

**The tool, as the acceptance names it.** `bash fitness/mutate.sh $TMPDIR/evalscratch
$TMPDIR/mutout HEAD` with `src/`, `build.zig`, `build.zig.zon` copied and `model_files.zig` the
only file that counts as changed: **58 generated, 49 planted, 9 did not compile, 45 killed, 0
survived, 4 claimed equivalent, `mutation_score 1`** — identical to the implementer's numbers.
No survivor in `open`, `open_shard` or `close`.

**The four claims, judged one by one — all four accepted.**
- `235` `allow_directory = false → true`: accepted. The suite's own directory test (1097) still
  gets `error.IsDir` with the option flipped — that is exactly why the mutant survived 215 tests.
  std refuses the map of a directory too, and `IsDir` is in both error sets, so the option only
  picks which call refuses.
- `244` `.populate = false → true`: accepted. `MAP_POPULATE` chooses when pages fault in; bytes,
  parse results and error codes are identical. The claim's side fact checks out:
  `/usr/lib/zig/std/Io/File/MemoryMap.zig:58` is `populate: bool = true,`.
- `135` guard-swap in `shard_path`: accepted (with the implementer's corrected reason): the two
  guards return the same error with nothing between them, and no index trips both.
- `263` guard-swap in `split_count`: accepted — `count < 1` and `count > shard_count_max` (8) are
  disjoint for a `u16`, and the errors differ only for inputs that reach one of them.

**Hand plants the operators cannot reach.** 15 mutants applied one at a time to the tree; 1 did
not compile (`map_slot.* = mapped;` deleted → "unused function parameter") and counts for
nothing; **9 killed, 5 survived.** Killed: `split_count(&files.files[1])` ("expected 2, found
1"); `files.shard_count = slot` (panic in `open`'s own assert); `slot.* = null` deleted in
`close`; `files.shard_count = 0` deleted ("expected 0, found 2"); `close`'s deinit loop bound
`files.shard_count → 1` ("leaked 2 allocations" in two tests); `open`'s
`errdefer close(&files, io)` deleted ("leaked 4 allocations"); the fixture's `u16` tag → `u32`
(3 tests); the fixture's literal key `"split.count"` → `"split.counX"` (2 tests); and the test
assertion at 1001 moved by +32. That last group is the evidence the new tests assert something:
every one of the four fails under at least one plant.

Deviation 4 is right and I confirmed it by reading the operator set (`mutants.zig:11-21`:
boundary, negate, logic, boolean, guard-swap, limit on `const name = N`, shift, mask,
endianness): `close` (313–329) contains no comparison outside asserts, no boolean literal and no
numeric constant, so the tool plants nothing there — "no survivor in `close`" is vacuous for the
tool, and the four hand plants inside `close` are the non-vacuous check.

The 5 survivors: the 4 product/fixture ones are item 1 below and Notes 2–3.

## Nits (non-blocking)

- `src/gguf/model_files.zig:294` — the sibling loop's `shard_path(&buffer, path, number, count)`
  survives swapping its two `u16` arguments (hand plant: 215/215 tests pass), because every
  fixture in this file declares two shards, where `number == count == 2` for the only iteration.
  It is **not** an equivalent mutant: with a three-shard model the swapped call asks for index 3
  of count 2 and `shard_path` answers `error.InvalidShardIndex` (line 136), so `open` fails
  instead of mapping three shards. Do: add a third shard file to the two-shard fixture (the
  helper already takes `shards: u16` at line 904; give shard 3 a tensor no other shard holds),
  declare 3, and assert `model.shard_count == 3`, the third map's `memory.len`, and that tensor's
  bytes. That also runs the loop's second iteration — the one the comment at 291–292
  ("before the next iteration overwrites them") describes but no test exercises.

## Notes (observations, not backlog)

- For a test-only diff the round's own gated pass plants nothing — `fitness.md` reads
  "### Mutation: 0 of 0 mutants killed" with "1 did not compile and count for nothing", so
  `no-surviving-mutants` is green without measuring anything. The acceptance's *per-file* pass
  (Deviation 2's setup) is the only real signal, and it is what I reproduced. If the gate is
  meant to bite on test-only tasks, it needs a whole-file fallback when the diff adds no product
  lines.
- Three release-path hand plants survive and nothing in this suite *can* see them, because
  `std.testing.allocator` reports GPA allocations only: `open_shard:237`
  `errdefer handle.close(io)` deleted (an fd leak), `open_shard:246` `errdefer mapped.destroy(io)`
  neutered (an mmap leak on the parse-error path — the path the task's fourth bullet names), and
  `close:320-321` with `destroy`/`close` swapped (POSIX keeps a mapping alive after the fd
  closes, so that order is not observable). Pinning any of them needs an OS-level observation
  (`/proc/self/fd`, `/proc/self/maps`) and is a scope decision for the humans, not a gap the
  implementer left quietly — all three are in its Concerns.
- Pre-existing wording, untouched by this diff: `close`'s doc comment at 306 says "`destroy`
  comes before `close` because the mapping is what holds the file's pages". On Linux that order
  is not needed for correctness (the swap mutant changes nothing observable), so the "because" is
  stronger than the mechanism.
- Evaluator-environment fact for the next round: these four tests are the first in the tree to
  touch the filesystem, so `zig build test` in the read-only worktree ends with
  "211/215 tests passed (4 crashed)" and the crash text
  `could not open file '.zig-cache/tmp/<random>': AccessDenied`. Run it in a writable copy
  (mine: `$TMPDIR/evalscratch`, 215/215, 198 + 9 + 8). The exit code alone is not reliable here —
  a first run in the worktree exited 0 with the same crashes, and only `--summary all` and the
  crash lines showed them.
