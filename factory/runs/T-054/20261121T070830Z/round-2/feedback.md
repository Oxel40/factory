VERDICT: APPROVE

All measurements ran in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR/ev` with
`ZIG_LOCAL_CACHE_DIR=$TMPDIR/ev/lc` (never in the read-only worktree). Baseline in that copy:
`zig build test` exit 0, no `panic:`; `zig build fuzz --fuzz=50K` exit 0, `Runs: 0 -> 251508`,
`Coverage: 0/13929 -> 637/13929 (4.57%)` from a cold corpus cache — round 1's cold run was
162/13922 (1.16%), so the corpus fix roughly quadruples the edges the fuzz tests reach.

## 1. Plan conformance

`git diff --stat d6da07c -- src tests bench build.zig build.zig.zon` → `build.zig +15`,
`src/gguf.zig +4`, `src/gguf/fuzz.zig +411`: exactly the three files §3 names, no product line of
`src/gguf/*.zig` touched, no `tests/`, `bench/`, `fitness/` or `docs/` change, no extra build
steps, `.use_llvm = true` and root `src/gguf.zig` as §2/§3 require, and the reference block sits in
`src/gguf.zig`'s alphabetical position. Five `std.testing.fuzz(` calls (§4.6's five names),
`input_bytes_max = 4 * seed.len` (§4.2), the four parser assert sets of §4.5 and the cursor
invariant of §4.3/§4.4 are all present.

Deviations are the four the implementer lists, and every one is a round-1 REVISE remedy, not scope
creep: the `SmithEntry` length prefix (item 1), three corpus slices instead of one raw seed
(item 2), the five reach counters (item 2), the cursor's operation sweep (item 2's "the cursor's
`.string` arm" requirement). The comptime corpus anchors (`fuzz.zig:162-166`) are new beyond the
plan's comptime list, and they earn their place — they are what turned a mis-sliced corpus into a
compile error. Nothing was added beyond that.

## 2. Round-1 feedback

1. **Corpus unusable — fixed.** Entries carry Smith's little-endian `u32` length
   (`write_smith_entry`, `fuzz.zig:104-109`), matching `/usr/lib/zig/std/testing/Smith.zig:637-661`
   (`readInt(u32, in[0..4], .little)`, then `in.* = in.*[in_len..]`).
2. **Pin that the corpus reaches the code — fixed, with teeth.** Measured: replacing the three
   entry views with round 1's raw slices makes `zig build fuzz` (corpus replay) fail **all five**
   tests at their `expect(hits_x > 0)` lines, and replacing only `file_input` makes
   `zig build test` fail two of them (`fuzz.zig:395`, `fuzz.zig:410`, `226/228 tests passed`). So
   the corpus really is replayed inside `zig build test`, and each unit's anchor is per-test.
3. **Doc comment — rewritten and true.** The module header states the three slices, which unit each
   is shaped for, and Smith's encoding; the key-length-20 and name-length-10 claims are pinned at
   compile time (`fuzz.zig:165-166`), and the Smith claims match the std source I read.
4. **Leak-guard comment — now true.** Deleting `defer gguf_file.deinit(...)` (`fuzz.zig:368`)
   fails with `leaked 2 allocations` (len 128, len 168). It survived green in round 1.
5. **13-byte example — fixed.** The comment now says "an empty key holding a one-byte value
   (`uint8`, `int8` or `bool`)", which is `src/gguf/metadata.zig:63` (`8 + 4 + 1`).

## 3. TigerStyle

No task ids, mutants or review history in `src/`; no line over 98 columns; `zig fmt --check` clean.
Every loop is bounded by a named quantity (`input_bytes_max` = 4 × the writer's `seed.len`,
`std.enums.values(Operation)`, the maxima-bounded `file.entries`/`file.tensors`/`info.dimensions`).
Integers are explicitly sized and units are named (`input_bytes_max`, `cursor_string_hits`,
`infos_start`, `payload`). Errors are handled, not swallowed: `catch return`, `catch @compileError`
and one documented `catch unreachable` whose meaning is stated in the comment above it. Asserts are
postconditions and invariants read from what the parse wrote, not restatements of a guard a few
lines above. `answered`/`check_refused` are leaf helpers, not a split to dodge `function-length`
(`fn_lines_max` 48).

## 4. Mutants

The tool planted none (`fitness.md`: "not applicable (no mutable src/ line changed since
d6da07c3de02)"; `summary.json` 0 generated): every changed `src/` line is inside a `test` block, a
`comptime` block or a `/// Test helper` body, which its policy excludes, and no product line is in
the diff. So `no-surviving-mutants` is vacuous here by construction, and the evidence is hand
plants. Nine planted, nine killed, each in one bash call against one scratch copy and one cache:

| plant | result |
| --- | --- |
| `if (count > self.available()) return error.Truncated;` deleted (`src/gguf/cursor.zig:52`) | acceptance item 2 holds: `zig build fuzz --fuzz=50K` exits 1 and 12 tests panic `index out of bounds: index 8, len 0`, including **all five** fuzz tests |
| `read_bool` validate-after-advance (`cursor.zig:125-126` reordered) | killed by the cursor fuzz test's sweep: `check_advance` at `fuzz.zig:215` (trace `read_one` → `fuzz.zig:281`) |
| `defer gguf_file.deinit(&file, std.testing.allocator);` deleted (`fuzz.zig:368`) | killed: `leaked 2 allocations` |
| corpus views = raw seed slices (round 1's bug) | killed: all five `expect(hits > 0)` fail, `9/14 tests passed (5 failed)` |
| only `file_input` = raw seed slice, under `zig build test` | killed at `fuzz.zig:395` and `:410` |
| wrong width literal (`.u32` arm, `4` → `5`, `fuzz.zig:247`) | killed by the sweep (13 pass, 1 crash) |
| `check_advance` value/error branch swap (`fuzz.zig:212`) | killed |
| `errdefer { …cursor.position = before; }` deleted (`tensor_info.zig:87-90`) | killed under generated inputs at `check_refused` (`fuzz.zig:223`), after ~105K runs |
| cursor operation sweep deleted (`fuzz.zig:279-282`) | killed: `cursor_string_hits` stays 0 |
| metadata and tensor-info corpus entries swapped between tests | killed: the tensor_info fuzz test panics |

The sweep is load-bearing, not decoration: with it deleted the corpus walk draws only `.u8` (Smith
falls back to `weights[0].min` once the entry's bytes are spent), so every non-`.u8` arm of
`read_one` is pinned to the corpus by that sweep alone.

One hand-identified **equivalent** mutant: flipping `.little` to `.big` on `write_smith_entry`'s
length prefix (`fuzz.zig:106`) is undetectable, because `sliceWeightedWithHash` clamps the drawn
length with `@min(len, in.len)` and the entry's bytes after the prefix are exactly the payload, so
any payload under 2^24 bytes yields the same input either way. Nothing to claim in
`tests/equivalent_mutants.jsonl` — no mutant was planted, and none can be.

## 5. Metric gaming

`tests` 231 → 237 is the five fuzz tests plus the reference block, no test-shaped anchors. The
counters are `std.testing.expect`, not asserts, and none restates a guard: each pins "this corpus
parsed as *this* unit", which no assert in the file or in the product gives. `fuzz_tests` 5 counts
real `testing.fuzz(` calls. `assertion-density` rose to 2.13 because the helpers hold real
cross-checks (`fuzz.zig:353` is the one assert that bounds a successful `tensor_info.parse` inside
the input; the corpus swap shows it fires). Nothing here is asserting a constant against its own
definition.

## Nits (non-blocking)

- None

## Notes (for the retro, no code change asked for)

- `zig build fuzz --fuzz=50K` exits **0** even when a fuzz test crashes: measured with the
  `tensor_info.parse` `errdefer` deleted, the log shows `terminated with signal ABRT; input saved
  to 'lc/f/crash'` and the step still exits 0. `fitness/run.sh`'s `fuzz_run` is right to require
  the exit status *and* no `f/crash` *and* no `terminated with signal|panic:` in the log; the task's
  acceptance item 2 should be read as "the fuzz log shows the crash" (the bounds-check plant does
  exit 1, because the same binary's ordinary unit tests crash first).
- Mutation coverage for a test-only diff is a judgment call by design: the `mutation_ok == 1` gate
  passing with 0 planted says only that no changed line was plantable, so an APPROVE of a
  fuzz/test round rests on hand plants. If the retro wants a mechanical signal for "the corpus
  reaches the parser", `Coverage: 637/13929` in the fuzz log is the number, and the five in-test
  counters are the cheaper per-unit anchor this round chose.
- Plan §7's `Fails when` column still over-claims for the parser tests' *guard* rows under corpus
  replay alone: the seed has 3 entries and 2 tensors, so removing `header.parse`'s
  `tensor_count_max` guard is caught by `header.zig`'s own unit tests, not by the fuzz test. The
  `errdefer` rows are true — I measured one. Planner-owned text; round 1's Notes said the same.
- `assert(cursor.position >= before)` (`fuzz.zig:210`) is implied by the equality asserts in the
  same function and can never fire without one of them firing. It is plan §4.3's paired invariant
  and is harmless; recorded so no reader treats it as pinning something the `==` asserts do not.
- Cross-round coverage: 162/13922 (round 1) → 637/13929 cold here (the implementer's 695 is a warm
  corpus cache). `Runs:` in the report is cumulative across cached runs, so compare `Coverage:`, as
  the implementer's report says.
