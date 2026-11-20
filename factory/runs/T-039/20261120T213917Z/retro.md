# Retro: T-039, Test opening a two-shard model from a temporary directory

## Outcome

Approved in one round: `src/gguf/model_files.zig` +233/−0 (four tests, three test helpers, a
`comptime` byte map) and a new `tests/equivalent_mutants.jsonl` with four claims, all four of
which the evaluator accepted after reproducing the acceptance's per-file mutation pass exactly
(58 generated, 49 planted, 45 killed, 0 survived). Every §12 metric the plan predicted came out
as predicted, and the evaluator added one non-blocking nit.

## What went well

- The plan's fixture arithmetic was right the first time and pinned twice over (the `comptime`
  residues 19 and 11 against `split_data_start_bytes = 160`, then the writer's `448` and `232` as
  literals), so no round went on a wrong number — the failure mode the lessons exist for.
- The task asked for a mutation result the gate does not produce, and the implementer built the
  measurement itself (a committed scratch copy with the one file left untracked, so `mutate.sh
  … HEAD` treats all of its lines as changed) and reported the setup as a Deviation rather than
  quietly quoting a number. The evaluator reproduced it byte for byte: 49/45/0/4.
- Deviation 1 is the best kind: the plan's §11 claim 3 said the two `shard_path` guards are
  "reachable together at `count == 0, index == 0`"; at `index == 0` the second guard is
  `0 > count`, never true of a `u16`, so no input trips both. The implementer disproved a claim
  the plan dictated, fixed it, and the evaluator confirmed the fix. The claims file is honest.
- The evaluator found the equivalence boundary the tool cannot see: the operators plant nothing
  inside `close` (no comparison outside asserts, no boolean or numeric constant), so the
  acceptance's "no survivor in `close`" is vacuous, and it substituted nine hand plants —
  including deleting `open`'s `errdefer close(&files, io)`, which fails on "leaked 4 allocations".

## What went wrong

- **`planner_attempts: 2`, and the journal calls it "planner attempt 1 produced no plan
  (status 1)".** The session says otherwise: the attempt read the code and `fitness/mutate.sh`
  for nine minutes and then its model request died — `the engine stopped unexpectedly
  (exit code -6)` after 301 s. Not a prompt or planner-behaviour fault, and nothing in a prompt
  prevents it. What the factory got wrong is the *diagnosis*: status 1 conflates "the agent
  process ended by itself" with "the watchdog stopped it", so attempt 2's prompt told it "A plan
  in your reply does not count: only the file does. Call the write tool" — advice for a failure
  that did not happen, and 570 s of reading lost with no record of why. Recurrence matters here:
  attempt 2 in T-038 (title typo) and T-052 (truncated plan) were different causes with the same
  single number in the note.
- **The mutation gate measured nothing on a test-only diff, and the run did not say so.** The
  task's whole diff is test blocks and helpers; the tool plants only inside non-test function
  bodies, so the gated pass reads `### Mutation: 0 of 0 mutants killed … No mutant survived.`
  `no-surviving-mutants` (gate, `<= 0`) passes on an empty set, and the four claims the task
  added are recorded as `mutants_equivalent: 0` in `metrics.jsonl` and `history.jsonl` — the
  claims file is checked by no gate until some later task edits those product lines. Three roles
  then spent time on it: the planner read `mutants.zig` to work out what is eligible, the
  implementer invented the scratch trick, the evaluator re-derived it. T-048's retro proposed
  exactly this and it has not been implemented, so it recurs.
- **The nit is a fixture that makes two arguments equal.** `open`'s sibling loop calls
  `shard_path(&buffer, path, number, count)`; every fixture in the file declares two shards, so
  `number == count == 2` for the only iteration and the swapped call passes 215/215. No operator
  plants an argument swap, so nothing but a three-shard fixture separates them — and the loop's
  second iteration, which the comment at 291-292 describes, still runs nowhere. The plan designed
  the two-shard fixture, so this is a plan-time gap, not an implementer slip.
- **The read-only sandbox stopped being able to run the suite, and the exit code hid it.** These
  four tests are the tree's first to touch the filesystem, so `zig build test` in an evaluator's
  worktree ends `211/215 tests passed (4 crashed)` — and with the shared warm build cache it
  prints `run test cached` and exits 0 without running anything (I reproduced that in a copy:
  read-only `.zig-cache`, warm `ZIG_LOCAL_CACHE_DIR` → `7/7 steps succeeded`, `run test cached`,
  exit 0). This is now permanent, and it will bite every future evaluator and any read-only role
  that runs the suite. T-039's evaluator found it and worked around it; the next one should not
  have to.
- Not a defect, but the residual risk this task left open: three release paths are invisible to
  `std.testing.allocator` because an mmap and an fd are not GPA allocations — `open_shard:237`
  `errdefer handle.close(io)`, `open_shard:246` `errdefer mapped.destroy(io)`, and `close`'s
  destroy/close order. All three survive a hand plant, all three are in the implementer's
  Concerns and the evaluator's Notes. Pinning them needs an OS-level observation, which is a
  scope decision.

## Changes made

- `factory/lessons.md` (Planner, the weakened-guard lesson): added to the symmetry clause that
  two same-typed arguments of one call need a fixture where they *differ*, with this run's
  example (`shard_path(buffer, path, number, count)` at two shards has `number == count`, so the
  swap passed 215 tests and no operator plants it; a third shard kills it). Prevents the T-039
  nit and its family in `open`-style loops. To hold the 150-line limit: dropped the T-028
  `ggml.c:663` parenthetical (the rule and the T-036 phantom carry it) and the evaluator
  lesson's "Report counts only from runs in this session", which its contract already says, and
  re-packed two ragged paragraphs.
- `factory/agents/evaluator.md` (Guidance): `zig build test` in the read-only worktree is not
  evidence — the tmpDir tests crash with `AccessDenied`, and a warm shared cache reports
  `run test cached` at exit 0 having run nothing; measure in a copy of `src tests build.zig
  build.zig.zon` under `$TMPDIR`. Prevents an evaluator approving on a run that never ran, or
  spending its budget discovering the crash is environmental.
- `fitness/manifest.json`: no change. Nothing is available to ratchet — `line_length_max` sits
  exactly at its fixed 100, `assertion-density`/`function-length`/`line-length` are style limits
  marked `fixed`, `alloc_untested_files` is 2 rather than 0, and a `mutants_planted >= 1` gate
  would fail the two merged tasks (T-048, T-052) that legitimately planted nothing.

## Proposals

1. **`fitness/mutate.sh`: make an acceptance that names a file expressible, and say why an empty
   pass is empty.** T-039's acceptance reads "`fitness/mutate.sh` over `src/gguf/model_files.zig`"
   and there is no such call: the script takes `<dir> <out> [<base>]`, so the implementer and the
   evaluator both reconstructed an undocumented trick (copy the tree to `$TMPDIR`, commit, leave
   that one file untracked so its every line counts as changed). Please accept path arguments
   (`mutate.sh <dir> <out> HEAD src/gguf/model_files.zig`, treating named files as wholly
   changed), and print `0 planted: the diff touched no eligible product line` when that is why the
   count is 0 — otherwise the `no-surviving-mutants` gate keeps passing on a test-only diff while
   the claims file the task added is checked by nothing (this is T-048's proposal 1, still open).
2. **Human decision: do we pin leaks the testing allocator cannot see?** Three hand plants
   survive because an mmap and a file descriptor are not GPA allocations: `open_shard:237`
   `errdefer handle.close(io)` deleted (fd leak), `open_shard:246` `errdefer mapped.destroy(io)`
   neutered on the parse-error path (mmap leak — the path the task's own fourth bullet names), and
   `close:320-321` with `destroy`/`close` swapped. Observing any of them means counting
   `/proc/self/fd` entries or mapping lines before and after, which is new measurement the
   analyzer does not have; decide whether that is in scope before M2 opens more files. If it is
   not, `close`'s doc comment claim that "`destroy` comes before `close` because the mapping is
   what holds the file's pages" should be weakened — it is stronger than the mechanism.
3. **`factory/lib.sh`/`iterate.sh`: tell a dead agent apart from a stopped one.** `agent_watch`
   returns 1 both when the pi process exits by itself with no result and when the grace-period
   watchdog stops it. T-039's planner attempt 1 is the first case (`engine stopped unexpectedly
   (exit code -6)` after 301 s) and was logged as status 1, so attempt 2's retry reason gave it
   advice for the wrong failure. Return a distinct status (e.g. 4) when the pid died on its own,
   note `planner attempt 1 died mid-run (engine crash); its work was lost` in the journal, and
   make the retry reason name the crash rather than the write tool. The crash is not preventable;
   the misdiagnosis is.
4. **Backlog decision, from `factory/hotspots.sh`:** `src/gguf/model_files.zig` is now the largest
   file in the tree at 1103 lines and the #3 hotspot (5 of the last 20 tasks, 365 lines changed),
   and this task put 233 of its 237 lines there as test code. Since area roots now register their
   own tests (T-052), moving its 17 test blocks and their helpers into
   `src/gguf/model_files_test.zig` would hold the product file at its 870 lines and keep the next
   change to it local. Not this retro's edit — it changes the tree's test layout convention, so it
   is a backlog call for the humans.
