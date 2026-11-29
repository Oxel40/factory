# T-099 round 3 — implementer

## Summary

Round 2's one blocking item is fixed: the capture refusal now reaches standard error whole, and the
name of the refused file is no longer the bytes that get overwritten. Done the way the feedback
measured — `src/cli/run.zig`'s `forward` arm answers the exit status instead of letting the error
reach `main`, so Zig's report for that error is never written to the descriptor the command has
already written to.

`src/cli/run.zig`:

```zig
/// The exit status of a command that started and could not finish, the same status an error out
/// of `main` gets. Units: exit status.
const exit_status_failure: u8 = 1;
```

```zig
        // `check` writes the line that names the capture file it refused on, and an error that
        // reaches `main` writes Zig's report at the start of standard error, on top of that line.
        // So this command answers the status instead of the error.
        .forward => |request| {
            cli_forward.check(io, gpa, request) catch return exit_status_failure;
        },
```

plus a comptime pin `assert(exit_status_failure != exit_status_usage);`, a re-worded `run` doc
comment (the old one said every failing command answers "with the error its own file reported",
which the new arm does not), and the §7 test re-asserted as a status. `src/main.zig`: two comment
lines, because its "1 when a command could not finish" sentence named only one of the two routes to
status 1.

Measured with two binaries built from this tree and from the tree at HEAD (round 2's commit),
default optimize mode, stderr redirected to a regular file — the sink `fitness/run.sh:85` uses:

```
$ app forward --check $TMPDIR/m3cut        # hc_init.bin cut 40960 -> 40956
round-2 binary  exit=1 stdout=0 stderr=1503 first_line=error: SizeMismatch
round-3 binary  exit=1 stdout=0 stderr=35   first_line=forward: hc_init.bin: SizeMismatch
$ cat -A $TMPDIR/zo-r3-fix.e
forward: hc_init.bin: SizeMismatch$
```

Round 2's stderr began `error: SizeMismatch$ /home/erik/.local/state/factory/worktree` — the
command's 35-byte line, gone under the report. Round 3's stderr is those 35 bytes and nothing else.
The other runs on the real reference, round-3 binary:

```
app forward --check <reference>            exit=0 stdout_lines=50 stderr_bytes=0
  first two: input max_abs 0e0 rel_l2 0e0 | layer 0 missing
  last two:  layer 47 missing | logits missing
app forward --check m3cut --json           exit=1 stdout=0 stderr=35: forward: hc_init.bin: SizeMismatch
app forward --check m3edit                 exit=1 stdout=0 stderr=39: forward: hc_init.bin: ChecksumMismatch
app forward --check /nonexistent-dir       exit=1 stdout=0 stderr=0
app forward --check m3nosums               exit=1 stdout=0 stderr=0
app inspect /nonexistent.gguf              exit=1 stderr_first=error: FileNotFound
```

`m3edit` is the capture with bit 0 of byte 100 of `hc_init.bin` flipped, same length, so it is the
task's *wrong sha256* half of the acceptance clause; `m3nosums` is the capture with `SHA256SUMS`
removed. Both refusal cases name the file whole; `inspect`'s error path is untouched and still
prints Zig's report (it writes nothing to standard error itself, so there is nothing to overwrite).

Pinned by a test, not only by a run: `src/cli/run.zig`'s
`test "a reference directory that is not there answers exit status 1, and is not usage"` spells the
status as the literal `const want: u8 = 1;` and asks for both shapes of the command (with and
without `--json`). Reverting the arm to round 2's `try cli_forward.check(io, gpa, request),` by hand
(a `$TMPDIR` copy for the restore, never `git checkout --`) fails it:

```
test
+- run test 445 pass, 1 fail (446 total)
error: 'cli.run.test.a reference directory that is not there answers exit status 1, and is not usage' failed:
```

with the trace under it pointing at `src/cli/forward.zig:139 in check_model` →
`src/cli/run.zig:118 in run`. Restoring the file (`sha1sum` identical, `392e1cba8c9ed2e259c6d76bc4ae9bf9f70ef92a`)
puts `zig build test` back at exit 0.

The tool's own pass plants one mutant on the lines this round changed —
`src/cli/run.zig:59` `limit`: `const exit_status_failure: u8 = 1;` → `... = 2;` (`analyzer --mutants`
prints exactly that one for the round-3 line window). It is one of the pass's 17 non-compiling
mutants, and I verified why by planting it: `src/cli/run.zig:80`'s
`assert(exit_status_failure != exit_status_usage)` gives
`error: reached unreachable code ... note: called at comptime here`, and the test's literal `1`
would fail it too if the assert were gone.

## Files changed

This round (`git diff --numstat`):

```
33	9	src/cli/run.zig
3	2	src/main.zig
```

`src/cli/run.zig`: `exit_status_failure`, the comptime assert, the `forward` arm answering it,
`run`'s doc comment, and the status test. `src/main.zig`: the doc comment's status sentence.
Nothing else — `src/cli/forward.zig`, `src/model/reference.zig`, `src/ops/compare.zig` and
`tests/` are as round 2 left them. Whole task against the task base
`b85425499597a9badc83c7f806f2179ed1c6f4cb`:

```
1	0	src/cli.zig
661	0	src/cli/forward.zig
2	2	src/cli/inspect.zig
135	18	src/cli/run.zig
3	2	src/main.zig
2	0	src/model.zig
175	0	src/model/forward.zig
661	0	src/model/reference.zig
1	0	src/ops.zig
130	0	src/ops/compare.zig
2	0	tests/equivalent_mutants.jsonl
```

## Deviations from the plan

Round 2's items 1 and 2 re-cited as the feedback asked, against the appendix that actually holds
the code (checked here: `grep -n "^## Appendix" plan.md` → Appendix D at `plan.md:897`;
`grep -n "interface.flush()" plan.md` → 1032, 1044, 1045). Nothing about the code changes.

1. **`check` is two functions, not one.** The code is **Appendix D** (`plan.md:897-1206`): it puts
   the two writers inside the command at `plan.md:1027-1030` and calls
   `write_report(... &stdout.interface, ..., &stderr_file.interface)`. A command that only ever
   writes process standard output cannot be tested through a sink, and the only way to prove the two
   `defer` lines free what they own is to run them under `std.testing.allocator` with a capture and a
   shard the test made. `check` now builds the two `std.Io.File.Writer`s and calls
   `check_model(io, gpa, request, model, out, refused)`; Appendix D's body is that function unchanged
   apart from `model_path` becoming the parameter `model`.
2. **Appendix D's three flush lines are not all in the tree.** `plan.md:1032` is
   `errdefer stderr_file.interface.flush() catch {};` and `plan.md:1044-1045` are
   `try stderr_file.interface.flush();` and `try stdout.interface.flush();`. The tree has none of
   them: `write_report` flushes the writer it refused on before returning the error and flushes the
   report writer after the last checkpoint line, so the command's bytes are the same either way
   (round 2's measurement: pasting the three back produced byte-identical output), and `catch {}` at
   `plan.md:1032` is what the `handled-errors` gate counts. The split in item 1 is what makes the
   two `defer` lines killable at all.
3. **`src/cli/inspect.zig` touched (2 lines).** Its doc comment named `dual_hidden_size`, a name
   that exists nowhere; the plan never mentions it.
4. **One test beyond §Tests** (`the command frees the digest list and the shard when the model holds
   no embedding row`) — the input the two round-1 `statement-delete` survivors needed.
5. **New this round: the `forward` arm does not match Appendix E.** `plan.md:1302` dictates
   `+        .forward => |request| try cli_forward.check(io, gpa, request),`; the tree catches and
   answers `exit_status_failure`. That line is round 2's blocking finding, and the fix is what the
   feedback prescribes and measured; the plan predates it.
6. **New this round: `src/main.zig` is not in §3's file table.** Two comment lines only. Its sentence
   "an error out of `main` is what Zig answers with status 1" stops being the whole story once `run`
   can answer 1 itself, and the replacement names both routes, each measured (exit 1 for the missing
   reference directory through the status; exit 1 with `error: FileNotFound` for `inspect` through
   the error).

## Feedback addressed

1. **`src/cli/run.zig:109` (with `src/cli/forward.zig:98,122-124`) — the corrupted refusal line.**
   Implemented as measured: `const exit_status_failure: u8 = 1;` next to `exit_status_usage`, and
   `cli_forward.check(io, gpa, request) catch return exit_status_failure;` in the `forward` arm.
   Measured before/after above: on `m3cut` with stderr a regular file, 1503 bytes whose first line is
   Zig's report and no trace of the command's line → 35 bytes, exactly
   `forward: hc_init.bin: SizeMismatch`, exit 1, stdout empty; and the `--json` shape and the
   ChecksumMismatch case print whole too. `src/cli/run.zig:476`'s test is re-asserted as a status
   (`expectEqual(1, try run(...))` for both command shapes) rather than `expectError(FileNotFound, …)`,
   and the revert of the arm is killed by it. The same test's companion for `MissingTensor` did not
   move: `src/cli/forward.zig:576` asserts `check_model`, not `run`, and `check_model` keeps its error
   contract so `check` can catch it and so `checkAllAllocationFailures` still drives it — no `run`
   call can reach `MissingTensor` without opening `model_path`, the real 83.6 GB model, which tests
   never read. `run`'s doc comment no longer says every failure answers with the error its own file
   reported; it names the two routes. Nothing was added to Appendix D's flush story — the feedback
   confirms Deviation 2 is behaviour-neutral.
2. **Both deviations re-cited to Appendix D above**, with this session's greps for the appendix
   bounds and the flush lines (`plan.md:897`, `1032`, `1044-1045` — the feedback's `1043-1044` is one
   line early; the code at `1044` is the stderr flush and `1045` the stdout one).

## Fitness

```
zig build            exit 0
zig fmt src build.zig  exit 0 (no reformat)
zig build test       exit 0   (29/29 steps succeeded; 755/755 tests passed with --summary all;
                               the cli test binary's 446 blocks are the one the plant above ran:
                               `445 pass, 1 fail (446 total)`; the 11 `failed command:` lines are
                               the golden ulp noise a green tree prints)
zig build -Doptimize=ReleaseFast   exit 0
zig build -Doptimize=ReleaseSmall  exit 0
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-r3b"` → exit 0,
`### Fitness: all gates pass`, no `FAIL` row. Key rows:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0056338028169014 | >= 2 | 2.02416918429003 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 610 | no_decrease - | 568 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | no_increase - | 1 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| comment-ratio | comment_ratio | 0.307 | <= 0.315 | 0.310 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
```

Mutation pass, the command from the prompt, run on the final tree:

```
MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh \
  . "$TMPDIR/mutation-r3b" b85425499597a9badc83c7f806f2179ed1c6f4cb
exit 0

### Mutation: 100 of 102 mutants killed (lines changed since `b85425499597`)

17 did not compile and count for nothing; 348 s.

No mutant survived.
```

with the two round-2 equivalence claims still in `tests/equivalent_mutants.jsonl`, unchanged (the
evaluator planted both and reproduced them). 17 non-compiling against round 2's 16: the extra one is
this round's `limit` mutant on `exit_status_failure`, verified above.

## Concerns

- **`forward` now fails silently before it has a name to print.** Measured:
  `app forward --check /nonexistent-dir` and `app forward --check m3nosums` (a capture with
  `SHA256SUMS` deleted) both exit 1 with 0 bytes on stdout and 0 bytes on stderr, because the error
  happens in `check_model` before `write_report` has a trace name to print, and the arm swallows it
  into the status. That is what the feedback prescribes ("`run` answering 1 for a missing directory
  and for `MissingTensor` rather than errors") and it matches `main.zig`'s "1 when a command could
  not finish", but a user of those two runs gets a status and nothing else. A refusal line for the
  paths that have no capture name — `forward: <dir>: <tag>` — is a small follow-up, and it is a
  different message from the one the acceptance clause asks for.
- **The report path is still not run by `zig build test`.** Round 2's note stands unchanged: the
  feedback's plant (swapping `given`/`expected` in the `write_report` call inside `check_model`,
  which the round-2 trace printed at `src/cli/forward.zig:168`) leaves the test suite green and shows only on the real model, where
  the `input` line moves to `max_abs 2.083206176788129e-2 rel_l2 1.000000000006163e0`. I did not
  touch that call this round, and the synthetic two-stream fixture that would cover it is T-102's
  acceptance item. My measured `input max_abs 0e0 rel_l2 0e0` above is the guard against it in the
  meantime.
- **Density headroom is unchanged** at 2.0056338028169014 (round 2 recorded 712 asserts over 355
  functions; 712/355 is that exact value). Test blocks
  are not functions to the analyzer, so this round's test work moved neither side; a next task that
  adds a function to these files without an assert in it fails the gate again.
- **The 35-byte and 39-byte refusal lines are only pinned through `write_report`'s own file-sink
  tests**, not through the command's real standard error: `check` writes process fd 2, and a test
  that let a command write the real standard output would hang `zig build test` (the artifact holds
  `--listen=-` there). The `run`-level test pins the status; the run pasted above pins the bytes.
