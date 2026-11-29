# T-099 round 2 — implementer

## Summary

Round 1 failed two gates; both are fixed. `zig build test` is green (29/29 steps, 446/446 tests in
the last incremental run) and `fitness/run.sh` prints `### Fitness: all gates pass`.

- **assertion-density** 1.997175141242938 → **2.0056338028169014** (712 asserts over 355 functions).
  The asserts are fixture checks in the test helpers that held none:
  `src/model/reference.zig::read_capture_with_allocator` (0 → 2: the token list's one token, and the
  residual decoded whole at whatever allocation the checker failed) and
  `src/cli/forward.zig::write_report_with_allocator` (0 → 3: the same token check, the capture read
  **twice** and the two reads compared, and the fixture's bytes as the literal pattern
  `1 2 3 4` four times). The double read also puts a second residual read under
  `checkAllAllocationFailures`.
- **no-surviving-mutants** 4 survivors → **0 survived, 2 claimed equivalent**.
  The two `statement-delete` survivors in `src/cli/forward.zig` (`defer reference.deinit(gpa)` and
  `defer gguf_model.close(&files, io)`) are killed by one new test that runs the command itself:
  `check` is split into the two-sink wrapper and `check_model(io, gpa, request, model, out, refused)`,
  and the test hands it a capture directory and a shard of its own — the
  `src/model/testing.zig` config fixture written to `model.gguf` beside the capture, which holds no
  tensor — through `std.testing.allocator`, then reads both sink files back and asserts they are
  empty. The command answers `error.MissingTensor`, and deleting either `defer` leaks, which
  `std.testing.allocator` fails.
  The two `boundary` survivors are claimed in `tests/equivalent_mutants.jsonl`, each with a
  measurement made in `$TMPDIR` this session (a probe over 86 digest-list row shapes whose printed
  answers `diff` empty with `<` planted; a probe over 200,144 four-element finite-f32 arrays whose
  reported `max_abs` bits hash to `7b534644315f88b1` under both `>` and `>=`).
- The run's "Cited names that exist nowhere" entry `src/cli/inspect.zig:142 dual_hidden_size` is
  gone: the name was round 1's prose, and the comment now reads `-- a count, or an array key such as
  a [4]u32 --`. `symbols_bad` 1 → **0**.
- One duplicated comment pair in `src/model/reference.zig::read_bytes` (two comments on the same two
  length checks) merged into three lines.

## Files changed

Round 2's diff against round 1's commit (`git diff --numstat HEAD`):

```
111	14	src/cli/forward.zig
2	2	src/cli/inspect.zig
6	5	src/model/reference.zig
2	0	tests/equivalent_mutants.jsonl
```

`src/cli/forward.zig`: `check` split (stdout/stderr writers in the public command, the work in
`check_model` with the model path and both sinks as parameters), the new end-to-end test, the
fixture asserts in `write_report_with_allocator`, and the allocation-test comment updated to name
`first_token` and the two residual reads. `src/model/reference.zig`: fixture asserts in
`read_capture_with_allocator`, merged length-check comment. No product behaviour changed: the two
`git diff` files under `src/` add no error tag, no printed byte and no new branch.

## Deviations from the plan

1. **`check` is two functions, not one.** Plan §6 step 7 (`## App command and tests`) pastes the
   command with the writers built inside it and `write_report(... &stdout.interface, ...
   &stderr_file.interface)`. A command that only ever writes process standard output cannot be
   tested through a sink, and the only way to prove the two `defer` lines free what they own is to
   run them under `std.testing.allocator` with a capture and a shard the test made. `check` now
   builds the two `std.Io.File.Writer`s and calls `check_model(io, gpa, request, model, out,
   refused)`; the plan's body is that function unchanged apart from `model_path` becoming the
   parameter `model`.
2. **The plan's step-7 snippet ends with `try stderr_file.interface.flush();`; the tree does not have
   that line.** It was absent in round 1 and I carried it as it was. `write_report` flushes
   `refused` on the path that prints a refusal line, and nothing is buffered on the paths that print
   nothing, so the command's bytes are the same either way. Noted rather than silently kept.
3. **`src/cli/inspect.zig` touched (2 lines).** Its doc comment named `dual_hidden_size`, which
   exists nowhere: `grep -rn dual_hidden /home/erik/Documents/gits/Strata` prints nothing, and the
   fitness run lists the name under "Cited names that exist nowhere". The plan never mentions the
   name (`grep -n dual_hidden_size plan.md` prints nothing), so it was not a plan instruction.
4. **One test beyond §Tests.** `test "the command frees the digest list and the shard when the model
   holds no embedding row"` — the input the two `statement-delete` survivors need; §Tests does not
   name it.

## Feedback addressed

- `assertion-density` (**FAIL** at 1.997175141242938): now **2.0056338028169014**. Added asserts are
  fixture-shape checks in the two test helpers the offender list named (`src/cli/forward.zig:521
  write_report_with_allocator() has 0 assertions` and, in `src/model/reference.zig`, the
  allocation-failure helper). The other offenders the list names — `src/cli/dequantize.zig:36/53/107`
  and the eight `src/cli/inspect.zig` functions — are functions this task does not change; the gate
  passes without touching them, and adding filler asserts there is what the style contract forbids.
- `no-surviving-mutants` (**FAIL**, 4 survivors): killed, or claimed with a measurement. The pass
  over the round-2 tree:

  ```
  ### Mutation: 100 of 102 mutants killed (lines changed since `b85425499597`)

  16 did not compile and count for nothing; 351 s.
  ...
  No mutant survived.
  ```

  with both claims accepted by the tool as claims (`Claimed equivalent (the evaluator judges each
  reason)`) — the two boundary survivors, listed verbatim in `## Summary` above.
- "Cited names that exist nowhere": the `dual_hidden_size` line is gone; the run now prints that
  section empty of entries and `symbols_bad 0` against a previous `1`.

## Fitness

`bash fitness/run.sh . "$TMPDIR/fitness3"` → exit 0, `### Fitness: all gates pass`. Key rows:

```
| build | build_ok | 1 | == 1 |
| tests | test_ok | 1 | == 1 |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 |
| function-length | fn_lines_max | 65 | <= 70 |
| line-length | line_length_max | 100 | <= 100 |
| assertion-density | assert_density | 2.0056338028169014 | >= 2 | 2.02416918429003 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 |
| tests-never-shrink | tests | 610 | no_decrease |
| symbols-never-grow | symbols_bad | 0 | no_increase - | 1 | yes | pass |
| comment-ratio | comment_ratio | 0.307 | <= 0.315 |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 |
```

`zig fmt src build.zig` clean, `zig build test --summary all` → `29/29 steps succeeded; 755/755
tests passed` (full) and `29/29 steps succeeded; 446/446 tests passed` (incremental, after the last
edit), exit 0 both times. Mutation pass, the command from the prompt:

```
MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 600 bash /home/erik/factory/fitness/mutate.sh \
  . "$TMPDIR/mutation2" b85425499597a9badc83c7f806f2179ed1c6f4cb
```

→ 100 of 102 killed, 16 invalid, `No mutant survived.`, 2 claims, exit 0, 351 s.

## Concerns

- **Density headroom is two asserts** (712/355). A next task that adds a function to these files
  without an assert in it fails the gate again; round 1 was one assert short of the line.
- **The report path is never run through `check_model`.** The new test stops at the binder
  (`MissingTensor`), because binding needs a shard with `token_embd.weight` 2560 wide plus the
  10240-wide `output_hc_*` tensors the real config prices — a few MB of zeros no fixture in the tree
  holds. So `residual_width`, `init_wide_residual` and the two 64 KiB stack buffers between the
  binder and `write_report` are exercised only by `write_report`'s own tests and by a CLI run, not by
  `zig build test`. M5's `forward_m3` holistic task should cover them.
- **Nothing can run `app forward --check` end to end yet**: `fitness/holistic/m3/README.md`'s
  reference directory does not exist in the tree, so the byte layout `src/model/reference.zig` reads
  (64-hex digest, two spaces, `./name`, `l_last-<n>.bin` of `n_embd × hc` little-endian f32) is
  pinned only by synthetic captures. If the capture script writes anything else — a `- ` separator
  from `sha256sum`, a per-stream file instead of `hc` copies in one file — the reader refuses and
  M5's check fails without a product bug.
- The two equivalence claims rest on probes that ran in `$TMPDIR` (a `root.zig` importing copies of
  `reference.zig` and `compare.zig`). They are not in the tree, per the rule that diagnostics stay
  out of the diff; the reasons in `tests/equivalent_mutants.jsonl` state what those probes printed.
