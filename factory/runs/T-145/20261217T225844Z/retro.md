# Retro T-145 (PLE across tokens: the n-gram predecessors and the conv history)

## Outcome

Approved in one round, every gate green at the first fitness pass, 45 of 45 mutants killed, 486
product diff lines over 7 files. The run's whole signal is the evaluation's single nit — a `zero_state`
doc comment naming a caller that this round's own Deviation 2 had deleted — plus two false sentences
that never reached the tree: the implementer's summary describing a `state[7]`→`state[6]` test edit its
diff does not contain, and the plan's `fitness-prediction` fence, still the base row (`plan_problems: 1`,
`plan_prediction_off: 9`).

## What went well

- The mutation survivors were closed by **moving the statement into code a test reaches**, not by
  claiming coverage: the history step went into `row_indices`, and the conv clear into
  `Buffers.from_slice` with the shape fixture carved from `undefined` memory so a deleted clear is read.
  The evaluator reproduced both plants (its 11 hand plants, 11 killed) and verified all four
  deviations by grep and by planting.
- The truncated mutation tail the implementer reported (24 of 55 generated mutants never run) was
  named in `Concerns` with the offset to re-run, and the round's own pass closed it (45 planted + 10
  invalid = 55 generated).
- `symbols_bad` was driven to 0 by this round: two new comments stopped naming `ple_eos_token_id`,
  which the reference tree does not hold.

## What went wrong

1. **A deviation that deletes a call does not take the sentence naming it.** The plan dictated a
   `model_ple.zero_state` call in the walk; Deviation 2 removed those calls, and the doc comment written
   in the same session kept "the walk that starts a new sequence calls it again". Root cause: the
   comment was authored as an explanation of the *plan's* shape, and nothing made the implementer re-read
   it after the shape changed. Cost: the run's only nit, in a file T-148 (which reuses one stage) is about
   to read. Lessons already cover rewritten comments and claims about distant functions; they did not
   cover a comment that names a **caller**.
2. **The summary described a hunk that is not in the diff.** `tests/golden/conv1d_test.zig`'s whole diff
   is four call sites gaining `, 1`; the report also moved an assertion from `state[7]` to `state[6]`.
   Root cause: the existing rule pins facts in the mutation claim and in `Deviations`, not facts in the
   `## Summary` prose, so a sentence about the change is written from memory of the edit session. The
   evaluator caught it; the record of an approved round held a fiction.
3. **Ported citations to a reference file that is not on this machine read as verified.** `src/ops/conv1d.zig:2,19`
   and `src/model/ple.zig:14,323` cite `build_conv_state_at` of `src/models/qwen4exp.cpp`; that file and
   that function are absent from Strata's checkout (only `conversion/qwen4exp.py` is), and `grep -rn` in the
   checkout finds neither `build_conv_state_at` nor the task's `build_inp_ple`. `symbols_bad` measured 0
   because `fitness/symbols.sh` counts a name as known when the tree's *own* generated
   `tests/golden/ops/README.md` and `tests/golden/gen/conv1d.c` print it — the citation verifies itself.
   The lesson told roles to grep the symbol; it did not say to grep the **file**, and the checker cannot
   see this class at all.
4. **A flagged plan defect shipped unchanged.** The document check fired at 00:58 ("every number in the
   fitness-prediction block equals the base tree's"), and `plan.md` still carries that fence (line 208) and
   a §8 row reading `function-length 69 → 69` while the tree measured 70. Same as T-134 (`off 7`). Root
   cause: the check is a printed note with no loop back to the plan author, and the author writes the
   fence at the start of a 7 177 s build. This cost no round, but it made the plan blind to the one number
   that matters next: the tree now sits **at** the `function-length` ceiling.
5. **Gate headroom exhausted at the tree's most-churned file.** `print_tokens_model`
   (`src/cli/forward.zig:547-616`) is 70 lines against a ceiling of 70, grown by one line when a
   `gather_ple` call split in two. The next task that touches it fails the gate — and `forward.zig` is in
   11 of the last 20 tasks with 7 060 lines changed. No role can fix that inside a task that does not
   need it; it is a backlog decision.

## Changes made

- `factory/lessons.md` (Comments): a doc comment naming a **caller** is read from `grep -rn <fn> src/`,
  or goes (T-135's line merged with T-145's nit: a `zero_state` sentence naming a caller its own
  deviation deleted). Prevents: the shape of this run's only nit, one edit later than the deviation that
  created it.
- `factory/lessons.md` (Comments): grep each cited symbol name **and its file** in the reference
  checkout (T-098's `ggml_sign`, T-145's `build_conv_state_at` of `qwen4exp.cpp`, absent from it).
  Prevents: a ported citation to a source that does not exist, which no gate can see.
- `factory/lessons.md` (Implementer): every fact in the claim's reason, the `Deviations` **and the
  summary** comes from a command you ran (T-145 invented a `state[7]` move its diff does not hold).
  Prevents: fictions in the approved record.
- `factory/lessons.md` trims to stay at the 1 800-word limit: dropped the analyzer's own flag list (a
  gate description, not a lesson), `nohup`/`tmux`/`seq` examples, and wording in three long bullets.
- `factory/agents/evaluator.md` (Guidance): a ported citation whose reference **file** is not in the
  checkout is a finding to name, not a note that nothing is wrong — `citations_bad`/`symbols_bad` count a
  name known once the tree's own generated README or C holds it; name the file on this machine that does
  hold the rule (here `engine/src/kernels/cuda/ple.cu`) and judge against that. Prevents: an unverifiable
  citation passing a round with `symbols_bad 0`.
- `factory/agents/retro.md` (Guidance): corrected "the plan-honesty check no `plan_problems` rule runs" —
  a base-copy rule exists; when it fires, price it and check whether the fence was re-pasted (T-145
  shipped it unchanged, off 9). Prevents: a later retro re-detecting a defect the note already named.
- `fitness/manifest.json` (tighten only): `comment-ratio` 0.307 → 0.305. The seven merged tasks since
  0.307 was set ran 0.301–0.305 and T-145 measured 0.302, so the old ceiling excluded nothing.

## Proposals

1. **Backlog task: split the print path of `src/cli/forward.zig`.** `print_tokens_model` is now exactly
   70 lines against the fixed `function-length` ceiling of 70, so any task that adds a line there fails
   the gate (it has already failed there twice, T-103 and T-100). Hotspots put `forward.zig` at 11 of the
   last 20 tasks and 7 060 lines changed; T-133 and T-157 split this file and neither took the printing.
   Refactoring task, no behaviour change, and it buys the headroom every later CLI task needs.
2. **Give the plan document check teeth.** The prediction-equals-base rule fired and the flagged fence
   shipped in the same run. Either reject `plan.md` and ask its author for one `run.sh` paste when the
   rule fires, or re-run the check on the final `plan.md` before the implementer is launched. Seconds of
   machine time; it also makes `plan_prediction_off` mean something.
3. **Fix `fitness/symbols.sh` self-verification and the missing model sources.** Its known-word set
   includes the project's own non-Zig files, so a citation to an absent reference file becomes
   self-certifying as soon as one task's generated `tests/golden/ops/README.md` or `gen/conv1d.c` prints
   the name (`build_conv_state_at`, and `src/models/qwen4exp.cpp:913` inside `line_citations`). Restrict
   the set to code — project code plus the reference checkout. Separately: this model's C++ sources
   (`src/models/qwen4exp.cpp`, `llama-kv-cache.cpp`, and the functions `build_inp_ple`, `get_prev_tokens`,
   `build_conv_state_at`) are **not in the pinned checkout at all**, so every acceptance criterion that
   says "port the rules of X from qwen4exp.cpp" is unverifiable on this machine. Either fetch them, or
   record in `AGENTS.md` which trees hold this model's rules.
4. **`allocation_sites` counts a method named `append`, not an allocation.** T-145 renamed
   `History.append` to `History.push` purely to keep `allocation_sites` at 28 and avoid the
   `allocation-failure-tests` gate demanding a `checkAllAllocationFailures` run of a file that allocates
   nothing (a fixed-size ring step). Code named to please a checker is a fitness-function bug: count the
   calls that take an allocator.
5. Recurrence, no new decision: the implementer's mutation pass again ran only a prefix of the generated
   mutants (`timeout 700`, 31 of 55 planted), as in T-104. Already filed as T-103 proposal 4 (done), T-105
   proposal 2 and T-156 proposal 1 — loop `MUTANTS_OFFSET` inside `run.sh`/the role's pass until the
   generated set is exhausted.
