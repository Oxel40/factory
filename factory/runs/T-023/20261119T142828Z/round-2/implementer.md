## Summary

Comment-only round. Every item in `round-1/feedback.md` is fixed: the three mutation-tool
narratives, the veiled "the task" references, and the quoted source line in `header.zig` are gone,
each replaced by the code element that actually owns the rule. No assert, alias, loop, anchor, or
`main` position was re-touched — the diff since `ca0f096` (round 1) is 24 lines in 6 files and every
changed line is a comment; the one line that is not a pure comment (`.array => unreachable, // …`)
has identical code and only its trailing comment reworded. `zig build`, `zig build test` (123 tests)
and all fitness gates pass.

## Files changed

| file | change (comments only) |
|---|---|
| `src/gguf/tensor_info.zig` | the `byte_count` overflow test's reason: "a mutant that deleted the guard outright would return a wrapped total instead" → "a guard that wrapped the total instead of refusing it would pass" |
| `src/gguf/header.zig` | count-limits test comment: dropped the `limit`-operator narrative and the quoted `pub const tensor_count_max: u64 = 4096` source line; now "Moving one of the constants moves every test that reads it; only a literal number pins where the limit sits" (the which-limit-belongs-to-which-field and `maxInt(u32)` arithmetic reasoning is kept) |
| `src/gguf/model_files.zig` | file doc: "Two rules the task leaves to this file" → "Two rules this file owns"; "because the task names no error …" → "because `docs/GGUF.md` names no error for that disagreement and inventing one would add a rule the format does not have" |
| `src/model/config.zig` | `Config` doc: "the three `u32` relations the task names are checked there" → "`from_metadata` … runs `validate` over the three `u32` relations"; `validate` doc: "The three relations the task names" → "Checks the three relations every `Config` must satisfy"; `write_entry` doc: "no config key of this task holds one" → "`Config` holds no array key"; `.array => unreachable` comment → "no `Config` key holds an array"; zero-acceptance test: "which is the mutant this test exists to kill" → "which is what these four pin" |
| `src/gguf/builder.zig` | `finish` doc: "the task's promise that `init` was told the truth" → "the caller's promise that `init` was told the truth" |
| `src/main.zig` | `Action` doc: "the task prescribes an exit status for it" → "it answers with `exit_status_usage`, not a failure to report" |

## Deviations from the plan

- Plan §3/§9 listed `src/model/config.zig` as off-limits, because §4.5's check was the
  `T-[0-9]{3}` grep, which cannot see the veiled references. Feedback items 2 and 5 name that file
  explicitly ("Touch comments here, nothing else"), so it changed — comments only, no code.
- Feedback item 5 suggested "`validate` checks" for both occurrences at `config.zig:78` and `:223`.
  At `:78` the doc now says `from_metadata` "runs `validate` over the three `u32` relations". At
  `:223` the doc is on `validate` itself, so naming the function there would be self-reference; it
  reads "Checks the three relations every `Config` must satisfy" — same effect, and the
  feedback's own principle ("name the thing that owns the rule") holds.
- The plan's §4.5 check cannot catch this class; the round-1 feedback says to fix the plan's check
  too. `factory/runs/…/plan.md` is outside my allowed paths, so the change is recorded here for the
  orchestrator: replace §6 step 7's check with
  `grep -rnE 'T-[0-9]{3}|\bmutants?\b|\btask\b' src` (both must print nothing).

## Feedback addressed

1. `tensor_info.zig:640` — mutation narrative replaced, reason kept.
2. `config.zig:626` — "the mutant this test exists to kill" → "which is what these four pin"; the
   existing sentence already said what a weakened `value <= 0` guard does to the four zeros.
3. `header.zig:210` — operator name and the quoted constant declaration both gone; the literal-only
   claim stays in prose that cannot go stale.
4. `model_files.zig:8` and `:11` — "the task" replaced by this file and by `docs/GGUF.md`.
5. `config.zig:78`, `:223`, `builder.zig:237`, `main.zig:85`, plus `config.zig:347` and `:372` —
   all veiled task references replaced (`validate`, `from_metadata`, the caller, `exit_status_usage`,
   `Config`).
- Round-1 check widened as asked: `grep -rnE '\bmutants?\b|\btask\b' src` → nothing (was 11 lines);
  `grep -rnE 'T-[0-9]{3}' src` → nothing; the round-1 greps (`parse_header`, `parse_tensor_info`,
  `find_tensor_info`, `find_tensor_data`, `_ = &`, `path.len > 0`) → still nothing; `pub fn main`
  still at 66, `const Action` at 87.

## Fitness

All gates pass (`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`):
`build_ok 1`, `test_ok 1`, `fmt_ok 1`, `fn_lines_max 40`, `line_length_max 98`,
`assert_density 2.4642857142857144`, `recursive_fns 0`, `unbounded_loops 0`, `swallowed_errors 0`,
`vacuous_asserts 0`, `dependencies 0`, `parse_errors 0`, `tests 123`, `usize_count 0`,
`allocation_sites 2`, `todo_count 0`. Also run: `zig build`, `zig build test` (123 pass),
`zig fmt src build.zig` (clean), and `zig build run -- … -- inspect` / bare `app`, both printing the
usage line and exiting 2 through the process (the fitness table's numbers are the after-state the
plan predicted, `loc` 6003 vs the predicted 6000 — comment reflow, no code line differs).
`fitness/mutate.sh` was not run, per plan §9.

## Concerns

- Nothing pins `deinit`'s two preconditions against a swapped limit, and `alignment_max == 4_096` is
  no longer asserted anywhere. Both were accepted as conscious trade-offs in round 1 (nits); this
  round changed neither, and re-adding a constant-against-its-own-literal assert would re-open the
  `no-vacuous-asserts` gate.
- The retro's planned `no-vacuous-asserts` move from `no_increase` to `<= 0` sits in `fitness/`,
  outside this task's paths; `vacuous_asserts` is 0 here, so the tightening is safe once it merges.
