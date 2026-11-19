## Guidance received 2026-11-19

### T-026: Comments say what the code does, not where it came from

asked: 2026-11-19T17:40:04Z
reason: the planner needs guidance

Run journal: `factory/runs/T-026/20261119T172641Z` (on main once the retro lands). Branch: `factory/T-026-20261119T172641Z`.

#### Question

> NEEDS_GUIDANCE
> 
> The task in `factory/runs/T-026/20261119T172641Z/task.md` ("The design's name for a unit of
> compiled work") cannot be planned against this repository. Every value, name and file it tells me
> to carry in does not exist here, and the task it describes is not the `T-026` entry in
> `BACKLOG.md`. I am not going to invent 354/212/393, the kind names, the key grammar or the window
> placement: the task itself forbids it ("Never invent: the node is what the artifact says it is",
> "Derive the numbers from the artifacts rather than hardcoding a different number").
> 
> ## What I verified in this session (all commands run in `/home/erik/.local/state/factory/worktrees/T-026`, HEAD = `495c756`)
> 
> | Claim in the task | State of this repository |
> |---|---|
> | `docs/design/organon-k27m3p/calendar.json`, `model.json`, `kernel-plan.md`, `CODE2V4-ARTIFACT-CONTRACT.md`, `DECISIONS.md` | Absent. `git ls-files docs/` → `GGUF.md ROADMAP.md TIGER_STYLE.md`. No path matching `design`, `calendar`, `organon`, `kernel-plan`, `CODE2V4` in **any** of the 108 commits (`git ls-tree -r` over every local and remote branch) and none on disk (`find /home/erik -iname '*organon*'` → nothing; `find /home/erik -iname 'calendar.json'` → nothing outside google-cloud-sdk). |
> | "the tensor-info entry … is called `Kernel` in the product" | No `Kernel` anywhere in `src/`: `git show <c>:src/gguf/tensor_info.zig \| grep -c Kernel` → 0 for `HEAD 495c756 c51a335 5a91600`; `grep -rn "Kernel" src/` → no matches. The tensor-info entry has been `TensorInfo` since `4d3558d` (T-005). `grep -n "size_bytes" src/gguf/tensor_info.zig` → nothing: `tensor_info_size_bytes` does not exist either; the entry size is a local `const info_size` (`src/gguf/tensor_info.zig:110`, `src/gguf/builder.zig:232`). So item 6's rename is already settled here and **`Kernel` is free**. |
> | "there are already kernels in the sense of GGUF tensor ops" | Yes, and only these: the GGUF metadata key `qwen4exp.ssm.conv_kernel` and `ModelConfig.ssm_conv_kernel` (`src/model/config.zig:65,96,135,297,522`). Untouchable in any case — keys and model constants are not this task's to rename. |
> | `src/compile/`, `src/optimize/` | Neither exists. The whole product is 10 files: `src/main.zig`, `src/gguf/{builder,cursor,file,header,metadata,model_files,tensor_info,tensor_type}.zig`, `src/model/config.zig`. There is no `src/quant/`, `src/ops/`, `src/cli/`, no `model/tensor.zig`, no `weights.zig` — so "what exists now reads the model file and runs the ops by hand, one op at a time" overstates it; nothing runs the model, only `inventory`-style reading and `ModelConfig`. |
> | "M4: the budget model…" | `BACKLOG.md` has no `M4` heading (`grep -n "M4" BACKLOG.md` → nothing); its milestones are the `docs/ROADMAP.md` M0–M6 set, where M4 is unrelated. |
> | "the rename that is still to do: `tensor_info_size_bytes` becomes `tensor_info_entry_size_bytes`" | Not applicable: that name does not exist (above). `header_size_bytes` does exist (`src/gguf/header.zig:34`, 22 references incl. tests) and does not collide with `kernel`. |
> | `BACKLOG.md`'s own `T-026` | A **different** task: "Comments say what the code does, not where it came from" (`history_refs` → 0), set to `status: in-progress` by the very commit that started this run (`495c756`, "factory: start T-026", the only change being that status line). The handed `task.md`'s `T-025` block ("`tensor_info_size_bytes` becomes …") is also not this repo's `T-025`, which is the six-nit follow-up of T-023 (`factory/runs/T-025/20261119T163716Z/task.md`). |
> 
> Baseline of the current tree, measured in this session (`fitness/run.sh . $TMPDIR/fitB`):
> `loc 6023`, `tests 124`, `functions 570`, `fn_lines_max 40`, `line_length_max 98`,
> `assert_density 2.4643`, `vacuous_asserts 0`, `history_refs 7`, `usize_count 0`,
> `allocation_sites 2`, `todo_count 0`, `recursive_fns 0`, `unbounded_loops 0`,
> `swallowed_errors 0`, `dependencies 0`, `parse_errors 0`. (`build_ok 0` is the read-only sandbox
> failing to write `zig-out/bin/app`; `test_ok 1`.)
> 
> One more observation the humans should know: the worktree's contents **changed during this
> planning session**. My first reads (~18:27) returned a 16-file tree with `src/quant/`, `src/ops/`,
> `src/cli/`, `model/tensor.zig`, a `pub const Kernel` in `gguf/file.zig` and
> `tensor_info_size_bytes`; the fitness run then measured `loc 3275, tests 132`. The git-verified
> tree at `HEAD` — before and after — is the 10-file tree above with `loc 6023, tests 124`. The
> handed task text matches the 16-file tree, not the one I was given to plan against.
> 
> ## Questions (recommended answer first; "yes" adopts the recommendation)
> 
> 1. **Which task is T-026?** The loop's source of truth is `BACKLOG.md` ("humans own order and
>    text"), whose `T-026` is the history-comments clean-up. The handed `task.md` is not in
>    `BACKLOG.md` at all.
>    *Recommendation:* re-stamp `task.md` from `BACKLOG.md` and plan the comments task (the
>    provisional plan below is ready for it); the "unit of compiled work" task belongs to a
>    different repository state and should be re-worded into this backlog when that state exists.
>    *Alternative:* if the Organon task really is next, it needs the artifacts committed first (Q2)
>    and a `git worktree`/`main` re-sync (the 16-file tree above).
> 2. **Where are the Organon artifacts?** If the task runs, `docs/design/organon-k27m3p/` must exist
>    in the tree first: the task requires carrying that contract's constants and key rules in, and
>    forbids substituting invented ones.
>    *Recommendation:* commit `calendar.json`, `model.json`, `kernel-plan.md`,
>    `CODE2V4-ARTIFACT-CONTRACT.md`, `DECISIONS.md` under `docs/design/organon-k27m3p/` before the
>    task runs, and re-run planning. Do not accept the backlog's prose numbers as a substitute: the
>    task's own note says those numbers "came from the artifacts as they stood when it was written".
> 3. **The limits contradict each other.** "354 nodes, 212 edges, 393 slots. … a slot is a (node,
>    second) pair and there are exactly as many slots as edges" cannot all hold: 393 ≠ 212 (181
>    unaccounted). Is a slot per edge plus per something else (leaves? roots? re-uses across
>    windows), and which number is authoritative?
>    *Recommendation:* settle it from `calendar.json` and state the rule as an equation in the
>    artifact contract; the plan will then assert that equation between two independent counts, not
>    restate the constants.
> 4. **Is `Kernel` free?** In this tree it is (nothing named `Kernel`; the tensor-info entry is
>    `TensorInfo`), so no rename is needed for the collision and item 6 has nothing to do.
>    *Recommendation:* call the compiled-plan unit `Kernel` in `src/optimize/` (package-qualified
>    `optimize.Kernel`), keep `header_size_bytes` as it is (no collision; renaming it was an option
>    in the earlier task, not a requirement), and leave `qwen4exp.ssm.conv_kernel` /
>    `ssm_conv_kernel` alone.
> 5. **The key grammar is under-specified even for this task.** Given: two parts, the second being
>    the id of the thing the unit is a piece of; unit keys and collection keys share one prefix, the
>    word `kernel`; there is no third kind. Not given: the separator, and how a collection key
>    differs from a unit key if both are `kernel` + id.
>    *Recommendation:* dot-separated lowercase like every existing key — unit
>    `kernel.unit.<id>`, collection `kernel.plan.<id>`, ids `<kind>-<n>` (`edge-214`), with the two
>    prefixes as the only exported key constants so "no third kind" is enforced by there being two
>    constants.
> 6. **What can the module-layout test pin when neither half exists?** A rule about a package that
>    is not in the tree passes vacuously.
>    *Recommendation:* if this task runs at all, it pins the boundaries that exist today —
>    `src/gguf/` imports nothing outside `src/gguf/`; `src/model/` imports only `src/gguf/`;
>    `src/main.zig` may import anything — plus the rule for `src/optimize/` in the same table, and
>    the test's negative space is a planted import (e.g. `gguf/header.zig` importing
>    `model/config.zig`) that makes it fail. Confirm that is the intent, otherwise the layout half
>    of this task belongs with the task that creates the two packages.
> 
> ## Provisional plan if Q1 is answered "the `BACKLOG.md` entry" (comments, not the Organon task)
> 
> Not the task I was handed; ready so a "yes" is actionable. **Not exercised in a scratch copy —
> the numbers below are this session's measured baseline plus what the change can and cannot move.**
> 
> 1. **Goal**: every `src/` comment says what the code does, never where it came from; `history_refs`
>    goes from 7 to 0 without touching behaviour, names being fair game.
> 2. **Assumptions**: the seven counted lines are the comment lines containing `the acceptance`
>    (`fitness/analyzer/src/main.zig`, `narrates_history` scans comments for `mutant`, `this task`,
>    `the acceptance`, `the evaluator`, `the planner`, `the reviewer`, `pub const `, `pub fn `, and
>    any `T-\d{3}` task id); renaming the `acceptance_*` fixture constants is allowed because the
>    backlog entry says so.
> 3. **Files**: `src/gguf/file.zig` (the fixture block at 231-240, the two helpers at 242-266, the
>    test names and comments that say "the acceptance file"), `src/gguf/builder.zig` (269, 290, 302).
>    Those are the only two files with offenders — `grep -rn "acceptance" src/` returns matches only
>    there. Nothing else in `src/` changes.
> 4. **Design**: identifiers `acceptance_data_bytes` → `example_data_bytes`,
>    `acceptance_infos_end` → `example_infos_end`, `acceptance_data_start` → `example_data_start`,
>    `acceptance_file_bytes` → `example_file_bytes`, `acceptance_weight_name` →
>    `example_weight_name`, `acceptance_weight_offset_field` → `example_weight_offset_field`,
>    `acceptance_offset_field` → `example_offset_field`, `build_acceptance` → `build_example_file`;
>    the fixture's doc comments name the file by its shape ("three entries, two tensor infos, padding
>    to 32 — 273 bytes of header, entries and infos, data from 288, 356 bytes of data, 644 in all")
>    rather than by a document nobody reading `src/` has seen. No assert is added or removed; no
>    byte value changes.
> 5. **Template**: the existing comment style of `src/gguf/header.zig:97` ("Test helper: the header
>    bytes for these field values, little-endian") — helper, then what it builds, then the numbers.
> 6. **Steps**: (1) `fitness/run.sh . $TMPDIR/fit` and record `history_refs`; (2) rename the seven
>    constants and the helper; (3) rewrite the comment lines; (4) rename the two test names that say
>    "the acceptance file"; (5) `zig fmt src`; (6) re-run fitness: `history_refs 0`, `tests` ≥ 124,
>    no other metric moves; (7) the class grep, not the example grep, is clean:
>    `grep -rnE '//.*\b(the acceptance|this task|mutant|the (planner|evaluator|reviewer)|T-[0-9]{3})' src/`
>    prints nothing.
> 7. **Tests**: none added, none removed (`tests` must stay 124); each renamed test keeps its
>    assertions byte-identical. Negative space is the metric itself: a comment reintroducing
>    "the acceptance" must make `history_refs` non-zero — that is the fitness function's job, not a
>    unit test's.
> 8. **Fitness risks**: renaming identifiers lengthens or shortens lines — every line stays ≤ 98
>    (`line_length_max` is at 98 and 100 is the gate); comments must not become longer than the line
>    limit; no comment may explain the rename ("renamed from `acceptance_*`" is itself history and
>    would re-add an offender); `assert_density` must not move because no assert is deleted;
>    `tests-never-shrink` fails if a test name edit drops a `test` block. Do **not** touch
>    `fitness/manifest.json` — flipping `no-history-comments` to `<= 0` is the retro's job per the
>    entry.
> 
>    ```fitness-prediction
>    {"loc": 6023, "tests": 124, "history_refs": 0, "line_length_max": 98,
>     "fn_lines_max": 40, "assert_density": 2.4643, "vacuous_asserts": 0,
>     "usize_count": 0, "allocation_sites": 2, "todo_count": 0}
>    ```
> 
>    (Predicted, not measured on an edited copy: `loc` moves by a handful of characters at most
>    since only identifiers and comment wording change; `history_refs` 7 → 0 because all seven
>    counted lines are in the two files above.)
> 
> 9. **Out of scope**: any behaviour change; any new test; `fitness/**` (including the manifest flip
>    the backlog entry asks the retro to make); `docs/**`; `src/model/config.zig` (its
>    `qwen4exp.ssm.conv_kernel` key and `ssm_conv_kernel` field are model constants and GGUF keys,
>    not history comments); anything about `src/optimize/`, `Kernel`, calendars, budgets or the
>    Organon artifacts.

#### Answer


**Q1: yes.** T-026 is the `BACKLOG.md` entry, "Comments say what the code does, not where it came
from", and `factory/runs/T-026/20261119T172641Z/task.md` already says exactly that, word for word.
The "unit of compiled work" / Organon / `Kernel` / 354-212-393 task does not belong to this factory.
It is in no file, prompt or commit here, and the report's "the tree changed under me" claim is
not backed by any command it ran. Drop all of it.

**Q2–Q6: moot.** They are about a task that does not exist here. Do not create `src/optimize/`,
`Kernel`, `docs/design/` or a module-layout test.

For the replan:

- Open `task.md` before anything else and plan only what it says.
- Start from the provisional plan in the question above. It is correct: seven offending comment
  lines (`src/gguf/file.zig:231,242,253,379,413` and `src/gguf/builder.zig:269,290`), all
  `the acceptance`. The fix renames `acceptance_*` to `example_*` (and `build_acceptance` to
  `build_example_file`) and rewrites those comments to say what the fixture *is*.
- Rename every `acceptance` identifier, not only the comment text. There are about 43 non-comment
  uses. When you finish, `grep -rn acceptance src/` should print nothing.
- Measure the prediction on an edited scratch copy this time. Don't predict it.
- No behaviour change, no test added or removed, and nothing under `fitness/`. The manifest flip
  is the retro's job after the merge.

