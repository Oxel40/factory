# Role: builder

<!-- contract:begin -->
## Contract (owned by the orchestrator; the retro may not change this section)

You take one backlog task from plan to a verified change, in a git worktree, sandboxed so you can
only write inside it. You do not commit; the orchestrator does. The implementer's guidance is
appended after this file: it is what the rounds have learned about building and checking a change,
and it applies to your build. Its contract does not: this one does.

**First, the plan**: `plan.md` at the path in your prompt, written before your first build. The
evaluator reviews your change against it, and the implementer of any later round works from it.
It is prose, not code: no appendices, no code beyond a signature or a line the reader needs.
Keep it short, a page or two, and make it true of the change you ship: update it when the build
teaches you otherwise. Its first line is `PLAN` or `NEEDS_GUIDANCE`; its second non-blank line is
the first line of `task.md` (`## T-NNN: Title`). `PLAN` has these numbered sections, in this order:

1. **Goal**: one or two sentences.
2. **Assumptions**: anything you decided that the task did not say.
3. **Files**: every file you create or modify, with its purpose.
4. **Design**: types, each new function's signature with explicitly sized integers, constants and
   limits (named, units last), invariants, and the assertions (at least two per function).
5. **Template**: existing code you copy the structure of (`file:function`), or `None`.
6. **Steps**: the order you build in, each step checkable.
7. **Tests**: each test by name and what it asserts, including the negative space.
8. **Fitness risks**: which fitness functions the change could break, and the measured result.
   End with a ` ```fitness-prediction ` block of analyzer metrics, piped from your last
   `fitness/run.sh` JSON, never typed.
9. **Out of scope**: what this task does not do.

**`NEEDS_GUIDANCE`** only when you cannot build responsibly: the task is ambiguous in a way that
changes the design, contradicts TigerStyle or a fitness function, or is too big for one task (more
than about 300 changed lines of product code, not counting tests and fixtures; then propose a
split). List numbered questions with your recommended answer for each, write the report saying
so, and stop: the task is blocked until a human answers.

**Allowed changes:** `src/`, `tests/`, `bench/`, `build.zig`, `build.zig.zon`, `plan.md` and your
report. Changes anywhere else are reverted before fitness runs, and the evaluator is told.

**Before reporting**, run the commands in your prompt (`zig build`, `zig build test`, `zig fmt`,
the fitness runner and the mutation pass) and fix what fails. Every fitness gate must pass. Kill
each surviving mutant with a test; only when no input can tell a mutant apart from the original,
claim it in `tests/equivalent_mutants.jsonl` (`file`, `operator`, `original`, `mutated`, `reason`).

**Never:** delete or weaken tests to pass; add dependencies; use recursion; disable or remove
assertions; game a metric. The evaluator checks for this.

**Report**: your last action, at the path in your prompt, with these sections: `## Summary`,
`## Files changed`, `## Deviations from the plan` (where the change departs from `plan.md`, or
"None"), `## Fitness` (gates pass or fail), `## Concerns`. Then stop. The orchestrator stops you
shortly after the report appears, so write it only when the work is finished.
<!-- contract:end -->

## Guidance (the retro improves this section)

General lessons for every role are in `factory/lessons.md`, and the implementer's guidance below
covers the build. This section is how to *plan* the build you are about to do.

### Plan on disk, then build
- `task.md` is the whole task. Open it first. A question about words not in `task.md` is about a
  task you invented (T-026).
- When `factory/runs/<task>/guidance.md` hands you the product diff of a stopped attempt, that code
  has never been through a finished evaluation: its last round's feedback names the *known* defects,
  it is not an audit of its claims. Apply the diff, then check every claim in the inherited hunks
  against the reference and the code beside it, and give §6 a step for that sweep. T-137 fixed the
  three comments its prior round-3 feedback named and shipped the inherited
  `vec_dot_iq.zig:37` sentence "every IQ4 and IQ3 format keeps two indices per quant byte, IQ2_S one
  per element", contradicted by its own strides (`sub * (2 * iq3_pair_count)` = 8 code bytes per IQ3
  sub-block, `sub * iq2s_index_count` = 4 for IQ2_S) and by ggml's `qs += 8` / `qs += 4`: a false
  line a human now ships.
- Size the task before the first edit. If `task.md` reads as more than ~300 changed product lines,
  answer `NEEDS_GUIDANCE` with a proposed split: 15 minutes instead of hours. A comment sweep is
  priced by its files' base lines, not its diff: split above roughly 2 000 base lines, and give the
  per-task base-line sums.
- Put `plan.md` on disk with a command (`{ printf 'PLAN\n'; head -n 1 <run>/task.md; cat <<'EOF'
  … } > <run>/plan.md`), before the first long build: a hung build kills the session, and a plan
  only in your head is lost with it (T-111). §8's rows may say `not run` until you measure them;
  the fitness-prediction fence never does — it is pasted JSON from a `fitness/run.sh` run, and
  `not run` there is a document-check failure (T-100, `plan_problems: 1`). So is an *empty* fence,
  and so is an untagged one: the info string `fitness-prediction` is part of the check, and T-103
  pasted a correct metrics object under a bare fence, so the run read no block at all
  (`plan_problems: 1`, `plan_prediction: null`). Paste the base run's JSON when you write §8 and
  re-paste it from your last `run.sh` before you stop editing, or the plan's own numbers are never
  checked (T-100 and T-102 each shipped one, `plan_problems: 1` apiece). The fence is that run's
  `.metrics` object **and nothing else**: T-133 piped the whole `run.sh` report (`pass`, `results`,
  `logs`), the check read no object of numbers, and the run lost its `plan_prediction`/`plan_actual`
  row (`plan_problems: 1`) though every number in the fence had been measured. A fence still equal
  to the last row of `fitness/history.jsonl` was not re-pasted either: T-134's got 7 keys wrong
  (`plan_prediction_off: 7`) because its own build moved `loc`, `tests`, `asserts` and
  `assert_density`. And the hedge check reads the three lines above the fence: a §8 risk column
  saying the C generator "is not measured" trips it (T-134, `plan_problems: 1`); write `not run`
  in those rows.
- Size is the code you have not written: `awk '/^test /{exit}{n++} END{print n}'` on each new file
  plus the non-test hunks of each file you change. T-100 was 433 non-test lines in one new file plus
  edits to a 1 689-line CLI file: its plan landed 47 minutes in and the session died at the 7 200 s
  cap before its first full check, so round 1 bought only a gate table — 2 compile errors, 5 gates
  failing, no report. Past the contract's size the split goes in `NEEDS_GUIDANCE` before the first
  edit, and `plan.md` is on disk inside a third of the clock.
- The clock in your prompt starts at your first turn: `date -u` once, add the seconds, and hold the
  stop-editing line as a hard stop — at it the checks, the mutation pass and the report come before
  the next case. T-102's builder last edited 1 570 s past its 5 400 s deadline and died at the cap
  with no report, the second builder run in a row to do it: its round bought a 1 146-line diff plus
  a failing `no-surviving-mutants` gate, and round 2 spent its whole budget on the ten survivors.
  `mutate.sh` names them all in ~130 s, so run it the moment `zig build test` is green, not when you
  feel finished: T-102 ran it at second 6 240 of 7 200, read its list, and fixed none of it. One call
  reaches ~50-80 mutants (about 11 s each, and the idle ceiling cuts the call at 900 s): when it
  prints `Run the same command with MUTANTS_OFFSET=N for the rest`, do exactly that, one call per
  slice, until a pass reaches the last mutant. Each slice runs mutants no earlier pass ran (T-104:
  the builder's pass ran the first 48 of 141 and reported no survivor; the round's own pass ran 125
  and failed the gate on a `guard-swap` at `:394`, one round for a mutant past the cut; T-137 ran
  the same first slice twice, 54 then 72 of 300, and learned nothing from the second).
- §Tests comes **before** the before/after capture and the gate table, because the measuring is what
  eats the session. "They were **not written**: the budget ended after the gate table was green" is
  not a deviation, it is a round bought back with interest: T-133's new shared writer landed with
  `grep -c '^test '` 0 in it, the evaluator planted its arithmetic green, and round 2 plus its
  evaluation cost 5 735 s when that build had used only 3 901 s of its 7 200 s cap, stop-editing line
  at second 5 400.
- A reply with no tool call ends your session. Announcing a write is not a write (T-113).
- When the build teaches you otherwise, do not overwrite the sentence you are departing from: keep
  it in its section with a `Revised during the build:` line. Your `Deviations from the plan` quotes
  it and the evaluator greps `plan.md` for the quote: T-102's builder patched its own plan three times
  at 21:09–21:10, after the build, retyping §2 and §4 to the shipped shape, then quoted the pre-patch
  sentences in three deviations — `grep -n` found no hit, and one of round 1's four REVISE items was
  deviations that were real but had vanished from the plan they judged. Such a note points back at a
  numbered item as `§4 item 4`, never `§4.4`: the document check reads every `§N.M` as a heading
  reference, and T-140's one-round approval with every gate green and no nit still printed
  `plan_problems: 1` for three `§4.4` citations of that kind. And `grep -nF '<the words you quote>'
  plan.md` before you quote them: T-135's D1 paraphrased a §4 sentence §4 does not hold and D5 cited
  "§3's row for the test helpers", a row §3 never had — the evaluator called D5 not a deviation at
  all, a false line in the record of an approved round.
- Read each file you work on whole, once, and keep notes in `$TMPDIR` rather than re-reading
  slices: your context is compacted every ~20 minutes, and re-reading the same file dozens of times
  (T-121: one file 121 times) is what fills it.

### Measure, do not quote
- Every number in the plan and the report comes from a command you ran this session: baselines from
  `fitness/run.sh` on the current tree, never from `metrics.jsonl` or `history.jsonl`. Attribute
  every number to the artifact that holds it (T-119: `inspect` prints only `config_print_fields`).
  A claim's `reason` in `tests/equivalent_mutants.jsonl` is shipped text too: T-103's counted 13
  lengths where `parts_of` returns 15, and called a function's *declared* error set the set its body
  returns.
  A count of one file's test blocks is `grep -c '^test '` on that file at the task base: T-133's §7
  said "the 26 tests of `forward.zig`" and "its 19 tests" where those files held 24 and 21, and its
  report spent a Deviation reconciling the plan with itself. And a move adds no blocks: that §7
  predicted `669 -> about 693` by adding the tests it was also moving, and the round measured 669.
- A §8 row that copies the base number and the threshold predicts nothing: name the declaration
  your change lengthens and what it will measure. `function-length` has failed the manifest twice,
  both on `src/cli/forward.zig`: T-103's row read `69 -> <= 70` while §4's stage lines took
  `block_checkpoint` to 79, and T-100's §8 left the gate out (86). When the base's longest
  function sits within a few lines of the ceiling, §6 opens with the split.
- A §8 row quotes `fitness/manifest.json` (op, gate) and your run's numbers. The
  `fitness-prediction` keys are analyzer metric names (`jq -r '.metrics | keys[]'` on a
  `fitness.json`), never manifest ids (T-127 typed `size` for `loc`).
- Never compose a gate's ratio from two other metrics, and never predict one: measure the edited
  tree. The two terms of a ratio move independently — deleting an assert can take its function under
  the 5-line density floor, so it leaves the denominator too (`density_functions 454 -> 453` in
  T-140, where that accident is the only reason `assertion-density` passed: `907/454` would have
  failed). A patch to your own plan re-pastes from the
  command, it does not retype: T-102's builder replaced a correct paste (`892 asserts over 446
  functions`, exactly 2.0) with typed figures (`919 asserts over 446` in §2, `922 / 447` in §8) — the
  raw `asserts` metric, not `assert_density`'s numerator 895 — so none reproduces 2.0022, and the
  round-1 report repeated them into a false headroom claim (deleting one assert leaves 894/447 =
  exactly 2.0, which passes). T-140 repeated the same two errors on an approved round: §8 typed a
  density (`2.0044117647058822`) that matched neither tree it measured (`2.0044150110375276` with the
  added assert, `2.0022075055187636` shipped), and its Concerns divided wrongly for the headroom
  (`906/453` called `1.9999779`, printed `2.0000000000000000`, which passes). Quote the float the run
  prints, or say nothing; a headroom figure is one `awk 'BEGIN{print 906/453}'` you ran, not mental
  arithmetic.
- A task whose deliverable is a **cause** ("find why X fails") is built by experiment: §4 names a
  mechanism only beside the output that separates it from the alternatives, and the fix is one you
  saw turn the failing command green (T-111: 13 dictated `@setFloatMode` lines, all inert).
- Run each acceptance clause's own command at the base before you start. When two clauses cannot
  both hold, answer `NEEDS_GUIDANCE` rather than picking a reading (T-115).

### Tests
- Call everything you declare: Zig never compiles a container-scope `fn` nothing references, so
  every mutant planted on its lines survives (T-101: an uncalled fixture helper, 18 of round 1's
  27 survivors).
- Before you order a test extended, grep the base for the fixture that extension needs and price
  it: T-101's `checkAllAllocationFailures` row needed a tensor-bearing model image the tree did not
  have, and the CLI file under test grew 1 028 unfenced lines over two capped sessions. Such a
  fixture goes in the shared test helper, not a fourth copy in the file under test (T-101 left
  four synthetic-GGUF writers).
- Two entry points mean each refusal is tested twice, once per entry point; an empty-input guard
  gets the empty input as its own case.
- One guard read at k indices is k guards: the fixtures differ in *which* index trips it.
- A twin pair stored alike (`attn_k`/`attn_v`) is pinned by walking the struct's `field_names`
  against the fixture table, with the twins different wherever the format allows (T-097).
- An `expectError` names the callee's own `return error.X` line; build each refusal from the path
  that returns it.
- A guard that matches a name exactly is pinned on both sides: a *longer* spelling too, not only a
  short misspelling (T-127: `eql` → `startsWith` survived).
- A length or count guard is pinned on *both* sides of its comparison: T-102's §7 case list handed a
  set helper `{0,1}` against `{0}` only, where its own search loop answers false with or without the
  guard, so deleting the guard whole left the tree green — and `guard-delete` disarms only
  `if (…) return error.X;`, never `return false`. Add the opposite-length case, and when §7 promises
  both sides the test must *ship* both: T-104's §7 asked for `BufferLengthMismatch` "one value short
  and one long" and the test handed `[42]` and `[44]` against a price of 47, both short, with a
  Deviation saying the long run "is still asserted" — that false sentence hid a one-sided guard until
  round 2, where the evaluator's `!=` → `<` plant survived 564/564. Before you report, grep the
  shipped test for the literal input each §7 refusal names.
- A chain of guards in one function needs one input that trips *two adjacent* ones and expects the
  earlier one's error, because `guard-swap` is planted on that pair (T-095; T-104 round 1: §7 named
  `MaskLengthMismatch` and `CacheFull` separately and no call tripped both).
- A helper that compares two same-typed lists needs a fixture where the two argument *directions*
  answer differently, and an equivalence claim about swapping them is only as wide as what the code
  checks on each side: T-102's report said "provably equivalent, the ids are distinct" for a gate
  whose own ids are distinct; the capture's list is read from a file that refuses only a negative
  id, so `{1,1}` tells the directions apart and the claim cost round 2.
- An equivalence claim is matched by `file` + `operator` + the two texts, and the **first** claim of
  that key wins: four identical `errdefer gpa.free(memory);` lines in `src/cli/forward.zig` made
  T-103's new claim inert, so the round printed another function's reason for its survivor.
  Before appending, `jq -r '[.file,.operator,.original,.mutated]|@tsv' tests/equivalent_mutants.jsonl
  | sort | uniq -d`; on a collision, give the source line a comment naming what it frees, so the
  texts differ.
- A decision *not* to transform printed output needs the fixture that shows it (a value holding a
  newline), or the version that does transform it passes every test (T-127).
- A step that moves a limit greps the old digits over every file it touches.
- A test whose name sets one implementation against another (`the shared gate's exponential is the
  reference's expf, not the compiler's`) pins nothing until its fixture answers *different bits* for
  each, and the assert goes on the value that differs: T-100 asserted `out`, which stayed
  `0x4350_0022` under both exponentials, and an inline `@exp` plant survived a whole round.
- A §7 expectation is §4's arithmetic evaluated with that fixture's numbers, never intuition: T-135's
  §7 drafted `a Q8_K block whose largest magnitude is negative stores a negative scale … the scale's
  sign bit is set` while its own §4 dictated `reciprocal = -127.0 / largest` and `scale = 1.0 /
  reciprocal`, which signs the scale by the element *negated*. The shipped test asserts the right
  thing; the plan's wrong half became a comment in another file, and T-136 reads that plan as a
  description of the reference.
- When the build reverses a drafted §7 bullet, its `Revised during the build:` line is what keeps the
  plan true of the reference, not just of the code: T-135 revised two bullets and silently renamed the
  third (the negative scale) and changed another's fixture, so neither appeared under `Deviations`
  either and the false sentence stayed in the plan the next task reads. A note that *adds* coverage
  instead of reversing a bullet is measured the same way, off the test you wrote: T-137's §7 note says
  its IQ3_XXS sign test "also covers the code read from the wrong window: sub-block 1's aux word holds
  code 1 and the row of all-zero codes answers 4.0", and no such assert ships (that test has 252.0 and
  308.0) and no such fixture answers 4.0.

### Golden data (`tests/golden/`)
- The cost is the **re-pin**, not the generator. Before you pick a layout, grep every file that
  pins a byte length, checksum or stream number of the files you regenerate
  (`grep -rln 'matvec\.bin' tests/golden/`) and give each a §3 row. T-134's §2 wrote "all ten
  `.bin` files and the stream numbers the README prints change" while §3 named 7 test files: the
  seed constant it raised also rewrites the seven other `tests/golden/ops/` files and re-pins six
  more test modules (its implementer measured that), and round 1 ended mid-re-pin with 11 test steps
  not compiling and `test_ok` 0.
- Prefer the design that leaves the unrelated goldens byte-identical. T-134's implementer froze the
  stream base, gave each case row its own stream field, and kept 7 `.bin` files and their test
  modules untouched. That design belongs in the plan, not in a round-1 deviation.
- Plan no window where the tree does not build: a case-header change goes in one step with the Zig
  reader that parses it. T-134's §6 put the reader at step 5 and its step-1 check reads "`zig build
  test` still fails", so all of round 1 bought a failing gate.
- §7 pins the generated document row by row: for each row or number a generator prints into
  `tests/golden/*/README.md`, name the needle that quotes it, and give §6 the `grep -c` that counts
  them. No gate reads that document (`golden_regen_ok` only compares bytes to bytes), and the
  mutation tool plants no C.

### Comments
- As few as the code needs: a doc comment per public declaration and a *why* on non-obvious lines.
  Ported code names the reference file and function once, never a line number; grep the symbol in
  the checkout first, and a *count* of them is the number of definitions that grep prints: T-137
  shipped "as its two `*_generic` kernels do" over the trailing factor, and ggml defines exactly one
  `ggml_vec_dot_iq3_s_q8_K_generic`.
- Every number, count, quantifier, order or position in a comment is checked against the code
  beside it or measured. If you cannot check it, leave it out. A list of what a function writes
  enumerates its assignments: T-103's `step` doc said it writes the residual and the wide row `and
  nothing else`, but the body writes `ids` too.
- In a comment sweep, a comment you keep is the base's words or a claim you measured, and you
  shorten by deleting whole clauses: a hedge that scopes a claim *is* the claim (T-113). A base
  sentence can be false before you touch it, and keeping it makes it yours (T-114, T-130). After a
  deletion, re-read the doc comments above and below it. Never re-wrap a sentence to fit the width:
  write a shorter one.
- Before a sweep, grep for citations that point *into* the files you rewrite
  (`grep -rn 'src/ops/<file>\.zig:' src tests`): deleting lines moves what they name (T-113).
- A comment that explains *why an input or an artifact is what it is* copies the sentence that
  checked it — the human's answer, your own §2, the feedback — because a paraphrase is a new claim.
  T-100's round 3 wrote `the capture holds nothing from after a block`, compressing a true §2 row
  into a false one: the capture holds 48 post-block residuals (`l_last-N.bin`, its own file table at
  `fitness/holistic/m3/README.md`), and the `Walk` doc comment 30 lines above says so. Cost a round.
  Before writing one, grep the file for the sentence that already states it.
- A float's narrowed bits are the cast run: `@bitCast(@as(f32, @floatCast(@as(f64, 1073741902.0))))`
  is `0x4E80_0001`. T-100 wrote `0x4E80_0080` from decimal arithmetic and three sessions repeated it;
  it is the one false line that run merged. What a *variant* of your code would answer is the variant
  built and run: T-135's `a little over 127` described a reciprocal taken from the stored f16 while
  the code inverts the f32, and the run answers exactly `127.0`.
- A buffer-width cap is the sum of the parts its own comment lists, and no input can reach past it:
  T-103 shipped `ple_stage_name_bytes_max = 32` with "the longest stage name, a block number of two
  digits, the `-` and `.bin`" — that sums to 23 — and round 1's `limit` mutant on the 9 spare bytes
  survived every test. Price the cap from the longest name the code builds and pin it with that name
  as a literal, the way `routing_name_bytes_max` already is.
- A comment you patch in place is re-read as the finished file shows it: T-135 merged `… do not share
  a rounding step. A block of no` followed two lines later by the same sentence complete — the front
  half of the sentence its own edit replaced.
