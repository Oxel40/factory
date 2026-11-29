# Lessons

Principles distilled from the retros. Each is here because breaking it cost a round more than
once; a task id names the run journal (`factory/runs/<task>/`) that shows the failure. Add a
lesson only as a principle with one short example. A rule a gate already enforces does not
belong here, and when the same lesson fails three times, propose a gate instead of a longer
paragraph.

## All roles

### Zig 0.17
- When unsure of a std API, grep the standard library (`zig env` prints `std_dir`). Guessed
  signatures cost whole rounds. Known traps:
  - `**` array repeat is gone: use `@splat`. `std.BoundedArray` is gone: `std.fmt.bufPrint`
    returns the written slice.
  - `@typeInfo` tags are lowercase (`.int`); `@"struct"` and `@"enum"` give
    `field_names`/`field_values`, not `.fields`.
  - `+` and `*` trap on overflow. `for (a..b)` panics when `a > b`, and its capture is `usize`.
  - `std.mem.readInt`/`writeInt` take `*const [N]u8`: slice with `raw[0..N]`.
  - At container scope write `comptime { assert(x); }`.
  - `zig fmt` wraps nothing: keep lines at 98 columns by hand and give a long call's arguments
    named locals.
  - `zig build test` can print `failed command: …` and still exit 0; a passing run prints `N/N
    steps succeeded` with no test counts, and a cached run prints nothing. Read the exit code; use
    a fresh `ZIG_LOCAL_CACHE_DIR` for the log.
- Zig compiles only what is referenced: a `pub fn` with no caller is never compiled or tested
  (T-018). Anchor code whose caller comes later with `_ = &f;` in the file's `comptime` block,
  with the reason, and delete the anchor when the caller lands. Never as `test { _ = &f; }`.

### Comments
- Fewer comments, each one true. TigerStyle: a doc comment on each public declaration says what
  it is for; a line comment explains a non-obvious *why*. Do not narrate the code or the
  reference line by line. Every comment is a claim a reviewer must verify, and the cheapest true
  comment is the one not written.
- Ported code names its source **file and function** once, in the doc comment:
  `Ported from ggml-cpu/ops.cpp, ggml_compute_forward_rms_norm_f32.` Never a line number
  (`ops.cpp:3960`): line numbers go stale and were the most common wrong fact in every review.
  `grep -rn` each symbol name in the reference checkout first (T-098 shipped `ggml_sign`; it is
  `ggml_sgn`).
- A number, count, bit pattern, quantifier (`every`, `both`, `only`), order or comparison in a
  comment is pasted from a command that measured it (a layering claim from the order in
  `fitness/analyzer/src/layers.zig`), or left out. What a *variant* of the code would answer
  is measured by planting the variant and running it, never by arithmetic (T-098: both roles got
  it wrong; T-128 shipped `validate refuses that first`, true of the two PLE counts alone). A
  rewritten comment is a new claim; keep a base comment that is still true as it is, and check that
  it is (T-114, round 1: copied base text `the blk.N.ple_* tensors are hc_dim wide`, false for
  `ple_value.weight`).
- A `path:N` inside a **string literal** is data, not a comment: the needle tables of
  `tests/golden/*_test.zig` pin the generated `ops/README.md` sentence by sentence, so deleting one
  is invisible to every gate (T-115: 11 of 24; T-116: 3 of 13; `line_citations` counts them with the
  prose ones). One direction only: a citation a generator stops printing fails the test that greps
  the README, so never call that pin unguarded (T-129).

### Asserts
- An assert pins something independent: name the edit to the lines above that would make it
  fire, or delete it. Never write one to reach the 2.0 density.
- Shapes the vacuous gate cannot see: a guard restated a few lines up, a fact the loop bounds
  give, a length assert on a `*const [N]T`, a precondition no input can reach. A relation between
  constants or fixed sizes goes in `comptime { … }`.
- An assert on a value a caller can hand over turns a documented error into a panic: a `pub fn`
  that re-checks what `parse` guaranteed returns an error, with a test (T-007).
- In a test the independent thing is the fixture: assert its shape, write its keys as literal
  strings (not the constants the code reads), and prefill output with a value the code cannot
  produce (an all-ones NaN) so an unwritten slot cannot match by luck.

### Tests that kill mutants
- Every claim needs an input that tells it apart from its mutant. For a bound: a value on each
  side and one *at* it, written as a literal, never `limit + 1` (a limit mutant moves both).
- A chain of n guards needs n−1 inputs that each trip two adjacent guards and expect the earlier
  one's error; the same for a validator that answers an enum of verdicts (T-095).
- Two same-typed arguments need a fixture where they differ; symmetric counts need fixtures in
  both orders; a first-winner scan needs a tie at the winner; zero and one get their own cases;
  every header field gets a non-zero, asymmetric value.
- A tolerance set to the measured worst is pinned by equality, not by a slack bound (T-082).
- An arithmetic order (association, where a scale applies) is pinned only by an input whose bits
  differ between the orders: find it by planting the other order. Powers of two hide it, and no
  mutant operator reassociates (T-087, T-098).
- A value no input distinguishes pins nothing: perturb a fixture parameter, and if nothing moves,
  pin it to the artifact's own record. A sentinel that means "absent" (`head_count == 0`) needs a
  fixture that sets the fields it skips (T-119: nothing said whether a zero-count block with both
  factors set was accepted or refused).
- The tool plants nothing inside `test` bodies, `comptime` blocks, `/// Test helper` bodies,
  `assert(` lines, or a **string literal**. An index or threshold inside a test assert, a comparison
  helper every check routes through, and every literal the code only *reports* (a name per guard, a
  needle per message) need a pin of their own, so a green `27 of 27 killed` says nothing about them:
  one input per entry that can reach it, and record the entries no input can (T-061, T-080; T-128
  added 28 quantity names and pinned 4, so swapping two adjacent ones failed no test).
- A harness proves nothing until an input is shown reaching what it guards. Copy a harness's
  refusal tests along with its shape. A fuzz run pastes its `Coverage:` line and pins each unit
  with a counter asserted `> 0` (T-054: green at 1.19% coverage). A number a shell computes is
  checked by breaking its input and showing the run stop.

### Facts
- A fact is measured in this session, never recalled: about this repo from `git ls-files` and the
  file at the task base; about the reference by grepping it; about the real model from
  `app inspect`; about a tool by running it and pasting its output. Write `not run` rather than
  report a measurement you did not take. What a compiler *does* at an optimize level is a tool fact
  too: plant the alternative and run it (T-111: LLVM constant-folds `@exp` of an `@embedFile`d load).
- A read of a bounded window says nothing about bytes past it, and a negative from one is not a
  fact. Reconcile the counts your own command printed: T-114 round 2 wrote `key absent from the real
  file` over an `n_kv=67` header whose 8 MiB scan of an 83 GB shard read 44 entries, the key sitting
  at byte 10 946 006.

## Planner
- Everything the plan dictates is pasted output: literals, sizes, bit patterns, counts, paths,
  the base hash (`git rev-parse --short HEAD`) and the `fitness-prediction` block, taken from the
  scratch copy that holds every appendix, after the last patch. Never retype a paste: T-120's
  §6 step 8 named `88280945`, no object in the repository, where the base was `88a6744`.
- Give each fact one owner. The appendix fence owns the code; §4 and §7 name it and do not
  restate it. Dictate an index as arithmetic, not as a second literal.
- Nothing declared may be inert: every constant and alias in a fence is read by code below it.
- Never dictate text a gate's grep rejects (`fitness/manifest.json` patterns and §7's greps).
- After the orchestrator applies the appendices, `HEAD` is the changed tree: every "before"
  command names the task base hash (T-067).
- A sweep is defined by its class: run the gate's own grep, or a grep of the shape, over the whole
  tree and rule every hit. A list in the task is where to start, not the set (T-096).
- In a split or move, `diff` each fence against the base text it replaces and read every hunk that
  is not a move: T-120's fence reworded a comment it was told to carry and left a `// test-only:` line
  above a live import; in a sweep the fence *is* the product, and
  T-115's three false kept sentences were reworded base text inside its fences. Before writing §9,
  grep the whole tree
  for names the change removes or re-points, and always allow appending to
  `tests/equivalent_mutants.jsonl`.

## Implementer
- Write every test §Tests names before reporting. Run the mutation pass your prompt shows once, as
  one call over all named files against the task base. `analyzer --mutants <file>` gives one
  file's reach in seconds.
- Never background a long command and poll it with `sleep` (`nohup`, `tmux`, a `seq` loop): the
  idle watchdog stops you at 900 s with nothing reported. Run it in the foreground with a `timeout`
  *under* that 900 s and a `$TMPDIR` cache dir that survives, so a cut build resumes where it
  stopped; a longer `timeout` is a self-inflicted stall (T-111's planner ran `timeout 1800 zig build
  test -Doptimize=ReleaseFast` and died idle at 900 s with no plan). A pass that dies is re-run, not
  wrapped (T-098).
- Claim an equivalent mutant by appending to `tests/equivalent_mutants.jsonl` (`cat >>`), never by
  rewriting it (T-106). Every fact in the claim's reason, and every number in your Deviations,
  comes from a command you ran.

## Evaluator
- Read the Mutation section of `round-N/fitness.json` first. Test-only, declaration-only and move
  diffs plant little or nothing, so plant what the tool cannot reach: a flipped golden byte, a
  deleted comparison, a neutered comparison helper, a deleted `_ = @import` registration, swapped
  offsets.
- Every survivor gets a verdict: a missing test (name the input that kills it) or an equivalent
  mutant (why no test can tell).
- Judge comments by volume as well as truth: a line-number citation, narration of what the code
  plainly does, or an unmeasured number is a nit, and deleting the comment is a valid fix.
