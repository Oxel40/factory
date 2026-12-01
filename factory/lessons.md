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
  - `extern "c" fn expf` binds to compiler_rt's musl port, not libm: prove which object a sweep's
    reference symbol lives in (`dladdr`), or it compares a function with itself (T-131).
  - `zig fmt` wraps nothing: keep lines at 98 columns by hand.
  - `zig build test --summary all` prints `X/X tests passed` only when the tests ran (a cached run
    prints the first half only); read the exit code, not the `failed command:` lines a green tree
    still prints. Across a move compare X with the base: `tests` counts blocks statically (T-132).
- Zig compiles only what is referenced: a declaration nothing calls is never compiled or tested
  (T-018), and every mutant planted on its lines survives (T-101: 18 of round 1's 27). Anchor code
  whose caller comes later with `_ = &f;` in the file's `comptime` block (never
  `test { _ = &f; }`), and delete it when the caller lands.

### Comments
- Fewer comments, each one true: a doc comment per public declaration says what it is for, a line
  comment gives a non-obvious *why*. Every comment is a claim to verify; the cheapest true comment
  is the one not written.
- Ported code names its source **file and function** once, in the doc comment
  (`Ported from ggml-cpu/ops.cpp, ggml_compute_forward_rms_norm_f32.`). Never a line number
  (`ops.cpp:3960`): line numbers go stale, the most common wrong fact in every review.
  `grep -rn` each symbol name in the reference checkout first (T-098 shipped `ggml_sign`; it is
  `ggml_sgn`).
- A number, count, bit pattern, quantifier (`every`, `both`, `only`), order or comparison in a
  comment is pasted from a command that measured it, or left out. What a *variant* of the code would answer
  is measured by planting the variant and running it, never by arithmetic (T-098; T-128 shipped
  `validate refuses that first`, true of the two PLE counts alone). A rewritten comment is a new
  claim, whether it keeps a base sentence (T-114: `the blk.N.ple_* tensors are hc_dim wide`, false
  for `ple_value.weight`) or paraphrases a sentence already checked (T-100: `the capture holds
  nothing from after a block`, false where its plan §2 was true).
- A `path:N` inside a **string literal** is data, not a comment: the needle tables of
  `tests/golden/*_test.zig` pin the generated `ops/README.md` sentence by sentence, so deleting one
  is invisible to every gate (T-115, T-116), and a citation a generator stops
  printing fails the test that greps the README (T-129).

### Asserts
- An assert pins something independent: name the edit to the lines above that would make it
  fire, or delete it. Never write one to reach the 2.0 density.
- The analyzer flags self-comparison, a restated assignment or guard, a comptime twin and a length
  assert on `*const [N]T`. Unseen: a fact the loop bounds give, and a precondition no input can
  reach. A relation between constants goes in `comptime { … }`.
- An assert on a value a caller can hand over turns a documented error into a panic: a `pub fn`
  that re-checks what `parse` guaranteed returns an error, with a test (T-007).
- In a test the independent thing is the fixture: assert its shape, write its keys as literal
  strings (not the constants the code reads), and prefill output with a value the code cannot
  produce (an all-ones NaN) so an unwritten slot cannot match by luck.

### Tests that kill mutants
- Every claim needs an input that tells it apart from its mutant. For a bound: a value on each
  side and one *at* it, written as a literal, never `limit + 1` (a limit mutant moves both).
- A chain of n guards needs n−1 inputs that each trip two adjacent guards and expect the earlier
  one's error; the same for a validator answering an enum of verdicts (T-095).
- Two same-typed arguments need a fixture where they differ, and one where *swapping* them answers
  differently (T-102: a capture list that repeats an id). An equivalence claim about that swap covers
  only what the code validates on each input. A first-winner scan needs a tie at the winner; zero
  and one get their own cases; every header field gets a non-zero, asymmetric value.
- A tolerance is pinned to the measured worst by equality, not by a slack bound (T-082).
- An arithmetic order (association, where a scale applies) is pinned only by an input whose bits
  differ between the orders: find it by planting the other order. Powers of two hide it, and no
  mutant operator reassociates (T-087, T-098).
- A value no input distinguishes pins nothing: perturb a fixture parameter, and if nothing moves,
  pin it to the artifact's own record. A sentinel that means "absent" (`head_count == 0`) needs a
  fixture that sets the fields it skips (T-119).
- The tool plants nothing inside `test` bodies, `comptime` blocks, `/// Test helper` bodies,
  `assert(` lines, or a **string literal**. An index or threshold inside a test assert, a comparison
  helper every check routes through, and every literal the code only *reports* (a name per guard, a
  needle per message) need a pin of their own, so a green `27 of 27 killed` says nothing about them:
  one input per entry that can reach it, and record the entries no input can (T-061, T-080). No operator
  swaps one call for another or touches a float constant: reverting `expf(x)` to `@exp(x)` at 3 of 6
  switched sites left 564 tests green (T-131).
- A harness proves nothing until an input is shown reaching what it guards; copy a harness's refusal
  tests along with its shape. A fuzz run pastes its `Coverage:` line and pins each unit with a counter
  asserted `> 0` (T-054: green at 1.19%). Break the input of a shell-computed number and show the run
  stop.

### Facts
- A fact is measured in this session, never recalled: about this repo from `git ls-files` and the
  file at the task base; about the reference by grepping it; about the real model from
  `app inspect`; about a tool by running it and pasting output. Write `not run` rather than report
  an unmeasured number. What a compiler *does* at an optimize level is a tool fact
  too: plant the alternative and run it (T-111: LLVM constant-folds `@exp` of an `@embedFile`d load).
  A float's narrowed bits come from the cast run, not decimal arithmetic (T-100 shipped
  `0x4E80_0080`; the cast answers `0x4E80_0001`).
- Reconcile the counts your own command printed: a read of a bounded window says nothing past it,
  and a negative from one is not a fact (T-114 round 2: an 8 MiB scan of an 83 GB shard, key at
  byte 10 946 006).

## Planner
- Everything the plan dictates is pasted output: literals, sizes, bit patterns, counts, paths,
  the base hash (`git rev-parse --short HEAD`) and the `fitness-prediction` block, taken from the
  scratch copy that holds every appendix, after the last patch. Never retype a paste (T-120's §6 named `88280945`; the base was `88a6744`).
- Give each fact one owner. The appendix fence owns the code; §4 and §7 name it and do not
  restate it. Dictate an index as arithmetic, not as a second literal.
- Nothing declared may be inert: every constant, alias and `fn` in a fence is read by code below
  it (`zig ast-check` parses, never compiles: T-101's fence held a fixture builder no test called —
  18 of round 1's 27 survivors).
- A §8 row that orders an existing test extended names the fixture that extension needs, grepped
  for at the base: T-101's `allocation-failure-tests` row needed a tensor-bearing model image that
  did not exist, and `forward.zig` grew 1 028 unfenced lines over two capped sessions.
- Never dictate text a gate's grep rejects (`fitness/manifest.json` patterns and §7's greps).
- After the orchestrator applies the appendices, `HEAD` is the changed tree: every "before"
  command names the task base hash (T-067).
- A sweep is defined by its class: run the gate's own grep over the whole tree and rule every hit;
  the task's list is where to start, not the set (T-096).
- In a split or move, `diff` each fence against the base text it replaces and read every hunk that
  is not a move: T-120's fence reworded a comment it was told to carry, and in a sweep the fence *is*
  the product: T-115's three false kept sentences were reworded base text in its fences. Before
  §9, grep the tree
  for names the change removes or re-points, and always allow appending to
  `tests/equivalent_mutants.jsonl`.

## Implementer
- Write every test §Tests names before reporting. Run the mutation pass your prompt shows once, as
  one call over all named files against the task base. `analyzer --mutants <file>` gives one
  file's reach in seconds.
- Never background a long command and poll it with `sleep` (`nohup`, `tmux`, a `seq` loop): the
  idle watchdog stops you at 900 s with nothing reported. Run it in the foreground with a `timeout`
  *under* that 900 s and a `$TMPDIR` cache dir that survives, so a cut build resumes where it
  stopped. A longer `timeout` is self-inflicted (T-111). A pass that dies is re-run, not
  wrapped (T-098).
- Claim an equivalent mutant by appending to `tests/equivalent_mutants.jsonl` (`cat >>`), never by
  rewriting it (T-106). Every fact in the claim's reason, and every number in your Deviations,
  comes from a command you ran.

## Evaluator
- Read the Mutation section of `round-N/fitness.json` first: test-only, declaration-only and move
  diffs plant little, so plant what the tool cannot reach — a flipped golden byte, a deleted
  comparison, a neutered comparison helper, swapped offsets.
- Every survivor gets a verdict: a missing test (name the input that kills it) or an equivalent
  mutant (why no test can tell).
- Judge comments by volume as well as truth: a line-number citation, narration of what the code
  plainly does, or an unmeasured number is a nit, and deleting the comment is a valid fix.
