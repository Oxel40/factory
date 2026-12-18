# Lessons

Principles distilled from the retros. Each is here because breaking it cost a round more than
once; a task id names the run journal (`factory/runs/<task>/`) that shows the failure. Add a
lesson only as a principle with one short example. A rule a gate already enforces does not
belong here, and when the same lesson fails three times, propose a gate instead of a longer
paragraph.

## All roles

### Zig 0.17
- When unsure of a std API, grep the standard library (`zig env` prints `std_dir`); guessed
  signatures cost rounds:
  - `**` array repeat is gone: use `@splat`. `std.BoundedArray` is gone: `std.fmt.bufPrint`
    returns the written slice.
  - `@typeInfo` tags are lowercase (`.int`); `@"struct"` and `@"enum"` give
    `field_names`/`field_values`, not `.fields`.
  - `+` and `*` trap on overflow. `for (a..b)` panics when `a > b`, and its capture is `usize`.
  - `extern "c" fn expf` binds to compiler_rt's musl port, not libm: prove which object a sweep's
    reference symbol lives in (`dladdr`), or it compares a function with itself (T-131).
  - `zig build test --summary all` prints `X/X tests passed` only when the tests ran: read the exit
    code, and compare X with the base across a move (`tests` counts blocks statically, T-132).
- Zig compiles only what is referenced: a declaration nothing calls is never compiled or tested
  (T-018), and every mutant planted on its lines survives (T-101: 18 of round 1's 27). Anchor code
  whose caller comes later with `_ = &f;` in the file's `comptime` block.

### Comments
- Fewer comments, each one true: a doc comment says what a declaration is for, a line comment the
  non-obvious *why*; the cheapest true comment is the one not written.
- Ported code names its source **file and function** once, in the doc comment, never a line number
  (`ops.cpp:3960` goes stale: the most common wrong fact in reviews). `grep -rn` each symbol
  name **and its file** there first (T-098's `ggml_sign` is `ggml_sgn`; T-145 cited
  `build_conv_state_at` of `qwen4exp.cpp`, absent from that checkout).
- A number, count, bit pattern, quantifier (`every`, `both`, `only`), order or comparison in a
  comment is pasted from a command that measured it, or left out. What a *variant* would answer comes
  from planting it, never from arithmetic (T-098, T-128, T-135). A
  rewritten comment is a new claim, keeping a base sentence true of only some inputs (T-114) or
  paraphrasing a checked one (T-100). A claim about a *distant* function, or a doc comment naming a
  caller, is read from `grep -rn <fn> src/`, or goes (T-135; T-145's only nit: a `zero_state` sentence
  naming a caller its own deviation deleted). A refusal's reason must hold for every input that
  reaches it; the plan's own cases routed to that error are the list (T-144's `PositionOutOfOrder`
  reason, false for the rewind).
- A `path:N` in a **string literal** is data, not a comment: the needle tables of
  `tests/golden/*_test.zig` pin the generated `ops/README.md`, deleting one
  is invisible to every gate (T-115, T-116), and one a generator stops printing fails the test
  that greps it (T-129).

### Asserts
- An assert pins something independent: name the edit above that would make it
  fire, or delete it. Never write one to reach the 2.0 density.
- The analyzer's own flags miss loop bounds and an unreachable precondition: put a relation between
  constants in `comptime { … }`.
- An assert on a value a caller can hand over turns a documented error into a panic: a `pub fn`
  that re-checks what `parse` guaranteed returns an error, with a test (T-007).
- In a test the independent thing is the fixture: assert its shape, write its keys as literal
  strings (not the constants the code reads), and prefill output with a value the code cannot
  produce (an all-ones NaN) so an unwritten slot cannot match by luck.

### Tests that kill mutants
- Every claim needs an input that tells it apart from its mutant. For a bound: a value on each
  side and one *at* it, written as a literal, never `limit + 1` (a limit mutant moves both).
- A chain of n guards needs n−1 inputs each tripping two adjacent guards and expecting the earlier
  one's error; likewise a validator answering an enum of verdicts (T-095).
- Two same-typed arguments need a fixture where they differ and one where *swapping* them answers
  differently (T-102: a capture list repeating an id). A first-winner scan needs a tie at the winner;
  zero and one their own cases; every header field a non-zero, asymmetric value.
- A tolerance is pinned to the measured worst by equality, not slack (T-082).
- An arithmetic order (association, where a scale applies) is pinned only by an input whose bits
  differ between the orders: find it by planting the other order. Powers of two hide it, and no
  mutant operator reassociates (T-087, T-098).
- A value no input distinguishes pins nothing: perturb a fixture parameter; if nothing moves,
  pin it to the artifact's own record. An "absent" sentinel (`head_count == 0`) needs a fixture
  setting the fields it skips (T-119).
- The tool plants nothing inside `test` bodies, `comptime` blocks, `/// Test helper` bodies,
  `assert(` lines, or a **string literal**. An index or threshold inside a test assert, a comparison
  helper every check routes through, and every literal the code only *reports* (a name per guard, a
  needle per message) need a pin of their own, so a green kill count says nothing: one input per entry
  that can reach it, and record the entries no input can (T-061, T-080). `call-swap` reverts `expf(x)`
  to `@exp(x)`, and survived a fixture answering the same bits either way (T-131, T-158); no operator
  touches a float constant.
- A harness proves nothing until an input reaches what it guards; copy a harness's refusal tests
  too. A fuzz run pastes its `Coverage:` line and pins each unit with a counter
  asserted `> 0` (T-054: green at 1.19%). Break the input of a shell-computed number and show the run
  stop.

### Facts
- A fact is measured in this session, never recalled: this repo from `git ls-files`, the file at
  the task base, the reference by grepping it, the real model from `app inspect`, a tool by running
  it. Write `not run` rather than an unmeasured number, and test a `not run` before writing one: a
  blocked knob is not a blocked measurement (T-105 cold pass: `/proc/sys/vm/drop_caches` is root-only,
  `posix_fadvise(DONTNEED)` is not); a gate row printing `-` is unmeasured; the table's `previous`
  column is not this round's value (T-158). A bound quoted from a document is in that document, or
  it does not exist (T-105 invented "the task's 0.01 relative and 0.1 nats", in no file). What a
  compiler *does* at an optimize level is a tool fact too: plant the alternative and run it
  (T-111: LLVM folds `@exp` of a load).
- Reconcile the counts your own command printed: a bounded window says nothing past it, and a
  negative from one is not a fact (T-114: an 8 MiB scan of an 83 GB shard).
- Anything handed over is a claim you now author: another role's nit, a stopped attempt's product
  diff. Measure it before it ships: T-139 blocked twice over a nit's "200 ulp vs the C libm's 800",
  measured 100 by the next task; T-105's resumed branch shipped four false claims in inherited hunks.

## Planner
- Everything the plan dictates is pasted output: literals, sizes, bit patterns, counts, paths,
  the base hash (`git rev-parse --short HEAD`) and the `fitness-prediction` block, taken from the
  scratch copy, after the last patch. Never retype a paste (T-120's §6 named a base hash no tree
  holds).
- Give each fact one owner: the fence owns the code; §4 and §7 name it, not restate it.
  Dictate an index as arithmetic, not a second literal.
- Nothing declared may be inert: every constant, alias and `fn` in a fence is read by code below
  it (`zig ast-check` parses, never compiles: T-101's fence held a fixture builder no test called).
- A §8 row that orders an existing test extended names the fixture that extension needs, grepped
  for at the base (T-101 needed a model image the tree lacked).
- Never dictate text a gate's grep rejects. A gate already failing at the base is a §8 finding to
  name, not unrelated files to rewrite (T-158: 17 citation names, root moved).
- After appendices are applied, `HEAD` is the changed tree: every "before"
  command names the task base hash (T-067).
- A sweep is defined by its class: run the gate's own grep over the whole tree, and rule every number,
  name and citation in a stopped attempt's hunks; the task's list and the claims you remember are
  where to start, not the set (T-096, T-105).
- In a split or move, `diff` each fence against the base text it replaces and read every hunk that
  is not a move (T-120 reworded a comment it must carry; T-115's sweep fence *is* the
  product). Before §9, grep the tree for names the change removes or re-points, and always
  allow appending to `tests/equivalent_mutants.jsonl`.

## Implementer
- Write every test §Tests names before reporting. Run the mutation pass your prompt shows once, over
  every named file against the task base; `analyzer --mutants <file>` gives one file's reach.
- Never background a long command and poll it with `sleep`: the idle watchdog stops you at 900 s
  with nothing reported. Run it in the foreground with a `timeout`
  *under* 900 s and a surviving `$TMPDIR` cache dir, so a cut build resumes. A longer `timeout` is
  self-inflicted (T-111); a pass that dies is re-run, not wrapped (T-098).
- Claim an equivalent mutant by appending to `tests/equivalent_mutants.jsonl` (`cat >>`), never by
  rewriting it (T-106). Every fact in the claim's reason, your Deviations and your summary comes from
  a command you ran (T-145's summary invented a `state[7]` move its diff does not hold).
- A move is proven by a diff, not by reading: each moved declaration's base text against the new
  file, `pub` and the qualification stripped; what is left is your Deviations
  (T-157: 380 lines moved, 2 changed). `Files changed` is `git diff --name-only <base>` plus new
  files, and every name in `Concerns` is grepped in the tree.

## Evaluator
- Read `round-N/fitness.json`'s Mutation section first: test-only, declaration-only and move diffs
  plant little, so plant what the tool cannot reach — a flipped golden byte, a neutered
  comparison helper, swapped offsets.
- Every survivor gets a verdict: a missing test (name the input that kills it) or an equivalent
  mutant (why no test can tell).
- Judge comments by volume as well as truth: a line-number citation, narration of what the code
  does, or an unmeasured number is a nit; deleting the comment is a valid fix.
