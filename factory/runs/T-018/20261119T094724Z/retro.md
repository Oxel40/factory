# Retro — T-018 Memory-map the model shards (20261119T094724Z)

## Outcome

Approved after 2 rounds. Round 1's `open`/`close`/`open_shard`/`split_count` were functionally
right — the implementer and evaluator both ran them against the real 83.6 GB model — but nothing in
the tree referenced them, so Zig never analyzed the 148 added lines: three planted errors in those
bodies left `zig build`, `zig build test` and all 17 fitness metrics green. Round 2 added the
anchor the evaluator measured (`_ = &open; _ = &close;` in the existing `comptime` block) plus three
nits; metrics landed on the plan's prediction (assert_density 2.5467 vs 2.55 predicted, from the one
deleted restatement assert).

## What went well

- Plan assumptions were measured, not assumed: `split.count` read off both real shards (type id 2 =
  uint16, value 2), and the evaluator corroborated it against the reference implementation
  (`gguf_set_val_u16`) — the format, not a lucky read of one file.
- The implementer did not accept a green build as proof: it compiled the file out of tree, ran the
  real model, leak-checked the failure path, and *reported* the unanchored-code problem under
  Concerns instead of shipping it silently.
- The evaluator converted a vague risk into a demonstrated failure (3 arity/field errors, all green)
  and prescribed a 4-line fix it had already measured — a one-item REVISE that round 2 closed
  exactly, then approved with 14/15 mutants killed in its own session.
- No path violations, no stalls, no timeouts; the plan prediction matched the measurement on every
  metric.

## What went wrong

1. **§8's "sketch applied and compiled … `fitness/run.sh` there" was vacuous.** The sketch's new
   functions were unreferenced in that scratch copy, so Zig's lazy analysis skipped their bodies: the
   sketch did **not** compile (a `for (2..(count + 1))` variable is `usize` in 0.17 and the plan fed
   it to a `u16` parameter), and every number measured there inherited the same vacuity. Why it
   happened: no signal in the factory separates *compiled* from *written* — `build_ok` is 1 whether
   or not the compiler read the new lines, so an unverified "it compiles" costs nothing to claim.
2. **The plan moved coverage to a later task without naming the interim anchor.** §7 deferred all
   behaviour to T-010's CLI (task-sanctioned) and named no test, so the implementer — correctly
   following §7 — added nothing, and nothing made the compiler read the code. An anchor is not a
   test; nobody knew that yet.
3. **Recurring shape, fifth time in nine tasks.** T-005 (wrong literals), T-007 (unpinned operands),
   T-008 (uncovered guard in a chain), T-009 (vacuous asserts), T-018 ("it compiles"): a plan claim
   that no measurement *in the plan* distinguished. Each cost exactly one round.

## Changes made

| File | Change | Failure it prevents |
|---|---|---|
| `factory/lessons.md` (All roles) | New lesson: Zig analyzes only what it references, so a `pub fn` nothing calls is never compiled; code whose caller comes later is anchored in the same change (`_ = &fn;` in the file's `comptime` block, deleted when the caller lands), and an anchor is not a test. Same rule applied to scratch copies: "the sketch compiles"/"metrics measured" are vacuous over unreferenced code. | The 148 green-but-unchecked lines, and any plan re-claiming a vacuous compile. |
| `factory/lessons.md` (Zig 0.17 gotchas) | `for (a..b) \|x\|` binds `x` as `usize` — `@intCast` before a `u16` parameter. | The plan's hard compile error, found only by an out-of-tree build. |
| `factory/agents/planner.md` (Guidance) | The scratch-copy bullet now requires *calling* the new functions (or `_ = &fn;`) before reporting "compiled"/measured metrics, and §4/§Steps must name the anchor when the product's caller arrives in a later task. | Plans whose §8 evidence proves nothing; unanchored code reaching round 1. |
| `factory/agents/evaluator.md` (Guidance) | New first check: plant a call-arity error in each new function's body; if `zig build test` stays green, the code is unanchored → REVISE with `_ = &fn;`, not a new test. | Ships code no gate reads; makes the mutation evidence downstream trustworthy. |
| `fitness/manifest.json` | Unchanged. No analyzer metric separates referenced from unreferenced code, and every non-fixed gate is already at 0 or `no_decrease`; the fixed style numbers are off-limits. | — |

## Proposals

1. **New fitness function: no unreferenced top-level declaration.** Needs analyzer work (outside the
   retro's reach): add a metric — say `unreferenced_fns`, top-level `pub fn`/`const` in `src/` that
   no other file in `src/` or `tests/` names — and gate it at `<= 0`. That is the durable form of
   this retro's lesson: today the only defense is prose plus an evaluator's arity probe, and the
   analyzer cannot currently tell "148 lines the compiler never read" from 148 live lines.
2. **T-010 acceptance line.** Its acceptance prints shard count and total tensor count; add each
   shard's **mapped byte length**. `.populate = false`, the read-only protection, and the
   unmap-before-close order are covered by no gate (the evaluator checked them by hand twice), and a
   per-shard length is what makes a future regression visible in a routine `zig build run` rather
   than in an evaluator's scratch session.
