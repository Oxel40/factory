# Retro for T-096: Model configuration for every layer

## Outcome

The planner ran out of wall clock twice and never created `plan.md`, so the task failed with 0 rounds:
2 × 5,400 s = 10,818 s of planner time for no plan, no `plan-attempt-1.md` to fall back on, and no
product line (`timeouts: 2`, `plan_problems: null`, `product_diff_lines: 0`). Both attempts spent the
whole budget *implementing* in `$TMPDIR` — attempt 2 grew `src/model/config.zig` from 912 to 1,951
lines, `src/cli/inspect.zig` 527 → 620 and `src/gguf/builder.zig` 549 → 606, 864 diff lines, and got
`zig build test` to 318/318 with every gate row green at 19:34 — sixteen minutes before the cap, when
it first started composing the plan.

## What went well

The scratch work itself was sound: the planner found that `qwen4exp.rope.dimension_sections` and
`ple.layers` are arrays the fixture writer cannot yet write, added `add_int_array` to
`src/gguf/builder.zig`, proved `fitness/holistic/inspect.expected` stays byte-identical, and read
Strata's `is_recr`/`is_ple` from the real metadata (`48` layers, attention at 3, 7, …, 47;
`attention.recurrent_layers` absent). Everything it needed to write the plan existed. It just was not
on disk.

## What went wrong

1. **The task is bigger than one planner attempt, and nothing in the run said so before minute 90.**
   `task.md` names ~20 new fields, three array keys, a new GGUF int-array writer, per-layer
   `is_recr`/`is_ple` predicates and tests for a 4- and an 8-layer config — over the contract's
   "~300 changed lines of product code" split signal, which is readable off `task.md` in two minutes,
   before a single scratch patch. The planner instead accepted the task and spent 3 hours proving it
   was too big. Why did it not take the `NEEDS_GUIDANCE` route its contract already offers? Because
   the split signal in the prompt is written as a property of a *prototype that grew past ~300 lines*
   — it can only fire after the work, at which point switching to a question buys nothing.
2. **The hidden coupling the task text does not name.** "`app inspect`'s output must not change"
   means four hand-pinned counts move with every new `Config` field: `assert(printed == 25)`
   (`src/cli/inspect.zig:143`), `assert(@typeInfo(Config).@"struct".field_names.len == 25)`
   (`src/model/config.zig:149`), `fixture_entry_count = 26` (`:333`) and the fixture byte map
   (attempt 2 moved its `1_184` to `1_632`); `print_config`'s `inline for` over field names had to be
   rewritten as an explicit list because `{d}` does not compile on `[4]u32`. That is a second task
   living inside the first.
3. **The seed-write lesson is keyed to an event that never fired.** The planner's rule says the plan
   write is "the first call after the scratch `run.sh` exits 0 and `zig build test` is green". On this
   task that happened at minute 74 of 90, so the rule produced no write at all — the fifth loss of a
   finished design to the cap after T-008, T-058, T-061 and T-086, and the first where the green event
   did arrive, too late. The clock half of the rule ("complete plan by the middle") was never applied.
4. **Context, not just time: each attempt compacted three times** (17:09, 17:32, 17:49; 18:34, 18:53,
   19:22). That is why attempt 2, handed the same `$TMPDIR` and a prompt telling it to "write the file
   first", spent its first 50 minutes re-deriving what attempt 1 had built and re-fixing gates.
   `TIMEOUT_PLANNER_S` (raised twice already, T-008 → 3600, T-033 → 5400) is not the binding limit;
   the session's context is, so more time would have bought more compactions, not a plan.
5. **The thin `assert_density` margin cost planner minutes too**: the scratch tree measured 1.9776
   (530 asserts / 268 functions) against the fixed floor of 2.0, and attempt 2 spent its last quarter
   hour pushing it to exactly 2.000 (534/267) — T-059 proposal 5's warning, now measured in planner
   wall clock, beside `usize_count`, `history_refs`, five > 100-column lines and a `zig fmt` reflow.
6. **The work is deleted.** `iterate.sh:190` runs `rm -rf "$AGENT_TMPDIR"` unconditionally, so when the
   human answers the open question file and T-096 is queued again, a ~1,000-line working implementation
   and its measurements no longer exist.

## Changes made

- `factory/agents/planner.md`, the "Wall clock, not difficulty, is what kills a plan" bullet: the
  midpoint plan write is now stated as **not conditional on the scratch tree** (the green-tree event
  never arrives on a task that does not fit the budget); the contract's ~300-line split signal must be
  read off `task.md` *before the first scratch patch*, with `NEEDS_GUIDANCE` proposing the split as the
  cheap answer; and a second `compaction` in a session is named as the same "this is too big" signal.
  Paid for by compressing the T-008/T-058/T-061/T-086 anecdotes into one parenthesised list — the file
  went from 9,098 to 9,036 words (cap 9,100). Prevents: another three-hour attempt that ends with
  nothing on disk, and a planner discovering the task's size only after building it.
- `factory/lessons.md`: no change (at its 150-line cap, and this is a planner-only rule).
- `fitness/manifest.json`: no change. No round reached fitness, so no metric was measured to ratchet on.

## Proposals

1. **Backlog: split T-096 into two tasks before it is queued again.** The open question file
   (`factory/questions/T-096.md`) is where the answer goes. Task A: the scalar hyperparameters as
   `Config` fields, read from the fixtures with a named error each, plus `layer_kind`/`injects_ple`
   and the 48-layer probe. Task B: the three array keys (`rope.dimension_sections`, `ple.layers`,
   `ple.head_offsets`) — which needs `add_int_array` in `src/gguf/builder.zig` — and the PLE table/row
   fields. `print_config`'s rewrite to an explicit list, `assert(printed == 25)`,
   `field_names.len == 25`, `fixture_entry_count` and the fixture byte map all move in whichever task
   first adds a field, and that coupling is a task of its own; consider a third task that makes those
   counts derived rather than hand-pinned, since M3 will add more fields. Precedent accepted twice:
   T-008 was split, and T-059 proposal 4 became T-077.
2. **Do not delete the planner's `$TMPDIR` when the plan phase fails, and record its path** in
   `orchestrator.md` and the question file. `iterate.sh:190` removes it on every path, so the re-run of
   T-096 starts from zero after 10,818 s had already produced a green 1,951-line `config.zig`, a green
   `inspect.expected` diff and the 48-layer probe. This *reuses* the mechanism that already keeps that
   tree across attempts (T-040 proposal 3, T-050's shared `AGENT_TMPDIR`); it adds no check.
3. **Record `compactions` per role in `factory/metrics.jsonl`**, counted from the session JSONL already
   written under `$FACTORY_STATE/sessions/<task>/`. Three per attempt is what separates "this task does
   not fit one session" from "this model is slow", and today the only trace is a retro reading the
   session by hand; T-061's failed attempt also ended in a compaction, so it is measured twice.
   `timeouts` alone called both of those a plain timeout.
