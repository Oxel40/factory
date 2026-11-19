VERDICT: REVISE

The code is right: all nine vacuous asserts are gone and their replacements fire, both alias
blocks are gone with `recursive_fns` still 0, `open`/`close` are still analyzed without the
anchor, the shard-loop rewrite is behaviour-identical, and no test moved. What is unfinished is
the task's third bullet — history in `src/` comments. Nine comments still narrate the review
process (the mutation tool) or point at an external task document, and `docs/TIGER_STYLE.md`
forbids both by name: "no task ids, review rounds, **mutants** or retro history in `src/`". The
plan's §4.5 table simply does not list them (its check was the `T-[0-9]{3}` grep, which cannot
see them), so this is a plan gap as much as an implementation gap — fix the code and the plan's
check.

1. `src/gguf/tensor_info.zig:640` — "Without this case **a mutant** that deleted the guard
   outright would return a wrapped total instead." Mutation-tool narrative, not the code as it
   is. Keep the reason, drop the tool: "Without this case a guard that wrapped the total instead
   of refusing it would pass."
2. `src/model/config.zig:626` — "…which is **the mutant** this test exists to kill." Same class.
   "…a guard weakened to `value <= 0` refuses every one of the four zeros below, which is what
   these four pin." (This file is off-limits in plan §3/§9 only because that plan's grep came
   back clean; the task's bullet covers it. Touch comments here, nothing else.)
3. `src/gguf/header.zig:210` — "A **`limit` mutant** moves a constant
   (`pub const tensor_count_max: u64 = 4096` becoming 4097) and every test that reads the
   constant follows it". Two problems: the operator name is review history, and quoting the
   constant's source line goes stale the moment the constant is edited. Say: "Moving one of the
   constants moves every test that reads it; only a literal number pins where the limit sits."
4. `src/gguf/model_files.zig:8` and `:11` — "Two rules **the task** leaves to this file" and
   "because **the task** names no error for that disagreement". "the task" is a veiled task id;
   name the thing that owns the rule: "Two rules this file owns" / "because `docs/GGUF.md` names
   no error for that disagreement, and inventing one would add a rule the format does not have".
5. `src/model/config.zig:78` and `:223`, `src/gguf/builder.zig:237`, `src/main.zig:85` — four
   more veiled task references: "the three relations **the task** names" (twice; say "`validate`
   checks"), "the two count asserts are **the task's** promise that `init` was told the truth"
   (say "the caller's promise"), "**the task** prescribes an exit status for it" (say
   "`usage`'s answer is `exit_status_usage`, not a failure to report"). Comments only; the
   implementer flagged these two under Concerns and asked — this is the answer: they go.
   Same class at `src/model/config.zig:347` ("this task holds one") and `:372` ("no config key
   of this task holds an array") — say what holds one: `Config`, or `from_metadata`.
   For round 2's check use `grep -rnE '\bmutants?\b|\btask\b' src` (prints nothing — 11 lines
   today), not only the `T-[0-9]{3}` grep; the task text's examples are a class, not a list.

Nothing else to change: do not re-touch the asserts, aliases, the `open` loop, the anchor, or
`main`'s position — they are correct as they stand, and a round spent re-verifying them is
wasted. Stay comment-only; `zig build test` must stay green with `tests` 123.

## What I verified this session (do not redo)

- Plan conformance: every §6 step present; exactly the 8 planned files changed; `build.zig`,
  `build.zig.zon`, `src/gguf/cursor.zig`, `src/model/config.zig` untouched; `tests` 123 with the
  one allowed `builder.zig` rename; no function split, no new alias or anchor, no added assert
  that restates a guard. The rewording at `model_files.zig:114` ("counted, not derived") is
  beyond §4.5's table but named in the task text — correct call, not scope creep.
- `grep -rnE 'T-[0-9]{3}' src` → nothing; `parse_header|parse_tensor_info|find_tensor_info|
  find_tensor_data|_ = &` → nothing; `path.len > 0` → nothing; `pub fn main` at line 66, above
  `Action` at 87; `zig fmt --check` clean; no line over 98.
- Anchor removal is safe (re-checked myself, not from the report): planting
  `const oops: u64 = nope.nope;` as the first line of `open` **and** of `close` in a scratch copy
  gives 2 compile errors under `zig build test`. Both bodies are still analyzed.
- `deinit`'s new preconditions are live, not inert: inverting `entries.len <=
  gguf_header.metadata_count_max` to `>=` panics the suite. Bounds are the right ones
  (`parse` sizes 1024 / 4096), and they read the lengths before either `free`.
- Range semantics of the rewritten loop: a standalone probe confirms `for (1..count)` runs zero
  times at `count == 1` and panics ("integer overflow") at `count == 0`; `split_count` refuses
  `count < 1`, so the panic is unreachable, exactly as the new comment states.
- Behaviour: base build (64c322e) and this build, run on the real 2-shard model, print
  byte-identical 41-line reports (`shard_count = 2`, `tensor_count = 1224`); the second-shard,
  missing-file, bare `app` and `inspect`-only paths give the same error and exit status (1, 1, 2,
  2) in both. `slot`/`number` and the alias removals are equivalent.

## Mutation (run in this session)

`FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh . "$TMPDIR/mutation" 64c322edd94f` → **3
planted, 0 killed, 0 invalid, 1 s** (the tool never touches `assert` lines or `test`/`comptime`
blocks, so the changed asserts generated nothing). Every survivor, with its verdict:

- `src/gguf/model_files.zig:290` arithmetic `slot + 1` → `slot - 1` — survived. Missing test is
  impossible here: nothing in the suite calls `open` (it mmaps real files, and no test reads a
  file). Equivalent-by-design, evidenced instead by the byte-identical CLI run above.
- `src/gguf/model_files.zig:290` operand `slot + 1` → `slot` — survived, same reason.
- `src/main.zig:70` negate `argv.len == 0` → `!=` — survived. Pre-existing line, moved by this
  diff, not introduced by it: only an empty argv reaching `main` can see it, and the suite tests
  `parse_args`, never `main`. Base and new both exit 2 with the usage line.

Hand-planted beyond the operators (this session): `for (1..count)` → `for (0..count)` in `open`
**survived** (same untestable-by-design verdict — the CLI run is the only check that sees it);
`assert(entries.len <= …)` → `>=` **killed** (suite panics); undeclared identifiers in `open` and
`close` **killed** at compile time (the anchor check).

## Nits (non-blocking)

- `deinit`'s preconditions are live but no test can tell them from a swapped limit
  (`tensor_count_max` 4096 vs `metadata_count_max` 1024, and every fixture holds ≤ 4 entries).
  Acceptable: same shape as the existing `find_tensor`'s
  `assert(files.shard_count <= shard_count_max)`.
- After §4.1(b), nothing pins `alignment_max == 4_096` any more — only the refused literal 4_097
  in the negative-space test bounds it from above. Conscious and correct (a constant against its
  own literal is exactly the flagged shape); recording it so nobody re-adds one.
- `src/gguf/file.zig` duplicate-keys test still spells `192` twice (`var buffer: [192 + data.len]`
  and `expectEqual(@as(u64, 192), file.data_start)`) while `second_offset` already names it.
- `tensor_info.zig` §4.1(f) is a strict improvement: the comptime assert now pins the same
  `exact_factor` the fixture's `dimensions` use, where before the literal in the assert and the
  constant in the fixture could drift apart.
