# Retro — T-031 (Dequantize Q8_0 and Q2_0), attempt 20261119T234014Z

## Outcome

Approved in one round: every gate passed first time and the tool killed 15 of 15 planted mutants
(plus the evaluator's 18 hand-planted ones, 17 killed and 1 invalid), so no survivor needed a
verdict. The plan's `fitness-prediction` was right on 12 of 13 numbers (`loc` 7454 predicted, 7450
measured). The only defects were in the plan's *prose*: a byte offset in §4.7 that contradicted the
plan's own passing scratch test, and a false superlative in a dictated comment; the implementer
caught both, deviated, and the evaluator confirmed each deviation.

## What went well

- The plan was built before it was written: the scratch tree held the whole deliverable, ran green,
  and every metric in §8 came off it. That is why the round needed no revision.
- The implementer did not just copy the plan: it noticed that §7's "every element of `out` is
  written" assertions were luck-dependent with a zero-filled buffer and added the `unwritten` NaN
  sentinel in both files. The evaluator credited that as the thing making those assertions real.
- Guard order was pinned before it was questioned: the 33/35 and 17/19 `SizeMismatch` cases make the
  size-before-dispatch claim testable, and the evaluator's arm-swap and deleted-check mutants showed
  why (the swap panics the row asserts rather than returning an error).
- Both the evaluator and the implementer reported mutation counts only from runs in their own session
  and stated which mutants were invalid rather than counting them as kills.

## What went wrong

1. **§4.7's byte offset contradicted the plan's own code.** The prose said block 1's scale sits at
   bytes `19..20`; block 1 starts at byte 18, and the same paragraph's `blocks[20] = 0x03` and
   element-64 `= +4` only work if the scale is at 18 and 19. The scratch test passed, so the *code*
   was right and only the dictated prose was wrong. Root cause: the plan dictated each fixture index
   twice — once in code the scratch run measured, once in prose nobody measured — and §2's blanket
   claim "every bit pattern, byte offset and count below is output pasted from that tree" covered the
   code and let the prose go unchecked. The implementer lost time working out which of the two was
   authoritative. The earlier lesson about hand arithmetic did not catch this because the number was
   not hand-computed, it was *re-narrated*.
2. **A dictated comment ranked one thing over a set it never enumerated.** `// wide enough for one
   block of the widest block format` on `var values: [64]f32` — the widest block in the tree is Q6_K
   at 256 elements, a fact §4.1 of the same plan had just quoted from `tensor_type.zig`. Same root
   cause as the recurring comment defects (T-025, T-028): a claim asserted in prose that no gate and
   no compile checks, and a superlative invites it because it names no comparison set.
3. **A green test run is loud.** The two corrupt-input golden tests print every mismatch they expect;
   with five goldens now, `zig build test` exited 0 while writing ~81 `sample N element M: expected
   …` lines to stderr. The implementer spent part of its report attributing them and filed a Concern
   that was not a defect. This is the second task (T-030, then T-031) where the same noise cost
   effort; the existing lesson only tells agents to read the exit code, which is true but does not
   make the noise cheap to ignore.
4. **The mutation operators cannot reach the bugs that matter for a quant port.** All 16 generated
   mutants were token flips; stride, scale endianness, per-block-vs-per-row state and the two
   dispatch arms are outside them, so the evaluator hand-planted 18 and the implementer 13. One hand
   mutant was invalid because deleting the size check left `expected_bytes` unused, and `limit` never
   touched the block strides because it only fires on `pub const`. Not a mistake this round — but the
   coverage of every future quant task depends on one agent thinking of each mutant by hand.
5. The `unwritten` constant sits at container scope in two product files and is read only by their
   tests, which drew a nit. The convention that fixes it (`/// Test helper:`, the marker the analyzer
   and `mutate.sh` already skip, used throughout `src/gguf/`) was nowhere the implementer would read.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (All roles, assert bullet) | A "every element of `out` is written" claim must judge a buffer prefilled with a value the code cannot produce (`const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));`), and such a test-only constant carries `/// Test helper:`. Under `@splat(0)`/`undefined` an unwritten slot agrees by luck. | A test that passes because the buffer was already the expected value; and an unmarked test-only const in product code (this round's nit). |
| `factory/lessons.md` (Planner, numbers bullet) | A number the scratch *code* already fixes must still be *pasted*, not restated in prose, and a dictated index is written as its arithmetic (`block * block_bytes + scale_bytes`): two owners of one offset, only the code is measured. | §4.7's `0x4000 at 19..20` clashing with the plan's own passing test and `blocks[20] = 0x03`; the implementer arbitrating between two plan statements. |
| `factory/lessons.md` (Planner, comment bullet) | Added the fourth comment-defect shape: a superlative must name the set it ranks and the two numbers that decide it, read from the table that holds them (`tensor_type.zig` prices Q6_K at 256 elements). | `// wide enough for one block of the widest block format` on a `[64]f32` — the false-comment class that has now cost two comment-only tasks. |
| `factory/lessons.md` (pruning) | Merged and tightened four existing lessons (caller-handover asserts, sweep tasks, copied harness guards, every-claim) so the file stays inside its hard limit at 149 lines. | Lesson file drift past 150 lines. |
| `fitness/manifest.json` | **No change.** Every threshold with slack is `"fixed": true` (function length, line length, assertion density), and `mutation-score` is not ready to gate: T-030's pass left a survivor and the metric is unset when the diff touches no plantable `src/` token. | A ratchet that turns a style limit into a target, or a gate that fails on an unmeasured metric. |
| `factory/agents/*.md` | No change — the three fixes are lessons, and every role reads `factory/lessons.md`. | Duplicated rules in two places. |

## Proposals

1. **Backlog task: silence the corrupt-input golden tests.** Give
   `tests/golden/dequantize_test.zig:compare_sample` a `quiet: bool` (true for the flipped-value and
   flipped-block tests, which assert only that *some* value disagrees) so a green `zig build test`
   writes no `sample N element M:` lines. Two tasks (T-030, T-031) have now lost effort attributing
   ~81 expected-mismatch lines that a passing run prints; the retro may not edit `tests/`.
2. **Factory tooling: extend the mutation operators** (`fitness/analyzer/src/mutants.zig`) to the
   bug classes the quant ports actually risk: `limit` on non-`pub` file-scope `const` (the block
   strides 34 and 18 were unplantable), `.little` ↔ `.big` in `readInt`/`writeInt`, and hoisting a
   per-block value out of the block loop. Also make `guard-delete` delete the computation that feeds
   the guard, or the mutant fails to compile and tests nothing — this round's deleted size check left
   `expected_bytes` unused and counted as invalid. Today each evaluator covers these by hand
   (18 planted this round, 13 by the implementer), so coverage is whatever one agent thinks of.
3. **New measurement, if 1 is not wanted:** count container-scope declarations in a file's product
   section that only its own tests read and whose doc comment lacks `Test helper:` (the analyzer
   already knows that marker for the product/test split and for mutant eligibility), as a hard-zero
   gate next to `no-history-comments`.
