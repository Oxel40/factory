# Retro for T-160: Q8 activation quantizers: no panic on tiny or non-finite blocks

## Outcome

Approved in one round: every gate green at round 1, `plan_prediction_off: 0` (the builder pasted its
own `run.sh` object and it reproduced exactly), mutation 14 planted / 14 killed with `mutants_unrun: 0`,
and `app forward --check` byte-identical to the base. The whole signal is the evaluation's three
nits, all of which the orchestrator filed under T-090; one of them is a real test gap the mutation
pass could not see. 98 minutes wall clock (builder 3 889 s, evaluator 1 456 s, 352 product lines).

## What went well

- The plan measured instead of deriving: the degenerate fixtures' expected bytes came from a compiled
  copy of ggml's own `quantize_row_q8_0_ref` / `quantize_row_q8_K_ref` in `$TMPDIR`, which is how the
  builder caught its own false §7 literal (`0xCE7F_FFFF (measured)` → `0xFC01_0204`) and recorded the
  correction under `Revised during the build` where the evaluator could grep it.
- The three comptime asserts on the f16 bit patterns made one of the tool's own `limit` mutants fail
  to compile (`f16_top_exponent = 31745` → invalid), i.e. the constant is now unmutatable — the
  comptime-as-gate habit from `factory/lessons.md` paying for itself.
- The builder ran the mutation pass to the last mutant (`unrun: 0`, one slice) and re-ran it after its
  three `line-length` fixes, so the reported table was from after its last edit.
- The evaluator did not take the report's numbers: it re-measured every reference constant in the
  report (numpy f32→f16) and hand-planted seven mutants, which found the one thing no gate saw.

## What went wrong

- **A guard with an ORed condition got a straddling pair for one of its two comparisons.** The Q8_0
  guard is `stored_scale == 0 or stored_scale & f16_top_exponent == f16_top_exponent`; the lower side
  has `2^-24` quantized against `2^-25` zeroed, and Q8_K's reciprocal guard got `-4e-37`/`-3e-37`, but
  the upper side had one fixture at `floatMax` (far side, zeroed) and no neighbour. The plan covered it
  with prose — "the same guard holds for the overflow comparison at 65504" — and nothing checks such a
  sentence. The evaluator's plant `>= 0x6400` (zeroes every block whose f16 scale is ≥ 1024) passed
  1007/1007 tests, exit 0. Root cause: the plan's §Tests list is written one bullet per *test*, not one
  per *comparison*, so an ORed condition reads as one thing to pin.
- **Four false comment lines shipped in a round whose code was right.** Three are fixture comments
  picturing what a loop writes instead of reading it: `x[case * 15]` reaches 0, 15, 30 of 32 under
  "the first, a middle and the last element of the block"; `case * 100` gives 0, 100, 200 of 256 under
  "the last element"; "32 blocks' worth" describes a 256-element row that is one Q8_K block (32 is the
  Q8_0 count). The fourth is a doc line, "a value of `x` that is not a number as
  `NonFiniteActivation`", narrower than the refusal, which covers ±inf too. Why they exist at all: the
  plan dictated fixture shapes it had not worked out (indices `0, 15, 31`; `case * 128`, which runs
  past a 256-element block), the implementer fixed the *code*, and the sentences written beside that
  correction were new claims nobody re-read. This is the same shape as T-087's citation that the
  correction pass itself authored, and the rule it broke is already in the lessons — a number, count
  or position in a comment is pasted from a command that measured it.
- **A source attribution copied from a sibling.** `src/quant/q8_0.zig:116` says "ggml's cap on the way
  to the byte"; `quantize_row_q8_0_ref` writes `y[i].qs[j] = roundf(x0);` with no cap, and only
  `quantize_row_q8_K_ref` has `MIN(127, v)` (verified in Strata's `ggml-quants.c` — the wording at
  `q8_k.zig:113` is true and stays). The comment is q8_K's, copied across a two-file symmetry, and the
  credit travelled with it. The task and plan both named the cap as Q8_K's; the comment attached it to
  the Q8_0 source that comment cites.
- Not a role's doing: the report's `## Concerns` names an intermittent `zig build test` failure
  (`panic: reached unreachable code` in `std/ops/vec_dot_float.zig:dot_refuses`, one
  `internal test runner failure`, captured `usage: app …` lines) on two runs, green on every later one;
  the evaluator did not reproduce it in 8 runs. See Proposals.

## Changes made

- `factory/lessons.md` (Tests that kill mutants): a condition that ORs two comparisons needs a
  straddling pair for **each** (T-160, the `>= 0x6400` plant at 1007/1007). Prevents: a one-sided guard
  approved with every gate green and the mutation pass clean — no operator and no metric sees it.
- `factory/lessons.md` (Comments): a comment about your **own** fixture reads its indices off the loop
  (`case * 15` reaches 0, 15, 30 of 32, not "the last element", T-160). Prevents: the three fixture
  comments that a correction pass authored without re-reading.
- `factory/lessons.md` (Comments): a behaviour credited to a cited source must be in *that* function
  (only `quantize_row_q8_K_ref` caps with `MIN(127, …)`; copying its comment into `q8_0.zig` shipped a
  false source, T-160). Prevents: a false line in an approved file that a human ships, and the
  sibling-template route by which such a nit re-enters (T-079 → T-080 for the dead `worst_ulp` print).
- Removed two redundant lines to stay under the word cap (1 795): the `## Builder` line about a §8 row
  naming the fixture an extension needs, already covered in longer form in `factory/agents/builder.md`
  Tests, and the old fixture-shape grab-bag ("zero and one their own cases; every header field a
  non-zero, asymmetric value") already carried by the `Asserts` fixture rule.
- `fitness/manifest.json`: no change. Nothing here has margin to ratchet — `line_length_max` is 100
  against `<= 100` (a fixed style rule), `assert_density` 2.0065 over a 2.0 floor the evaluator itself
  calls nearly exhausted, `mutants_unrun: 0` and `plan_prediction_off: 0` already at their best.
- No prompt edited: `builder.md` already orders "Every number, count, quantifier, order or **position**
  in a comment … checked against the code beside it or measured", and it is at its word cap; the three
  new rules are all-role and go in the lessons, which reach every prompt.

## Proposals

1. **Second sighting of T-146 proposal 3** (stabilize the fork-based panic-refusal helper in
   `src/ops/vec_dot_float.zig`): T-160's implementer saw `panic: reached unreachable code` from
   `dot_refuses`, an `internal test runner failure`, and captured `usage: app …` lines on two
   `zig build test` runs, with every later run green and 30 test binaries run directly at 8 seeds
   clean; the evaluator did not reproduce it in 8 runs. It makes any red `test_ok` ambiguous, which is
   exactly what a round-failing gate needs to be trusted. The earlier filing stands; this adds one
   occurrence and a note that the crashing frames sat in a file the diff did not touch.
2. **`plan.md` in the builder's writable paths, in `AGENTS.md`** (humans own that file). The contract
   gives the builder `plan.md` and it edited it in the build (`Revised during the build`, §8, the
   prediction fence), but `AGENTS.md`'s role-path description does not mention it, so the evaluation
   spent a paragraph on a process note. One clause removes a recurring doubt about whether a real
   `path_violations` event is being missed.
3. **Where a hand plant's verdict goes.** The evaluator's plant of `std.math.clamp(...)` deleted in a
   compile-clean form survives every test by construction (a totality guard, no input can tell), and it
   owed no `tests/equivalent_mutants.jsonl` entry because the tool cannot generate that mutant
   (statement-delete of `const bounded` does not compile). So that verdict lives only in this
   evaluation. Decide whether such hand-plant findings belong in `equivalent_mutants.jsonl` (it has the
   `file` + `operator` + two texts the analyzer keys on) or in a separate blind-spot record, so the next
   round does not spend its budget trying to test a guard no input can reach.
