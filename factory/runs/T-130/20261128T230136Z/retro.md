# Retro: T-130 — Comments in the golden test harness, part 3: dense attention

## Outcome

Approved in one round, every gate green on the first pass, and `plan_prediction` equal to
`plan_actual` key for key — the first exact prediction of the sweep series. `plan_apply` wrote the
plan's whole-file Appendix A (924 lines) into the tree at 23:45, so the implementer spent 871 s
verifying §6/§7 and correcting six comment lines the fence had cut mid-sentence; the evaluator
approved with four nits, and `nits_followup` has already put them in T-090.

## What went well

- The sweep series has found its shape: 1 round here against T-113's 2 and T-114's 3, and the
  implementer's 871 s against T-114's 3 885 — because the fence *is* the product and the
  orchestrator commits it, so there is no decode pass.
- Both plan fictions were caught by measurement, not judgment, and cost no rounds: Deviation 1
  pastes the six cut comment lines with the applied-fence diff (6 comment lines, no code, same
  line count), Deviation 2 pastes the raw citation grep (2 lines) against §7 item 3's "three".
- The mutation gate was correctly vacuous (every changed line is a comment) and the evaluator
  substituted the two things that could carry the load: a string-aware code-identity diff
  (`STRICT_CODE_IDENTICAL`, 783 lines each side) and a control plant (`case_exact_values`
  5_910 → 5_911) that fails 3 tests, proving the swept file is compiled and its asserts bite.
- Needle discipline held: 23 README literals compared in order, byte-identical, so
  `golden_regen_ok` and the README test stayed meaningful.

## What went wrong

- All four shipped nits were authored by the plan, not the implementer: the evaluator's
  `diff fence file` reports 6 changed comment lines and nothing else, and none of the four sits on
  one of them. Two are base falsehoods the fence copied verbatim (`// one KV head's worth` over
  `kv_values`, which the file's own `comptime` block pins to *both* KV heads; `// Every recorded
  operand is finite` over a loop that walks `k_at` and `v_at` only) and two the fence created by
  cutting (`Units: ulps` over a ulp array *and* an element-index array the base called
  `Units: ulps and elements`; `the head test keeps the two equal` after the doc line over
  `mirrored_worst_index` was deleted, so read alone it says `2_179_754_183 == 4_416`).
- Why did the humans' accepted cut-comment check not fire? `comment_cut` (`factory/iterate.sh:451`)
  only reports a block of **two or more** comment-only lines. All six danglers in this fence are
  *single* comment lines — the tail of a base sentence dropped, the head left dangling — so
  `plan_problems: 0`, the appendix was applied, and §7 item 6's `Measured clean` was true of the
  checker and false of the file. The rule was set to dodge 5 one-line labels in the merged tree and
  in doing so excluded the class that actually shipped.
- Why the two new false units sentences? The fence deletes whole doc lines and trims clause tails,
  and nothing re-reads the comments that *survive* the cut. T-113's lesson covers the sentence you
  compress; this is its mirror — the sentence you left alone next to a deletion, whose referent
  went away.
- Why the two kept base falsehoods? Third recurrence of "a base sentence a sweep copies becomes the
  sweep's claim" (T-113, T-114, T-130). A quantifier (`every`, `both`, `one … worth`) in kept text
  is a claim about the code the sweep left below it, and no gate reads a quantifier.
- §7 item 3 asserted a count its own grep contradicts ("prints exactly the three needle lines of
  §2", third item being bare `:2660`-style needles that hold no path and cannot match the pattern).
  Fourth recurrence of quoting a literal or count from memory (T-110, T-120, T-129) and T-129's
  proposal 1 for that checker is still open.

## Changes made

- `factory/agents/planner.md`, Guidance → *A comment sweep's fences*:
  (a) the existing "read the last line of every comment block" bullet now says the orchestrator's
  check sees only runs of two or more comment lines, so a single cut line passes it — read the last
  word of every one-line comment, and run §7's block check over the fence you wrote rather than a
  scratch copy you no longer hold. Prevents: six danglers entering the tree under `plan_problems: 0`
  and a §7 line that calls them clean.
  (b) new bullet: a cut is judged on the comments that survive it — a relation between two
  declarations must name both, and a `Units:` clause must cover every declaration under it; after
  any deletion re-read the doc comments above and below it. Prevents: nits 2 and 3.
  (c) the existing base-false sentence now names T-130's two kept falsehoods as its second case.
  Prevents: nits 1 and 4.
- `fitness/manifest.json`: `comment-ratio` threshold 0.335 → 0.33 (measured 0.326: 8 138 commented
  lines over 24 983 non-blank, ~105 lines of headroom), following the ratchet the sweep series has
  kept since T-112. Prevents: a non-sweep task putting comment lines back.
- `factory/agents/retro.md`, Guidance: a Notes-flagged false line may not be handed to "the next
  sweep edits that file" without `grep -n '<file>' BACKLOG.md` over the tasks still `todo`.
  Prevents: repeating T-115's and T-129's proposal 3/4, which each parked Notes lines in files the
  very next sweep had already taken (four such lines are still in the tree, proposal 4 below).
- `factory/lessons.md`: unchanged — it is at its 1 800-word cap and every shape in this run is
  already carried by a planner-side line.

## Proposals

1. **`comment_cut` (`factory/iterate.sh:451`): drop `run >= 2` to `run >= 1`** so a *single*
   comment-only line ending without closing punctuation is a plan problem too. Measured over the
   merged tree: 11 hits, all one-line labels
   (`src/gguf/builder.zig:224`, `src/model/config_test.zig:180,184`, `src/model/weights.zig:12,412`,
   `src/model/weights_test.zig:9,219,390`, `tests/golden/gdn_step_test.zig:504`,
   `tests/golden/hc_mix_test.zig:579,592`) — 6 more than the 5 the T-114 decision counted, because
   the sweeps have added some. It flags all six of T-130's danglers. Decide whether to sweep those
   11 first or let 11 plans carry the problem; either way the current rule cannot see the class
   that shipped.
2. **T-129 proposal 1 is still open and this is its fourth recurrence**: a §7 or §4 sentence that
   quotes a count or a literal from memory (§7 item 3's "three needle lines" against a grep that
   prints 2). Build the fence/prose pass together with T-115's still-open proposal 2 — `diff` each
   whole-file fence against the base and report every changed comment line — since one pass over
   fence and base would have named all four of this run's nits before round 1.
3. **One false line with no carrier — exact fix.** `tests/golden/dense_attn_test.zig:218-221`:
   `Ported from ggml-cpu/ops.cpp, ggml_compute_forward_soft_max_f32:` lists "the dot scaled by
   `kq_scale`" among that function's steps; the scale is there (`ggml_vec_scale_f32(ne00, wp,
   scale)`) and the dot is not — it is the generator's `ggml_mul_mat(k, q)`, whose result the
   helper recomputes. Drop the words `the dot scaled by `kq_scale`,`, as the implementer itself
   proposed, or fold this into T-090. `## Nits` does not hold it, so nothing queues it.
4. **Four more Notes-flagged lines from T-115 and T-129 have no carrier either**: `sample.zig:225-227`,
   `ops_table.zig:4-6`, `gdn_step_test.zig:238-239` (`neither reads a second case` — nothing names
   the two) and `ops_test.zig:7-8` (`those files`). No task still `todo` lists those files
   (T-116: router, hc_mix, swiglu, rms_norm; T-121: mrope, ple_rows, matvec, dequantize; T-117…T-125
   are `src/` sweeps). Add them to T-090's list or drop them with a reason.
5. **No hotspot task from this run.** `factory/hotspots.sh report . 20` still leads with
   `src/model/config_test.zig` (4 tasks, 1 832 lines changed) — already backlog T-126 — and this
   run's only file, `dense_attn_test.zig`, is #5 and now swept. The coupling that would make a
   sweep local is T-086 proposal 2 / T-088 proposal 3, which the humans deferred to M3; do not open
   a third.
