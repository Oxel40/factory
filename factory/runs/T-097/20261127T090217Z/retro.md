# Retro T-097 — Bind a layer's weights by name (approved, 2 rounds)

## Outcome

Approved in two rounds, every gate green in both (`first_round_fitness_pass` true, 0 path
violations, 0 stalls/timeouts). The plan needed two attempts: attempt 1 ran the whole 5 400 s
planner cap and left §1–§9 on disk with `Appendix A`/`Appendix B` cited and never written, which
`plan_problems` caught; attempt 2 copied that file and appended both fences in 172 s
(`plan-attempt-1.md` → `plan.md`: 991 lines added, 0 changed), so both appendices applied
(`plan_files_applied: 2`). Round 1 went REVISE on seven things the gates cannot see; round 2
closed all seven and approved with two nits. Product: 1 482 lines over 3 paths
(`src/model/weights.zig`, one registration line in `src/model.zig`, one line appended to
`tests/equivalent_mutants.jsonl`); 66 mutants planted, 62 killed, 0 unexplained survivors, 4
claims the evaluator accepted.

## What went well

- The real-model probe landed in round 1 with the plan's own command: 2 shards, 48 blocks,
  12 attention blocks, 1 PLE block, 1 249 tensors bound, no tensor bytes read. Acceptance was
  never in doubt after round 1, and `inspect_real_ok` held all the way through.
- The incomplete-plan machinery did its job end to end: the checker named the exact gap
  ("cites Appendix A, but no heading has it"), attempt 1's file was kept as the retry's head, the
  retry reason told it to `cat >>` the missing sections before measuring, and the retry cost 172 s
  instead of a re-plan. Compare the T-040/T-058/T-061 timeouts, where nothing was kept.
- Round 2 absorbed seven feedback items in one pass, went beyond the ask (four vacuous asserts
  deleted, two whole-block `@typeInfo` field-name walks the plan never specified), and disclosed
  all six deviations — two of them correct findings *about the plan*.
- Plan conformance was auditable: §3's file set is exactly what changed, and the evaluator checked
  every deviation against a `plan.md` line number.

## What went wrong

1. **The round's real cost was a fixture blind spot the plan dictated: no test could tell two
   bound names apart.** Only 6 of the 63 name→field bindings had their `info.name` asserted, and
   the fixture stored the twin pairs at one shape (`attn_k`/`attn_v` both `head_dim` columns,
   `hc_attn`/`hc_ffn` both `u32 = 1`), so swapping two name literals in a binder — the whole point
   of a name-binding task — left every gate green, and the mutation tool cannot plant it (its
   operators are the list at the head of `fitness/analyzer/src/mutants.zig`; none pairs a name
   with a field). Why did the plan not pin it? §7 listed one refusal and one shape case per
   struct and never asked what distinguishes field *i* from field *i+1* of the same struct.
   Root cause: a plan can specify a fixture's *values* completely and its *identity coverage* not
   at all. That is feedback item 3, and round 2's fix (`@typeInfo(S).@"struct".field_names` walked
   against the fixture table, `attention_value_length 6` against `attention_key_length 4`) is what
   the plan should have dictated — a whole round.
2. **§4's prose over-claimed what its own appendix guards, and the claim was inherited twice.**
   §4.3: `derived()` "runs `dimension_range` on every config count it copies" — the fence
   range-checks the factors of the `conv_columns` sum but not the sum, and prices `ple_dim` and
   `ple_conv_kernel` with a bare `@intCast`. §4.3: `ple_rows_min` "needs no error set" because
   `config.zig`'s `Ple` validation "refused the same" — that validation
   (`check_ple_head_ranges`, `config.zig:395-408`) runs only on the `from_metadata` path, while
   `config.zig:33` says a `Config` is a plain struct a caller assembles by hand. Measured at the
   task base: `head_count = 100` → `panic: index out of bounds: index 64, len 64`;
   `head_offsets[0] = maxInt(u64)` → `panic: integer overflow`. Feedback items 1 and 4 are this,
   and *both* nits of the approved run are still this. No checker sees a prose/fence disagreement.
3. **The implementer fixed the line the feedback named, not the family the feedback described** —
   and had already named that family itself. Round 1's own `## Concerns` says `derived()` prices
   `ple_dim` and `ple_conv_kernel` with `@intCast` and "is the one pricing path with no range
   guard"; round 2 wrapped the `conv_columns` sum and left those two lines. That is nit 1 of the
   APPROVE, i.e. the one thing in an approved run a human will ship.
4. **Two §7 cases the plan dictated cannot exist** — item 2 asks for a `MissingTensor` case naming
   `output.weight` (its absence *is* the tied-output path, so no fixture of that kind can raise
   it), item 7 asks for `ssm_state_size = gguf_tensor_info.element_count_max`, a `1 << 45`
   constant assigned to `ssm_state_size: u32` (`config.zig:250`), which cannot compile. Both were
   caught by the implementer, substituted correctly and disclosed, so the cost was two report
   paragraphs — but they are the second and third instances of the `expectError`-is-a-claim-about-
   the-callee family (T-064), and the second is a type-range claim nobody had named.
5. Attempt 1's timeout is a scheduling failure, not a knowledge one: the prompt's rule to write
   §1–§9 first and append each fence after is right about *output limits* and wrong about *time
   budget* for a 967-line whole-file appendix, and `PLAN_NUDGE_S` (2 700 s) fires only when
   `plan.md` **does not exist** — attempt 1 had §1–§9 on disk at 45 minutes, so nothing told it the
   deliverable was still missing. That is an orchestrator gap, so it goes under Proposals; the
   planner already carries the rule that the plan is unfinished until the last cited appendix is on
   disk, and changing no prompt for it is deliberate.

## Changes made

`factory/agents/planner.md` (Guidance; the file was at the 9 100-word cap, so 210 words of
already-recorded T-058/T-063/T-065/T-079/T-093 detail were compressed to make room — no rule
removed):

- New bullet: a fixture that hands a **name** to a struct field pins nothing while a twin pair
  shares one stored shape; §Tests must walk one whole bound block's
  `@typeInfo(S).@"struct".field_names` against that struct's fixture table, the fixture must
  separate each twin pair, and no mutant operator reaches a pairing. Prevents: feedback item 3's
  whole round (the swapped `attn_k`/`attn_v` and `hc_attn`/`hc_ffn` bindings).
- Extended the "the appendix fence is the single owner of the code it holds" rule with the
  quantifier case: prose that says a helper runs on *every* member of a set is refuted by listing
  the fence's assignments to that set, and a claim that another module's validator already refuses
  an input must say whose path runs that validator (T-097's `dimension_range`-everywhere and
  `ple_rows_min`-needs-no-error-set sentences, both inherited into the round and both still nit-level
  at approval). Prevents: feedback items 1 and 4 and both round-2 nits.
- Extended "a dictated `expectError` is a claim about the callee" to the *case* that reaches it:
  build each refusal case from the path that returns its error, and check every dictated literal
  against the type that receives it. Prevents: the two plan errors the implementer had to work
  around (item 2's `output.weight`, item 7's `element_count_max` into a `u32`).

`factory/agents/implementer.md` (Guidance, 3 799 → 3 910 words):

- New bullet: when feedback names a missing guard or range check, the finding is the **family** —
  grep every assignment to that value in the function and guard them all in the same round, and
  treat your own previous round's `## Concerns` entry that names the same hazard as part of the
  item. Prevents: round 2's partial fix, which is why the APPROVE still carried a nit.

`fitness/manifest.json`: **unchanged.** Every non-fixed gate sits at a hard zero or a temporal
compare, and the one ratchet that would be free — `citations_bad` from `track` to `<= 0` — is
blocked by 9 pre-existing bad citations in files no recent task touched, so it is a human task
under Proposals, not a threshold to lower.

## Proposals

1. **Orchestrator: fire the planner nudge on an *incomplete* plan, not only a missing one.**
   `planner_nudge` (factory/iterate.sh:561) fires at `PLAN_NUDGE_S` = 2 700 s only when
   `plan.md` does not exist. T-097's attempt 1 had §1–§9 and the `fitness-prediction` block on
   disk at that point, so it was never nudged, and it hit the 5 400 s cap with both appendices
   unwritten — the one shape `plan_problems` reports. Cheap fix: at `PLAN_NUDGE_S`, run
   `plan_problems` on the file that exists and, if it names anything, send that list as the nudge
   ("write these with `cat >>` before you measure anything"), reusing the retry reason's wording.
   Cost this run: ~45 minutes of planner wall clock and one retry (the retry itself was 172 s).
2. **Backlog (hotspot + this run's cause): give `Config` one validation entry point a consumer can
   call.** `src/model/config.zig` is the top hotspot (3 tasks, 1 861 lines changed, 2 383 lines)
   and is the file this task had to reason about without being able to rely on it: its
   `Ple`/range validators run inside `from_metadata`, while `Config` is documented as a plain
   struct a caller assembles by hand (`config.zig:33`, `:448-449`, `:576`). Every later consumer
   that indexes a fixed array by a config count, or sums config counts into a stored dimension,
   must today either re-implement those guards (what T-097's `derived()` did, twice and
   incompletely) or panic — feedback item 1, feedback item 4 and both nits are that one question.
   A `Config.validate()` (or making the existing checks callable and required at the point a
   `Config` enters the model area) settles it once for the inference tasks ahead. This is the
   semantic half of T-107's proposal 4, which splits the same file's fixture and test half out;
   they are complementary and could be one task.
3. **Clear the 9 pre-existing `citations_bad`** (open since T-107's proposal 3) so `citations-bad`
   can be gated at 0 rather than trended. T-097's second nit is the shape no checker can see —
   `src/models/qwen4exp.cpp:116-119` cited in `weights.zig:676` for "the reference gathers by that
   same sum", where those lines are the *refusal* and the gather is at `:175`/`:1121`, dictated by
   plan.md:1031 and applied verbatim — so clearing the resolvable-but-blank ones is what lets the
   gate cover the class `fitness/citations.sh` can actually see.
