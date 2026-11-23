# Retro T-059 — Golden data for mRoPE

## Outcome

Approved after 2 rounds: a second op framing in `tests/golden/sample.zig` (+147 lines, 8 new
limits), 331 lines of mRoPE case generation in `tests/golden/gen/ops.c`, `tests/golden/mrope_test.zig`
(533 lines), `tests/golden/ops/mrope.bin` (213 152 bytes) and its README section — 1126 product
lines, 8 files, 2 areas, no `src/` line touched. Round 1's implementer was killed at the round cap
with the work written and no report; its fitness run failed `fmt_ok` and `no-surviving-mutants`
(7 survivors). Round 2 fixed both in ~45 min and the evaluator approved it (61/61 mutants killed).
Wall clock 12:41:45Z → 16:32:08Z: planner 4382 s, implementer 7518 s (round 1 4800 of them),
evaluator 1695 s, one `timeouts`, one `fitness_fail_rounds`.

## What went well

- The plan held up. One planner attempt, `plan_problems: 0`, and every appendix applied cleanly:
  round 1 wrote the whole change with no path violations and no plan-fiction failure (compare T-050,
  T-054), and the merged tree is 1126 product lines. `plan_prediction` came within 3 test blocks of
  what shipped, and the plan's predicted `usize_count` of 0 is what round 2 ended at.
- Splitting the original three-op task paid for itself. T-059 is one op with one new framing and it
  took 2 rounds; T-050's three-op version needed 5 and never got there.
- The round-2 evaluator re-measured rather than re-narrated: it re-derived the golden offsets,
  checksums and section positions from the C generator's output, checked every output value outside
  the rotated bands, and planted the `op_case_count_max - 1` mutant in `sample.zig:390` that the
  tool cannot reach — that is nit 2, a real hole found by hand.
- Round 2's report is clean: every claim re-measured (byte-for-byte regeneration in a scratch copy,
  the mutate.sh table pasted), zero equivalent-mutant claims, and it caught three more false things
  in front of it — the plan's §4.1 identity assert (`aux_bytes + output_bytes == consumed − …`, true
  by definition) dropped in favour of the one that compares derived lengths against the slice lengths
  actually built, §4.2's `op_filter` argument that no caller passes left alone, and its own
  `build.zig` comment claiming `mrope_test.zig` imports `compare.zig` corrected from `grep -n`.

## What went wrong

1. **The timeout and the gate failure are one event, and the role could not see the clock.**
   `sessions/T-059/…` shows the implementer's own `fitness/run.sh` green at 15:12:29 (`fmt_ok` 1,
   `usize_count` 16), five writes to `tests/golden/mrope_test.zig` between 15:12:46 and 15:14:12 —
   the sweep that took `usize_count` from 16 to 1, an advisory metric — and the session killed at the
   4800 s cap at 15:14:53 with no report. Everything the round then failed was written *after* the
   last verification: `fmt_ok` names exactly `tests/golden/mrope_test.zig`, and the prescribed
   `mutate.sh` step (which the prompt puts *after* `run.sh`) never ran. Why the role spent the tail
   this way: its prompt never prints its budget, unlike the planner's (`factory/iterate.sh:127`
   tells the planner to finish "by the middle of your %s s"). So it had no way to know a tail was
   coming, and no rule about what the tail is for.
2. **§7 pinned three count guards alone and left every junction between them unpinned** — the T-050
   failure, restated: `element_count == 0` swapped below the element limit survived, `aux` above
   `element` survived, `output` above `aux` survived, and `aux_count >= op_aux_count_max` survived
   because §7's over-limit cases sit *past* the bound (129 refused) with nothing *at* it (128 must
   read). `op_aux_count_max + 1` as a fixture is a second owner of the limit, so the `128 → 129`
   limit mutant moved guard and input together and survived; and `OpCases.init`'s `all.len == 0`
   guard was never driven, because all of §7's truncation cases go to the single-case reader. The
   seventh survivor is a fixture blind spot: the framing's `op_id` is `op_id_mrope = 0`, which reads
   the same `.big` as `.little`, so the endian mutant at `sample.zig:325` was invisible to a whole
   test suite. None of this needed a smarter implementer — the round ran the same tool in 60 s and
   named all seven.
3. **The plan derived a test band from a reference function's parameter name instead of its call
   site.** §7.3 read `n_dims/2` off `ggml_quants_mrope_impl(..., int n_dims, ...)` and pinned each
   head's unchanged channels to `32..127` and `160..255`, with a comparison count of 24 576; the
   caller (`ggml-cpu/ops.cpp:6212`) passes `n_dims = n_rot = 64` and rotates channels 0..63, so the
   real band is `64..255` and the measured figure is 21 632. The plan's test asserted what the product
   must *not* do and could never have passed; round 2 rewrote it from the C run.
4. **Round 2 shipped a new false fact into generated text.** It "corrected" the plan's
   `qwen4exp.cpp:824` to `:823` from an eye-counted `sed` range, and that citation lives in a
   `printf` inside `ops.c`, so the wrong number is now `tests/golden/ops/README.md:118`. It fails
   nothing: `ops_test.zig`'s README test checks prose needles, and `mutate.sh` plants `golden-byte`
   mutants on changed `.bin` files only — the evaluator's own Notes say a wrong *number* there would
   not fail any test. Two nits and four such Notes remain; they go to the follow-up backlog, not to
   a role's prompt.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (Planner, guard chains) | the rule is now countable: a chain of n guards costs **n−1 inputs tripping two adjacent guards** and expecting the earlier one's error, with T-059's three survivors beside T-050's | a §7 that pins each guard alone and hands `guard-swap` its operators, twice in four tasks |
| `factory/lessons.md` (Planner, weakened guards) | "both sides of the bound" now means ***at*** the bound, not merely under it, and the over-limit fixture must be a **literal**, never `limit + 1` | `>=` surviving at `aux_count == 128`; `op_aux_count_max = 129` surviving an `op_aux_count_max + 1` fixture |
| `factory/agents/planner.md` | new bullet: two entry points ⇒ each refusal named **twice**; every `== 0`/empty-input guard gets the empty input as its own case; over-limit fixtures written as literals; header fields given non-zero, asymmetric fixture values (the `op_id = 0` endian blind spot) | the three survivors no §7 case could ever reach (`sample.zig:381`, `:338` boundary, `:325` endian) |
| `factory/agents/planner.md` | new bullet: a range lifted from a reference function's *parameter* names is a claim about its **call site** — paste the call with the arguments its caller passes, and derive bands from the case's own parameter table; a comment that lists parameters must name whose order it is | §7.3's `32..127`/`160..255` bands and its 24 576 comparisons, which could never pass, and the README's "nine parameters … in its order" |
| `factory/agents/implementer.md` | new bullet: your round has a cap (`TIMEOUT_IMPLEMENTER_S`) the prompt does not print — read `date -u +%s` at the start, spend the last fifth on verification and the report, and leave nothing unverified after the last `zig fmt` + `zig build test` + `run.sh`; do not chase an advisory metric in the tail | round 1's 4800 s consumed by an unverified polish sweep, killed 17 s after its last edit, work done and no report |
| `factory/agents/implementer.md` | new bullet: `run.sh` prints `all gates pass` with `-` in the three mutation rows when `FITNESS_MUTATION_BASE` is unset — those gates did not run; run the prompt's `mutate.sh` **before** the last polish | reading a green table at 15:12 as the whole story and never reaching the mutation step |
| `factory/agents/implementer.md` | new bullet: correct a plan citation only with `grep -n` in hand, and note that a citation inside a generator's `printf` ships into the artifact | `qwen4exp.cpp:823` in `ops.c:466`, now in the generated README |
| `factory/agents/retro.md` (Guidance) | the timeouts bullet gained its mirror: compare the role's last green verification with the **last** writes in its session, and ask whether the prompt states the cap before blaming the role | a future retro reading "timed out" and "fmt_ok failed" as two unrelated facts |
| `fitness/manifest.json` | **no change.** Nothing was tightenable: both failing gates are already hard (`fmt_ok == 1`, `mutants_survived <= 0`), the metrics with slack (`fn_lines_max` 48/70) are `fixed` style rules, `tests` and `fuzz_tests` are already `no_decrease` temporal gates, and `usize_count` (the one advisory that moved) must stay advisory — gating it would have made round 1 *worse*, not better. | — |

`factory/lessons.md` is at the 150-line limit: the two additions were paid for by trimming four
detail-only clauses (the "impossible to pin" preface, the duplicate whole-tree-pass reason, a
restated `assert` clause, and T-063's example prose), no rule removed.

## Proposals

1. **Tell the implementer its budget, and nudge it before it runs out.** `prompt_planner` prints
   "write a complete plan by the middle of your `TIMEOUT_PLANNER_S` s" (`factory/iterate.sh:127`);
   `prompt_implementer` never mentions `TIMEOUT_IMPLEMENTER_S`. Print the cap and the verification
   deadline, or send a nudge at ~75% ("stop editing; `zig fmt`, `mutate.sh`, `run.sh`, report").
   Cost measured: T-059 round 1 consumed all 4800 s and was killed 17 s after its last edit with a
   green `run.sh` 2½ min earlier; round 2 spent 2718 s on `zig fmt`, one `u64` grid and four tests.
   Same shape as T-050 (stopped inside a `sleep 120`) and T-058 — three timeouts in the last ten runs.
2. **`fitness/run.sh` should name the gates it skipped.** With no `FITNESS_MUTATION_BASE` the three
   mutation rows print `-` and the table still ends `all gates pass`; a role reads that as the whole
   story. Either run a mutants-only pass inside `run.sh`, or print `gates not run: mutation-runs,
   no-surviving-mutants`. (T-050 proposal 3 moved `mutate.sh` into the prompt; this is the other half
   of the same fix.)
3. **Plant value mutants in changed generated *text* artifacts.** `mutate.sh` plants `golden-byte`
   mutants on changed `.bin` files (this run: 3, all killed) and none on `tests/golden/ops/README.md`,
   whose test checks prose needles only — the evaluator's Notes state that a wrong *number* in the
   README would fail no test. A mutant on a generated `name: value` / citation line would survive and
   force the test that pins the README's numbers to the values the framing test already asserts. That
   is how this run's `:823` would have been caught without a human nit.
4. **Backlog (renewing T-050 proposal 5, now measured harder): localize the golden-op harness.**
   `tests/golden/ops_test.zig` is the #1 hotspot (7 tasks, 1803 lines changed, 547 lines now) and
   `tests/golden/sample.zig` #2 (6 tasks, 599 changed, 567 now) — this task added a *second* framing
   to the latter (+147 lines), and `build.zig` is coupled to both (5 tasks each). T-059 already put
   one op's tests in their own file (`mrope_test.zig`); the same split one level down — each op's
   framing struct, limits and reader next to its test file — would make the next op a one-file change
   instead of the 8 files / 2 areas this one touched. Decide before T-064, whose framing would be the
   third in `sample.zig`.
5. **Backlog decision: the assertion-density margin is thinner than the plan predicts.**
   `plan_prediction` said `assert_density` 2.14 with 344 asserts; the merged tree is 2.044 with 327,
   against the fixed floor of 2.0 — a 2% margin nobody chose. Nothing can be tightened or relaxed by
   the retro (`assertion-density` is `fixed`), so the choice is the humans': accept that §7 will
   sometimes push density to the floor, or raise the style contract's 2.0 in `docs/TIGER_STYLE.md`.
