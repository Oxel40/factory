# Retro T-107 — approved after 2 rounds (2026-11-27T03:36Z)

## Outcome

T-107 (five array-valued config keys, `add_int_array` in the GGUF builder, `injects_ple`) was
approved in 2 rounds, 15,148 s total, after one planner attempt was rejected for an incomplete
document. Round 1 passed every gate at 596/596 tests and was still REVISE: the evaluator's hostile
pair `head_offsets[0]=2^63`, `head_vocab_sizes[0]=2^63+1` made `check_ple_head_ranges` **panic with
an integer overflow** where the product must answer `PleHeadRangeInvalid`, and the new doc comment
claimed the opposite. Round 2 fixed it and was APPROVE, but its implementer was killed by the 900 s
stall on its last command and filed no report.

## What went well

- The plan measured the two false answers the product had to refuse (`tensor_count=18`,
  `tensor_data=624`) and dictated `injects_ple`'s guard chain with a §7 item per boundary; the
  implementer followed it and 25/25 tool mutants died, tests 577 → 596, `vacuous_asserts` 0.
- The one real defect was caught by an evaluator hand plant of a hostile shard, not by a fitness
  number: `mutation_ok` passed round 1 on 25/25 killed. That is exactly the evaluator's job, and
  round-2's tool run then killed the equivalent-of-my-plant boundary mutant (`=> size >= …`) at
  config.zig:402.
- Round 2's fix re-used the reference's own guard shape and cited it, so the repair carries its
  proof into the tree.

## What went wrong

1. **`plan.md`'s appendix headings are unparseable, and the factory notices nothing.** `plan_apply`
   reported "1 applied, 0 not applied" for a plan with three appendices: `appendix_extract` in
   `factory/iterate.sh` registers a heading only as ``Appendix A: `path.zig` (whole file, N lines)``,
   and the plan wrote `## Appendix C. src/model/config.zig, the whole file as the scratch tree holds
   it (2245 lines)` — a period after the letter, path unquoted. So the implementer **decoded 2,906
   appendix lines through its write tool** (builder 2,164, config 742) out of a 6,431 s round;
   `plan_problems` was 0 because the document checker only matches the *text* `## Appendix [A-Z0-9]`.
2. **The plan dropped one conjunct of a ported reference guard and dictated a comment denying the
   consequence.** `qwen4exp.cpp:118` refuses `head_vocab_sizes[h] > INT32_MAX` *before* the sum at
   `:119`; §4's chain tested `size == 0`, `offset > max` and `offset + size > max`, and its doc
   comment asserted "the sum is taken in `u64`, so the addition cannot wrap" — Zig's `+` traps. Why
   no gate saw it: no input in the suite reaches the wrap (the fixture's `i64` element cannot hold
   the pair), and the tool plants no `u64` literal. The missing conjunct and the false sentence are
   one act.
3. **The plan dictated a `comptime` guarantee that fails the shipping modes**: three `Ple` fields
   defaulted to `if (std.debug.runtime_safety) @splat(0) else @compileError("… unset")`. The base
   builds in Debug, ReleaseSafe, ReleaseFast and ReleaseSmall; the tree builds only in the first two,
   and `runtime_safety` is false in exactly the modes that ship. No gate compiles a mode other than
   the default, so only the implementer's own probe (`zig build -Doptimize=ReleaseSmall`) saw it.
4. **That probe killed the session.** `zig build test -Doptimize=ReleaseFast` with no `timeout` of
   its own — a cold optimize mode compiling every test binary with LLVM — ran past `STALL_S` (900 s)
   after 43 minutes of correct, verified fixes, and the round ended with no report; the evaluator had
   to diff the round against the plan itself.
5. **Five nits, one family, no gate:** `head_count == ple_head_count_max`, `Spec.key.len ==
   key_ple_kv_self.len`, `array_element_type` returning constant results, and the runtime `for` over
   `ple_key_reads` — every one a fact about fixed-size declarations the compiler can refuse, so the
   compiler never judges them and `no-vacuous-asserts` cannot see them.

## Changes made

- `factory/agents/planner.md`: new bullet giving the appendix-heading grammar `appendix_extract`
  accepts, with T-107's cost (1 of 3 applied, 2,906 retyped). Prevents a plan whose appendices are
  prose for the implementer to retype. Trimmed older anecdotes to stay inside the 9,100-word cap
  (9,093 now).
- `factory/agents/planner.md`: extended the reference-fidelity bullet — paste the reference's
  `if (...)` lines under a ported guard and count conjuncts; a doc comment that claims an arithmetic
  safety property names the conjunct that gives it. Prevents round 2 entirely.
- `factory/agents/implementer.md`: new bullet — no gate compiles a non-default build mode, so run
  `-Doptimize=ReleaseFast`/`ReleaseSmall` in a `$TMPDIR` copy, and `std.debug.runtime_safety` is
  false in the shipping modes, so it can never mean "fill this field"; note `zig build test
  -Doptimize=ReleaseSafe` already fails at the base.
- `factory/agents/implementer.md`: extended the stall bullet — every build takes its own `timeout`,
  and when the gates are green the report is what survives, so write it before a probe no gate asked
  for. Prevents a killed session with no report.
- `factory/lessons.md`: extended the vacuous-assert family — a fact the compiler can refuse (two
  container-scope constants compared, `.len` over fixed arrays, `@sizeOf` of fixed types, a runtime
  `for` over a const table) belongs in `comptime { … }`. Still 150 lines.
- `factory/agents/retro.md`: audit `plan_files_applied` against the plan's appendix count with
  `appendix_extract` before blaming a role.
- `fitness/manifest.json`: unchanged. Nothing this run justifies tightening.

## Proposals

1. **`iterate.sh`: fail loudly when a plan names appendices it cannot extract.** Compare the
   appendix ids the plan's headings and text name with those `appendix_extract` registers; write the
   mismatch into `orchestrator.md` and a `plan_appendices_unparsed` count in `metrics.jsonl`, and
   widen the heading regex to accept `## Appendix C. <path>, …` if it is not tightened instead. Only
   the orchestrator can see this, and it is worth ~1,900 s of a round.
2. **Two more fitness functions: `build_fast_ok` and `build_small_ok`** — `timeout 900 zig build
   -Doptimize=ReleaseFast` and `-Doptimize=ReleaseSmall` against `$TMPDIR/zig-out`, `== 1`. The base
   at T-082 passes all four modes, so the ratchet is free. Do *not* gate `zig build test` in those
   modes: it already fails at the base for ReleaseSafe (`hc_mix_test`'s golden ulp drift, ±5 against
   a `±1` limit, since T-106) — that pre-existing failure needs a human decision of its own.
3. **An `comptime_assert_count` metric** (the analyzer already walks every file's assertions) so the
   "fixed facts asserted at runtime" family becomes a number; advisory first, then a `>=` ratchet
   once the tree is converted. Related: `citations-bad` and `citations-never-grow` ran in both rounds
   and reported **9 bad citations in the tree, 2 in the changed lines** — all of them
   `line N is blank` at a range endpoint, several in files whose name matches two reference copies
   (`qwen4exp.cpp`, `ops.cpp`). A human batch should clear or disambiguate those 9; the advisory gate
   can then be turned on for the diff. (This is not a new checker — `fitness/citations.sh` already
   measures it and the gates stay advisory because of that debt.)
4. **Hotspot task: split `src/model/config.zig` (2,383 lines, 3 tasks, 1,861 lines churned — the top
   churn file).** Only ~600 of its lines are product code; lines 599–2,383 are the fixture tables,
   fixture writer and tests, so every key-adding task must regenerate the whole file — T-107's
   Appendix A reproduced 2,164 lines to add ~220. Moving the fixture and tests to their own file
   (the `src/model/` root's `test { _ = @import(...) }` block already registers the area; a
   `tests/` home is a human area decision) keeps the next config task's diff in one small product
   file and shrinks the plan's appendix to it.
