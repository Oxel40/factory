# Retro — T-063, Pin the SIMD width of the golden generator

## Outcome

`tests/golden/gen/run.sh` now compiles ggml with `-O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma
-mno-sse3 -ffp-contract=off` and, above the first compile, probes `zig c++ "${cflags[@]}" -E -dM -`
and refuses unless the target defines `__SSE2__` and no wider SIMD macro ggml branches on; the ops
README says which path those flags select. Approved in one round, every gate green, no golden byte
moved (27 hashes equal to the base), and the plan's `fitness-prediction` block equalled the round's
values key for key. 5583 s of role time for a 56-line diff in two files.

## What went well

- The plan was measured, not asserted: nine appendix rows of compiler macro output, the three guard
  refusals, the 27 hashes, the `mutate.sh` line it would print, and every `file:NNN` citation copied
  from `grep -n`. It also predicted correctly that the mutation tool plants nothing on a non-Zig
  diff, so §8 told the implementer and evaluator what evidence to expect instead.
- The implementer did not paste the prose. It re-derived every dictated claim and turned four false
  ones into Deviations with measurements: the default target defines no wider macro, `-mno-sse3`
  drops five SSE3-family macros, `-mamx-tile` alone defines `__AMX_TILE__`, and a rebuild with a
  wider target moved 0 of 640 SwiGLU words under `-mavx2 -mfma` and 3 under `-mavx512f`. That
  measurement work is why this took one round where T-058's dictated comments took two.
- The evaluator treated a vacuous mutation row (`mutants_planted 0`) as its own responsibility: six
  hand plants each with the input that kills it, a reachability sweep of every alternative in the
  `wider` regex (no member dead, none missing), and a grep of each claimed Deviation against the
  plan line it cited before weighing it.

## What went wrong

- The plan dictated five claims its own appendices refute. The appendix measured *flag sets*; the
  sentences justifying them were written from recall beside the measurements. Four shapes:
  "zig cc otherwise targets the machine that runs it" (its row 1: the default target defines no
  wider macro at all); "a compiler that defines `__AMX*__` was told to target a CPU by name" (row F
  *chose* `-march=sapphirerapids` to stand for that case; the converse was never measured and
  `-mamx-tile` alone refutes it); "`-mno-sse3` drops `__SSE3__`, `__SSSE3__`, `__SSE4_1__`,
  `__SSE4_2__`" — four names for the five row 3 lists; and §6's "about 30 s" cold against Appendix
  C's own 10.7 s and 22.9 s. None needed a scratch copy, only a grep over a block already in the
  file.
- The one that reached the tree: "each pair is a different polynomial" (`run.sh:137-138`, printed
  into `tests/golden/ops/README.md:18-19`). The plan cited the `vec.h` line numbers of the three
  `ggml_v_expf` overloads and never compared their bodies; the `__m128` and `__m256` pairs take the
  same coefficients and differ only in FMA fusion, so it is the `__m512` pair that is another
  polynomial. The implementer refuted the neighbouring clause ("each moves every output word", 0 of
  640 move under `-mavx2 -mfma`) and kept this one — its own numbers said the pairs might be the
  same, and it did not re-read the surviving clause. That line is the round's only nit, and closing
  this run puts it in the nits backlog.
- No gate saw any of it, correctly: the diff is a shell script and the markdown it writes, so
  `mutants_planted 0` and the verdict rested entirely on hand evidence. The cost of the plan's false
  prose was not a round but the implementer's measuring pass and a follow-up task.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (Planner, dictated-comment lesson) | "two shapes refuted by the plan's own text" → four: the **because**-clause about the case *without* the flag, refuted by the appendix's no-flag row, and the **converse** of the premise a probe was chosen to stand for, plus a count that disagrees with its own row (T-063). | A plan whose appendix is measured and whose justification prose is recall. |
| `factory/agents/planner.md` (Guidance) | New bullet: write each dictated "why" from the appendix row that measured the absent-flag case; never extend a probe's chosen premise to its converse; a claim that two things *differ* needs the bodies diffed or the measured delta, never line numbers; a stated duration is the row's number. | The three false flag reasons and the `__m256`/`__m128` polynomial claim that became the nit. |
| `factory/agents/implementer.md` (Guidance, plan-comment bullet) | When measurement refutes a dictated sentence, re-read every clause you *keep* against the numbers you just pasted. | The clause that survived into the merged tree — the round's only nit, now a task. |
| `fitness/manifest.json` | None. Every gate held at the base tree's values, the diff adds no Zig line, and the analyzer measures nothing new here to ratchet. | — |

## Proposals

1. **Stale flag prose no role may touch.** `docs/ROADMAP.md:118` still promises the goldens are
   "reproduced byte for byte with `-mcpu=baseline -ffp-contract=off`", and `BACKLOG.md:961` repeats
   it; both have been false since this task, whose §9 put them out of scope and both sit outside
   `src/ tests/ bench/ build.zig`, so no role can fix them and no nit bullet can queue them. A human
   edit or a backlog task, with the flags now in use: `-O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma
   -mno-sse3 -ffp-contract=off`.
2. **`fitness/mutate.sh`'s "not applicable" wording is wrong about why.** It prints `no src/ or
   tests/ line changed` for a diff that changes 37 lines of `tests/golden/gen/run.sh`; the real
   reason is that no `.zig` line changed. The plan, the implementer and the evaluator each spent a
   paragraph reconciling it. Naming the actual reason (`no .zig line in the diff`) keeps the gate
   honest and the reports short.
