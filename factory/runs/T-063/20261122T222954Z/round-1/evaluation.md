VERDICT: APPROVE

## What I measured myself (scratch copy of `tests/` under `$TMPDIR`; nothing planted in the worktree)

- **Regeneration reproduces the tree.** `bash tests/golden/gen/run.sh` in the copy: exit 0, 21.77 s
  cold. All 27 tracked data files under `tests/golden/` hash equal to `692c739`, and
  `tests/golden/quant/README.md` too; `tests/golden/ops/README.md` is byte-identical to the
  worktree's regenerated copy. Acceptance line 1 holds.
- **Plan conformance.** `diff` of plan Appendix A (fence at plan.md:290-466, 175 lines) against
  `tests/golden/gen/run.sh` is exactly the three declared prose rewrites (lines 21-25, 32-35,
  132-140) — no undeclared change. Line numbers as designed: `cflags` 26-28, guard 29-42, probe 37,
  `if` 38; `git diff --numstat` `37 8` and `11 0`; `wc -l` 175 and 93. No `.zig` line, no new test,
  no `-mcpu`/`-march` anywhere in the script, no task id in either prose file.
- **Deviations audited** (all grepped in `plan.md` before weighing): plan.md:312 "zig cc otherwise
  targets the machine that runs it" — refuted by the plan's own row 1 (default defines no wider
  macro; I re-ran it); plan.md:322 lists four SSE3-family macros dropped by `-mno-sse3` while
  plan.md:206 counts five — I measured `-march=native` ±`-mno-sse3`: the delta is exactly `__SSE3__
  __SSSE3__ __SSE4A__ __SSE4_1__ __SSE4_2__`, so `__SSE4A__` belongs; plan.md:324 "a compiler that
  defines it was told to target a CPU by name" — false, `-mamx-tile` alone defines `__AMX_TILE__`
  (measured). All three deviations are corrections of false dictated text, not scope creep.

## Plants (the mutation tool planted 0 — see Notes — so these are the evidence)

Killed, i.e. the shipped code refuses and the mutant accepts, each with the input named:
`wider` reduced to `AVX512[A-Z0-9_]*` → `-mavx2` ACCEPTS; the `SSE3` alternative removed → `-msse3`
ACCEPTS; the `AMX[A-Z_]*` alternative removed → `-mamx-tile` ACCEPTS; the
`! grep -q '^#define __SSE2__ 1$'` clause deleted → `-mno-sse -mno-sse2` ACCEPTS; the probe line
stripped of `"${cflags[@]}"` (with `-mavx2` in `cflags`) → ACCEPTS, so the guard really is pinned to
the array the compiles use; the guard block moved below the first `zig cc -c` → `ggml.o` (1.28 MB)
exists at refusal where the shipped code leaves only `cpu/`, `ggml-version.h` and `macros.txt`.
Unchanged behaviour: with `-march=native` added and `-mno-sse3` dropped the guard refuses (SSE3
family defined) and accepts with it — that flag is the load-bearing one; each of the four AVX flags
is individually redundant under a native default (`-mno-avx` alone removes the family), which the
comment says out loud ("named anyway because those are the macros of ggml's own branches"). A
refusal leaves every golden's hash and mtime sum identical. Reachability sweep of the alternation:
removing any of `SSSE3, SSE4_1, SSE4_2, SSE4A, FMA, F16C, AVX, AVX2, AVX512` still refuses, because
every clang flag that defines one (`-msse3 -mssse3 -msse4.1 -msse4.2 -msse4a -mfma -mf16c -mavx
-mavx2 -mavx512f -mavx512vl -mavx512bw -mavx512bf16 -mavx512vnni -mavxvnni -mavxvnniint8 -mavxifma
-mavxneconvert -mvpclmulqdq -mavx512fp16`) also defines one that is listed — no member of the list
is dead, none is missing a reachable macro.

## Correctness

Probe output is written to `$build` outside the tree; an empty probe fails closed (the `__SSE2__`
clause fires); `|| true` on the offender grep keeps `set -e` from masking the message; `zig cc` and
`zig c++` emit the same macro set for the shipped array (both measured). The README's load-bearing
claims check out: `vec.cpp:419/423/427` is the `#if`/`#elif` chain; `vec.h:1264` is the
`#elif defined(__SSE2__)` branch with `ggml_v_expf`/`ggml_v_silu` at 1278/1309; `vec.o` built with
the shipped flags has 0 `ymm`, 0 `zmm`, 361 `xmm` references and the polynomial's `0x1.715476p+0`
(`3baab83f`) in `.rodata.cst16`, so the 640-element case (7696 = 16 + 2560 + 2560 + 4×640, 640 % 4
== 0, no scalar tail) does go through the `__m128` pair.

## Nits (non-blocking)

- `tests/golden/gen/run.sh:137-138` (written out at `tests/golden/ops/README.md:18-19`): "each pair
  is a different polynomial" is false for the `__m256` pair — `ggml_v_expf` at `vec.h:1215` and at
  `vec.h:1278` use the identical coefficient set and the identical sequence, differing only in that
  the `__m256` one fuses (`_mm256_fmadd_ps`) while the `__m128` one expands `MADD128`/`NMADD128` to
  `_mm_add_ps(_mm_mul_ps(…))` when `__FMA__` is off (`vec.h:1266-1272`); the pair that really is a
  different polynomial is `__m512` (`vec.h:1172`, `_mm512_scalef_ps` instead of the `k`/`s1`/`s2`
  scaling). The implementer's own rebuild agrees: 0 of 640 words differ under `-mavx2 -mfma`, 3 of
  640 under `-mavx512f -mavx512dq`. Say that instead — the `__m512` pair is another polynomial and
  moves words, the `__m256` pair is the same polynomial with fused multiply-add — then regenerate
  `tests/golden/ops/README.md` and re-run the hash loop.

## Notes

- The `no-surviving-mutants` / `mutation-score` gates are vacuous for this diff: `### Mutation: not
  applicable (no src/ or tests/ line changed …)`, `mutants_planted 0`. The tool plants only in Zig;
  the verdict rests on the hand plants above, not on that green row.
- The regex does not name `__AVXVNNI__` or `__AVXVNNIINT8__` (3 and 1 uses in the 20 compiled files),
  but `iqp.cpp:48` gates them behind `defined(__AVX2__)` and every clang flag I tried that defines
  them also defines `__AVX2__`, so no input reaches the gap; `__BMI2__`/`__POPCNT__`/`__LZCNT__`
  count 1/0/0 over those files (the one `__BMI2__` is `ggml_cpu_has_bmi2`, `ggml-cpu.c:3708`), as
  plan Appendix B row G claims. I am not asking for those alternatives.
- The pin is on the macros ggml dispatches on, not on encodings: with the shipped array this
  toolchain emits legacy `mulss`/`addss`, and with `-march=native` plus the five flags it emits
  VEX-encoded `vmulss` while the macros stay at the baseline. Same semantics, and plan §9 forbids
  `-march=`, so nothing in the script reaches it — the implementer's Concern is accurate (verified).
- The task's premise ("a build that defaults to AVX2 or AVX-512 … would move every SwiGLU output
  byte") is only true of AVX-512; the implementer's rebuild is the input that shows it. The pin is
  still needed, so this is a task-text observation, not a defect here.
- Plan §6 step 4's "about 30 s" cold is wrong in the plan (my cold run 21.77 s; the plan's own
  Appendix C measured 10.7 s and 22.9 s). Plan arithmetic, not the tree's.
- `docs/ROADMAP.md:118` and `BACKLOG.md:961` still say `-mcpu=baseline -ffp-contract=off` and are now
  false for the flags `run.sh` uses. Plan §9 puts both out of scope and both sit outside
  `src/ tests/ bench/ build.zig`, so no nit bullet can queue them; they are for the human.
